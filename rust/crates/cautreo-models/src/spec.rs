//! Speculative decoding for Qwen4 with its MTP (nextn) draft block, for one or many sessions.
//!
//! Every pass drafts tokens per session, verifies all sessions' rows in one trunk call and keeps
//! the prefix the trunk agrees with, so the output is the one plain decoding gives (for a sampler
//! too: each position's token is drawn from the trunk's logits, and drafts only decide how many
//! positions one pass covers). `Qwen4Model::spec_commit` ends the pass at any row, so a miss never
//! re-runs the trunk.
//!
//! How many tokens to draft is decided token by token: a draft is worth verifying when the chance
//! that it is reached and accepted pays for its row at the current speed, i.e.
//! `P(accepted) > seconds_per_row * tokens_per_second`. Row, draft and pass times are measured
//! while decoding, so the same code drafts long where rows are cheap and stops drafting where
//! they are not. The chance comes from a [`DraftScorer`]; the default calibrates the draft
//! block's own confidence. Another scorer (for example a trained decision model reading the
//! draft block's hidden state) plugs in through [`SpecDecoder::with_scorer`].
use crate::{Model, MtpCache, MtpMark, Qwen4Model, State};
use cautreo_formats::ModelSource;
use std::time::Instant;

/// What is known about one drafted token before it is verified.
pub struct DraftFeat<'a> {
    pub session: usize,
    /// 0 for the first draft of the pass.
    pub depth: usize,
    pub token: u32,
    /// Draft probability of `token`, and of the runner-up.
    pub p1: f32,
    pub p2: f32,
    /// The draft block's residual for this row (`hc * d` floats).
    pub hidden: &'a [f32],
}

/// Estimates whether a drafted token will be accepted, given that all drafts before it were.
pub trait DraftScorer: Send {
    fn accept_prob(&mut self, f: &DraftFeat<'_>) -> f32;
    /// One verified draft: `f`'s `(depth, p1)` and whether the trunk agreed. Drafts after the
    /// first miss are not reported.
    fn outcome(&mut self, _depth: usize, _p1: f32, _accepted: bool) {}
}

/// Default scorer: acceptance counts per depth and confidence bin, starting from the draft
/// probability itself.
pub struct Calibrated {
    n: [[(f32, f32); 10]; 4],
}

impl Default for Calibrated {
    fn default() -> Self {
        // each bin starts as 6 observations at its own mid-point
        let b = std::array::from_fn(|i| ((i as f32 + 0.5) / 10.0 * 6.0, 6.0));
        Self { n: [b; 4] }
    }
}

impl Calibrated {
    fn bin(depth: usize, p: f32) -> (usize, usize) {
        (depth.min(3), ((p * 10.0) as usize).min(9))
    }
}

impl DraftScorer for Calibrated {
    fn accept_prob(&mut self, f: &DraftFeat<'_>) -> f32 {
        let (d, b) = Self::bin(f.depth, f.p1);
        let (a, n) = self.n[d][b];
        a / n
    }
    fn outcome(&mut self, depth: usize, p1: f32, accepted: bool) {
        let (d, b) = Self::bin(depth, p1);
        let c = &mut self.n[d][b];
        if c.1 > 200.0 {
            *c = (c.0 * 0.5, c.1 * 0.5);
        }
        c.0 += accepted as u8 as f32;
        c.1 += 1.0;
    }
}

/// Running fit of `seconds = a + b * rows` for the verify pass, the time of one draft step, and
/// the speed reached.
#[derive(Clone, Debug, Default)]
pub struct Cost {
    w: f64,
    sn: f64,
    snn: f64,
    st: f64,
    snt: f64,
    draft: f64,
    tok: f64,
    sec: f64,
}

impl Cost {
    const KEEP: f64 = 0.97;
    fn verify(&mut self, rows: usize, s: f64) {
        let n = rows as f64;
        for v in [&mut self.w, &mut self.sn, &mut self.snn, &mut self.st, &mut self.snt] {
            *v *= Self::KEEP;
        }
        self.w += 1.0;
        self.sn += n;
        self.snn += n * n;
        self.st += s;
        self.snt += n * s;
    }
    fn draft_step(&mut self, s: f64) {
        self.draft = if self.draft == 0.0 { s } else { 0.9 * self.draft + 0.1 * s };
    }
    fn pass(&mut self, tokens: usize, s: f64) {
        self.tok = self.tok * Self::KEEP + tokens as f64;
        self.sec = self.sec * Self::KEEP + s;
    }
    /// Seconds one more row adds to a verify pass.
    pub fn per_row(&self) -> f64 {
        let mean_n = self.sn / self.w.max(1.0);
        let mean_t = self.st / self.w.max(1.0);
        let var = self.snn / self.w.max(1.0) - mean_n * mean_n;
        let per = mean_t / mean_n.max(1.0);
        if var < 0.05 {
            return 0.3 * per;
        }
        ((self.snt / self.w - mean_n * mean_t) / var).clamp(0.05 * per, per)
    }
    /// Seconds one draft step takes.
    pub fn per_draft(&self) -> f64 {
        self.draft
    }
    /// Tokens per second reached lately.
    pub fn speed(&self) -> f64 {
        if self.sec > 0.0 { self.tok / self.sec } else { 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpecConfig {
    /// Most drafts per session and pass (0: plain decoding).
    pub max_draft: usize,
    /// Always draft `max_draft` tokens instead of deciding per token.
    pub fixed: bool,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self { max_draft: 5, fixed: false }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    pub passes: usize,
    pub rows: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_s: f64,
    pub verify_s: f64,
    pub commit_s: f64,
}

/// One sequence being decoded.
pub struct SpecSession {
    st: Box<dyn State>,
    mtp: Option<MtpCache>,
    mark: MtpMark,
    /// last emitted token, not fed yet
    tok: u32,
    /// trunk residual of the last fed position
    prev_h: Vec<f32>,
    /// tokens fed to the trunk
    len: usize,
    /// accepted drafts to re-feed to the draft block with the trunk's true residuals
    refeed: Vec<(u32, Vec<f32>, usize)>,
    /// the draft block has already consumed `tok` in this pass
    primed: bool,
}

impl SpecSession {
    pub fn last_token(&self) -> u32 {
        self.tok
    }
    /// Tokens the trunk has consumed (`last_token` comes after them).
    pub fn fed(&self) -> usize {
        self.len
    }
    pub fn state(&self) -> &dyn State {
        self.st.as_ref()
    }
}

pub struct SpecDecoder<'m, S: ModelSource + Send + Sync> {
    m: &'m Qwen4Model<S>,
    cfg: SpecConfig,
    scorer: Box<dyn DraftScorer>,
    cost: Cost,
    pub stats: SpecStats,
}

fn top2(l: &[f32]) -> (u32, f32, f32) {
    let (mut i1, mut v1, mut v2) = (0usize, f32::MIN, f32::MIN);
    for (i, &v) in l.iter().enumerate() {
        if v > v1 {
            (v2, v1, i1) = (v1, v, i);
        } else if v > v2 {
            v2 = v;
        }
    }
    let z: f32 = l.iter().map(|v| (v - v1).exp()).sum();
    (i1 as u32, 1.0 / z, (v2 - v1).exp() / z)
}

impl<'m, S: ModelSource + Send + Sync> SpecDecoder<'m, S> {
    pub fn new(m: &'m Qwen4Model<S>, cfg: SpecConfig) -> Self {
        Self { m, cfg, scorer: Box::new(Calibrated::default()), cost: Cost::default(), stats: SpecStats::default() }
    }

    pub fn with_scorer(mut self, s: Box<dyn DraftScorer>) -> Self {
        self.scorer = s;
        self
    }

    pub fn cost(&self) -> &Cost {
        &self.cost
    }

    /// Prefills several prompts together. `pick(i, logits)` chooses the first token of prompt `i`.
    pub fn start(&mut self, prompts: &[&[u32]], pick: &mut dyn FnMut(usize, &[f32]) -> u32) -> Result<Vec<SpecSession>, String> {
        if prompts.iter().any(|p| p.is_empty()) {
            return Err("empty prompt".into());
        }
        let mut sts: Vec<Box<dyn State>> = prompts.iter().map(|_| self.m.new_state()).collect();
        let skips: Vec<usize> = prompts.iter().map(|p| p.len() - 1).collect();
        let (lg, res) = {
            let mut r: Vec<&mut dyn State> = Vec::with_capacity(sts.len());
            for s in sts.iter_mut() {
                r.push(s.as_mut());
            }
            self.m.forward_multi_logits_res(prompts, &mut r, &skips)?
        };
        let mut mtps: Vec<Option<MtpCache>> = prompts.iter().map(|_| if self.cfg.max_draft > 0 { self.m.mtp_cache() } else { None }).collect();
        if mtps.iter().all(|m| m.is_some()) {
            // the draft block's row for position q takes token q and the trunk residual of q - 1
            let zero = vec![0f32; res[0][0].len()];
            let (mut sess, mut toks, mut hid, mut pos) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (s, p) in prompts.iter().enumerate() {
                for (q, t) in p.iter().enumerate() {
                    sess.push(s);
                    toks.push(*t);
                    hid.push(if q == 0 { zero.as_slice() } else { res[s][q - 1].as_slice() });
                    pos.push(q);
                }
            }
            let want = vec![false; toks.len()];
            let mut mr: Vec<&mut MtpCache> = mtps.iter_mut().flatten().collect();
            self.m.mtp_step_rows(&mut mr, &sess, &toks, &hid, &pos, &want)?;
        }
        Ok(sts
            .into_iter()
            .zip(mtps)
            .enumerate()
            .map(|(i, (st, mtp))| SpecSession {
                st,
                mtp,
                mark: MtpMark::default(),
                tok: pick(i, &lg[i][0]),
                prev_h: res[i].last().cloned().unwrap_or_default(),
                len: prompts[i].len(),
                refeed: Vec::new(),
                primed: false,
            })
            .collect())
    }

    /// An empty session, to be filled by `feed`.
    pub fn open(&self) -> SpecSession {
        SpecSession {
            st: self.m.new_state(),
            mtp: if self.cfg.max_draft > 0 { self.m.mtp_cache() } else { None },
            mark: MtpMark::default(),
            tok: 0,
            prev_h: Vec::new(),
            len: 0,
            refeed: Vec::new(),
            primed: false,
        }
    }

    /// Reads `toks` after what `s` has consumed (not after `last_token`, which only counts once
    /// it is fed) and returns the logits of the last one. Call `set_next` before `step`.
    pub fn feed(&mut self, s: &mut SpecSession, toks: &[u32]) -> Result<Vec<f32>, String> {
        let Some(last) = toks.len().checked_sub(1) else { return Err("nothing to feed".into()) };
        self.m.spec_begin(s.st.as_mut())?;
        let (mut lg, mut res) = self.m.forward_multi_logits_res(&[toks], &mut [s.st.as_mut()], &[last])?;
        self.m.spec_commit(s.st.as_mut(), toks.len())?;
        let res = std::mem::take(&mut res[0]);
        if let Some(c) = s.mtp.as_mut() {
            let zero = vec![0f32; res[0].len()];
            let old = std::mem::take(&mut s.refeed);
            let (mut tk, mut hid, mut pos) = (Vec::new(), Vec::new(), Vec::new());
            for (t, h, p) in &old {
                tk.push(*t);
                hid.push(h.as_slice());
                pos.push(*p);
            }
            for (q, t) in toks.iter().enumerate() {
                tk.push(*t);
                hid.push(match q {
                    0 if s.prev_h.is_empty() => zero.as_slice(),
                    0 => s.prev_h.as_slice(),
                    _ => res[q - 1].as_slice(),
                });
                pos.push(s.len + q);
            }
            let n = tk.len();
            self.m.mtp_step_rows(&mut [c], &vec![0; n], &tk, &hid, &pos, &vec![false; n])?;
        }
        s.prev_h = res[last].clone();
        s.len += toks.len();
        Ok(lg[0].pop().unwrap_or_default())
    }

    /// The token drawn from `feed`'s logits.
    pub fn set_next(&self, s: &mut SpecSession, tok: u32) {
        s.tok = tok;
    }

    /// One pass over `ss`. `room[i]` caps the tokens session `i` may emit (at least 1);
    /// `pick(i, logits)` draws a token from the trunk's logits, position by position, and is
    /// called exactly once per emitted token. Returns the new tokens per session.
    pub fn step(&mut self, ss: &mut [&mut SpecSession], room: &[usize], pick: &mut dyn FnMut(usize, &[f32]) -> u32) -> Result<Vec<Vec<u32>>, String> {
        let t_pass = Instant::now();
        let n = ss.len();
        let mut drafts: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        self.draft(ss, room, &mut drafts)?;
        self.stats.draft_s += t_pass.elapsed().as_secs_f64();
        // verify
        let feeds: Vec<Vec<u32>> = ss.iter().zip(&drafts).map(|(s, d)| std::iter::once(s.tok).chain(d.iter().map(|x| x.0)).collect()).collect();
        let rows: usize = feeds.iter().map(|f| f.len()).sum();
        let tv = Instant::now();
        for s in ss.iter_mut() {
            self.m.spec_begin(s.st.as_mut())?;
        }
        let toks: Vec<&[u32]> = feeds.iter().map(|f| f.as_slice()).collect();
        let (lgs, hs) = {
            let mut r: Vec<&mut dyn State> = Vec::with_capacity(n);
            for s in ss.iter_mut() {
                r.push(s.st.as_mut());
            }
            self.m.forward_multi_logits_res(&toks, &mut r, &vec![0; n])?
        };
        let v = tv.elapsed().as_secs_f64();
        self.cost.verify(rows, v);
        self.stats.verify_s += v;
        self.stats.passes += 1;
        self.stats.rows += rows;
        let tc = Instant::now();
        let mut out = Vec::with_capacity(n);
        let mut emitted = 0;
        for (i, s) in ss.iter_mut().enumerate() {
            let d = &drafts[i];
            let mut got = Vec::with_capacity(d.len() + 1);
            for k in 0..=d.len() {
                let t = pick(i, &lgs[i][k]);
                got.push(t);
                if k < d.len() {
                    self.scorer.outcome(k, d[k].1, t == d[k].0);
                    if t != d[k].0 {
                        break;
                    }
                }
            }
            let j = got.len() - 1; // accepted drafts
            self.m.spec_commit(s.st.as_mut(), j + 1)?;
            if let Some(mc) = s.mtp.as_mut() {
                let primed = std::mem::take(&mut s.primed);
                if primed {
                    mc.rollback(&s.mark)?;
                }
                if !primed {
                    // nothing was drafted: the draft block still has to see the fed token
                    s.refeed.push((s.tok, std::mem::take(&mut s.prev_h), s.len));
                }
                for r in 1..=j {
                    s.refeed.push((d[r - 1].0, hs[i][r - 1].clone(), s.len + r));
                }
            }
            s.prev_h = hs[i][j].clone();
            s.len += j + 1;
            s.tok = got[j];
            self.stats.drafted += d.len();
            self.stats.accepted += j;
            emitted += got.len();
            out.push(got);
        }
        self.stats.commit_s += tc.elapsed().as_secs_f64();
        self.cost.pass(emitted, t_pass.elapsed().as_secs_f64());
        Ok(out)
    }

    fn draft(&mut self, ss: &mut [&mut SpecSession], room: &[usize], drafts: &mut [Vec<(u32, f32)>]) -> Result<(), String> {
        // the first passes try different lengths so the row cost can be fitted
        let probe = [1usize, 3, 2, 3].get(self.stats.passes).copied();
        let cap = |i: usize| self.cfg.max_draft.min(room[i].saturating_sub(1)).min(if self.cfg.fixed { usize::MAX } else { probe.unwrap_or(usize::MAX) });
        let mut act: Vec<usize> = (0..ss.len()).filter(|&i| ss[i].mtp.is_some() && cap(i) > 0).collect();
        let mut reach = vec![1f32; ss.len()];
        let speed = self.cost.speed();
        let mut last: Vec<(u32, Vec<f32>)> = ss.iter().map(|s| (s.tok, Vec::new())).collect();
        let mut depth = 0;
        while !act.is_empty() {
            let td = Instant::now();
            let (mut sess, mut toks, mut hid, mut pos, mut want) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut refeeds: Vec<Vec<(u32, Vec<f32>, usize)>> = vec![Vec::new(); ss.len()];
            if depth == 0 {
                for &i in &act {
                    refeeds[i] = std::mem::take(&mut ss[i].refeed);
                }
            }
            for &i in &act {
                for (t, h, p) in &refeeds[i] {
                    sess.push(i);
                    toks.push(*t);
                    hid.push(h.as_slice());
                    pos.push(*p);
                    want.push(false);
                }
                sess.push(i);
                toks.push(last[i].0);
                hid.push(if depth == 0 { ss[i].prev_h.as_slice() } else { last[i].1.as_slice() });
                pos.push(ss[i].len + depth);
                want.push(true);
            }
            let (lg, mut res) = {
                // `mtp_step_rows` wants a cache per session index: idle sessions lend theirs
                let mut taken: Vec<(usize, MtpCache)> = Vec::new();
                let hid_own: Vec<Vec<f32>> = hid.iter().map(|h| h.to_vec()).collect();
                drop(hid);
                let mut map = vec![usize::MAX; ss.len()];
                for &i in &act {
                    if let Some(c) = ss[i].mtp.take() {
                        map[i] = taken.len();
                        taken.push((i, c));
                    }
                }
                let sx: Vec<usize> = sess.iter().map(|&i| map[i]).collect();
                let hr: Vec<&[f32]> = hid_own.iter().map(|h| h.as_slice()).collect();
                let r = {
                    let mut mr: Vec<&mut MtpCache> = taken.iter_mut().map(|(_, c)| c).collect();
                    self.m.mtp_step_rows_short(&mut mr, &sx, &toks, &hr, &pos, &want)
                };
                for (i, c) in taken {
                    ss[i].mtp = Some(c);
                }
                r?
            };
            let dt = td.elapsed().as_secs_f64();
            if depth > 0 {
                self.cost.draft_step(dt);
            }
            let (row_s, step_s) = (self.cost.per_row(), self.cost.per_draft().max(0.5 * dt * (depth > 0) as u8 as f64));
            let mut next = Vec::new();
            for (r, &i) in sess.iter().enumerate() {
                if !want[r] {
                    continue;
                }
                if depth == 0 {
                    let s = &mut *ss[i];
                    if let Some(c) = &s.mtp {
                        c.mark(&mut s.mark);
                    }
                    s.primed = true;
                }
                let (ti, p1, p2) = top2(&lg[r]);
                let t = self.m.draft_ids().map_or(ti, |ids| ids[ti as usize]);
                let a = self.scorer.accept_prob(&DraftFeat { session: i, depth, token: t, p1, p2, hidden: &res[r] });
                reach[i] *= a.clamp(0.0, 1.0);
                let free = self.cfg.fixed || probe.is_some();
                // worth a row at the current speed?
                if !free && (reach[i] as f64) < row_s * speed {
                    continue;
                }
                drafts[i].push((t, p1));
                // worth another draft step? its row must pay too, with the same confidence again
                let again = drafts[i].len() < cap(i) && (free || (reach[i] * a) as f64 > (row_s + step_s / act.len() as f64) * speed);
                if again {
                    last[i] = (t, std::mem::take(&mut res[r]));
                    next.push(i);
                }
            }
            act = next;
            depth += 1;
        }
        Ok(())
    }
}
