//! Reuse of prompt state across requests and conversations (design and criteria: 05h).
//!
//! A hybrid model (linear attention + KV) cannot rewind its recurrent state, so a request can
//! only continue from a state taken exactly at a prefix of its prompt. The cache keeps:
//! - the live state of every recent conversation (moved, never copied, when it is continued);
//! - snapshots at message starts (token `boundary`, e.g. `<|im_start|>`): the end of the first
//!   message (a system prompt shared by new conversations) and the start of the last user
//!   message (an edit or a regenerate of the last question).
//!
//! All of it lives under one RAM budget, least recently used first out.

use crate::decoder::{DecoderModel, Snapshot};
use crate::{Model, State};
use cautreo_formats::ModelSource;
use std::time::Instant;

/// Result of one request.
#[derive(Debug, Clone)]
pub struct Reply {
    pub tokens: Vec<u32>,
    /// Prompt tokens served from a kept state.
    pub reused: usize,
    /// Prompt tokens that went through the model.
    pub prefilled: usize,
    pub prompt_s: f64,
    pub gen_s: f64,
    /// Bytes held by the cache after the request (live states + snapshots).
    pub cache_bytes: usize,
}

struct Live {
    hist: Vec<u32>,
    st: Box<dyn State>,
    used: u64,
}

struct Snap {
    hist: Vec<u32>,
    snap: Snapshot,
    used: u64,
}

pub struct PromptCache<'m, S: ModelSource + Send + Sync> {
    m: &'m DecoderModel<S>,
    live: Vec<Live>,
    snaps: Vec<Snap>,
    boundary: Option<u32>,
    budget: usize,
    clock: u64,
    enabled: bool,
}

/// A snapshot point closer than this to the known state is taken at the known state instead.
const NEAR_CUT: usize = 8;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
        .0 as u32
}

impl<'m, S: ModelSource + Send + Sync> PromptCache<'m, S> {
    /// `budget` bytes for everything kept between requests; `enabled = false` recomputes every
    /// prompt from scratch (reference for correctness checks).
    pub fn new(m: &'m DecoderModel<S>, boundary: Option<u32>, budget: usize, enabled: bool) -> Self {
        PromptCache { m, live: Vec::new(), snaps: Vec::new(), boundary, budget, clock: 0, enabled }
    }

    pub fn bytes(&self) -> usize {
        self.live.iter().map(|l| self.m.state_bytes(l.st.as_ref())).sum::<usize>()
            + self.snaps.iter().map(|s| s.snap.bytes()).sum::<usize>()
    }

    /// Greedy `n` tokens after `prompt`.
    pub fn generate(&mut self, prompt: &[u32], n: usize) -> Result<Reply, String> {
        if prompt.is_empty() || n == 0 {
            return Err("empty prompt or n = 0".into());
        }
        self.clock += 1;
        let t0 = Instant::now();
        let is_prefix = |h: &[u32]| h.len() < prompt.len() && prompt[..h.len()] == *h;
        let (mut st, reused) = if !self.enabled {
            (self.m.new_state(), 0)
        } else {
            let bl = (0..self.live.len())
                .filter(|&i| is_prefix(&self.live[i].hist))
                .max_by_key(|&i| self.live[i].hist.len());
            let bs = (0..self.snaps.len())
                .filter(|&i| is_prefix(&self.snaps[i].hist))
                .max_by_key(|&i| self.snaps[i].hist.len());
            let ll = bl.map_or(0, |i| self.live[i].hist.len());
            let sl = bs.map_or(0, |i| self.snaps[i].hist.len());
            if ll > 0 && ll >= sl {
                (self.live.swap_remove(bl.unwrap()).st, ll)
            } else if sl > 0 {
                let i = bs.unwrap();
                self.snaps[i].used = self.clock;
                let mut st = self.m.new_state();
                self.m.restore(st.as_mut(), &self.snaps[i].snap)?;
                (st, sl)
            } else {
                (self.m.new_state(), 0)
            }
        };
        // Snapshot points inside the part still to be fed.
        let mut cuts = Vec::new();
        if let (true, Some(b)) = (self.enabled, self.boundary) {
            let starts: Vec<usize> =
                (1..prompt.len()).filter(|&i| prompt[i] == b).collect();
            let mut want = Vec::new();
            if let Some(&first) = starts.first() {
                want.push(first);
            }
            if starts.len() >= 2 {
                want.push(starts[starts.len() - 2]);
            }
            want.sort_unstable();
            want.dedup();
            for p in want {
                let known = self.snaps.iter().any(|s| s.hist.len() == p && s.hist[..] == prompt[..p]);
                if p > reused && !known {
                    cuts.push(p);
                }
            }
        }
        let mut pos = reused;
        for &c in &cuts {
            if c - pos <= NEAR_CUT {
                // A few tokens past what is already known: a separate forward for them would
                // cost a whole pass over the weights. Keep the state at `pos` instead; an edit
                // from `c` replays only those few tokens.
                let known = self.snaps.iter().any(|s| s.hist.len() == pos && s.hist[..] == prompt[..pos]);
                if pos > 0 && !known {
                    let snap = self.m.snapshot(st.as_ref())?;
                    self.snaps.push(Snap { hist: prompt[..pos].to_vec(), snap, used: self.clock });
                }
                continue;
            }
            self.m.forward(&prompt[pos..c], st.as_mut())?;
            let snap = self.m.snapshot(st.as_ref())?;
            self.snaps.push(Snap { hist: prompt[..c].to_vec(), snap, used: self.clock });
            pos = c;
        }
        let mut lg = self.m.forward(&prompt[pos..], st.as_mut())?;
        let prompt_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(n);
        loop {
            out.push(argmax(&lg));
            if out.len() == n {
                break;
            }
            lg = self.m.forward(&out[out.len() - 1..], st.as_mut())?;
        }
        let gen_s = t1.elapsed().as_secs_f64();
        if self.enabled {
            let mut hist = prompt.to_vec();
            hist.extend_from_slice(&out[..n - 1]);
            self.live.push(Live { hist, st, used: self.clock });
            self.evict();
        }
        Ok(Reply {
            tokens: out,
            reused,
            prefilled: prompt.len() - reused,
            prompt_s,
            gen_s,
            cache_bytes: self.bytes(),
        })
    }

    /// Drops least recently used live states and snapshots until under budget. The state used
    /// by the current request is kept.
    fn evict(&mut self) {
        while self.bytes() > self.budget {
            let lv = self
                .live
                .iter()
                .enumerate()
                .filter(|(_, l)| l.used != self.clock)
                .min_by_key(|(_, l)| l.used)
                .map(|(i, l)| (l.used, i));
            let sn = self
                .snaps
                .iter()
                .enumerate()
                .filter(|(_, s)| s.used != self.clock)
                .min_by_key(|(_, s)| s.used)
                .map(|(i, s)| (s.used, i));
            match (lv, sn) {
                (Some((a, i)), Some((b, _))) if a <= b => {
                    self.live.swap_remove(i);
                }
                (_, Some((_, j))) => {
                    self.snaps.swap_remove(j);
                }
                (Some((_, i)), None) => {
                    self.live.swap_remove(i);
                }
                (None, None) => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{SynthModel, SynthSpec};

    const B: u32 = 47; // stands in for <|im_start|>

    fn hybrid() -> DecoderModel<SynthModel> {
        let mut spec = SynthSpec::tiny("qwen3next");
        let t = ["linear_attention", "linear_attention", "full_attention"];
        spec.n_layers = t.len();
        spec.layer_types = Some(t.iter().map(|s| s.to_string()).collect());
        spec.max_ctx = 512;
        DecoderModel::load(SynthModel::build(&spec)).unwrap()
    }

    fn msg(role: u32, body: &[u32]) -> Vec<u32> {
        let mut v = vec![B, role];
        v.extend_from_slice(body);
        v.push(45);
        v
    }

    /// Runs the 05h scenario on `pc`; returns every reply (tokens, reused).
    fn scenario(pc: &mut PromptCache<'_, SynthModel>) -> Vec<(Vec<u32>, usize)> {
        let sys = msg(1, &[3, 4, 5, 6, 7, 8, 9, 10]);
        let user = |k: u32| msg(2, &[11 + k, 12 + k, 13, 14]);
        let head = [B, 44];
        let mut out = Vec::new();
        let mut ask = |pc: &mut PromptCache<'_, SynthModel>, hist: &[u32]| {
            let r = pc.generate(hist, 5).unwrap();
            out.push((r.tokens.clone(), r.reused));
            r.tokens
        };
        let mut c1 = sys.clone();
        let mut turn_starts = Vec::new();
        for k in 0..4 {
            turn_starts.push(c1.len());
            c1.extend(user(k));
            c1.extend(head);
            let g = ask(pc, &c1);
            c1.extend(&g);
            c1.push(45);
        }
        // edit the third question
        let mut e = c1[..turn_starts[2]].to_vec();
        e.extend(user(9));
        e.extend(head);
        ask(pc, &e);
        // new conversation, same system prompt
        let mut c2 = sys.clone();
        c2.extend(user(5));
        c2.extend(head);
        ask(pc, &c2);
        // back to conversation 1
        c1.extend(user(6));
        c1.extend(head);
        ask(pc, &c1);
        out
    }

    #[test]
    fn reuse_gives_the_same_tokens_and_skips_work() {
        let m = hybrid();
        let want = scenario(&mut PromptCache::new(&m, Some(B), 0, false));
        let got = scenario(&mut PromptCache::new(&m, Some(B), usize::MAX, true));
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert_eq!(w.0, g.0, "request {i}");
        }
        let reused: Vec<usize> = got.iter().map(|r| r.1).collect();
        assert_eq!(reused[0], 0);
        assert!(reused[1..].iter().all(|&r| r > 0), "{reused:?}");
        // edit restarts at the third question, new conversation after the system prompt
        assert_eq!(reused[5], 11, "{reused:?}");
        // the edit starts from the state kept at the end of the second turn's prompt+reply
        // (2 tokens before the third question: last reply token and end-of-message are replayed)
        assert_eq!(reused[4], 39, "{reused:?}");
        // a zero budget keeps only what the current request uses, and is still correct
        let tight = scenario(&mut PromptCache::new(&m, Some(B), 0, true));
        for (w, g) in want.iter().zip(&tight) {
            assert_eq!(w.0, g.0);
        }
    }
}
