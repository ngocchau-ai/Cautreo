//! Prompt prefix cache shared by every request (every lane) of the server.
//!
//! A hybrid model (linear attention + KV) cannot rewind its recurrent state, so a request can only
//! continue from a state taken exactly at a prefix of its prompt. Two kinds of entries are kept:
//! - the state each finished request leaves (prompt + fed reply): the next turn of that
//!   conversation continues from it. Taken by one request (moved, not copied).
//! - copies taken at message starts (`<|im_start|>`): the end of the first message (a system
//!   prompt shared by every lane), the start of the last user message and of the reply. Copied
//!   out, so any number of lanes start from the same one.
//!
//! One RAM budget for all of it: finished requests' states out first, then least recently used
//! copies. `CAUTREO_PREFIX_CACHE_MB` sets the budget
//! (default 512, 0 turns the cache off and every prompt is computed from scratch).

use cautreo_models::{Model, State};
use std::sync::Mutex;

/// A cut closer than this to the known state is skipped: a separate forward for a few tokens
/// costs one more pass over the weights.
const NEAR_CUT: usize = 8;

/// State after a prefill, the last token's logits, prompt tokens reused from the cache.
pub(crate) type Prefilled = (Box<dyn State>, Vec<f32>, usize);

struct Entry {
    hist: Vec<u32>,
    st: Box<dyn State>,
    bytes: usize,
    used: u64,
    /// End state of a request (moved out when continued), else a shared copy.
    live: bool,
}

#[derive(Default)]
struct Slots {
    /// Model the states belong to (`Arc` data pointer); a model swap empties the cache.
    owner: usize,
    entries: Vec<Entry>,
    clock: u64,
}

pub(crate) struct PrefixCache {
    budget: usize,
    slots: Mutex<Slots>,
}

impl PrefixCache {
    pub fn new(budget: usize) -> Self {
        PrefixCache { budget, slots: Mutex::new(Slots::default()) }
    }

    pub fn from_env() -> Self {
        let mb = std::env::var("CAUTREO_PREFIX_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512);
        Self::new(mb << 20)
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    pub fn bytes(&self) -> usize {
        self.slots.lock().map(|s| s.entries.iter().map(|e| e.bytes).sum()).unwrap_or(0)
    }

    fn lock(&self, owner: usize) -> Option<std::sync::MutexGuard<'_, Slots>> {
        let mut s = self.slots.lock().ok()?;
        if s.owner != owner {
            s.entries.clear();
            s.owner = owner;
        }
        Some(s)
    }

    /// State to start `prompt` from and how many of its tokens it already holds. At least one
    /// prompt token is always left to feed (the request needs its logits).
    pub fn take(&self, model: &dyn Model, owner: usize, prompt: &[u32]) -> (Box<dyn State>, usize) {
        if !self.enabled() {
            return (model.new_state(), 0);
        }
        let Some(mut s) = self.lock(owner) else { return (model.new_state(), 0) };
        s.clock += 1;
        let clock = s.clock;
        let best = s
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.hist.len() < prompt.len() && prompt[..e.hist.len()] == e.hist[..])
            .max_by_key(|(_, e)| (e.hist.len(), e.live))
            .map(|(i, _)| i);
        let Some(i) = best else { return (model.new_state(), 0) };
        let n = s.entries[i].hist.len();
        if s.entries[i].live {
            return (s.entries.swap_remove(i).st, n);
        }
        s.entries[i].used = clock;
        match model.fork_state(s.entries[i].st.as_ref()) {
            Some(st) => (st, n),
            None => (model.new_state(), 0),
        }
    }

    /// Message starts after `from` worth a copy: end of the first message, start of the last
    /// user message, start of the reply. Sorted, not yet kept, each before the prompt's end.
    pub fn cuts(&self, owner: usize, prompt: &[u32], from: usize, boundary: Option<u32>) -> Vec<usize> {
        let Some(b) = boundary.filter(|_| self.enabled()) else { return Vec::new() };
        let starts: Vec<usize> = (1..prompt.len()).filter(|&i| prompt[i] == b).collect();
        let mut want: Vec<usize> = Vec::new();
        want.extend(starts.first());
        if starts.len() >= 2 {
            want.push(starts[starts.len() - 2]);
        }
        want.extend(starts.last());
        want.sort_unstable();
        want.dedup();
        let Some(s) = self.lock(owner) else { return Vec::new() };
        let mut pos = from;
        let mut out = Vec::new();
        for c in want {
            if c <= pos + NEAR_CUT || c >= prompt.len() {
                continue;
            }
            if s.entries.iter().any(|e| !e.live && e.hist.len() == c && e.hist[..] == prompt[..c]) {
                continue;
            }
            out.push(c);
            pos = c;
        }
        out
    }

    /// Marks the copy holding exactly `hist` as just used (a request started from it has
    /// finished, so its own new entries do not push the shared prefix out first).
    pub fn touch(&self, owner: usize, hist: &[u32]) {
        if hist.is_empty() {
            return;
        }
        let Some(mut s) = self.lock(owner) else { return };
        s.clock += 1;
        let clock = s.clock;
        if let Some(e) = s.entries.iter_mut().find(|e| !e.live && e.hist[..] == *hist) {
            e.used = clock;
        }
    }

    /// Starts `prompt` from the longest kept prefix, feeds the rest and keeps copies at message
    /// starts on the way. Returns the state, the last token's logits and the reused token count.
    pub fn prefill(
        &self,
        model: &dyn Model,
        owner: usize,
        prompt: &[u32],
        boundary: Option<u32>,
    ) -> Result<Prefilled, String> {
        let (mut st, reused) = self.take(model, owner, prompt);
        let mut pos = reused;
        for c in self.cuts(owner, prompt, reused, boundary) {
            model.forward(&prompt[pos..c], st.as_mut())?;
            if let Some(copy) = model.fork_state(st.as_ref()) {
                self.put(model, owner, prompt[..c].to_vec(), copy, false);
            }
            pos = c;
        }
        let logits = model.forward(&prompt[pos..], st.as_mut())?;
        Ok((st, logits, reused))
    }

    /// Keeps `st` (holding exactly `hist`). Drops least recently used entries over budget; an
    /// entry larger than the whole budget is not kept.
    pub fn put(&self, model: &dyn Model, owner: usize, hist: Vec<u32>, st: Box<dyn State>, live: bool) {
        if !self.enabled() || hist.is_empty() {
            return;
        }
        let bytes = model.state_bytes(st.as_ref());
        if bytes == 0 || bytes > self.budget {
            return;
        }
        let Some(mut s) = self.lock(owner) else { return };
        s.clock += 1;
        let used = s.clock;
        // Same tokens already kept: keep the newer one only.
        s.entries.retain(|e| !(e.live == live && e.hist == hist));
        s.entries.push(Entry { hist, st, bytes, used, live });
        while s.entries.iter().map(|e| e.bytes).sum::<usize>() > self.budget {
            let Some(i) = s
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.used != used)
                // Finished requests' states go first: a chat template usually re-renders the
                // reply differently, so they are the least likely to be continued.
                .min_by_key(|(_, e)| (!e.live, e.used))
                .map(|(i, _)| i)
            else {
                break;
            };
            s.entries.swap_remove(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_models::testutil::{SynthModel, SynthSpec};
    use cautreo_models::DecoderModel;

    const B: u32 = 47; // stands in for <|im_start|>

    fn hybrid() -> DecoderModel<SynthModel> {
        let mut spec = SynthSpec::tiny("qwen3next");
        let t = ["linear_attention", "linear_attention", "full_attention"];
        spec.n_layers = t.len();
        spec.layer_types = Some(t.iter().map(|s| s.to_string()).collect());
        spec.max_ctx = 512;
        DecoderModel::load(SynthModel::build(&spec)).unwrap()
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32
    }

    /// Greedy `n` tokens, as the server does: the last token is sampled but not fed.
    fn ask(pc: &PrefixCache, m: &dyn Model, prompt: &[u32], n: usize) -> (Vec<u32>, usize) {
        let (mut st, mut lg, reused) = pc.prefill(m, 1, prompt, Some(B)).unwrap();
        let mut fed = prompt.to_vec();
        let mut out = Vec::new();
        loop {
            out.push(argmax(&lg));
            if out.len() == n {
                break;
            }
            lg = m.forward(&out[out.len() - 1..], st.as_mut()).unwrap();
            fed.push(out[out.len() - 1]);
        }
        pc.touch(1, &prompt[..reused]);
        pc.put(m, 1, fed, st, true);
        (out, reused)
    }

    fn msg(role: u32, body: &[u32]) -> Vec<u32> {
        let mut v = vec![B, role];
        v.extend_from_slice(body);
        v.push(45);
        v
    }

    /// Two lanes on one system prompt, a multi-turn conversation, an edit of its last question.
    fn scenario(pc: &PrefixCache, m: &dyn Model) -> Vec<(Vec<u32>, usize)> {
        let sys = msg(1, &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
        let user = |k: u32| msg(2, &[15 + k, 16 + k, 17, 18]);
        let head = [B, 44];
        let mut out = Vec::new();
        let mut c1 = sys.clone();
        for k in 0..3 {
            let last_q = c1.len();
            c1.extend(user(k));
            c1.extend(head);
            let (g, r) = ask(pc, m, &c1, 5);
            out.push((g.clone(), r));
            if k == 2 {
                // regenerate after an edit of the last question
                let mut e = c1[..last_q].to_vec();
                e.extend(user(9));
                e.extend(head);
                out.push(ask(pc, m, &e, 5));
            }
            c1.extend(&g[..4]);
            c1.push(45);
        }
        // another lane, same system prompt
        let mut c2 = sys.clone();
        c2.extend(user(5));
        c2.extend(head);
        out.push(ask(pc, m, &c2, 5));
        out
    }

    #[test]
    fn shared_prefixes_give_the_same_tokens_and_skip_work() {
        let m = hybrid();
        let want = scenario(&PrefixCache::new(0), &m);
        assert!(want.iter().all(|w| w.1 == 0));
        let pc = PrefixCache::new(usize::MAX);
        let got = scenario(&pc, &m);
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert_eq!(w.0, g.0, "request {i}");
        }
        let reused: Vec<usize> = got.iter().map(|r| r.1).collect();
        assert_eq!(reused[0], 0);
        assert!(reused[1..].iter().all(|&r| r > 0), "{reused:?}");
        // the other lane starts right after the system prompt
        assert_eq!(reused[4], 15, "{reused:?}");
        // a budget too small for any state keeps nothing and stays correct
        let tiny = scenario(&PrefixCache::new(1), &m);
        for (w, g) in want.iter().zip(&tiny) {
            assert_eq!(w.0, g.0);
            assert_eq!(g.1, 0);
        }
    }

    #[test]
    fn a_model_swap_empties_the_cache() {
        let m = hybrid();
        let pc = PrefixCache::new(usize::MAX);
        let p: Vec<u32> = msg(1, &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]).into_iter().chain([B, 44]).collect();
        ask(&pc, &m, &p, 2);
        assert!(pc.bytes() > 0);
        let (_, _, r) = pc.prefill(&m, 2, &p, Some(B)).unwrap();
        assert_eq!(r, 0);
    }
}
