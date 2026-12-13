//! Seeded long-context generator and harness (goal C gate).
//!
//! Two kinds of planted facts (8 whitespace tokens each) are hidden at random positions in filler:
//! * single-hop: "The code of item k<K> is v<hex> ." asked as "What is the code of item k<K> ?"
//! * multi-hop: "Item m<A> is stored in box x<B> ." plus, elsewhere, "Box x<B> is located in
//!   room r<C> ." asked as "Where is item m<A> ?" (answer: room r<C>, needs BOTH facts).
//!
//! The harness streams the text through chunk store + BM25 + summary tree + composer with a small
//! `max_ctx` and measures overflow count, recall (single-hop and multi-hop separately) and memory.
//! Raw text is never kept: the store holds tokens only, the summary tree holds a bounded window
//! of leaf words and the summaries themselves.

use crate::bm25::Bm25Index;
use crate::chunk::{whitespace_tokenizer, ChunkStore};
use crate::compose::{compose, ComposeInput, Retrieved};
use crate::summary::{mixed_retrieval, ExtractiveSummarizer, SummaryTree, SUMMARY_ID_FLAG};
use std::collections::VecDeque;
use std::time::Instant;

pub const FACT_TOKENS: u64 = 8;
const FILLER_VOCAB: u64 = 5000;

pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        // splitmix to avoid the all-zero xorshift state
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fact {
    pub item: u32,
    pub value: String,
    /// Stream position of the first token of the fact sentence.
    pub pos: u64,
}

impl Fact {
    pub fn text(&self) -> String {
        format!("The code of item k{} is {} .", self.item, self.value)
    }
    pub fn question(&self) -> String {
        format!("What is the code of item k{} ?", self.item)
    }
}

/// A two-fact question: item -> box -> room.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HopFact {
    pub item: u32,
    pub boxid: u32,
    pub room: u32,
    pub pos_item: u64,
    pub pos_box: u64,
}

impl HopFact {
    pub fn item_text(&self) -> String {
        format!("Item m{} is stored in box x{} .", self.item, self.boxid)
    }
    pub fn box_text(&self) -> String {
        format!("Box x{} is located in room r{} .", self.boxid, self.room)
    }
    pub fn question(&self) -> String {
        format!("Where is item m{} ?", self.item)
    }
}

/// Number of single-hop facts for a stream of `tokens` tokens.
pub fn default_n_facts(tokens: u64) -> usize {
    (tokens / 5000).clamp(10, 200) as usize
}

/// Number of multi-hop pairs (two planted facts each) for a stream of `tokens` tokens.
pub fn default_n_hops(tokens: u64) -> usize {
    default_n_facts(tokens) / 2
}

pub struct LongCtx {
    pub tokens: u64,
    pub facts: Vec<Fact>,
    pub hops: Vec<HopFact>,
    /// All planted sentences, sorted by position.
    plants: Vec<(u64, String)>,
    rng: Rng,
    pos: u64,
    next_plant: usize,
}

impl LongCtx {
    /// Single-hop facts only. See [`LongCtx::with_hops`].
    pub fn new(seed: u64, tokens: u64, n_facts: usize) -> Result<Self, String> {
        Self::with_hops(seed, tokens, n_facts, 0)
    }

    /// The stream is cut into `n_facts + 2 * n_hops` equal segments; each planted sentence sits at
    /// a random offset in its own segment, so positions never overlap. With `n_hops == 0` the
    /// segments go to the facts in order. Requires `tokens >= slots * 2 * FACT_TOKENS`.
    pub fn with_hops(
        seed: u64,
        tokens: u64,
        n_facts: usize,
        n_hops: usize,
    ) -> Result<Self, String> {
        let slots = (n_facts + 2 * n_hops) as u64;
        if n_facts == 0 || tokens < slots * 2 * FACT_TOKENS {
            return Err(format!(
                "stream of {tokens} tokens too short for {slots} planted facts"
            ));
        }
        let mut rng = Rng::new(seed);
        let seg = tokens / slots;
        let mut order: Vec<u64> = (0..slots).collect();
        if n_hops > 0 {
            for i in (1..order.len()).rev() {
                let j = rng.below(i as u64 + 1) as usize;
                order.swap(i, j);
            }
        }
        let slot_pos = |k: usize, rng: &mut Rng| order[k] * seg + rng.below(seg - FACT_TOKENS);
        let mut facts = Vec::with_capacity(n_facts);
        let mut plants: Vec<(u64, String)> = Vec::new();
        for i in 0..n_facts {
            let f = Fact {
                item: i as u32,
                value: format!("v{:08x}", rng.next_u64() as u32),
                pos: slot_pos(i, &mut rng),
            };
            plants.push((f.pos, f.text()));
            facts.push(f);
        }
        let mut hops = Vec::with_capacity(n_hops);
        for h in 0..n_hops {
            let hf = HopFact {
                item: h as u32,
                boxid: h as u32,
                room: rng.below(1000) as u32,
                pos_item: slot_pos(n_facts + 2 * h, &mut rng),
                pos_box: slot_pos(n_facts + 2 * h + 1, &mut rng),
            };
            plants.push((hf.pos_item, hf.item_text()));
            plants.push((hf.pos_box, hf.box_text()));
            hops.push(hf);
        }
        plants.sort();
        Ok(Self {
            tokens,
            facts,
            hops,
            plants,
            rng,
            pos: 0,
            next_plant: 0,
        })
    }

    pub fn is_done(&self) -> bool {
        self.pos >= self.tokens
    }
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Next block of about `n` tokens (a planted sentence is never split).
    pub fn next_block(&mut self, n: usize) -> String {
        let mut out = String::with_capacity(n * 6);
        let mut emitted = 0usize;
        while emitted < n && self.pos < self.tokens {
            if let Some((_, text)) = self.plants.get(self.next_plant).filter(|p| p.0 == self.pos) {
                out.push_str(text);
                out.push(' ');
                self.pos += FACT_TOKENS;
                emitted += FACT_TOKENS as usize;
                self.next_plant += 1;
            } else {
                out.push('w');
                out.push_str(&self.rng.below(FILLER_VOCAB).to_string());
                out.push(' ');
                self.pos += 1;
                emitted += 1;
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct HarnessConfig {
    pub tokens: u64,
    pub seed: u64,
    pub max_ctx: usize,
    pub chunk_tokens: usize,
    pub overlap: usize,
    pub block_tokens: usize,
    /// Leaf chunks retrieved per question (per hop for multi-hop questions).
    pub top_n: usize,
    /// Compose a "live" prompt every this many blocks while streaming.
    pub compose_every: usize,
    pub n_facts: usize,
    pub n_hops: usize,
    /// T2 hierarchical summaries on/off.
    pub summaries: bool,
    pub fanout: usize,
    pub summary_budget: usize,
}

impl HarnessConfig {
    pub fn new(tokens: u64, seed: u64) -> Self {
        Self {
            tokens,
            seed,
            max_ctx: 1024,
            chunk_tokens: 128,
            overlap: 16,
            block_tokens: 1000,
            top_n: 4,
            compose_every: 10,
            n_facts: default_n_facts(tokens),
            n_hops: default_n_hops(tokens),
            summaries: true,
            fanout: 8,
            summary_budget: 64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HarnessResult {
    pub tokens: u64,
    pub facts: usize,
    pub hops: usize,
    pub chunks: usize,
    pub compose_calls: u64,
    pub overflow_count: u64,
    pub eviction_events: u64,
    pub summary_events: u64,
    pub summary_nodes: usize,
    pub summary_levels: usize,
    /// Summary tokens that made it into composed final-question contexts.
    pub summary_tokens_in_ctx: u64,
    pub single_questions: usize,
    pub single_recalled: usize,
    pub single_recall: f64,
    pub multi_questions: usize,
    pub multi_recalled: usize,
    pub multi_recall: f64,
    /// Both kinds together.
    pub recall: f64,
    /// Proxy: bytes held by chunk store + index + summary tree (peak). Not a process RSS.
    pub peak_store_bytes: usize,
    /// Peak resident set (VmHWM) in kB, Linux only; `None` elsewhere (e.g. Windows).
    pub vm_hwm_kb: Option<u64>,
    pub max_ctx: usize,
    pub summaries_on: bool,
    pub elapsed_s: f64,
}

/// Peak RSS in kB from /proc/self/status (Linux), `None` elsewhere.
pub fn vm_hwm_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn contains_seq(hay: &[u32], needle: &[u32]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

/// Window of the most recent raw words (one per token for the whitespace tokenizer) so the summary
/// tree can get the text of a chunk without the harness keeping the whole stream.
struct WordWindow {
    base: u64,
    words: VecDeque<Box<str>>,
}

impl WordWindow {
    fn push_text(&mut self, text: &str) {
        self.words.extend(text.split_whitespace().map(Box::from));
    }
    fn slice(&self, start: u64, len: usize) -> String {
        let from = (start - self.base) as usize;
        let mut s = String::new();
        for w in self.words.iter().skip(from).take(len) {
            s.push_str(w);
            s.push(' ');
        }
        s
    }
    fn drop_before(&mut self, pos: u64) {
        while self.base < pos && self.words.pop_front().is_some() {
            self.base += 1;
        }
    }
}

pub fn run_harness(cfg: &HarnessConfig) -> Result<HarnessResult, String> {
    let t0 = Instant::now();
    let mut gen = LongCtx::with_hops(cfg.seed, cfg.tokens, cfg.n_facts, cfg.n_hops)?;
    let mut store = ChunkStore::new(whitespace_tokenizer(), cfg.chunk_tokens, cfg.overlap)?;
    let mut index = Bm25Index::new();
    let tok = whitespace_tokenizer();
    let mut tree = if cfg.summaries {
        Some(SummaryTree::new(
            whitespace_tokenizer(),
            cfg.fanout,
            cfg.summary_budget,
        )?)
    } else {
        None
    };
    let mut summarizer = ExtractiveSummarizer::default();
    let mut win = WordWindow {
        base: 0,
        words: VecDeque::new(),
    };
    let stride = (cfg.chunk_tokens - cfg.overlap) as u64;
    let system: Vec<u32> = (0..16).map(|i| 0xF000_0000 + i).collect();
    let task_state: Vec<u32> = (0..32).map(|i| 0xF100_0000 + i).collect();
    let mut rng = Rng::new(cfg.seed ^ 0xABCD);

    let mut res = HarnessResult {
        tokens: 0,
        facts: gen.facts.len(),
        hops: gen.hops.len(),
        chunks: 0,
        compose_calls: 0,
        overflow_count: 0,
        eviction_events: 0,
        summary_events: 0,
        summary_nodes: 0,
        summary_levels: 0,
        summary_tokens_in_ctx: 0,
        single_questions: 0,
        single_recalled: 0,
        single_recall: 0.0,
        multi_questions: 0,
        multi_recalled: 0,
        multi_recall: 0.0,
        recall: 0.0,
        peak_store_bytes: 0,
        vm_hwm_kb: None,
        max_ctx: cfg.max_ctx,
        summaries_on: cfg.summaries,
        elapsed_s: 0.0,
    };
    let mut recent: Vec<Vec<u32>> = Vec::new();
    let mut block_no = 0usize;

    // One compose step over an already retrieved list; counts overflow and eviction events.
    let step = |retrieved: &[Retrieved],
                recent: &[Vec<u32>],
                res: &mut HarnessResult|
     -> Option<Vec<u32>> {
        res.compose_calls += 1;
        let mut events = 0u64;
        let out = compose(
            &ComposeInput {
                max_ctx: cfg.max_ctx,
                model_sha256: "longctx-harness",
                system: &system,
                task_state: &task_state,
                recent,
                retrieved,
            },
            &mut |_| events += 1,
        );
        res.eviction_events += events;
        match out {
            Ok(c) if c.tokens.len() <= cfg.max_ctx => Some(c.tokens),
            _ => {
                res.overflow_count += 1;
                None
            }
        }
    };

    // Index chunks completed by the store and, when on, feed the summary tree.
    let mut ingest = |store: &ChunkStore,
                      index: &mut Bm25Index,
                      tree: &mut Option<SummaryTree>,
                      win: &mut WordWindow,
                      ids: &[u32],
                      res: &mut HarnessResult|
     -> Result<(), String> {
        for &id in ids {
            let c = store.get(id).ok_or("missing chunk")?;
            index.add_chunk(c)?;
            if let Some(t) = tree.as_mut() {
                let text = win.slice(c.start, c.tokens.len());
                let end = c.start + c.tokens.len() as u64;
                t.add_leaf(id, (c.start, end), text, &mut summarizer, &mut |_| {
                    res.summary_events += 1;
                });
            }
            win.drop_before(c.start + stride);
        }
        Ok(())
    };

    while !gen.is_done() {
        let text = gen.next_block(cfg.block_tokens);
        win.push_text(&text);
        let new_chunks = store.append(&text);
        ingest(
            &store,
            &mut index,
            &mut tree,
            &mut win,
            &new_chunks,
            &mut res,
        )?;
        recent.push(tok(&text));
        drop(text);
        if recent.len() > 3 {
            recent.remove(0);
        }
        block_no += 1;
        let held = store.bytes_held()
            + index.bytes_held()
            + tree.as_ref().map_or(0, SummaryTree::bytes_held)
            + win.words.len() * 24;
        res.peak_store_bytes = res.peak_store_bytes.max(held);
        if block_no.is_multiple_of(cfg.compose_every) {
            // ask about a single-hop fact that has already been streamed
            let seen: Vec<&Fact> = gen
                .facts
                .iter()
                .filter(|f| f.pos + FACT_TOKENS <= gen.position())
                .collect();
            if !seen.is_empty() {
                let f = seen[rng.below(seen.len() as u64) as usize];
                let r = mixed_retrieval(
                    &store,
                    &index,
                    tree.as_ref(),
                    &tok(&f.question()),
                    cfg.top_n,
                );
                step(&r, &recent, &mut res);
            }
        }
    }
    if let Some(id) = store.flush() {
        ingest(&store, &mut index, &mut tree, &mut win, &[id], &mut res)?;
    }
    if let Some(t) = tree.as_mut() {
        t.finish(&mut summarizer, &mut |_| res.summary_events += 1);
        res.summary_nodes = t.node_count();
        res.summary_levels = t.levels();
    }
    res.tokens = store.total_tokens();
    res.chunks = store.len();
    res.peak_store_bytes = res.peak_store_bytes.max(
        store.bytes_held() + index.bytes_held() + tree.as_ref().map_or(0, SummaryTree::bytes_held),
    );

    // Final questions: the composed context must contain the planted fact(s).
    let short_recent: Vec<Vec<u32>> = recent
        .iter()
        .map(|t| t[t.len().saturating_sub(100)..].to_vec())
        .collect();
    let count_summary = |r: &[Retrieved], ctx: &[u32], res: &mut HarnessResult| {
        // summary tokens are counted when the whole summary landed in the composed context
        for s in r.iter().filter(|x| x.id & SUMMARY_ID_FLAG != 0) {
            if contains_seq(ctx, &s.tokens) {
                res.summary_tokens_in_ctx += s.tokens.len() as u64;
            }
        }
    };
    let facts = gen.facts.clone();
    for f in &facts {
        res.single_questions += 1;
        let r = mixed_retrieval(
            &store,
            &index,
            tree.as_ref(),
            &tok(&f.question()),
            cfg.top_n,
        );
        if let Some(ctx) = step(&r, &short_recent, &mut res) {
            count_summary(&r, &ctx, &mut res);
            if contains_seq(&ctx, &tok(&f.text())) {
                res.single_recalled += 1;
            }
        }
    }
    let hops = gen.hops.clone();
    let box_marker = tok("box");
    for h in &hops {
        res.multi_questions += 1;
        // hop 1: retrieve with the question; a deterministic reader finds "item m<A> ... box x<B>"
        let item_tok = tok(&format!("m{}", h.item));
        let r1 = mixed_retrieval(
            &store,
            &index,
            tree.as_ref(),
            &tok(&h.question()),
            cfg.top_n,
        );
        let mut box_tok = None;
        for r in r1.iter().filter(|x| x.id & SUMMARY_ID_FLAG == 0) {
            if let Some(p) = r.tokens.iter().position(|&t| t == item_tok[0]) {
                if r.tokens.get(p + 4) == Some(&box_marker[0]) {
                    box_tok = r.tokens.get(p + 5).copied();
                    break;
                }
            }
        }
        // hop 2: retrieve with the box found in hop 1 (nothing found: hop 1 results only)
        let r2 = box_tok.map_or_else(Vec::new, |b| {
            let mut q = tok("Box is located in room");
            q.push(b);
            mixed_retrieval(&store, &index, tree.as_ref(), &q, cfg.top_n)
        });
        // interleave so both hops get their best chunks in before the window is full
        let mut merged: Vec<Retrieved> = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();
        let (mut a, mut b) = (r1.iter(), r2.iter());
        loop {
            let (x, y) = (a.next(), b.next());
            if x.is_none() && y.is_none() {
                break;
            }
            for r in [x, y].into_iter().flatten() {
                if seen_ids.insert(r.id) {
                    merged.push(r.clone());
                }
            }
        }
        if let Some(ctx) = step(&merged, &short_recent, &mut res) {
            count_summary(&merged, &ctx, &mut res);
            if contains_seq(&ctx, &tok(&h.item_text())) && contains_seq(&ctx, &tok(&h.box_text())) {
                res.multi_recalled += 1;
            }
        }
    }
    let rate = |a: usize, b: usize| a as f64 / b.max(1) as f64;
    res.single_recall = rate(res.single_recalled, res.single_questions);
    res.multi_recall = rate(res.multi_recalled, res.multi_questions);
    res.recall = rate(
        res.single_recalled + res.multi_recalled,
        res.single_questions + res.multi_questions,
    );
    res.vm_hwm_kb = vm_hwm_kb();
    res.elapsed_s = t0.elapsed().as_secs_f64();
    Ok(res)
}

/// Run metadata written into the result JSON.
#[derive(Clone, Copy, Debug)]
pub struct RunInfo<'a> {
    pub name: &'a str,
    pub date: &'a str,
    pub commit: &'a str,
    pub command: &'a str,
    pub threads: usize,
    pub cpu: &'a str,
    pub runner_kind: &'a str,
}

/// Result JSON following `plan/08_EVIDENCE.md`, plus extra metric fields.
/// `runner_kind` is e.g. "local-dev" or "kaggle". `rss_source` is "VmHWM" only when the process
/// peak was really read (Linux); otherwise `peak_rss_gb` is the store-size proxy and says so.
pub fn result_json(r: &HarnessResult, info: &RunInfo<'_>) -> String {
    let RunInfo {
        name,
        date,
        commit,
        command,
        threads,
        cpu,
        runner_kind,
    } = *info;
    let (rss_gb, src) = match r.vm_hwm_kb {
        Some(kb) => (kb as f64 / 1_048_576.0, "VmHWM"),
        None => (r.peak_store_bytes as f64 / 1e9, "store_proxy"),
    };
    let hwm = r
        .vm_hwm_kb
        .map_or_else(|| "null".to_string(), |k| k.to_string());
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "{{\"schema\":1,\"name\":\"{}\",\"date\":\"{}\",\"commit\":\"{}\",\n \"runner\":{{\"kind\":\"{}\",\"os\":\"{}\",\"cpu\":\"{}\",\"features\":[],\"threads\":{},\"ram_gb\":0}},\n \"model\":{{\"id\":\"none\",\"weights_sha256\":\"\",\"dtype\":\"\",\"true_bpw\":0.0}},\n \"metrics\":{{\"peak_rss_gb\":{:.6},\"rss_source\":\"{}\",\"vm_hwm_kb\":{},\"memory_proxy_bytes\":{},\"recall\":{:.6},\"single_hop_recall\":{:.6},\"single_hop_questions\":{},\"single_hop_recalled\":{},\"multi_hop_recall\":{:.6},\"multi_hop_questions\":{},\"multi_hop_recalled\":{},\"overflow_count\":{},\"tokens\":{},\"facts\":{},\"hop_pairs\":{},\"chunks\":{},\"max_ctx\":{},\"compose_calls\":{},\"eviction_events\":{},\"summaries_on\":{},\"summary_nodes\":{},\"summary_levels\":{},\"summary_write_events\":{},\"summary_tokens_in_ctx\":{},\"elapsed_s\":{:.3}}},\n \"command\":\"{}\",\"label\":\"MEASURED\"}}\n",
        esc(name),
        esc(date),
        esc(commit),
        esc(runner_kind),
        std::env::consts::OS,
        esc(cpu),
        threads,
        rss_gb,
        src,
        hwm,
        r.peak_store_bytes,
        r.recall,
        r.single_recall,
        r.single_questions,
        r.single_recalled,
        r.multi_recall,
        r.multi_questions,
        r.multi_recalled,
        r.overflow_count,
        r.tokens,
        r.facts,
        r.hops,
        r.chunks,
        r.max_ctx,
        r.compose_calls,
        r.eviction_events,
        r.summaries_on,
        r.summary_nodes,
        r.summary_levels,
        r.summary_events,
        r.summary_tokens_in_ctx,
        r.elapsed_s,
        esc(command),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_is_seeded_and_exact() {
        let collect = |seed| {
            let mut g = LongCtx::new(seed, 10_000, 10).unwrap();
            let mut all = String::new();
            while !g.is_done() {
                all.push_str(&g.next_block(333));
            }
            (g.facts.clone(), all)
        };
        let (f1, t1) = collect(7);
        let (f2, t2) = collect(7);
        let (_, t3) = collect(8);
        assert_eq!(f1, f2);
        assert_eq!(t1, t2);
        assert_ne!(t1, t3);
        assert_eq!(t1.split_whitespace().count(), 10_000);
        // facts at the recorded positions, sorted, non-overlapping
        let words: Vec<&str> = t1.split_whitespace().collect();
        for w in f1.windows(2) {
            assert!(w[0].pos + FACT_TOKENS <= w[1].pos);
        }
        for f in &f1 {
            let p = f.pos as usize;
            assert_eq!(words[p..p + 8].join(" "), f.text());
        }
        assert!(LongCtx::new(1, 100, 10).is_err());
    }

    #[test]
    fn multi_hop_facts_are_planted_at_recorded_positions() {
        let mut g = LongCtx::with_hops(3, 20_000, 10, 6).unwrap();
        let mut all = String::new();
        while !g.is_done() {
            all.push_str(&g.next_block(500));
        }
        assert_eq!(all.split_whitespace().count(), 20_000);
        let words: Vec<&str> = all.split_whitespace().collect();
        assert_eq!(g.hops.len(), 6);
        let mut pos: Vec<u64> = g.facts.iter().map(|f| f.pos).collect();
        for h in &g.hops {
            for (p, t) in [(h.pos_item, h.item_text()), (h.pos_box, h.box_text())] {
                let p = p as usize;
                assert_eq!(words[p..p + 8].join(" "), t);
                pos.push(p as u64);
            }
            assert_eq!(t_len(&h.item_text()), FACT_TOKENS);
            assert_eq!(t_len(&h.box_text()), FACT_TOKENS);
        }
        pos.sort_unstable();
        for w in pos.windows(2) {
            assert!(w[0] + FACT_TOKENS <= w[1], "planted facts overlap");
        }
    }

    fn t_len(s: &str) -> u64 {
        s.split_whitespace().count() as u64
    }

    #[test]
    fn harness_100k_single_and_multi_hop() {
        let cfg = HarnessConfig::new(100_000, 1);
        let r = run_harness(&cfg).unwrap();
        assert_eq!(r.tokens, 100_000);
        assert_eq!(r.overflow_count, 0);
        assert!(r.eviction_events > 0, "harness should exercise evictions");
        assert!(r.single_recall >= 0.95, "single {}", r.single_recall);
        assert!(r.multi_recall >= 0.9, "multi {}", r.multi_recall);
        assert!(r.multi_questions > 0);
        assert!(r.summary_nodes > 0 && r.summary_events as usize == r.summary_nodes);
        assert!(r.peak_store_bytes < 64 << 20);
        let j = result_json(
            &r,
            &RunInfo {
                name: "t",
                date: "2026-12-06",
                commit: "c",
                command: "cmd",
                threads: 1,
                cpu: "cpu",
                runner_kind: "local-dev",
            },
        );
        assert!(j.contains("\"overflow_count\":0"));
        assert!(j.contains("\"multi_hop_recall\""));
        // summaries off: still no overflow, no summary events
        let mut off = cfg.clone();
        off.summaries = false;
        let r = run_harness(&off).unwrap();
        assert_eq!(r.overflow_count, 0);
        assert_eq!(r.summary_events, 0);
    }

    #[test]
    #[ignore = "1M tokens; run with --release -- --ignored"]
    fn harness_1m() {
        let r = run_harness(&HarnessConfig::new(1_000_000, 1)).unwrap();
        println!(
            "[MEASURED local] tokens={} facts={} hops={} chunks={} overflow={} single={:.4} \
             multi={:.4} store_bytes={} vm_hwm_kb={:?} elapsed_s={:.2}",
            r.tokens,
            r.facts,
            r.hops,
            r.chunks,
            r.overflow_count,
            r.single_recall,
            r.multi_recall,
            r.peak_store_bytes,
            r.vm_hwm_kb,
            r.elapsed_s
        );
        assert_eq!(r.overflow_count, 0);
        assert!(r.single_recall >= 0.95);
    }
}
