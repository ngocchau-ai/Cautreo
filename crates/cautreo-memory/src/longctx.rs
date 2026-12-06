//! Seeded long-context generator and harness (goal C gate).
//!
//! Facts "The code of item k<K> is v<hex> ." (8 whitespace tokens) are planted at random positions
//! in filler text. Questions "What is the code of item k<K> ?" are derived from the same seed.
//! The harness streams the text through chunk store + BM25 + composer with a small `max_ctx` and
//! measures overflow count, recall, and memory.

use crate::bm25::Bm25Index;
use crate::chunk::{whitespace_tokenizer, ChunkStore};
use crate::compose::{compose, ComposeInput, Retrieved};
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

/// Number of facts for a stream of `tokens` tokens.
pub fn default_n_facts(tokens: u64) -> usize {
    (tokens / 5000).clamp(10, 200) as usize
}

pub struct LongCtx {
    pub tokens: u64,
    pub facts: Vec<Fact>,
    rng: Rng,
    pos: u64,
    next_fact: usize,
}

impl LongCtx {
    /// One fact per equal stream segment at a random offset: positions are random, sorted and
    /// never overlap. Requires `tokens >= n_facts * 2 * FACT_TOKENS`.
    pub fn new(seed: u64, tokens: u64, n_facts: usize) -> Result<Self, String> {
        let n = n_facts as u64;
        if n == 0 || tokens < n * 2 * FACT_TOKENS {
            return Err(format!("stream of {tokens} tokens too short for {n} facts"));
        }
        let mut rng = Rng::new(seed);
        let seg = tokens / n;
        let mut facts = Vec::with_capacity(n_facts);
        for i in 0..n {
            let pos = i * seg + rng.below(seg - FACT_TOKENS);
            facts.push(Fact {
                item: i as u32,
                value: format!("v{:08x}", rng.next_u64() as u32),
                pos,
            });
        }
        Ok(Self {
            tokens,
            facts,
            rng,
            pos: 0,
            next_fact: 0,
        })
    }

    pub fn is_done(&self) -> bool {
        self.pos >= self.tokens
    }
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Next block of about `n` tokens (a fact sentence is never split).
    pub fn next_block(&mut self, n: usize) -> String {
        let mut out = String::with_capacity(n * 6);
        let mut emitted = 0usize;
        while emitted < n && self.pos < self.tokens {
            let fact_here = self
                .facts
                .get(self.next_fact)
                .filter(|f| f.pos == self.pos)
                .cloned();
            if let Some(f) = fact_here {
                out.push_str(&f.text());
                out.push(' ');
                self.pos += FACT_TOKENS;
                emitted += FACT_TOKENS as usize;
                self.next_fact += 1;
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
    pub top_n: usize,
    /// Compose a "live" prompt every this many blocks while streaming.
    pub compose_every: usize,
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
        }
    }
}

#[derive(Clone, Debug)]
pub struct HarnessResult {
    pub tokens: u64,
    pub facts: usize,
    pub chunks: usize,
    pub compose_calls: u64,
    pub overflow_count: u64,
    pub eviction_events: u64,
    pub questions: usize,
    pub recalled: usize,
    pub recall: f64,
    pub peak_store_bytes: usize,
    /// Peak resident set (VmHWM) in kB, when /proc is available.
    pub vm_hwm_kb: Option<u64>,
    pub max_ctx: usize,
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

pub fn run_harness(cfg: &HarnessConfig) -> Result<HarnessResult, String> {
    let t0 = Instant::now();
    let mut gen = LongCtx::new(cfg.seed, cfg.tokens, default_n_facts(cfg.tokens))?;
    let mut store = ChunkStore::new(whitespace_tokenizer(), cfg.chunk_tokens, cfg.overlap)?;
    let mut index = Bm25Index::new();
    let tok = whitespace_tokenizer();
    let system: Vec<u32> = (0..16).map(|i| 0xF000_0000 + i).collect();
    let task_state: Vec<u32> = (0..32).map(|i| 0xF100_0000 + i).collect();
    let mut rng = Rng::new(cfg.seed ^ 0xABCD);

    let mut res = HarnessResult {
        tokens: 0,
        facts: gen.facts.len(),
        chunks: 0,
        compose_calls: 0,
        overflow_count: 0,
        eviction_events: 0,
        questions: 0,
        recalled: 0,
        recall: 0.0,
        peak_store_bytes: 0,
        vm_hwm_kb: None,
        max_ctx: cfg.max_ctx,
        elapsed_s: 0.0,
    };
    let mut recent: Vec<Vec<u32>> = Vec::new();
    let mut block_no = 0usize;

    // One compose step; counts overflow and eviction events.
    let step = |store: &ChunkStore,
                index: &Bm25Index,
                query: &[u32],
                recent: &[Vec<u32>],
                res: &mut HarnessResult|
     -> Option<Vec<u32>> {
        let retrieved: Vec<Retrieved> = index
            .search(query, cfg.top_n)
            .into_iter()
            .filter_map(|(id, _)| {
                store.get(id).map(|c| Retrieved {
                    id,
                    tokens: c.tokens.clone(),
                })
            })
            .collect();
        res.compose_calls += 1;
        let mut events = 0u64;
        let out = compose(
            &ComposeInput {
                max_ctx: cfg.max_ctx,
                model_sha256: "longctx-harness",
                system: &system,
                task_state: &task_state,
                recent,
                retrieved: &retrieved,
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

    while !gen.is_done() {
        let text = gen.next_block(cfg.block_tokens);
        let new_chunks = store.append(&text);
        for id in new_chunks {
            index.add_chunk(store.get(id).ok_or("missing chunk")?)?;
        }
        let toks = tok(&text);
        recent.push(toks);
        if recent.len() > 3 {
            recent.remove(0);
        }
        block_no += 1;
        res.peak_store_bytes = res
            .peak_store_bytes
            .max(store.bytes_held() + index.bytes_held());
        if block_no.is_multiple_of(cfg.compose_every) {
            // ask about a fact that has already been streamed
            let seen: Vec<&Fact> = gen
                .facts
                .iter()
                .filter(|f| f.pos + FACT_TOKENS <= gen.position())
                .collect();
            if !seen.is_empty() {
                let f = seen[rng.below(seen.len() as u64) as usize];
                let q = tok(&f.question());
                step(&store, &index, &q, &recent, &mut res);
            }
        }
    }
    if let Some(id) = store.flush() {
        index.add_chunk(store.get(id).ok_or("missing chunk")?)?;
    }
    res.tokens = store.total_tokens();
    res.chunks = store.len();
    res.peak_store_bytes = res
        .peak_store_bytes
        .max(store.bytes_held() + index.bytes_held());

    // Final questions: the composed context must contain the planted fact.
    let short_recent: Vec<Vec<u32>> = recent
        .iter()
        .map(|t| t[t.len().saturating_sub(100)..].to_vec())
        .collect();
    let facts = gen.facts.clone();
    for f in &facts {
        res.questions += 1;
        let q = tok(&f.question());
        let want = tok(&f.text());
        if let Some(ctx) = step(&store, &index, &q, &short_recent, &mut res) {
            if contains_seq(&ctx, &want) {
                res.recalled += 1;
            }
        }
    }
    res.recall = res.recalled as f64 / res.questions.max(1) as f64;
    res.vm_hwm_kb = vm_hwm_kb();
    res.elapsed_s = t0.elapsed().as_secs_f64();
    Ok(res)
}

/// Result JSON following `plan/08_EVIDENCE.md`, plus extra metric fields.
pub fn result_json(
    r: &HarnessResult,
    name: &str,
    date: &str,
    commit: &str,
    command: &str,
    threads: usize,
    cpu: &str,
) -> String {
    let (rss_gb, src) = match r.vm_hwm_kb {
        Some(kb) => (kb as f64 / 1_048_576.0, "VmHWM"),
        None => (r.peak_store_bytes as f64 / 1e9, "store_proxy"),
    };
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "{{\"schema\":1,\"name\":\"{}\",\"date\":\"{}\",\"commit\":\"{}\",\n \"runner\":{{\"os\":\"{}\",\"cpu\":\"{}\",\"features\":[],\"threads\":{},\"ram_gb\":0}},\n \"model\":{{\"id\":\"none\",\"weights_sha256\":\"\",\"dtype\":\"\",\"true_bpw\":0.0}},\n \"metrics\":{{\"peak_rss_gb\":{:.6},\"rss_source\":\"{}\",\"memory_proxy_bytes\":{},\"recall\":{:.6},\"overflow_count\":{},\"tokens\":{},\"facts\":{},\"questions\":{},\"recalled\":{},\"chunks\":{},\"max_ctx\":{},\"compose_calls\":{},\"eviction_events\":{},\"elapsed_s\":{:.3}}},\n \"command\":\"{}\",\"label\":\"MEASURED\"}}\n",
        esc(name),
        esc(date),
        esc(commit),
        std::env::consts::OS,
        esc(cpu),
        threads,
        rss_gb,
        src,
        r.peak_store_bytes,
        r.recall,
        r.overflow_count,
        r.tokens,
        r.facts,
        r.questions,
        r.recalled,
        r.chunks,
        r.max_ctx,
        r.compose_calls,
        r.eviction_events,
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
    fn harness_100k() {
        let cfg = HarnessConfig::new(100_000, 1);
        let r = run_harness(&cfg).unwrap();
        assert_eq!(r.tokens, 100_000);
        assert_eq!(r.overflow_count, 0);
        assert!(r.eviction_events > 0, "harness should exercise evictions");
        assert!(r.recall >= 0.95, "recall {}", r.recall);
        assert!(r.peak_store_bytes < 64 << 20);
        let j = result_json(&r, "t", "2026-12-06", "c", "cmd", 1, "cpu");
        assert!(j.contains("\"overflow_count\":0"));
    }

    #[test]
    #[ignore = "1M tokens; run with --release -- --ignored"]
    fn harness_1m() {
        let r = run_harness(&HarnessConfig::new(1_000_000, 1)).unwrap();
        println!(
            "[MEASURED local] tokens={} facts={} chunks={} overflow={} recall={:.4} \
             store_bytes={} vm_hwm_kb={:?} elapsed_s={:.2}",
            r.tokens,
            r.facts,
            r.chunks,
            r.overflow_count,
            r.recall,
            r.peak_store_bytes,
            r.vm_hwm_kb,
            r.elapsed_s
        );
        assert_eq!(r.overflow_count, 0);
        assert!(r.recall >= 0.95);
    }
}
