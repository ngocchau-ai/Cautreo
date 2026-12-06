//! T2 hierarchical summaries tier.
//!
//! Consecutive leaf chunks are grouped `fanout` at a time; each group is summarised by an injected
//! [`Summarizer`] (the real model later), and the summaries are grouped and summarised again, up
//! to a single root. Every node keeps its level and its span (chunk ids and stream positions).
//! Every summary write is reported as an `nps_core::Event` of kind "summary_write".
//! Retrieval ([`mixed_retrieval`]) returns the top BM25 leaf chunks followed by the summaries on
//! their ancestor path; the composer then decides what fits (and logs evictions).

use crate::bm25::Bm25Index;
use crate::chunk::{ChunkStore, Tokenizer};
use crate::compose::Retrieved;
use nps_core::{Event, Verdict};
use std::collections::{HashMap, HashSet};

/// Summary ids passed to the composer carry this flag so they never collide with chunk ids.
pub const SUMMARY_ID_FLAG: u32 = 0x8000_0000;

/// Injected summariser. `budget_tokens` is a hard target: the tree truncates longer output.
pub trait Summarizer {
    fn summarize(&mut self, chunks: &[&str], budget_tokens: usize) -> String;
}

/// Deterministic, model-free summariser: keeps the sentences with the highest mean squared idf
/// (idf from the texts it has seen so far), up to the budget, in original order.
/// A sentence ends at a word ending in `. ! ?`, before an upper-case-initial word, or after
/// `max_sentence_words` words.
pub struct ExtractiveSummarizer {
    df: HashMap<String, u32>,
    docs: u32,
    max_sentence_words: usize,
}

impl Default for ExtractiveSummarizer {
    fn default() -> Self {
        Self::new(16)
    }
}

impl ExtractiveSummarizer {
    pub fn new(max_sentence_words: usize) -> Self {
        Self {
            df: HashMap::new(),
            docs: 0,
            max_sentence_words: max_sentence_words.max(1),
        }
    }

    fn sentences<'a>(&self, text: &'a str) -> Vec<Vec<&'a str>> {
        let mut out: Vec<Vec<&str>> = Vec::new();
        let mut cur: Vec<&str> = Vec::new();
        for w in text.split_whitespace() {
            let upper = w.chars().next().is_some_and(char::is_uppercase);
            if upper && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            cur.push(w);
            let end = w.ends_with(['.', '!', '?']);
            if end || cur.len() >= self.max_sentence_words {
                out.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    }
}

impl Summarizer for ExtractiveSummarizer {
    fn summarize(&mut self, chunks: &[&str], budget_tokens: usize) -> String {
        for c in chunks {
            self.docs += 1;
            let uniq: HashSet<String> = c.split_whitespace().map(str::to_lowercase).collect();
            for w in uniq {
                *self.df.entry(w).or_insert(0) += 1;
            }
        }
        let mut sents: Vec<(f64, Vec<&str>)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for c in chunks {
            for s in self.sentences(c) {
                if !seen.insert(s.join(" ")) {
                    continue; // overlap between chunks repeats whole sentences
                }
                let sum: f64 = s
                    .iter()
                    .map(|w| {
                        let df = f64::from(*self.df.get(&w.to_lowercase()).unwrap_or(&1));
                        let idf = (1.0 + f64::from(self.docs) / df).ln();
                        idf * idf
                    })
                    .sum();
                sents.push((sum / s.len() as f64, s));
            }
        }
        let mut order: Vec<usize> = (0..sents.len()).collect();
        order.sort_by(|&a, &b| sents[b].0.total_cmp(&sents[a].0).then(a.cmp(&b)));
        let mut left = budget_tokens;
        let mut picked: Vec<(usize, usize)> = Vec::new(); // (position, words kept)
        for i in order {
            if left == 0 {
                break;
            }
            let n = sents[i].1.len().min(left);
            // a truncated sentence is only worth keeping when nothing else was picked
            if n < sents[i].1.len() && !picked.is_empty() {
                continue;
            }
            left -= n;
            picked.push((i, n));
        }
        picked.sort_unstable();
        let words: Vec<&str> = picked
            .iter()
            .flat_map(|&(i, n)| sents[i].1[..n].iter().copied())
            .collect();
        words.join(" ")
    }
}

#[derive(Clone, Debug)]
pub struct SummaryNode {
    /// 1 = summary of leaf chunks, 2 = summary of level-1 summaries, ...
    pub level: u8,
    /// Span in leaf chunk ids, inclusive.
    pub first_chunk: u32,
    pub last_chunk: u32,
    /// Span in stream positions: `[start_tok, end_tok)`.
    pub start_tok: u64,
    pub end_tok: u64,
    pub text: String,
    pub tokens: Vec<u32>,
}

struct Item {
    first_chunk: u32,
    last_chunk: u32,
    start_tok: u64,
    end_tok: u64,
    text: String,
}

pub struct SummaryTree {
    tokenizer: Tokenizer,
    fanout: usize,
    budget: usize,
    /// `levels[k]` holds the nodes of level `k + 1`, ordered by span.
    levels: Vec<Vec<SummaryNode>>,
    /// `pending[k]` holds items of level `k` (0 = leaf chunks) waiting for a full group.
    pending: Vec<Vec<Item>>,
    writes: u64,
}

impl SummaryTree {
    /// `fanout >= 2`, `budget_tokens >= 1`.
    pub fn new(tokenizer: Tokenizer, fanout: usize, budget_tokens: usize) -> Result<Self, String> {
        if fanout < 2 || budget_tokens == 0 {
            return Err(format!(
                "invalid summary tree: fanout={fanout} budget={budget_tokens}"
            ));
        }
        Ok(Self {
            tokenizer,
            fanout,
            budget: budget_tokens,
            levels: Vec::new(),
            pending: vec![Vec::new()],
            writes: 0,
        })
    }

    /// Adds one completed leaf chunk (its raw text and span). Chunks must arrive in id order.
    /// Full groups are summarised immediately, bottom-up.
    pub fn add_leaf(
        &mut self,
        chunk_id: u32,
        span: (u64, u64),
        text: String,
        summarizer: &mut dyn Summarizer,
        sink: &mut dyn FnMut(Event),
    ) {
        self.pending[0].push(Item {
            first_chunk: chunk_id,
            last_chunk: chunk_id,
            start_tok: span.0,
            end_tok: span.1,
            text,
        });
        let mut l = 0;
        while self.pending[l].len() >= self.fanout {
            self.collapse(l, summarizer, sink);
            l += 1;
        }
    }

    /// Summarises the trailing partial groups bottom-up so every leaf chunk gets an ancestor
    /// (when the tree has more than one leaf). A lone item is promoted unchanged to the next level.
    pub fn finish(&mut self, summarizer: &mut dyn Summarizer, sink: &mut dyn FnMut(Event)) {
        let mut l = 0;
        while l < self.pending.len() {
            let n = self.pending[l].len();
            let higher = self.pending[l + 1..].iter().any(|p| !p.is_empty());
            match n {
                0 => {}
                1 if !higher => break,
                1 => {
                    let it = self.pending[l].pop().expect("len 1");
                    self.ensure_level(l + 1);
                    self.pending[l + 1].push(it);
                }
                _ => self.collapse(l, summarizer, sink),
            }
            l += 1;
        }
    }

    fn ensure_level(&mut self, l: usize) {
        while self.pending.len() <= l {
            self.pending.push(Vec::new());
        }
    }

    /// Summarises all pending items of level `l` into one node of level `l + 1`.
    fn collapse(&mut self, l: usize, summarizer: &mut dyn Summarizer, sink: &mut dyn FnMut(Event)) {
        let items = std::mem::take(&mut self.pending[l]);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        let text = summarizer.summarize(&texts, self.budget);
        let mut tokens = (self.tokenizer)(&text);
        tokens.truncate(self.budget);
        let first = &items[0];
        let last = &items[items.len() - 1];
        let node = SummaryNode {
            level: (l + 1) as u8,
            first_chunk: first.first_chunk,
            last_chunk: last.last_chunk,
            start_tok: first.start_tok,
            end_tok: last.end_tok,
            text: text.clone(),
            tokens,
        };
        sink(Event {
            kind: "summary_write",
            model_sha256: "summary-tree".to_string(),
            verdict: Verdict::Allow,
            detail: format!(
                "level={} chunks={}..{} tokens={}..{} summary_tokens={}",
                node.level,
                node.first_chunk,
                node.last_chunk,
                node.start_tok,
                node.end_tok,
                node.tokens.len()
            ),
        });
        self.writes += 1;
        let item = Item {
            first_chunk: node.first_chunk,
            last_chunk: node.last_chunk,
            start_tok: node.start_tok,
            end_tok: node.end_tok,
            text,
        };
        while self.levels.len() <= l {
            self.levels.push(Vec::new());
        }
        self.levels[l].push(node);
        self.ensure_level(l + 1);
        self.pending[l + 1].push(item);
    }

    /// Summary id as passed to the composer: flag | level (4 bits) | index in level (27 bits).
    pub fn summary_id(level: u8, index: usize) -> u32 {
        SUMMARY_ID_FLAG | ((u32::from(level) & 0xF) << 27) | (index as u32 & 0x07FF_FFFF)
    }

    pub fn node(&self, level: u8, index: usize) -> Option<&SummaryNode> {
        self.levels
            .get(usize::from(level).checked_sub(1)?)?
            .get(index)
    }

    /// Ancestors of a leaf chunk, lowest level first, as (composer id, node).
    pub fn ancestors(&self, chunk_id: u32) -> Vec<(u32, &SummaryNode)> {
        let mut out = Vec::new();
        for (k, nodes) in self.levels.iter().enumerate() {
            let p = nodes.partition_point(|n| n.first_chunk <= chunk_id);
            if p == 0 {
                continue;
            }
            let n = &nodes[p - 1];
            if n.last_chunk >= chunk_id {
                out.push((Self::summary_id((k + 1) as u8, p - 1), n));
            }
        }
        out
    }

    pub fn levels(&self) -> usize {
        self.levels.len()
    }
    pub fn node_count(&self) -> usize {
        self.levels.iter().map(Vec::len).sum()
    }
    /// Number of summary writes (events emitted).
    pub fn writes(&self) -> u64 {
        self.writes
    }
    pub fn bytes_held(&self) -> usize {
        let nodes: usize = self
            .levels
            .iter()
            .flatten()
            .map(|n| n.text.len() + n.tokens.len() * 4 + std::mem::size_of::<SummaryNode>())
            .sum();
        let pend: usize = self
            .pending
            .iter()
            .flatten()
            .map(|i| i.text.len() + std::mem::size_of::<Item>())
            .sum();
        nodes + pend
    }
}

/// Top-`top_n` BM25 leaf chunks (best first), then the summaries covering them (ancestor path,
/// ranked by the best leaf they cover, lowest level first, no duplicates).
pub fn mixed_retrieval(
    store: &ChunkStore,
    index: &Bm25Index,
    tree: Option<&SummaryTree>,
    query: &[u32],
    top_n: usize,
) -> Vec<Retrieved> {
    let leaves: Vec<(u32, &[u32])> = index
        .search(query, top_n)
        .into_iter()
        .filter_map(|(id, _)| store.get(id).map(|c| (id, c.tokens.as_slice())))
        .collect();
    let mut out: Vec<Retrieved> = leaves
        .iter()
        .map(|&(id, t)| Retrieved {
            id,
            tokens: t.to_vec(),
        })
        .collect();
    if let Some(tree) = tree {
        let mut seen: HashSet<u32> = HashSet::new();
        for &(id, _) in &leaves {
            for (sid, n) in tree.ancestors(id) {
                if seen.insert(sid) {
                    out.push(Retrieved {
                        id: sid,
                        tokens: n.tokens.clone(),
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::whitespace_tokenizer;
    use crate::compose::{compose, ComposeInput};

    /// Fake model: the summary is the first word of every input.
    struct FirstWords;
    impl Summarizer for FirstWords {
        fn summarize(&mut self, chunks: &[&str], _b: usize) -> String {
            chunks
                .iter()
                .filter_map(|c| c.split_whitespace().next())
                .collect::<Vec<_>>()
                .join(" ")
        }
    }

    fn build(n: u32, fanout: usize) -> (SummaryTree, Vec<Event>) {
        let mut t = SummaryTree::new(whitespace_tokenizer(), fanout, 100).unwrap();
        let mut ev = Vec::new();
        for i in 0..n {
            t.add_leaf(
                i,
                (u64::from(i) * 10, u64::from(i) * 10 + 10),
                format!("c{i} x"),
                &mut FirstWords,
                &mut |e| ev.push(e),
            );
        }
        t.finish(&mut FirstWords, &mut |e| ev.push(e));
        (t, ev)
    }

    #[test]
    fn rejects_bad_params() {
        assert!(SummaryTree::new(whitespace_tokenizer(), 1, 8).is_err());
        assert!(SummaryTree::new(whitespace_tokenizer(), 4, 0).is_err());
    }

    #[test]
    fn tree_shape_spans_and_events() {
        let (t, ev) = build(20, 4);
        // level 1: 5 groups of 4; level 2: one group of 4 (chunks 0..16), the 5th is promoted
        assert_eq!(t.node(1, 0).unwrap().first_chunk, 0);
        assert_eq!(t.node(1, 0).unwrap().last_chunk, 3);
        assert_eq!(t.node(1, 4).unwrap().last_chunk, 19);
        assert_eq!(t.node(2, 0).unwrap().last_chunk, 15);
        assert_eq!(t.node(1, 0).unwrap().text, "c0 c1 c2 c3");
        assert_eq!(t.node(2, 0).unwrap().text, "c0 c4 c8 c12");
        assert_eq!(t.node(2, 0).unwrap().end_tok, 160);
        assert_eq!(ev.len() as u64, t.writes());
        assert_eq!(ev.len(), t.node_count());
        assert!(ev.iter().all(|e| e.kind == "summary_write"));
        // chunk 17: level-1 node 4, then the level-2 leftover is merged into a level-3 root
        let a = t.ancestors(17);
        assert_eq!(a.iter().map(|x| x.1.level).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(t.node(3, 0).unwrap().last_chunk, 19);
        let a = t.ancestors(5);
        assert_eq!(
            a.iter().map(|x| x.1.level).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_ne!(a[0].0 & SUMMARY_ID_FLAG, 0);
    }

    #[test]
    fn partial_groups_are_summarised_on_finish() {
        let (t, _) = build(7, 3);
        // groups 0..3 and 3..6 at level 1; lone leaf 6 is promoted and merged into a level-2 root
        assert_eq!(t.ancestors(6).len(), 1);
        assert_eq!(t.ancestors(6)[0].1.level, 2);
        assert_eq!(t.ancestors(0).len(), 2);
        let (t, _) = build(8, 3);
        assert_eq!(t.ancestors(7).len(), 2); // partial group {6,7}, then the level-2 root
    }

    #[test]
    fn budget_is_enforced() {
        struct Long;
        impl Summarizer for Long {
            fn summarize(&mut self, _c: &[&str], _b: usize) -> String {
                "a b c d e f g".into()
            }
        }
        let mut t = SummaryTree::new(whitespace_tokenizer(), 2, 3).unwrap();
        t.add_leaf(0, (0, 1), "x".into(), &mut Long, &mut |_| {});
        t.add_leaf(1, (1, 2), "y".into(), &mut Long, &mut |_| {});
        assert_eq!(t.node(1, 0).unwrap().tokens.len(), 3);
    }

    #[test]
    fn extractive_keeps_rare_sentence_within_budget_and_is_deterministic() {
        let filler: String = (0..200).map(|i| format!("w{} ", i % 10)).collect();
        let text = format!("{filler} The code of item k7 is vdeadbeef . {filler}");
        let run = || {
            let mut s = ExtractiveSummarizer::default();
            for _ in 0..5 {
                s.summarize(&[filler.as_str()], 8); // prime idf with filler-only chunks
            }
            s.summarize(&[text.as_str()], 12)
        };
        let a = run();
        assert_eq!(a, run());
        assert!(a.contains("vdeadbeef"), "{a}");
        assert!(a.split_whitespace().count() <= 12);
    }

    #[test]
    fn mixed_retrieval_returns_leaves_then_ancestors_and_composes_within_ctx() {
        let mut store = ChunkStore::new(whitespace_tokenizer(), 8, 0).unwrap();
        let mut index = Bm25Index::new();
        let mut tree = SummaryTree::new(whitespace_tokenizer(), 2, 4).unwrap();
        let mut sum = ExtractiveSummarizer::default();
        let mut writes = 0;
        for i in 0..8u64 {
            let text: String = (0..8)
                .map(|j| {
                    if i == 5 && j == 0 {
                        "needle".to_string()
                    } else {
                        format!("f{i}x{j}")
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            let ids = store.append(&text);
            assert_eq!(ids.len(), 1);
            index.add_chunk(store.get(ids[0]).unwrap()).unwrap();
            tree.add_leaf(ids[0], (i * 8, i * 8 + 8), text, &mut sum, &mut |_| {
                writes += 1;
            });
        }
        tree.finish(&mut sum, &mut |_| writes += 1);
        assert_eq!(writes, 7); // 4 + 2 + 1
        let q = store.tokenize("needle");
        let r = mixed_retrieval(&store, &index, Some(&tree), &q, 1);
        assert_eq!(r[0].id, 5);
        assert_eq!(r.len(), 4); // leaf + 3 ancestors
        assert!(r[1..].iter().all(|x| x.id & SUMMARY_ID_FLAG != 0));
        let ids: HashSet<u32> = r.iter().map(|x| x.id).collect();
        assert_eq!(ids.len(), r.len());
        // tiny window: composer must still fit and report evictions through events
        let mut evicted = 0;
        let c = compose(
            &ComposeInput {
                max_ctx: 14,
                model_sha256: "t",
                system: &[1, 2],
                task_state: &[],
                recent: &[],
                retrieved: &r,
            },
            &mut |_| evicted += 1,
        )
        .unwrap();
        assert!(c.tokens.len() <= 14);
        assert!(evicted > 0);
        assert_eq!(mixed_retrieval(&store, &index, None, &q, 1).len(), 1);
    }
}
