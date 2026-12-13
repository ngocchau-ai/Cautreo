//! BM25 index over token ids (k1 = 1.2, b = 0.75). Pure Rust, incremental, deterministic.

use crate::chunk::Chunk;
use std::collections::HashMap;

pub const K1: f64 = 1.2;
pub const B: f64 = 0.75;

#[derive(Default)]
pub struct Bm25Index {
    /// term -> postings (doc, term frequency), docs ascending.
    postings: HashMap<u32, Vec<(u32, u32)>>,
    doc_len: Vec<u32>,
    total_len: u64,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a document; its id is the next sequential id, which must equal `chunk.id`.
    pub fn add_chunk(&mut self, chunk: &Chunk) -> Result<(), String> {
        if chunk.id as usize != self.doc_len.len() {
            return Err(format!(
                "chunk id {} out of order, expected {}",
                chunk.id,
                self.doc_len.len()
            ));
        }
        let mut tf: HashMap<u32, u32> = HashMap::new();
        for &t in &chunk.tokens {
            *tf.entry(t).or_insert(0) += 1;
        }
        for (t, f) in tf {
            self.postings.entry(t).or_default().push((chunk.id, f));
        }
        self.doc_len.push(chunk.tokens.len() as u32);
        self.total_len += chunk.tokens.len() as u64;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.doc_len.len()
    }
    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    /// Rough bytes held by the index.
    pub fn bytes_held(&self) -> usize {
        self.postings
            .values()
            .map(|v| v.len() * 8 + 24 + 8)
            .sum::<usize>()
            + self.doc_len.len() * 4
    }

    /// Top-`n` chunks for the query terms: (chunk id, score), best first; ties by lower id.
    pub fn search(&self, query: &[u32], n: usize) -> Vec<(u32, f64)> {
        if n == 0 || self.doc_len.is_empty() {
            return Vec::new();
        }
        let mut terms: Vec<u32> = query.to_vec();
        terms.sort_unstable();
        terms.dedup();
        let n_docs = self.doc_len.len() as f64;
        let avg = self.total_len as f64 / n_docs;
        let mut scores: HashMap<u32, f64> = HashMap::new();
        for t in terms {
            let Some(post) = self.postings.get(&t) else {
                continue;
            };
            let df = post.len() as f64;
            let idf = (1.0 + (n_docs - df + 0.5) / (df + 0.5)).ln();
            for &(d, f) in post {
                let f = f64::from(f);
                let len = f64::from(self.doc_len[d as usize]);
                let norm = f * (K1 + 1.0) / (f + K1 * (1.0 - B + B * len / avg));
                *scores.entry(d).or_insert(0.0) += idf * norm;
            }
        }
        let mut v: Vec<(u32, f64)> = scores.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{whitespace_tokenizer, ChunkStore};

    fn build(docs: &[&str]) -> (ChunkStore, Bm25Index) {
        // chunk_tokens large so each append + flush makes exactly one chunk
        let mut s = ChunkStore::new(whitespace_tokenizer(), 1000, 0).unwrap();
        let mut ix = Bm25Index::new();
        for d in docs {
            s.append(d);
            let id = s.flush().unwrap();
            ix.add_chunk(s.get(id).unwrap()).unwrap();
        }
        (s, ix)
    }

    #[test]
    fn ranks_matching_doc_first() {
        let (s, ix) = build(&[
            "the cat sat on the mat",
            "dogs bark at the moon all night",
            "the quick brown fox jumps over the lazy dog",
            "cats and dogs and cats again",
        ]);
        let q = s.tokenize("fox jumps");
        let r = ix.search(&q, 3);
        assert_eq!(r[0].0, 2);
        let q = s.tokenize("cats");
        let r = ix.search(&q, 4);
        assert_eq!(r[0].0, 3); // tf=2 beats nothing else with "cats"; "cat" differs
        assert_eq!(r.len(), 1); // only one doc contains the term
    }

    #[test]
    fn rare_term_outweighs_common_term() {
        let (s, ix) = build(&[
            "the the the the apple",
            "the banana the the",
            "the the the the the",
        ]);
        let r = ix.search(&s.tokenize("the banana"), 3);
        assert_eq!(r[0].0, 1);
    }

    #[test]
    fn exact_score_matches_formula() {
        let (s, ix) = build(&["a b", "a c c c", "d"]);
        let r = ix.search(&s.tokenize("c"), 1);
        // N=3, df=1, idf=ln(1+(3-1+.5)/(1+.5)); avg len=7/3; doc1 len=4, tf=3
        let idf = (1.0f64 + 2.5 / 1.5).ln();
        let avg = 7.0 / 3.0;
        let expect = idf * 3.0 * (K1 + 1.0) / (3.0 + K1 * (1.0 - B + B * 4.0 / avg));
        assert_eq!(r[0].0, 1);
        assert!((r[0].1 - expect).abs() < 1e-12);
    }

    #[test]
    fn limits_unknown_terms_and_order() {
        let (s, ix) = build(&["x y", "x y"]);
        assert!(ix.search(&s.tokenize("zzz"), 5).is_empty());
        assert!(ix.search(&s.tokenize("x"), 0).is_empty());
        let r = ix.search(&s.tokenize("x"), 5);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(ix.search(&s.tokenize("x y"), 1).len(), 1);
        assert!(Bm25Index::new().search(&[1], 3).is_empty());
    }

    #[test]
    fn rejects_out_of_order_chunk() {
        let mut ix = Bm25Index::new();
        let c = Chunk {
            id: 3,
            start: 0,
            tokens: vec![1],
        };
        assert!(ix.add_chunk(&c).is_err());
    }
}
