//! Expert co-activation counting -> link keys.
//!
//! Experts routed for the same token are "co-activated". For each expert we keep its top-N
//! partners (highest co-count first, ties by lower id). The link keys drive prefetch ("when
//! expert A loads, also load its partners") and on-disk ordering (partners stored adjacent).
//! Everything here is pure and deterministic: no hashing order leaks into the output.

use crate::UnitId;
use std::collections::{BTreeMap, HashMap};

/// Pairwise co-activation counter.
#[derive(Default)]
pub struct CoActivation {
    pairs: HashMap<(UnitId, UnitId), u64>,
    seen: BTreeMap<UnitId, ()>,
}

impl CoActivation {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the experts routed for one token (duplicates ignored).
    pub fn observe(&mut self, token: &[UnitId]) {
        let mut t = token.to_vec();
        t.sort_unstable();
        t.dedup();
        for (i, &a) in t.iter().enumerate() {
            self.seen.insert(a, ());
            for &b in &t[i + 1..] {
                *self.pairs.entry((a, b)).or_insert(0) += 1;
            }
        }
    }

    /// Co-activation count of an unordered pair.
    pub fn count(&self, a: UnitId, b: UnitId) -> u64 {
        let k = if a < b { (a, b) } else { (b, a) };
        self.pairs.get(&k).copied().unwrap_or(0)
    }

    /// Top-`n` partners per observed expert, ordered by expert id; each list is sorted by
    /// count descending then partner id ascending. An expert seen only alone maps to `[]`.
    pub fn link_keys(&self, n: usize) -> Vec<(UnitId, Vec<UnitId>)> {
        let mut adj: BTreeMap<UnitId, Vec<(u64, UnitId)>> =
            self.seen.keys().map(|k| (*k, Vec::new())).collect();
        for (&(a, b), &c) in &self.pairs {
            adj.get_mut(&a).expect("seen").push((c, b));
            adj.get_mut(&b).expect("seen").push((c, a));
        }
        adj.into_iter()
            .map(|(id, mut v)| {
                v.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
                (id, v.into_iter().take(n).map(|(_, p)| p).collect())
            })
            .collect()
    }
}

/// Pure convenience: link keys straight from a routing trace.
pub fn link_keys(trace: &[Vec<UnitId>], top_n: usize) -> Vec<(UnitId, Vec<UnitId>)> {
    let mut c = CoActivation::new();
    for t in trace {
        c.observe(t);
    }
    c.link_keys(top_n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_pairs_symmetrically() {
        let mut c = CoActivation::new();
        c.observe(&[3, 1, 2]);
        c.observe(&[1, 3]);
        assert_eq!(c.count(1, 3), 2);
        assert_eq!(c.count(3, 1), 2);
        assert_eq!(c.count(1, 2), 1);
        assert_eq!(c.count(2, 9), 0);
    }

    #[test]
    fn top_n_partners_by_count_then_id() {
        let trace = vec![
            vec![0, 1],
            vec![0, 1],
            vec![0, 2],
            vec![0, 2],
            vec![0, 3],
            vec![4],
        ];
        let k = link_keys(&trace, 2);
        // 0: partners 1 and 2 tie at 2 -> lower id first; 3 (count 1) is cut by top-2
        assert_eq!(k[0], (0, vec![1, 2]));
        assert_eq!(k[1], (1, vec![0]));
        assert_eq!(k[3], (3, vec![0]));
        // expert seen only alone has an empty list
        assert_eq!(k[4], (4, vec![]));
        assert_eq!(k.len(), 5);
    }

    #[test]
    fn deterministic_regardless_of_token_order_and_duplicates() {
        let a = link_keys(&[vec![5, 2, 9], vec![9, 5], vec![2, 2, 9]], 3);
        let b = link_keys(&[vec![2, 9, 2], vec![5, 9], vec![9, 5, 2]], 3);
        assert_eq!(a, b);
        for _ in 0..5 {
            assert_eq!(a, link_keys(&[vec![5, 2, 9], vec![9, 5], vec![2, 2, 9]], 3));
        }
    }

    #[test]
    fn zero_n_gives_empty_lists() {
        let k = link_keys(&[vec![1, 2]], 0);
        assert_eq!(k, vec![(1, vec![]), (2, vec![])]);
    }
}
