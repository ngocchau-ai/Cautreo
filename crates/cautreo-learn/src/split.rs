//! W10-1: deterministic L/V/H split by document id, held-out list I/O and the leak guard.

use crate::{stats::Stats, LearnError};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// Learn.
    L,
    /// Select (lambda, rank).
    V,
    /// Held-out report. Never read by learner code.
    H,
}

/// FNV-1a 64-bit hash of the document id bytes.
pub fn fnv1a64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Split by `fnv1a64(id) % 100`: `[0, l_pct)` -> L, `[l_pct, l_pct + v_pct)` -> V, rest -> H.
pub fn assign(doc_id: &str, l_pct: u64, v_pct: u64) -> Split {
    let b = fnv1a64(doc_id) % 100;
    if b < l_pct {
        Split::L
    } else if b < l_pct + v_pct {
        Split::V
    } else {
        Split::H
    }
}

/// Default protocol: 80 / 10 / 10.
pub fn assign_default(doc_id: &str) -> Split {
    assign(doc_id, 80, 10)
}

/// The committed set of held-out document ids.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HeldOut(BTreeSet<String>);

impl HeldOut {
    pub fn from_ids<I: IntoIterator<Item = String>>(ids: I) -> Self {
        HeldOut(ids.into_iter().collect())
    }

    /// All ids of `all_ids` that the default split assigns to H.
    pub fn from_corpus<'a, I: IntoIterator<Item = &'a str>>(all_ids: I) -> Self {
        Self::from_ids(
            all_ids
                .into_iter()
                .filter(|i| assign_default(i) == Split::H)
                .map(str::to_string),
        )
    }

    pub fn contains(&self, id: &str) -> bool {
        self.0.contains(id)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Text form: one id per line, sorted, `#` lines are comments.
    pub fn to_text(&self) -> String {
        let mut s = String::from("# cautreo held-out split H: one document id per line, sorted\n");
        for id in &self.0 {
            s.push_str(id);
            s.push('\n');
        }
        s
    }

    pub fn parse(text: &str) -> Result<Self, LearnError> {
        let mut set = BTreeSet::new();
        for line in text.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if t.contains(char::is_whitespace) {
                return Err(LearnError::Format(format!("id with whitespace: {t}")));
            }
            set.insert(t.to_string());
        }
        Ok(HeldOut(set))
    }

    pub fn write_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_text())
    }

    pub fn read_file(path: &std::path::Path) -> Result<Self, LearnError> {
        let t = std::fs::read_to_string(path).map_err(|e| LearnError::Format(e.to_string()))?;
        Self::parse(&t)
    }
}

/// Fails on the first input document that is in H.
pub fn assert_no_heldout<'a, I: IntoIterator<Item = &'a str>>(
    inputs_doc_ids: I,
    h_ids: &HeldOut,
) -> Result<(), LearnError> {
    for id in inputs_doc_ids {
        if h_ids.contains(id) {
            return Err(LearnError::HeldOutLeak(id.to_string()));
        }
    }
    Ok(())
}

/// Learner entry point: the only way documents reach the statistics. Every input is guarded.
#[derive(Clone, Debug)]
pub struct GuardedLearner {
    heldout: HeldOut,
    stats: Stats,
}

impl GuardedLearner {
    pub fn new(d: usize, m: usize, heldout: HeldOut) -> Self {
        GuardedLearner {
            heldout,
            stats: Stats::new(d, m),
        }
    }

    /// Adds samples of one document. Refuses (and adds nothing) if the document is in H.
    pub fn observe(&mut self, doc_id: &str, x: &[f32], y: &[f32]) -> Result<(), LearnError> {
        assert_no_heldout([doc_id], &self.heldout)?;
        self.stats.add_batch(x, y)
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("doc-{i:05}")).collect()
    }

    #[test]
    fn assignment_is_deterministic_and_roughly_80_10_10() {
        let all = ids(5000);
        let mut c = [0usize; 3];
        for id in &all {
            let s = assign_default(id);
            assert_eq!(s, assign_default(id));
            c[s as usize] += 1;
        }
        assert!((3800..4200).contains(&c[0]), "{c:?}");
        assert!((300..700).contains(&c[1]), "{c:?}");
        assert!((300..700).contains(&c[2]), "{c:?}");
    }

    #[test]
    fn fnv_known_vectors() {
        assert_eq!(fnv1a64(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64("a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn heldout_file_round_trip() {
        let all = ids(300);
        let h = HeldOut::from_corpus(all.iter().map(String::as_str));
        assert!(!h.is_empty());
        let back = HeldOut::parse(&h.to_text()).unwrap();
        assert_eq!(h, back);
        let p = std::env::temp_dir().join("cautreo_learn_heldout_test.txt");
        h.write_file(&p).unwrap();
        assert_eq!(HeldOut::read_file(&p).unwrap(), h);
        let _ = std::fs::remove_file(&p);
        assert!(HeldOut::parse("a b\n").is_err());
    }

    #[test]
    fn guard_rejects_h_and_accepts_l() {
        let all = ids(300);
        let h = HeldOut::from_corpus(all.iter().map(String::as_str));
        let l: Vec<&str> = all
            .iter()
            .map(String::as_str)
            .filter(|i| !h.contains(i))
            .collect();
        assert_eq!(assert_no_heldout(l.iter().copied(), &h), Ok(()));
        let bad = h.0.iter().next().unwrap().clone();
        let mixed = vec![l[0], bad.as_str(), l[1]];
        assert_eq!(
            assert_no_heldout(mixed, &h),
            Err(LearnError::HeldOutLeak(bad))
        );
    }

    #[test]
    fn learner_api_refuses_h_document_and_adds_nothing() {
        let all = ids(300);
        let h = HeldOut::from_corpus(all.iter().map(String::as_str));
        let mut lr = GuardedLearner::new(2, 1, h.clone());
        let h_doc = h.0.iter().next().unwrap().clone();
        let l_doc = all.iter().find(|i| !h.contains(i)).unwrap().clone();
        assert!(matches!(
            lr.observe(&h_doc, &[1.0, 2.0], &[3.0]),
            Err(LearnError::HeldOutLeak(_))
        ));
        assert_eq!(lr.stats().n(), 0);
        lr.observe(&l_doc, &[1.0, 2.0], &[3.0]).unwrap();
        assert_eq!(lr.stats().n(), 1);
    }

    #[test]
    fn committed_heldout_file_is_consistent_with_protocol() {
        // CI check: every id committed in bench/sets/heldout_H.txt must be H under the protocol.
        let p =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/sets/heldout_H.txt");
        if !p.exists() {
            return;
        }
        let h = HeldOut::read_file(&p).unwrap();
        for id in &h.0 {
            assert_eq!(assign_default(id), Split::H, "{id} is not H by protocol");
        }
    }
}
