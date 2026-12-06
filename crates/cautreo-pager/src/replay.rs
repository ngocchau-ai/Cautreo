//! Routing-trace replay: how many expert loads (misses) does a residency policy cause?
//!
//! Trace text format: one line per token, space-separated expert ids (`u32`). A blank line is
//! a token that routed to no expert (the tick still advances); lines starting with `#` are
//! comments and skipped. The replay mirrors what the loader does: a hit costs nothing, a miss
//! loads synchronously (so logits never depend on the policy), evicting a policy-chosen
//! victim that is not needed by the current token.

use crate::{Ema, Lru, ResidencyPolicy, UnitId};

/// Miss statistics of one replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayStats {
    pub accesses: u64,
    pub misses: u64,
}

impl ReplayStats {
    pub fn miss_rate(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            self.misses as f64 / self.accesses as f64
        }
    }
}

/// Parse a trace; `Err` names the first bad line (1-based).
pub fn parse_trace(text: &str) -> Result<Vec<Vec<UnitId>>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        let ids = line
            .split_whitespace()
            .map(|t| {
                t.parse::<UnitId>()
                    .map_err(|e| format!("line {}: {t}: {e}", n + 1))
            })
            .collect::<Result<Vec<_>, _>>()?;
        out.push(ids);
    }
    Ok(out)
}

/// Replay `trace` against `policy` with room for `capacity` resident experts.
/// Panics if a single token needs more distinct experts than `capacity`.
pub fn replay(
    trace: &[Vec<UnitId>],
    capacity: usize,
    policy: &mut dyn ResidencyPolicy,
) -> ReplayStats {
    let mut resident: Vec<UnitId> = Vec::with_capacity(capacity);
    let mut st = ReplayStats {
        accesses: 0,
        misses: 0,
    };
    for (tick, token) in trace.iter().enumerate() {
        let mut distinct = token.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(
            distinct.len() <= capacity,
            "token {tick} needs {} experts, capacity {capacity}",
            distinct.len()
        );
        for &id in token {
            st.accesses += 1;
            if !resident.contains(&id) {
                st.misses += 1;
                if resident.len() >= capacity {
                    let v = policy.victims(&resident, 1, token);
                    let v = *v.first().expect("policy returned no victim");
                    resident.retain(|r| *r != v);
                }
                resident.push(id);
            }
            policy.on_access(id, tick as u64);
        }
    }
    st
}

/// Replay with every built-in policy: LRU baseline and EMA-64 default.
pub fn compare(trace: &[Vec<UnitId>], capacity: usize) -> Vec<(&'static str, ReplayStats)> {
    vec![
        ("lru", replay(trace, capacity, &mut Lru::new())),
        ("ema64", replay(trace, capacity, &mut Ema::new(64))),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cyclic(n: u32, tokens: usize) -> Vec<Vec<UnitId>> {
        (0..tokens).map(|t| vec![t as u32 % n]).collect()
    }

    #[test]
    fn parses_trace_format() {
        let t = parse_trace("# header\n1 2\n\n3\n").unwrap();
        assert_eq!(t, vec![vec![1, 2], vec![], vec![3]]);
        assert!(parse_trace("1 x\n").unwrap_err().contains("line 1"));
    }

    #[test]
    fn lru_cyclic_thrash_when_capacity_below_cycle() {
        // cycle of 3 with room for 2: classic LRU worst case, every access misses
        let s = replay(&cyclic(3, 30), 2, &mut Lru::new());
        assert_eq!((s.accesses, s.misses), (30, 30));
        assert_eq!(s.miss_rate(), 1.0);
    }

    #[test]
    fn lru_cyclic_only_cold_misses_when_it_fits() {
        let s = replay(&cyclic(3, 30), 3, &mut Lru::new());
        assert_eq!(s.misses, 3);
        assert!((s.miss_rate() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn multi_expert_tokens_protect_current_experts() {
        // capacity 2, tokens {0,1} then {2,3}: each token loads two cold experts
        let t = vec![vec![0, 1], vec![2, 3], vec![0, 1]];
        let s = replay(&t, 2, &mut Lru::new());
        assert_eq!((s.accesses, s.misses), (6, 6));
        let s = replay(&t, 4, &mut Lru::new());
        assert_eq!((s.accesses, s.misses), (6, 4));
    }

    #[test]
    fn repeated_expert_in_one_token_counts_one_miss() {
        let s = replay(&[vec![5, 5]], 1, &mut Lru::new());
        assert_eq!((s.accesses, s.misses), (2, 1));
    }

    #[test]
    fn ema_beats_lru_on_hot_set_with_scan() {
        // experts 0,1 are hot (every token); a scan over 2..=9 pollutes an LRU cache
        let t: Vec<Vec<UnitId>> = (0..80)
            .map(|i| {
                if i % 2 == 0 {
                    vec![0, 1]
                } else {
                    vec![2 + (i as u32 / 2) % 8]
                }
            })
            .collect();
        let r = compare(&t, 3);
        let (lru, ema) = (r[0].1, r[1].1);
        assert_eq!(r[0].0, "lru");
        assert!(ema.misses <= lru.misses, "{ema:?} {lru:?}");
        // hot experts 0,1 stay resident under EMA: only scan loads miss (40) + 2 cold
        assert_eq!(ema.misses, 42);
    }

    #[test]
    fn deterministic() {
        let t = cyclic(5, 100);
        assert_eq!(compare(&t, 3), compare(&t, 3));
    }
}
