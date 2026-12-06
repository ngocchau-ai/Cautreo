//! Heat-based residency. Policy is pure (no I/O); the loader executes its decisions.
//! Rule: policy may change WHAT is resident, never the logits (a miss loads synchronously).

use std::collections::HashMap;

pub type UnitId = u32;

pub trait ResidencyPolicy {
    /// Record one access at logical time `tick`.
    fn on_access(&mut self, id: UnitId, tick: u64);
    /// Pick units to evict among `resident` to free `need` units. Never returns `protect`.
    fn victims(&self, resident: &[UnitId], need: usize, protect: &[UnitId]) -> Vec<UnitId>;
}

/// Exponential moving average of access rate with half-life `window` ticks (EMA-64 default).
pub struct Ema {
    alpha: f64,
    score: HashMap<UnitId, (f64, u64)>,
}

impl Ema {
    pub fn new(window: u64) -> Self {
        Self {
            alpha: 1.0 - 0.5f64.powf(1.0 / window as f64),
            score: HashMap::new(),
        }
    }

    fn heat(&self, id: UnitId, now: u64) -> f64 {
        self.score.get(&id).map_or(0.0, |(s, t)| {
            s * (1.0 - self.alpha).powf(now.saturating_sub(*t) as f64)
        })
    }
}

impl ResidencyPolicy for Ema {
    fn on_access(&mut self, id: UnitId, tick: u64) {
        let h = self.heat(id, tick);
        self.score.insert(id, (h + self.alpha, tick));
    }

    fn victims(&self, resident: &[UnitId], need: usize, protect: &[UnitId]) -> Vec<UnitId> {
        let now = self.score.values().map(|(_, t)| *t).max().unwrap_or(0);
        let mut c: Vec<(f64, UnitId)> = resident
            .iter()
            .filter(|id| !protect.contains(id))
            .map(|id| (self.heat(*id, now), *id))
            .collect();
        c.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        c.into_iter().take(need).map(|(_, id)| id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_coldest_not_protected() {
        let mut p = Ema::new(64);
        p.on_access(3, 0);
        for t in 0..100 {
            p.on_access(1, t);
            if t % 10 == 0 {
                p.on_access(2, t);
            }
        }
        assert_eq!(p.victims(&[1, 2, 3], 1, &[]), vec![3]);
        assert_eq!(p.victims(&[1, 2, 3], 1, &[3]), vec![2]);
    }
}
