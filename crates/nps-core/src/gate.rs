//! Output gate: compares a metric before and after a change.
use crate::Verdict;

/// Decides on a "higher is better" metric (accuracy, pass rate, negative loss).
///
/// * improvement or no change (`after >= before`) -> `Allow`
/// * drop within `tolerance` -> `Warn`
/// * drop beyond `tolerance` -> `Block`
/// * NaN anywhere, or a negative/NaN tolerance -> `Block` (fail closed)
pub fn gate(metric_before: f64, metric_after: f64, tolerance: f64) -> Verdict {
    if metric_before.is_nan() || metric_after.is_nan() || tolerance.is_nan() || tolerance < 0.0 {
        return Verdict::Block;
    }
    let delta = metric_after - metric_before;
    if delta.is_nan() {
        // inf - inf
        return Verdict::Block;
    }
    if delta >= 0.0 {
        Verdict::Allow
    } else if -delta <= tolerance {
        Verdict::Warn
    } else {
        Verdict::Block
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Verdict::*;

    #[test]
    fn decisions() {
        assert_eq!(gate(0.80, 0.85, 0.01), Allow);
        assert_eq!(gate(0.80, 0.80, 0.0), Allow);
        assert_eq!(gate(0.80, 0.795, 0.01), Warn);
        assert_eq!(gate(0.75, 0.5, 0.25), Warn); // exactly at tolerance (exact in binary)
        assert_eq!(gate(0.80, 0.78, 0.01), Block);
        assert_eq!(gate(0.80, 0.799, 0.0), Block); // zero tolerance = no regression
    }

    #[test]
    fn fail_closed() {
        assert_eq!(gate(f64::NAN, 1.0, 0.1), Block);
        assert_eq!(gate(1.0, f64::NAN, 0.1), Block);
        assert_eq!(gate(1.0, 1.0, f64::NAN), Block);
        assert_eq!(gate(1.0, 2.0, -0.1), Block);
        assert_eq!(gate(f64::INFINITY, f64::INFINITY, 0.1), Block);
        assert_eq!(gate(1.0, f64::NEG_INFINITY, 0.1), Block);
        assert_eq!(gate(1.0, f64::INFINITY, 0.1), Allow);
    }
}
