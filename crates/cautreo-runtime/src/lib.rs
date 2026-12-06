//! Session, sampler, context guard. Owner: WS3 (sampler) + WS6 (context guard).

pub mod generate;
pub mod sampler;
pub mod session;

pub use generate::generate;
pub use sampler::{Sampler, SamplerConfig};
pub use session::{ledger_sink, EventSink, LedgerSink, Session, SessionConfig, SessionError};

/// What to do when a request would exceed the context window. Never silently truncate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowPolicy {
    /// Return an error with the token counts.
    Refuse,
    /// Keep the first `keep_prefix` tokens (system prompt) and a sliding window of the rest.
    SlidingWindow { keep_prefix: usize },
}

#[derive(Debug, PartialEq, Eq)]
pub enum ContextDecision {
    Fits,
    Evict { drop_from: usize, drop_len: usize },
    Refused { need: usize, max: usize },
}

/// Pure decision: no I/O, no model access. Unit-testable.
pub fn plan_context(
    used: usize,
    incoming: usize,
    max: usize,
    policy: OverflowPolicy,
) -> ContextDecision {
    let need = used + incoming;
    if need <= max {
        return ContextDecision::Fits;
    }
    match policy {
        OverflowPolicy::Refuse => ContextDecision::Refused { need, max },
        OverflowPolicy::SlidingWindow { keep_prefix } => {
            let over = need - max;
            if keep_prefix + incoming > max || over > used.saturating_sub(keep_prefix) {
                ContextDecision::Refused { need, max }
            } else {
                ContextDecision::Evict {
                    drop_from: keep_prefix,
                    drop_len: over,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_guard() {
        use OverflowPolicy::*;
        assert_eq!(plan_context(10, 5, 16, Refuse), ContextDecision::Fits);
        assert_eq!(
            plan_context(10, 10, 16, Refuse),
            ContextDecision::Refused { need: 20, max: 16 }
        );
        assert_eq!(
            plan_context(10, 10, 16, SlidingWindow { keep_prefix: 2 }),
            ContextDecision::Evict {
                drop_from: 2,
                drop_len: 4
            }
        );
        assert!(matches!(
            plan_context(4, 20, 16, SlidingWindow { keep_prefix: 2 }),
            ContextDecision::Refused { .. }
        ));
    }
}
