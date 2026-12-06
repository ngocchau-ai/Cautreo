//! Context composer: builds a prompt that ALWAYS fits `max_ctx`.
//! Priority: system > task state > recent turns (newest first) > retrieved chunks (ranked).
//! Nothing is dropped silently: every dropped or trimmed item becomes an [`Eviction`] and is
//! emitted as an `nps_core::Event` of kind "evict" through the injected sink.
//! Output order: system, task state, retrieved (best first), recent turns (oldest first).

use nps_core::{Event, Verdict};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retrieved {
    pub id: u32,
    pub tokens: Vec<u32>,
}

pub struct ComposeInput<'a> {
    pub max_ctx: usize,
    pub model_sha256: &'a str,
    pub system: &'a [u32],
    pub task_state: &'a [u32],
    /// Oldest first.
    pub recent: &'a [Vec<u32>],
    /// Best first.
    pub retrieved: &'a [Retrieved],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Eviction {
    /// "task_state" | "recent" | "retrieved"
    pub tier: &'static str,
    /// Index in `recent`, chunk id for retrieved, 0 for task state.
    pub item: u32,
    pub dropped_tokens: usize,
    pub kept_tokens: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Composed {
    pub tokens: Vec<u32>,
    pub evictions: Vec<Eviction>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ComposeError {
    SystemTooLarge { system: usize, max_ctx: usize },
}

impl std::fmt::Display for ComposeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SystemTooLarge { system, max_ctx } => {
                write!(
                    f,
                    "system prompt ({system} tokens) exceeds max_ctx {max_ctx}"
                )
            }
        }
    }
}

impl std::error::Error for ComposeError {}

pub fn compose(
    inp: &ComposeInput<'_>,
    sink: &mut dyn FnMut(Event),
) -> Result<Composed, ComposeError> {
    if inp.system.len() > inp.max_ctx {
        return Err(ComposeError::SystemTooLarge {
            system: inp.system.len(),
            max_ctx: inp.max_ctx,
        });
    }
    let mut left = inp.max_ctx - inp.system.len();
    let mut ev: Vec<Eviction> = Vec::new();

    // Task state: keep the newest tokens (tail) if it does not fit.
    let ts_keep = inp.task_state.len().min(left);
    let ts = &inp.task_state[inp.task_state.len() - ts_keep..];
    left -= ts_keep;
    if ts_keep < inp.task_state.len() {
        ev.push(Eviction {
            tier: "task_state",
            item: 0,
            dropped_tokens: inp.task_state.len() - ts_keep,
            kept_tokens: ts_keep,
        });
    }

    // Recent turns, newest first; a turn that does not fit whole keeps its newest tokens.
    let mut recent_kept: Vec<&[u32]> = Vec::new(); // newest first
    for (i, turn) in inp.recent.iter().enumerate().rev() {
        let keep = turn.len().min(left);
        left -= keep;
        if keep > 0 {
            recent_kept.push(&turn[turn.len() - keep..]);
        }
        if keep < turn.len() {
            ev.push(Eviction {
                tier: "recent",
                item: i as u32,
                dropped_tokens: turn.len() - keep,
                kept_tokens: keep,
            });
        }
    }

    // Retrieved chunks in rank order; whole chunks only.
    let mut ret_kept: Vec<&[u32]> = Vec::new();
    for r in inp.retrieved {
        if r.tokens.len() <= left {
            left -= r.tokens.len();
            ret_kept.push(&r.tokens);
        } else {
            ev.push(Eviction {
                tier: "retrieved",
                item: r.id,
                dropped_tokens: r.tokens.len(),
                kept_tokens: 0,
            });
        }
    }

    let mut tokens = Vec::with_capacity(inp.max_ctx - left);
    tokens.extend_from_slice(inp.system);
    tokens.extend_from_slice(ts);
    for r in ret_kept {
        tokens.extend_from_slice(r);
    }
    for t in recent_kept.iter().rev() {
        tokens.extend_from_slice(t);
    }

    for e in &ev {
        sink(Event {
            kind: "evict",
            model_sha256: inp.model_sha256.to_string(),
            verdict: Verdict::Warn,
            detail: format!(
                "tier={} item={} dropped={} kept={} max_ctx={}",
                e.tier, e.item, e.dropped_tokens, e.kept_tokens, inp.max_ctx
            ),
        });
    }
    Ok(Composed {
        tokens,
        evictions: ev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(base: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| base + i).collect()
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    #[test]
    fn everything_fits_no_evictions() {
        let sys = toks(0, 3);
        let ts = toks(100, 2);
        let recent = vec![toks(200, 2), toks(300, 2)];
        let ret = vec![Retrieved {
            id: 7,
            tokens: toks(400, 3),
        }];
        let mut events = Vec::new();
        let out = compose(
            &ComposeInput {
                max_ctx: 20,
                model_sha256: "m",
                system: &sys,
                task_state: &ts,
                recent: &recent,
                retrieved: &ret,
            },
            &mut |e| events.push(e),
        )
        .unwrap();
        assert!(out.evictions.is_empty() && events.is_empty());
        let mut expect = sys.clone();
        expect.extend(&ts);
        expect.extend(toks(400, 3));
        expect.extend(toks(200, 2));
        expect.extend(toks(300, 2));
        assert_eq!(out.tokens, expect);
    }

    #[test]
    fn refuses_when_system_too_big() {
        let sys = toks(0, 10);
        let r = compose(
            &ComposeInput {
                max_ctx: 9,
                model_sha256: "m",
                system: &sys,
                task_state: &[],
                recent: &[],
                retrieved: &[],
            },
            &mut |_| panic!("no event expected"),
        );
        assert_eq!(
            r,
            Err(ComposeError::SystemTooLarge {
                system: 10,
                max_ctx: 9
            })
        );
    }

    #[test]
    fn priority_and_evictions() {
        let sys = toks(0, 4);
        let ts = toks(100, 3);
        let recent = vec![toks(200, 5), toks(300, 5)];
        let ret = vec![
            Retrieved {
                id: 1,
                tokens: toks(400, 6),
            },
            Retrieved {
                id: 2,
                tokens: toks(500, 2),
            },
        ];
        let mut events = Vec::new();
        // budget after system+ts = 8: newest recent 5, older recent keeps 3 newest tokens,
        // retrieved all dropped.
        let out = compose(
            &ComposeInput {
                max_ctx: 15,
                model_sha256: "sha",
                system: &sys,
                task_state: &ts,
                recent: &recent,
                retrieved: &ret,
            },
            &mut |e| events.push(e),
        )
        .unwrap();
        assert_eq!(out.tokens.len(), 15);
        assert_eq!(&out.tokens[..4], &sys[..]);
        assert_eq!(&out.tokens[7..10], &toks(202, 3)[..]);
        assert_eq!(&out.tokens[10..], &toks(300, 5)[..]);
        assert_eq!(events.len(), out.evictions.len());
        assert_eq!(events.len(), 3);
        assert!(events
            .iter()
            .all(|e| e.kind == "evict" && e.model_sha256 == "sha"));
        let dropped: usize = out.evictions.iter().map(|e| e.dropped_tokens).sum();
        assert_eq!(dropped, 2 + 6 + 2);
    }

    #[test]
    fn task_state_trimmed_keeps_tail() {
        let sys = toks(0, 2);
        let ts = toks(100, 10);
        let out = compose(
            &ComposeInput {
                max_ctx: 6,
                model_sha256: "m",
                system: &sys,
                task_state: &ts,
                recent: &[toks(200, 3)],
                retrieved: &[],
            },
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(out.tokens, vec![0, 1, 106, 107, 108, 109]);
        assert_eq!(out.evictions.len(), 2);
    }

    #[test]
    fn property_always_fits_and_accounts_for_every_token() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut errs = 0;
        for case in 0..5000u32 {
            let max_ctx = rng.below(200);
            let sys = toks(0, rng.below(220));
            let ts = toks(10_000, rng.below(120));
            let recent: Vec<Vec<u32>> = (0..rng.below(8))
                .map(|i| toks(20_000 + 1000 * i as u32, rng.below(60)))
                .collect();
            let ret: Vec<Retrieved> = (0..rng.below(8))
                .map(|i| Retrieved {
                    id: i as u32,
                    tokens: toks(40_000 + 1000 * i as u32, rng.below(80)),
                })
                .collect();
            let mut events = Vec::new();
            let r = compose(
                &ComposeInput {
                    max_ctx,
                    model_sha256: "p",
                    system: &sys,
                    task_state: &ts,
                    recent: &recent,
                    retrieved: &ret,
                },
                &mut |e| events.push(e),
            );
            if sys.len() > max_ctx {
                errs += 1;
                assert!(r.is_err(), "case {case}");
                assert!(events.is_empty());
                continue;
            }
            let out = r.unwrap();
            assert!(out.tokens.len() <= max_ctx, "case {case}");
            assert_eq!(&out.tokens[..sys.len()], &sys[..], "case {case}");
            let input_after_sys: usize = ts.len()
                + recent.iter().map(Vec::len).sum::<usize>()
                + ret.iter().map(|r| r.tokens.len()).sum::<usize>();
            let kept = out.tokens.len() - sys.len();
            let dropped: usize = out.evictions.iter().map(|e| e.dropped_tokens).sum();
            assert_eq!(kept + dropped, input_after_sys, "case {case}");
            assert_eq!(events.len(), out.evictions.len(), "case {case}");
            assert!(events.iter().all(|e| e.kind == "evict"));
            // every eviction really removed something
            assert!(out.evictions.iter().all(|e| e.dropped_tokens > 0));
        }
        assert!(errs > 0, "generator never produced a refusal case");
    }
}
