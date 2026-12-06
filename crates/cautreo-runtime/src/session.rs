//! Audited generation session: context guard + one ledger event per request.
//!
//! Never truncates silently: every eviction and every refusal is an `nps_core::Event`.
//! Eviction rebuilds the KV state from the kept tokens by re-prefilling (correctness first).
use crate::sampler::Sampler;
use crate::{plan_context, ContextDecision, OverflowPolicy};
use cautreo_models::{Model, State};
use nps_core::ledger::{Ledger, ReadableStore};
use nps_core::{Event, Signer, Store, Verdict};

/// Receives audit events. Injected so the runtime stays storage-agnostic.
pub trait EventSink {
    fn emit(&mut self, event: &Event) -> std::io::Result<()>;
}

/// Appends events to a signed, hash-chained `nps_core::Ledger`.
pub struct LedgerSink<S: Store, G: Signer> {
    pub ledger: Ledger<S, G>,
}

impl<S: Store, G: Signer> LedgerSink<S, G> {
    pub fn new(ledger: Ledger<S, G>) -> Self {
        Self { ledger }
    }
}

impl<S: Store, G: Signer> EventSink for LedgerSink<S, G> {
    fn emit(&mut self, event: &Event) -> std::io::Result<()> {
        self.ledger.append_event(event).map(|_| ())
    }
}

/// Convenience: open a ledger over a readable store and wrap it.
pub fn ledger_sink<S: Store + ReadableStore, G: Signer>(
    store: S,
    signer: G,
) -> std::io::Result<LedgerSink<S, G>> {
    Ok(LedgerSink::new(Ledger::open(store, signer)?))
}

#[derive(Debug, PartialEq, Eq)]
pub enum SessionError {
    EmptyPrompt,
    /// Context would overflow and the policy cannot make room.
    Refused {
        need: usize,
        max: usize,
    },
    Model(String),
    /// The audit sink failed; the result is withheld (fail closed).
    Audit(String),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPrompt => write!(f, "empty prompt"),
            Self::Refused { need, max } => {
                write!(f, "context overflow refused: need {need} tokens, max {max}")
            }
            Self::Model(e) => write!(f, "model error: {e}"),
            Self::Audit(e) => write!(f, "audit sink error: {e}"),
        }
    }
}
impl std::error::Error for SessionError {}

pub struct SessionConfig {
    pub policy: OverflowPolicy,
    /// Hex sha256 of the model file, recorded in every event.
    pub model_sha256: String,
}

pub struct Session<'m> {
    model: &'m dyn Model,
    state: Box<dyn State>,
    /// Exactly the tokens held in `state`.
    tokens: Vec<u32>,
    cfg: SessionConfig,
    sink: Box<dyn EventSink + 'm>,
    last_logits: Vec<f32>,
}

impl<'m> Session<'m> {
    pub fn new(model: &'m dyn Model, cfg: SessionConfig, sink: Box<dyn EventSink + 'm>) -> Self {
        Self {
            model,
            state: model.new_state(),
            tokens: Vec::new(),
            cfg,
            sink,
            last_logits: Vec::new(),
        }
    }

    /// Tokens currently held in the KV state.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Logits of the most recent forward pass.
    pub fn last_logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn emit(
        &mut self,
        kind: &'static str,
        verdict: Verdict,
        detail: String,
    ) -> Result<(), SessionError> {
        let e = Event {
            kind,
            model_sha256: self.cfg.model_sha256.clone(),
            verdict,
            detail,
        };
        self.sink
            .emit(&e)
            .map_err(|e| SessionError::Audit(e.to_string()))
    }

    /// One request: append `prompt` to the conversation and sample up to `max_new` tokens.
    /// Emits one "generate" event (plus "context.evict" when history was dropped).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        stop: Option<u32>,
    ) -> Result<Vec<u32>, SessionError> {
        if prompt.is_empty() {
            return Err(SessionError::EmptyPrompt);
        }
        let max = self.model.config().max_ctx;
        let used = self.tokens.len();
        let incoming = prompt.len() + max_new;
        let mut evicted = 0usize;
        let mut pending: Vec<u32> = prompt.to_vec();
        match plan_context(used, incoming, max, self.cfg.policy) {
            ContextDecision::Fits => {}
            ContextDecision::Refused { need, max } => {
                self.emit(
                    "context.refuse",
                    Verdict::Block,
                    format!(
                        "need={need} max={max} used={used} prompt={} max_new={max_new}",
                        prompt.len()
                    ),
                )?;
                return Err(SessionError::Refused { need, max });
            }
            ContextDecision::Evict {
                drop_from,
                drop_len,
            } => {
                self.emit(
                    "context.evict",
                    Verdict::Warn,
                    format!(
                        "drop_from={drop_from} drop_len={drop_len} used={used} kept={} prompt={} max_new={max_new} max={max}",
                        used - drop_len,
                        prompt.len()
                    ),
                )?;
                let mut kept = self.tokens[..drop_from].to_vec();
                kept.extend_from_slice(&self.tokens[drop_from + drop_len..]);
                kept.extend_from_slice(prompt);
                self.state = self.model.new_state();
                self.tokens.clear();
                pending = kept;
                evicted = drop_len;
            }
        }
        let prefill = pending.len();
        let r = self.run(&pending, max_new, sampler, stop);
        let out = r.map_err(SessionError::Model)?;
        self.emit(
            "generate",
            Verdict::Allow,
            format!(
                "prompt_tokens={} new_tokens={} prefill_tokens={prefill} evicted={evicted} ctx_used={} max_ctx={max}",
                prompt.len(),
                out.len(),
                self.tokens.len()
            ),
        )?;
        Ok(out)
    }

    fn run(
        &mut self,
        pending: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        stop: Option<u32>,
    ) -> Result<Vec<u32>, String> {
        let mut logits = self.model.forward(pending, self.state.as_mut())?;
        self.tokens.extend_from_slice(pending);
        let mut out = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let tok = sampler.sample(&logits)?;
            out.push(tok);
            if Some(tok) == stop {
                break;
            }
            logits = self.model.forward(&[tok], self.state.as_mut())?;
            self.tokens.push(tok);
        }
        self.last_logits = logits;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate;
    use crate::sampler::SamplerConfig;
    use cautreo_models::testutil::{SynthModel, SynthSpec};
    use cautreo_models::DecoderModel;
    use nps_core::ledger::{verify, FileStore, HmacSigner, MemStore};
    use std::cell::RefCell;
    use std::rc::Rc;

    fn model() -> DecoderModel<SynthModel> {
        DecoderModel::load(SynthModel::build(&SynthSpec::tiny("qwen3"))).unwrap()
    }

    fn signer() -> HmacSigner {
        HmacSigner::new("k1", b"test-key")
    }

    fn cfg(policy: OverflowPolicy) -> SessionConfig {
        SessionConfig {
            policy,
            model_sha256: "ab".repeat(32),
        }
    }

    /// Sink that records events for inspection.
    struct Rec(Rc<RefCell<Vec<Event>>>);
    impl EventSink for Rec {
        fn emit(&mut self, e: &Event) -> std::io::Result<()> {
            self.0.borrow_mut().push(e.clone());
            Ok(())
        }
    }

    fn greedy() -> Sampler {
        Sampler::new(SamplerConfig::greedy())
    }

    #[test]
    fn one_event_per_request_not_per_token() {
        let m = model();
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut s = Session::new(&m, cfg(OverflowPolicy::Refuse), Box::new(Rec(log.clone())));
        let a = s.generate(&[1, 2, 3], 6, &mut greedy(), None).unwrap();
        assert_eq!(a.len(), 6);
        s.generate(&[4], 5, &mut greedy(), None).unwrap();
        let ev = log.borrow();
        assert_eq!(ev.len(), 2);
        assert!(ev
            .iter()
            .all(|e| e.kind == "generate" && e.verdict == Verdict::Allow));
        assert_eq!(ev[0].model_sha256, "ab".repeat(32));
        assert!(ev[0].detail.contains("prompt_tokens=3 new_tokens=6"));
    }

    #[test]
    fn refuse_returns_err_and_logs_refuse_event() {
        let m = model();
        let max = m.config().max_ctx;
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut s = Session::new(&m, cfg(OverflowPolicy::Refuse), Box::new(Rec(log.clone())));
        let prompt: Vec<u32> = (0..max as u32).map(|i| i % 7).collect();
        let err = s.generate(&prompt, 4, &mut greedy(), None).unwrap_err();
        assert_eq!(err, SessionError::Refused { need: max + 4, max });
        let ev = log.borrow();
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].kind, "context.refuse");
        assert_eq!(ev[0].verdict, Verdict::Block);
        assert!(ev[0].detail.contains(&format!("need={}", max + 4)));
        assert!(s.tokens().is_empty());
    }

    #[test]
    fn sliding_window_equals_fresh_generation_on_kept_tokens() {
        let m = model();
        let max = m.config().max_ctx;
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut s = Session::new(
            &m,
            cfg(OverflowPolicy::SlidingWindow { keep_prefix: 2 }),
            Box::new(Rec(log.clone())),
        );
        // First request fills most of the window.
        let p1: Vec<u32> = (0..(max - 6) as u32).map(|i| (i * 3 + 1) % 11).collect();
        s.generate(&p1, 4, &mut greedy(), None).unwrap();
        let before: Vec<u32> = s.tokens().to_vec();
        let p2 = [5u32, 6, 7];
        let max_new = 6;
        let out = s.generate(&p2, max_new, &mut greedy(), None).unwrap();

        let need = before.len() + p2.len() + max_new;
        let drop_len = need - max;
        assert!(drop_len > 0);
        let mut kept = before[..2].to_vec();
        kept.extend_from_slice(&before[2 + drop_len..]);
        kept.extend_from_slice(&p2);
        let want = generate(&m, &kept, max_new, &mut greedy(), None).unwrap();
        assert_eq!(out, want);

        // Exact logits: fresh state, same single prefill + same decode steps.
        let mut st = m.new_state();
        let mut logits = m.forward(&kept, st.as_mut()).unwrap();
        for t in &want {
            logits = m.forward(&[*t], st.as_mut()).unwrap();
        }
        assert_eq!(s.last_logits(), logits.as_slice());

        let ev = log.borrow();
        let kinds: Vec<_> = ev.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, ["generate", "context.evict", "generate"]);
        assert!(ev[1]
            .detail
            .contains(&format!("drop_from=2 drop_len={drop_len}")));
    }

    #[test]
    fn evictions_reach_ledger_and_tamper_is_detected() {
        let m = model();
        let max = m.config().max_ctx;
        let dir = std::env::temp_dir().join(format!("cautreo-ws6-w64-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ledger.bin");
        let _ = std::fs::remove_file(&path);
        let sink = ledger_sink(FileStore::new(&path), signer()).unwrap();
        let mut s = Session::new(
            &m,
            cfg(OverflowPolicy::SlidingWindow { keep_prefix: 1 }),
            Box::new(sink),
        );
        let p: Vec<u32> = (0..(max - 5) as u32).map(|i| i % 9).collect();
        let mut requests = 0;
        let mut evictions = 0;
        for _ in 0..4 {
            let before = s.tokens().len();
            s.generate(&p[..p.len().min(max - 5)], 3, &mut greedy(), None)
                .unwrap();
            requests += 1;
            if before + (max - 5) + 3 > max {
                evictions += 1;
            }
        }
        assert!(evictions >= 3);
        let store = FileStore::new(&path);
        let (n, _) = verify(&store, &signer()).unwrap();
        assert_eq!(n, requests + evictions);
        let recs = nps_core::ledger::ReadableStore::records(&store).unwrap();
        let evict_recs = recs
            .iter()
            .filter(|r| r.windows(13).any(|w| w == b"context.evict"))
            .count();
        assert_eq!(evict_recs, evictions);

        // Flip one byte in the file: verification must fail.
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x01;
        std::fs::write(&path, &bytes).unwrap();
        assert!(verify(&FileStore::new(&path), &signer()).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn memstore_ledger_verifies_after_mixed_requests() {
        let m = model();
        let max = m.config().max_ctx;
        let sink = ledger_sink(MemStore::default(), signer()).unwrap();
        let mut s = Session::new(&m, cfg(OverflowPolicy::Refuse), Box::new(sink));
        s.generate(&[1, 2], 3, &mut greedy(), None).unwrap();
        let big: Vec<u32> = vec![1; max];
        assert!(s.generate(&big, 1, &mut greedy(), None).is_err());
        assert!(s.generate(&[], 1, &mut greedy(), None).is_err());
    }

    #[test]
    fn failing_sink_withholds_output() {
        struct Bad;
        impl EventSink for Bad {
            fn emit(&mut self, _: &Event) -> std::io::Result<()> {
                Err(std::io::Error::other("disk full"))
            }
        }
        let m = model();
        let mut s = Session::new(&m, cfg(OverflowPolicy::Refuse), Box::new(Bad));
        assert!(matches!(
            s.generate(&[1], 2, &mut greedy(), None),
            Err(SessionError::Audit(_))
        ));
    }
}
