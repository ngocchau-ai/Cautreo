//! One worker thread that serves many generation requests on one Qwen4 model: running sessions
//! are decoded together in one trunk pass (with MTP drafts when the block is loaded), new prompts
//! are read in chunks between passes, and finished sessions are kept so that the next turn of the
//! same conversation only reads its new tokens.
use crate::spec::{SpecConfig, SpecDecoder, SpecSession};
use crate::Qwen4Model;
use cautreo_formats::ModelSource;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;

/// Prompt tokens read between two decode passes of the running sessions.
const CHUNK: usize = 256;

/// Draws the next token from the trunk's logits.
pub type Pick = Box<dyn FnMut(&[f32]) -> Result<u32, String> + Send>;

pub struct GenRequest {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    /// Generation ends at any of these; the token itself is not reported.
    pub stop: Vec<u32>,
    pub pick: Pick,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GenEvent {
    /// The prompt is read; `cached` of its tokens came from an earlier session.
    Started { cached: usize },
    Token(u32),
    /// `true`: a stop token ended it, `false`: `max_tokens`.
    Done(bool),
    Failed(String),
}

struct Run {
    s: SpecSession,
    /// every token the trunk has consumed
    fed: Vec<u32>,
    prompt: Vec<u32>,
    left: usize,
    stop: Vec<u32>,
    pick: Pick,
    tx: Sender<GenEvent>,
    cached: usize,
    /// prompt fully read, first token drawn
    ready: bool,
    over: bool,
}

impl Run {
    fn send(&mut self, e: GenEvent) {
        // the client is gone: stop working for it
        if self.tx.send(e).is_err() {
            self.over = true;
        }
    }
    /// Reports `t`; ends the session on a stop token or at the budget.
    fn emit(&mut self, t: u32) {
        if self.over {
            return;
        }
        if self.stop.contains(&t) {
            self.send(GenEvent::Done(true));
            self.over = true;
            return;
        }
        self.send(GenEvent::Token(t));
        self.left -= 1;
        if self.left == 0 {
            self.send(GenEvent::Done(false));
            self.over = true;
        }
    }
}

/// Handle to the worker; dropping the last one ends it.
pub struct SpecEngine {
    tx: Sender<(GenRequest, Sender<GenEvent>)>,
}

impl SpecEngine {
    /// `max_run` sessions decode together, others wait. `keep` finished sessions stay in memory.
    pub fn new<S: ModelSource + Send + Sync + 'static>(model: Arc<Qwen4Model<S>>, cfg: SpecConfig, max_run: usize, keep: usize) -> Result<Self, String> {
        let (tx, rx) = channel();
        std::thread::Builder::new().name("cautreo-engine".into()).spawn(move || work(&model, cfg, max_run.max(1), keep, &rx)).map_err(|e| e.to_string())?;
        Ok(Self { tx })
    }

    /// Queues a request; its events arrive on the returned channel. Dropping the channel cancels.
    pub fn submit(&self, r: GenRequest) -> Receiver<GenEvent> {
        let (tx, rx) = channel();
        if r.prompt.is_empty() || r.max_tokens == 0 {
            let _ = tx.send(if r.prompt.is_empty() { GenEvent::Failed("empty prompt".into()) } else { GenEvent::Done(false) });
        } else if let Err(e) = self.tx.send((r, tx)) {
            let _ = e.0 .1.send(GenEvent::Failed("the engine has stopped".into()));
        }
        rx
    }
}

fn work<S: ModelSource + Send + Sync>(m: &Qwen4Model<S>, cfg: SpecConfig, max_run: usize, keep: usize, rx: &Receiver<(GenRequest, Sender<GenEvent>)>) {
    let mut dec = SpecDecoder::new(m, cfg);
    let mut runs: Vec<Run> = Vec::new();
    let mut idle: Vec<(Vec<u32>, SpecSession)> = Vec::new(); // oldest first
    loop {
        while runs.len() < max_run {
            let (r, tx) = if runs.is_empty() {
                let Ok(x) = rx.recv() else { return };
                x
            } else {
                match rx.try_recv() {
                    Ok(x) => x,
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                }
            };
            // the kept session that covers most of this prompt (at least one token stays to read)
            let hit = (0..idle.len()).filter(|&i| idle[i].0.len() < r.prompt.len() && r.prompt.starts_with(&idle[i].0)).max_by_key(|&i| idle[i].0.len());
            let (fed, s) = hit.map_or_else(|| (Vec::new(), dec.open()), |i| idle.remove(i));
            runs.push(Run { cached: fed.len(), s, fed, prompt: r.prompt, left: r.max_tokens, stop: r.stop, pick: r.pick, tx, ready: false, over: false });
        }
        // one chunk of the oldest unread prompt
        if let Some(r) = runs.iter_mut().find(|r| !r.ready) {
            let end = (r.fed.len() + CHUNK).min(r.prompt.len());
            let part = r.prompt[r.fed.len()..end].to_vec();
            match dec.feed(&mut r.s, &part) {
                Err(e) => {
                    r.send(GenEvent::Failed(e));
                    r.over = true;
                }
                Ok(lg) => {
                    r.fed.extend(part);
                    if end == r.prompt.len() {
                        r.ready = true;
                        r.send(GenEvent::Started { cached: r.cached });
                        match (r.pick)(&lg) {
                            Ok(t) => {
                                dec.set_next(&mut r.s, t);
                                r.emit(t);
                            }
                            Err(e) => {
                                r.send(GenEvent::Failed(e));
                                r.over = true;
                            }
                        }
                    }
                }
            }
        }
        retire(&mut runs, &mut idle, keep);
        let mut act: Vec<&mut Run> = runs.iter_mut().filter(|r| r.ready).collect();
        if act.is_empty() {
            continue;
        }
        let room: Vec<usize> = act.iter().map(|r| r.left).collect();
        let next: Vec<u32> = act.iter().map(|r| r.s.last_token()).collect();
        let mut errs: Vec<Option<String>> = vec![None; act.len()];
        let res = {
            let (mut ss, mut picks) = (Vec::new(), Vec::new());
            for r in act.iter_mut() {
                ss.push(&mut r.s);
                picks.push(&mut r.pick);
            }
            dec.step(&mut ss, &room, &mut |i, l| match picks[i](l) {
                Ok(t) => t,
                Err(e) => {
                    errs[i].get_or_insert(e);
                    0
                }
            })
        };
        match res {
            Err(e) => {
                // a failed pass leaves the sessions in an unknown state: drop them
                for mut r in runs.drain(..) {
                    r.send(GenEvent::Failed(e.clone()));
                }
            }
            Ok(new) => {
                for (i, r) in act.into_iter().enumerate() {
                    if let Some(e) = errs[i].take() {
                        r.send(GenEvent::Failed(e));
                        r.over = true;
                    }
                    r.fed.push(next[i]);
                    r.fed.extend(&new[i][..new[i].len() - 1]);
                    for &t in &new[i] {
                        r.emit(t);
                    }
                }
            }
        }
        retire(&mut runs, &mut idle, keep);
    }
}

fn retire(runs: &mut Vec<Run>, idle: &mut Vec<(Vec<u32>, SpecSession)>, keep: usize) {
    let mut i = 0;
    while i < runs.len() {
        if runs[i].over {
            let r = runs.remove(i);
            idle.push((r.fed, r.s));
        } else {
            i += 1;
        }
    }
    let n = idle.len().saturating_sub(keep);
    idle.drain(..n);
}
