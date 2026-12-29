//! OpenAI-compatible local HTTP server over any `cautreo_models::Model` (std only, no new
//! dependencies). Endpoints: `GET /health`, `GET /metrics`, `POST /v1/completions`,
//! `POST /v1/chat/completions` (optionally streamed as Server-Sent Events), plus the desktop
//! additions `GET /v1/models`, `POST /admin/load`, `GET /ledger/tail?n=` and an optional
//! embedded UI page at `GET /`.
//!
//! Integration points: `Tokenizer` (text <-> ids, WS1), `ChatTemplate` (messages -> prompt, WS1),
//! `EventSink` (one nps-core `Event` per inference request, never per token).
pub mod http;
pub mod json;
mod openai;
mod prefix;

pub use openai::{chatml, ByteTokenizer, ChatMessage, ChatTemplate, Tokenizer};

use cautreo_models::Model;
use nps_core::Event;
use std::collections::VecDeque;
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// Receives one audit event per inference request.
pub trait EventSink: Send + Sync {
    fn record(&self, event: Event);

    /// The most recent `n` events, oldest first. Sinks that do not keep events return none.
    fn tail(&self, _n: usize) -> Vec<Event> {
        Vec::new()
    }
}

/// Discards events.
pub struct NullSink;

impl EventSink for NullSink {
    fn record(&self, _event: Event) {}
}

/// Keeps events in memory (tests, desktop ledger tail).
#[derive(Default)]
pub struct MemorySink(Mutex<Vec<Event>>);

impl MemorySink {
    pub fn events(&self) -> Vec<Event> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl EventSink for MemorySink {
    fn record(&self, event: Event) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(event);
    }

    fn tail(&self, n: usize) -> Vec<Event> {
        let v = self.0.lock().unwrap_or_else(|e| e.into_inner());
        v[v.len().saturating_sub(n)..].to_vec()
    }
}

/// Bounded in-memory ring of the latest events (desktop ledger tail).
pub struct RingSink {
    cap: usize,
    buf: Mutex<VecDeque<Event>>,
}

impl RingSink {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            buf: Mutex::new(VecDeque::new()),
        }
    }
}

impl EventSink for RingSink {
    fn record(&self, event: Event) {
        let mut b = self.buf.lock().unwrap_or_else(|e| e.into_inner());
        if b.len() == self.cap {
            b.pop_front();
        }
        b.push_back(event);
    }

    fn tail(&self, n: usize) -> Vec<Event> {
        let b = self.buf.lock().unwrap_or_else(|e| e.into_inner());
        b.iter().skip(b.len().saturating_sub(n)).cloned().collect()
    }
}

/// A model ready to serve: weights, tokenizer, chat template and identity.
#[derive(Clone)]
pub struct LoadedModel {
    /// Stable id used by `/v1/models` and `/admin/load`.
    pub id: String,
    /// Name reported in responses.
    pub name: String,
    /// Recorded in every ledger event.
    pub sha256: String,
    pub model: Arc<dyn Model>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub template: ChatTemplate,
    /// Decodes all requests together (with MTP drafts) instead of one forward call per token and
    /// request. `None`: every request runs on its own through `model`.
    pub engine: Option<Arc<cautreo_models::engine::SpecEngine>>,
}

/// One selectable model in `/v1/models`.
#[derive(Clone, Debug)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    /// `gguf`, `hf`, `synth`, ...
    pub kind: String,
}

/// Lists and loads models for the desktop picker. Only ids returned by `list` can be loaded, so
/// the HTTP API never accepts an arbitrary filesystem path.
pub trait ModelProvider: Send + Sync {
    fn list(&self) -> Vec<ModelEntry>;
    fn load(&self, id: &str) -> Result<LoadedModel, String>;
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Name reported in `/health` and responses.
    pub model_name: String,
    /// Recorded in every ledger event.
    pub model_sha256: String,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    /// Used when a request omits `max_tokens`.
    pub default_max_tokens: usize,
    pub max_connections: usize,
    pub io_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "cautreo".into(),
            model_sha256: String::new(),
            max_header_bytes: 16 * 1024,
            max_body_bytes: 4 * 1024 * 1024,
            default_max_tokens: 16,
            max_connections: 64,
            io_timeout: Duration::from_secs(30),
        }
    }
}

#[derive(Default)]
pub(crate) struct Metrics {
    pub requests: AtomicU64,
    pub errors: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub tokens: AtomicU64,
    /// f64 bits.
    pub last_tps: AtomicU64,
    pub ids: AtomicU64,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: AtomicU64,
}

pub(crate) struct Inner {
    pub active: RwLock<Arc<LoadedModel>>,
    pub sink: Arc<dyn EventSink>,
    pub cfg: ServerConfig,
    pub metrics: Metrics,
    pub provider: Option<Arc<dyn ModelProvider>>,
    pub ui: Option<&'static str>,
    /// Prompt prefix states shared by all requests.
    pub prefix: prefix::PrefixCache,
}

impl Inner {
    pub fn active(&self) -> Arc<LoadedModel> {
        self.active
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_active(&self, m: LoadedModel) {
        *self.active.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(m);
    }
}

/// The server. Cheap to clone (shared state).
#[derive(Clone)]
pub struct Server {
    inner: Arc<Inner>,
}

/// A running server bound to a socket; `shutdown` stops it.
pub struct ServerHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop_now();
    }

    fn stop_now(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wake the blocking accept().
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop_now();
    }
}

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Server {
    pub fn new(
        model: Arc<dyn Model>,
        tokenizer: Arc<dyn Tokenizer>,
        template: ChatTemplate,
        sink: Arc<dyn EventSink>,
        cfg: ServerConfig,
    ) -> Self {
        let active = LoadedModel {
            id: cfg.model_name.clone(),
            name: cfg.model_name.clone(),
            sha256: cfg.model_sha256.clone(),
            model,
            tokenizer,
            template,
            engine: None,
        };
        Self::with_model(active, sink, cfg)
    }

    /// Like `new`, with an explicit model identity (id/name/sha256) for the picker.
    pub fn with_model(active: LoadedModel, sink: Arc<dyn EventSink>, cfg: ServerConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                active: RwLock::new(Arc::new(active)),
                sink,
                cfg,
                metrics: Metrics::default(),
                provider: None,
                ui: None,
                prefix: prefix::PrefixCache::from_env(),
            }),
        }
    }

    fn inner_mut(&mut self) -> &mut Inner {
        Arc::get_mut(&mut self.inner).expect("configure the server before cloning or binding it")
    }

    /// Enables `/admin/load` and the model list of `/v1/models`.
    pub fn with_provider(mut self, provider: Arc<dyn ModelProvider>) -> Self {
        self.inner_mut().provider = Some(provider);
        self
    }

    /// Serves `html` at `GET /` (a single self-contained page).
    pub fn with_ui(mut self, html: &'static str) -> Self {
        self.inner_mut().ui = Some(html);
        self
    }

    /// Binds and serves on a background thread. Use port 0 for an ephemeral port.
    pub fn bind(&self, addr: impl ToSocketAddrs) -> io::Result<ServerHandle> {
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let (srv, stop2) = (self.clone(), stop.clone());
        let join = std::thread::spawn(move || srv.serve(listener, &stop2));
        Ok(ServerHandle {
            addr,
            stop,
            join: Some(join),
        })
    }

    /// Blocking accept loop; one thread per connection, capped by `max_connections`.
    pub fn serve(&self, listener: TcpListener, stop: &AtomicBool) {
        let active = Arc::new(AtomicUsize::new(0));
        for conn in listener.incoming() {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            let Ok(mut stream) = conn else { continue };
            let _ = stream.set_read_timeout(Some(self.inner.cfg.io_timeout));
            let _ = stream.set_write_timeout(Some(self.inner.cfg.io_timeout));
            if active.fetch_add(1, Ordering::SeqCst) >= self.inner.cfg.max_connections {
                active.fetch_sub(1, Ordering::SeqCst);
                let _ = http::write_response(
                    &mut stream,
                    503,
                    "text/plain",
                    &[],
                    b"too many connections",
                );
                continue;
            }
            let guard = ConnGuard(active.clone());
            let inner = self.inner.clone();
            std::thread::spawn(move || {
                let _guard = guard;
                // A panic must never take the server down.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = openai::handle_connection(&inner, stream);
                }));
            });
        }
    }
}
