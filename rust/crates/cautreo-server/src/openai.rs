//! Request routing, OpenAI request parsing, generation and response shapes.
use crate::http::{self, ReadError, Request};
use crate::json::Json;
use crate::{Inner, LoadedModel};
use cautreo_runtime::{plan_context, ContextDecision, OverflowPolicy, Sampler, SamplerConfig};
use nps_core::{Event, Verdict};
use std::io::{self, Write};
use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Text <-> token ids. WS1 supplies real tokenizers; tests use `ByteTokenizer`.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, tokens: &[u32]) -> String;
    /// Token that ends generation (not included in the output text).
    fn eos(&self) -> Option<u32> {
        None
    }
}

/// Trivial tokenizer for synthetic models: byte `b` -> id `b % vocab`; ids decode to printable
/// ASCII (`32 + id % 95`). Lossy by design; only for tests and `--synth`.
pub struct ByteTokenizer {
    pub vocab: usize,
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let v = self.vocab.max(1);
        text.bytes().map(|b| (b as usize % v) as u32).collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        tokens
            .iter()
            .map(|t| char::from(32 + (*t % 95) as u8))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Messages -> prompt text. WS1 provides model-specific templates later.
pub type ChatTemplate = Arc<dyn Fn(&[ChatMessage]) -> String + Send + Sync>;

/// Default template: ChatML, ending with an open assistant turn.
pub fn chatml(messages: &[ChatMessage]) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            m.role, m.content
        ));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

pub(crate) fn handle_connection(inner: &Inner, mut stream: TcpStream) -> io::Result<()> {
    let req = match http::read_request(
        &mut stream,
        inner.cfg.max_header_bytes,
        inner.cfg.max_body_bytes,
    ) {
        Ok(r) => r,
        Err(e) => {
            if let Some((status, msg)) = e.status() {
                inner.metrics.requests.fetch_add(1, Ordering::Relaxed);
                inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
                return error(&mut stream, status, "invalid_request_error", msg);
            }
            debug_assert_eq!(e, ReadError::Closed);
            return Ok(());
        }
    };
    inner.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let mut set_cookie_hdr: Option<String> = None;
    if let Some(expected) = inner.cfg.auth_token.as_deref() {
        let (ok, from_query) = check_auth(&req, expected);
        if !ok {
            inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return error(&mut stream, 401, "auth_error", "unauthorized");
        }
        if from_query && matches!(req.path.as_str(), "/" | "/index.html") {
            set_cookie_hdr = Some(format!(
                "caco_auth={expected}; Path=/; HttpOnly; SameSite=Lax"
            ));
        }
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let act = inner.active();
            let cfg = act.model.config();
            json_response(
                &mut stream,
                200,
                &Json::obj(vec![
                    ("status", Json::str("ok")),
                    ("model", Json::str(&act.name)),
                    ("max_ctx", Json::num(cfg.max_ctx)),
                    ("vocab", Json::num(cfg.vocab)),
                ]),
            )
        }
        ("GET", "/metrics") => {
            let body = metrics_text(inner);
            http::write_response(
                &mut stream,
                200,
                "text/plain; version=0.0.4",
                &[],
                body.as_bytes(),
            )
        }
        ("GET", "/" | "/index.html") => match inner.ui {
            Some(html) => {
                let mut hdrs: Vec<(&str, &str)> = vec![("Cache-Control", "no-store")];
                if let Some(ref c) = set_cookie_hdr {
                    hdrs.push(("Set-Cookie", c.as_str()));
                }
                http::write_response(
                    &mut stream,
                    200,
                    "text/html; charset=utf-8",
                    &hdrs,
                    html.as_bytes(),
                )
            }
            None => {
                inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
                error(&mut stream, 404, "not_found", "no UI configured")
            }
        },
        ("GET", "/v1/models") => json_response(&mut stream, 200, &models_json(inner)),
        ("GET", "/ledger/tail") => {
            let n = query_param(&req.query, "n")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(50)
                .min(1000);
            json_response(&mut stream, 200, &ledger_json(inner, n))
        }
        ("POST", "/admin/load") => admin_load(inner, &req, &mut stream),
        ("POST", "/v1/completions") => inference(inner, &req, &mut stream, false),
        ("POST", "/v1/chat/completions") => inference(inner, &req, &mut stream, true),
        (_, "/health" | "/metrics" | "/v1/models" | "/ledger/tail" | "/" | "/index.html") => {
            method_not_allowed(inner, &mut stream, "GET")
        }
        (_, "/v1/completions" | "/v1/chat/completions" | "/admin/load") => {
            method_not_allowed(inner, &mut stream, "POST")
        }
        _ => {
            inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
            error(&mut stream, 404, "not_found", "unknown route")
        }
    }
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_auth(req: &Request, expected: &str) -> (bool, bool) {
    let eb = expected.as_bytes();
    if let Some(auth) = req.header("authorization") {
        if let Some(tok) = auth.strip_prefix("Bearer ") {
            if ct_eq(tok.trim().as_bytes(), eb) {
                return (true, false);
            }
        }
    }
    if let Some(qtok) = query_param(&req.query, "token") {
        if ct_eq(qtok.as_bytes(), eb) {
            return (true, true);
        }
    }
    if let Some(cookie) = req.header("cookie") {
        for part in cookie.split(';') {
            if let Some((k, v)) = part.trim().split_once('=') {
                if k.trim() == "caco_auth" && ct_eq(v.trim().as_bytes(), eb) {
                    return (true, false);
                }
            }
        }
    }
    (false, false)
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
}

fn models_json(inner: &Inner) -> Json {
    let act = inner.active();
    let mut entries = inner
        .provider
        .as_ref()
        .map(|p| p.list())
        .unwrap_or_default();
    if !entries.iter().any(|e| e.id == act.id) {
        entries.insert(
            0,
            crate::ModelEntry {
                id: act.id.clone(),
                name: act.name.clone(),
                kind: "loaded".into(),
            },
        );
    }
    let data = entries
        .iter()
        .map(|e| {
            Json::obj(vec![
                ("id", Json::str(&e.id)),
                ("object", Json::str("model")),
                ("owned_by", Json::str("cautreo")),
                ("name", Json::str(&e.name)),
                ("kind", Json::str(&e.kind)),
                ("active", Json::Bool(e.id == act.id)),
            ])
        })
        .collect();
    Json::obj(vec![
        ("object", Json::str("list")),
        ("active", Json::str(&act.id)),
        ("data", Json::Arr(data)),
    ])
}

fn ledger_json(inner: &Inner, n: usize) -> Json {
    let events = inner
        .sink
        .tail(n)
        .iter()
        .map(|e| {
            Json::obj(vec![
                ("kind", Json::str(e.kind)),
                ("model_sha256", Json::str(&e.model_sha256)),
                (
                    "verdict",
                    Json::str(format!("{:?}", e.verdict).to_lowercase()),
                ),
                ("detail", Json::str(&e.detail)),
            ])
        })
        .collect();
    Json::obj(vec![("events", Json::Arr(events))])
}

/// Browser-origin guard for state-changing admin calls: when an `Origin` header is present its
/// host must equal the `Host` header (blocks cross-site requests to the loopback server).
fn same_origin(req: &Request) -> bool {
    match (req.header("origin"), req.header("host")) {
        (None, _) => true,
        (Some(o), Some(h)) => o
            .split_once("://")
            .is_some_and(|(_, rest)| rest.eq_ignore_ascii_case(h)),
        (Some(_), None) => false,
    }
}

fn admin_load(inner: &Inner, req: &Request, w: &mut TcpStream) -> io::Result<()> {
    if !same_origin(req) {
        inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return error(w, 403, "forbidden", "cross-origin request refused");
    }
    let Some(provider) = inner.provider.as_ref() else {
        inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return error(
            w,
            501,
            "not_implemented",
            "this server has no model provider",
        );
    };
    let body = std::str::from_utf8(&req.body).ok().and_then(|t| Json::parse(t).ok());
    let id = body
        .as_ref()
        .and_then(|j| j.get("id").and_then(Json::as_str).map(str::to_string));
    // Optional RAM limit for this load ("6G", "512M", "none"); applies to later loads too.
    if let Some(v) = body.as_ref().and_then(|j| j.get("ram_limit").and_then(Json::as_str)) {
        match cautreo_models::residency::parse_size(v) {
            Some(b) => cautreo_models::residency::set_ram_limit(b),
            None => {
                inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
                return error(w, 400, "invalid_request_error", "ram_limit must look like 6G, 512M or none");
            }
        }
    }
    let Some(id) = id else {
        inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return error(
            w,
            400,
            "invalid_request_error",
            "body must be {\"id\": \"<model id>\"}",
        );
    };
    match provider.load(&id) {
        Ok(m) => {
            let (name, sha) = (m.name.clone(), m.sha256.clone());
            inner.set_active(m);
            inner.sink.record(Event {
                kind: "serve.load",
                model_sha256: sha,
                verdict: Verdict::Allow,
                detail: format!("id={id} name={name}"),
            });
            json_response(
                w,
                200,
                &Json::obj(vec![
                    ("status", Json::str("ok")),
                    ("active", Json::str(&id)),
                ]),
            )
        }
        Err(e) => {
            inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
            inner.sink.record(Event {
                kind: "serve.load",
                model_sha256: String::new(),
                verdict: Verdict::Warn,
                detail: format!("id={id} error={e}"),
            });
            error(w, 400, "load_failed", &e)
        }
    }
}

fn method_not_allowed(inner: &Inner, s: &mut TcpStream, allow: &str) -> io::Result<()> {
    inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
    let body = error_body("invalid_request_error", "method not allowed").encode();
    http::write_response(
        s,
        405,
        "application/json",
        &[("Allow", allow)],
        body.as_bytes(),
    )
}

fn json_response(w: &mut impl Write, status: u16, v: &Json) -> io::Result<()> {
    http::write_response(w, status, "application/json", &[], v.encode().as_bytes())
}

fn error_body(kind: &str, msg: &str) -> Json {
    Json::obj(vec![(
        "error",
        Json::obj(vec![("message", Json::str(msg)), ("type", Json::str(kind))]),
    )])
}

fn error(w: &mut impl Write, status: u16, kind: &str, msg: &str) -> io::Result<()> {
    json_response(w, status, &error_body(kind, msg))
}

#[cfg(windows)]
fn rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        rest: [usize; 6],
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(h: isize, c: *mut ProcessMemoryCounters, cb: u32) -> i32;
    }
    let mut c = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set: 0,
        working_set: 0,
        rest: [0; 6],
    };
    // SAFETY: `c` is a valid, correctly sized PROCESS_MEMORY_COUNTERS for the current process.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (ok != 0).then_some(c.working_set as u64)
}

#[cfg(not(windows))]
fn rss_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

fn metrics_text(inner: &Inner) -> String {
    let m = &inner.metrics;
    let tps = f64::from_bits(m.last_tps.load(Ordering::Relaxed));
    let mut s = String::new();
    let mut put = |name: &str, kind: &str, help: &str, val: String| {
        s.push_str(&format!(
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {val}\n"
        ));
    };
    put(
        "cautreo_requests_total",
        "counter",
        "HTTP requests received",
        m.requests.load(Ordering::Relaxed).to_string(),
    );
    put(
        "cautreo_request_errors_total",
        "counter",
        "Requests answered with an error status",
        m.errors.load(Ordering::Relaxed).to_string(),
    );
    put(
        "cautreo_prompt_tokens_total",
        "counter",
        "Prompt tokens processed",
        m.prompt_tokens.load(Ordering::Relaxed).to_string(),
    );
    put(
        "cautreo_prompt_cached_tokens_total",
        "counter",
        "Prompt tokens served from the shared prefix cache",
        m.cached_tokens.load(Ordering::Relaxed).to_string(),
    );
    put(
        "cautreo_prefix_cache_bytes",
        "gauge",
        "RAM held by the shared prefix cache",
        inner.prefix.bytes().to_string(),
    );
    put(
        "cautreo_tokens_generated_total",
        "counter",
        "Tokens generated",
        m.tokens.load(Ordering::Relaxed).to_string(),
    );
    put(
        "cautreo_last_tokens_per_second",
        "gauge",
        "Tokens per second of the last finished request",
        format!("{tps}"),
    );
    if let Some(rss) = rss_bytes() {
        put(
            "cautreo_process_resident_memory_bytes",
            "gauge",
            "Resident set size",
            rss.to_string(),
        );
    }
    s
}

struct Params {
    prompt: Vec<u32>,
    max_tokens: usize,
    sampler: SamplerConfig,
    stream: bool,
}

fn opt_f64(body: &Json, key: &str) -> Result<Option<f64>, String> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Num(n)) => Ok(Some(*n)),
        Some(_) => Err(format!("`{key}` must be a number")),
    }
}

fn opt_uint(body: &Json, key: &str) -> Result<Option<u64>, String> {
    match opt_f64(body, key)? {
        None => Ok(None),
        Some(n) if n.fract() == 0.0 && (0.0..=9_007_199_254_740_992.0).contains(&n) => {
            Ok(Some(n as u64))
        }
        Some(_) => Err(format!("`{key}` must be a non-negative integer")),
    }
}

fn parse_common(inner: &Inner, body: &Json) -> Result<(usize, SamplerConfig, bool), String> {
    let max_tokens = opt_uint(body, "max_tokens")?
        .map(|n| n as usize)
        .unwrap_or(inner.cfg.default_max_tokens);
    if max_tokens == 0 {
        return Err("`max_tokens` must be at least 1".into());
    }
    let temperature = opt_f64(body, "temperature")?.unwrap_or(1.0);
    if !(0.0..=100.0).contains(&temperature) {
        return Err("`temperature` must be in [0, 100]".into());
    }
    let top_p = opt_f64(body, "top_p")?.unwrap_or(1.0);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err("`top_p` must be in (0, 1]".into());
    }
    let top_k = opt_uint(body, "top_k")?.unwrap_or(0) as usize;
    let seed = opt_uint(body, "seed")?.unwrap_or(0);
    if let Some(n) = opt_uint(body, "n")? {
        if n != 1 {
            return Err("only `n` = 1 is supported".into());
        }
    }
    let stream = match body.get("stream") {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err("`stream` must be a boolean".into()),
    };
    Ok((
        max_tokens,
        SamplerConfig {
            temperature: temperature as f32,
            top_k,
            top_p: top_p as f32,
            seed,
        },
        stream,
    ))
}

fn parse_prompt(act: &LoadedModel, body: &Json) -> Result<Vec<u32>, String> {
    match body.get("prompt") {
        Some(Json::Str(s)) => Ok(act.tokenizer.encode(s)),
        Some(Json::Arr(a)) => {
            let vocab = act.model.config().vocab;
            a.iter()
                .map(|v| match v {
                    Json::Num(n) if n.fract() == 0.0 && *n >= 0.0 && (*n as usize) < vocab => {
                        Ok(*n as u32)
                    }
                    _ => Err(format!(
                        "`prompt` token ids must be integers in [0, {vocab})"
                    )),
                })
                .collect()
        }
        _ => Err("`prompt` must be a string or an array of token ids".into()),
    }
}

fn message_content(v: Option<&Json>) -> Result<String, String> {
    match v {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                match (
                    p.get("type").and_then(Json::as_str),
                    p.get("text").and_then(Json::as_str),
                ) {
                    (Some("text"), Some(t)) => out.push_str(t),
                    _ => return Err("only text content parts are supported".into()),
                }
            }
            Ok(out)
        }
        Some(_) => Err("message `content` must be a string or an array of text parts".into()),
    }
}

fn parse_messages(body: &Json) -> Result<Vec<ChatMessage>, String> {
    let arr = body
        .get("messages")
        .and_then(Json::as_arr)
        .ok_or("`messages` must be an array")?;
    if arr.is_empty() {
        return Err("`messages` must not be empty".into());
    }
    arr.iter()
        .map(|m| {
            let role = m
                .get("role")
                .and_then(Json::as_str)
                .ok_or("each message needs a string `role`")?;
            Ok(ChatMessage {
                role: role.to_string(),
                content: message_content(m.get("content"))?,
            })
        })
        .collect()
}

fn parse_inference(
    inner: &Inner,
    act: &LoadedModel,
    body: &[u8],
    chat: bool,
) -> Result<Params, String> {
    let text = std::str::from_utf8(body).map_err(|_| "body is not valid UTF-8".to_string())?;
    let json = Json::parse(text).map_err(|e| format!("malformed JSON: {e}"))?;
    if !matches!(json, Json::Obj(_)) {
        return Err("request body must be a JSON object".into());
    }
    let (max_tokens, sampler, stream) = parse_common(inner, &json)?;
    let prompt = if chat {
        let msgs = parse_messages(&json)?;
        act.tokenizer.encode(&(act.template)(&msgs))
    } else {
        parse_prompt(act, &json)?
    };
    if prompt.is_empty() {
        return Err("prompt is empty".into());
    }
    Ok(Params {
        prompt,
        max_tokens,
        sampler,
        stream,
    })
}

struct Outcome {
    status: u16,
    verdict: Verdict,
    prompt_tokens: usize,
    completion_tokens: usize,
    note: &'static str,
}

fn inference(inner: &Inner, req: &Request, w: &mut TcpStream, chat: bool) -> io::Result<()> {
    let route = if chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    };
    let act = inner.active();
    let res = run_inference(inner, &act, req, w, chat);
    let (out, io_res) = match res {
        Ok(o) => (o, Ok(())),
        Err(e) => (
            Outcome {
                status: 499,
                verdict: Verdict::Warn,
                prompt_tokens: 0,
                completion_tokens: 0,
                note: "client_io_error",
            },
            Err(e),
        ),
    };
    if out.status >= 400 {
        inner.metrics.errors.fetch_add(1, Ordering::Relaxed);
    }
    inner.sink.record(Event {
        kind: "serve.request",
        model_sha256: act.sha256.clone(),
        verdict: out.verdict,
        detail: format!(
            "route={route} status={} prompt_tokens={} completion_tokens={} note={}",
            out.status, out.prompt_tokens, out.completion_tokens, out.note
        ),
    });
    io_res
}

fn run_inference(
    inner: &Inner,
    act: &LoadedModel,
    req: &Request,
    w: &mut TcpStream,
    chat: bool,
) -> io::Result<Outcome> {
    let p = match parse_inference(inner, act, &req.body, chat) {
        Ok(p) => p,
        Err(msg) => {
            error(w, 400, "invalid_request_error", &msg)?;
            return Ok(Outcome {
                status: 400,
                verdict: Verdict::Warn,
                prompt_tokens: 0,
                completion_tokens: 0,
                note: "bad_request",
            });
        }
    };
    let max_ctx = act.model.config().max_ctx;
    if let ContextDecision::Refused { need, max } = plan_context(
        p.prompt.len(),
        p.max_tokens,
        max_ctx,
        OverflowPolicy::Refuse,
    ) {
        let msg = format!(
            "context length exceeded: prompt has {} tokens, max_tokens is {}, total {need} > model context {max}",
            p.prompt.len(),
            p.max_tokens
        );
        let body = Json::obj(vec![(
            "error",
            Json::obj(vec![
                ("message", Json::str(msg)),
                ("type", Json::str("context_length_exceeded")),
                ("prompt_tokens", Json::num(p.prompt.len())),
                ("max_tokens", Json::num(p.max_tokens)),
                ("max_context", Json::num(max)),
            ]),
        )]);
        json_response(w, 400, &body)?;
        return Ok(Outcome {
            status: 400,
            verdict: Verdict::Block,
            prompt_tokens: p.prompt.len(),
            completion_tokens: 0,
            note: "context_refused",
        });
    }

    let id_n = inner.metrics.ids.fetch_add(1, Ordering::Relaxed);
    let id = format!("{}-{id_n:016x}", if chat { "chatcmpl" } else { "cmpl" });
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let model_name = act.name.as_str();
    let n_prompt = p.prompt.len();

    let chunk = |delta: &str, role: bool, finish: Option<&str>, usage: Option<(usize, usize, usize)>, timings: Option<&GenOutcome>| {
        let fin = finish.map_or(Json::Null, Json::str);
        let choice = if chat {
            let mut d = vec![];
            if role {
                d.push(("role", Json::str("assistant")));
            }
            if !delta.is_empty() || role {
                d.push(("content", Json::str(delta)));
            }
            Json::obj(vec![
                ("index", Json::num(0)),
                ("delta", Json::obj(d)),
                ("finish_reason", fin),
            ])
        } else {
            Json::obj(vec![
                ("index", Json::num(0)),
                ("text", Json::str(delta)),
                ("finish_reason", fin),
            ])
        };
        let mut o = vec![
            ("id", Json::str(&id)),
            (
                "object",
                Json::str(if chat {
                    "chat.completion.chunk"
                } else {
                    "text_completion"
                }),
            ),
            ("created", Json::Num(created as f64)),
            ("model", Json::str(model_name)),
            ("choices", Json::Arr(vec![choice])),
        ];
        if let Some((pt, ct, cached)) = usage {
            o.push(("usage", usage_json(pt, ct, cached)));
            if let Some(go) = timings {
                o.push(("timings", timings_json(go, ct)));
            }
        }
        Json::obj(o).encode()
    };

    let t0 = Instant::now();
    let mut generated: Vec<u32> = Vec::new();
    let mut emitted = String::new();
    let result = if p.stream {
        http::write_sse_head(w)?;
        if chat {
            http::write_sse_data(w, &chunk("", true, None, None, None))?;
        }
        let r = generate(inner, act, &p, &mut generated, |toks| {
            // Emit only the text that is final: the decode of all tokens must extend what was sent.
            let full = act.tokenizer.decode(toks);
            if full.len() > emitted.len() && full.starts_with(&emitted) {
                let delta = full[emitted.len()..].to_string();
                emitted = full;
                http::write_sse_data(w, &chunk(&delta, false, None, None, None))?;
            }
            Ok(())
        });
        match &r {
            Ok(go) => {
                let full = act.tokenizer.decode(&generated);
                if full.len() > emitted.len() && full.starts_with(&emitted) {
                    let delta = full[emitted.len()..].to_string();
                    http::write_sse_data(w, &chunk(&delta, false, None, None, None))?;
                }
                http::write_sse_data(
                    w,
                    &chunk("", false, Some(go.finish), Some((n_prompt, generated.len(), go.cached)), Some(go)),
                )?;
            }
            Err(GenError::Model(m)) => {
                http::write_sse_data(w, &error_body("server_error", m).encode())?;
            }
            Err(GenError::Io(_)) => {}
        }
        if !matches!(r, Err(GenError::Io(_))) {
            http::write_sse_data(w, "[DONE]")?;
        }
        r
    } else {
        let r = generate(inner, act, &p, &mut generated, |_| Ok(()));
        match &r {
            Ok(go) => {
                let text = act.tokenizer.decode(&generated);
                let choice = if chat {
                    Json::obj(vec![
                        ("index", Json::num(0)),
                        (
                            "message",
                            Json::obj(vec![
                                ("role", Json::str("assistant")),
                                ("content", Json::str(text)),
                            ]),
                        ),
                        ("finish_reason", Json::str(go.finish)),
                    ])
                } else {
                    Json::obj(vec![
                        ("index", Json::num(0)),
                        ("text", Json::str(text)),
                        ("logprobs", Json::Null),
                        ("finish_reason", Json::str(go.finish)),
                    ])
                };
                let body = Json::obj(vec![
                    ("id", Json::str(&id)),
                    (
                        "object",
                        Json::str(if chat {
                            "chat.completion"
                        } else {
                            "text_completion"
                        }),
                    ),
                    ("created", Json::Num(created as f64)),
                    ("model", Json::str(model_name)),
                    ("choices", Json::Arr(vec![choice])),
                    ("usage", usage_json(n_prompt, generated.len(), go.cached)),
                    ("timings", timings_json(go, generated.len())),
                ]);
                json_response(w, 200, &body)?;
            }
            Err(GenError::Model(m)) => {
                error(w, 500, "server_error", m)?;
            }
            Err(GenError::Io(_)) => {}
        }
        r
    };

    let secs = t0.elapsed().as_secs_f64();
    if cautreo_models::prof::on() {
        eprintln!("prof {}", cautreo_models::prof::report());
    }
    let m = &inner.metrics;
    m.prompt_tokens
        .fetch_add(n_prompt as u64, Ordering::Relaxed);
    m.tokens
        .fetch_add(generated.len() as u64, Ordering::Relaxed);
    if secs > 0.0 && !generated.is_empty() {
        m.last_tps
            .store((generated.len() as f64 / secs).to_bits(), Ordering::Relaxed);
    }
    if let Ok(go) = &result {
        m.cached_tokens.fetch_add(go.cached as u64, Ordering::Relaxed);
    }
    match result {
        Ok(_) => Ok(Outcome {
            status: 200,
            verdict: Verdict::Allow,
            prompt_tokens: n_prompt,
            completion_tokens: generated.len(),
            note: "ok",
        }),
        Err(GenError::Model(_)) => Ok(Outcome {
            status: if p.stream { 200 } else { 500 },
            verdict: Verdict::Warn,
            prompt_tokens: n_prompt,
            completion_tokens: generated.len(),
            note: "model_error",
        }),
        Err(GenError::Io(e)) => Err(e),
    }
}

fn usage_json(prompt: usize, completion: usize, cached: usize) -> Json {
    Json::obj(vec![
        ("prompt_tokens", Json::num(prompt)),
        ("completion_tokens", Json::num(completion)),
        ("total_tokens", Json::num(prompt + completion)),
        (
            "prompt_tokens_details",
            Json::obj(vec![("cached_tokens", Json::num(cached))]),
        ),
    ])
}

enum GenError {
    Model(String),
    Io(io::Error),
}

struct GenOutcome {
    finish: &'static str,
    cached: usize,
    prompt_eval: usize,
    prefill_ms: f64,
    decode_steps: usize,
    decode_ms: f64,
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn timings_json(o: &GenOutcome, predicted_n: usize) -> Json {
    let prompt_tps = if o.prompt_eval > 0 && o.prefill_ms > 0.0 {
        (o.prompt_eval as f64) / (o.prefill_ms / 1000.0)
    } else {
        0.0
    };
    let predicted_tps = if o.decode_steps > 0 && o.decode_ms > 0.0 {
        (o.decode_steps as f64) / (o.decode_ms / 1000.0)
    } else {
        0.0
    };
    Json::obj(vec![
        ("prompt_n", Json::num(o.prompt_eval)),
        ("prompt_ms", Json::Num(round2(o.prefill_ms))),
        ("prompt_per_second", Json::Num(round2(prompt_tps))),
        ("predicted_n", Json::num(predicted_n)),
        ("predicted_ms", Json::Num(round2(o.decode_ms))),
        ("predicted_per_second", Json::Num(round2(predicted_tps))),
    ])
}

/// Prefill + sampling loop. `on_token` sees all tokens so far after each new (non-EOS) token.
/// Returns finish reason, prefix cache hit count, and separate prefill/decode timings.
/// The EOS token is neither stored in `out` nor decoded into text.
fn generate(
    inner: &Inner,
    act: &LoadedModel,
    p: &Params,
    out: &mut Vec<u32>,
    mut on_token: impl FnMut(&[u32]) -> io::Result<()>,
) -> Result<GenOutcome, GenError> {
    let model = act.model.as_ref();
    let cache = &inner.prefix;
    let owner = Arc::as_ptr(&act.model) as *const () as usize;
    let boundary = match act.tokenizer.encode("<|im_start|>").as_slice() {
        [b] => Some(*b),
        _ => None,
    };
    let t_pre = Instant::now();
    let (mut state, mut logits, reused) = cache
        .prefill(model, owner, &p.prompt, boundary)
        .map_err(GenError::Model)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let t_dec = Instant::now();
    let mut fed = p.prompt.clone();
    let mut sampler = Sampler::new(p.sampler.clone());
    let eos = act.tokenizer.eos();
    let mut finish = "length";
    let mut decode_steps = 0usize;
    for _ in 0..p.max_tokens {
        let tok = sampler.sample(&logits).map_err(GenError::Model)?;
        if Some(tok) == eos {
            finish = "stop";
            break;
        }
        out.push(tok);
        on_token(out).map_err(GenError::Io)?;
        if out.len() == p.max_tokens {
            break;
        }
        logits = model
            .forward(&[tok], state.as_mut())
            .map_err(GenError::Model)?;
        decode_steps += 1;
        fed.push(tok);
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    cache.touch(owner, &p.prompt[..reused]);
    cache.put(model, owner, fed, state, true);
    Ok(GenOutcome {
        finish,
        cached: reused,
        prompt_eval: p.prompt.len().saturating_sub(reused),
        prefill_ms,
        decode_steps,
        decode_ms,
    })
}
