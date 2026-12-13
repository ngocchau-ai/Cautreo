//! Contract tests: the server runs in-process on 127.0.0.1:0 over the synthetic model and is
//! driven with raw HTTP over `TcpStream`.
use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::DecoderModel;
use cautreo_server::json::Json;
use cautreo_server::{chatml, ByteTokenizer, MemorySink, Server, ServerConfig, ServerHandle};
use nps_core::Verdict;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

struct Fixture {
    handle: ServerHandle,
    sink: Arc<MemorySink>,
    max_ctx: usize,
}

fn start_with(cfg: ServerConfig) -> Fixture {
    let spec = SynthSpec::tiny("qwen3");
    let (vocab, max_ctx) = (spec.vocab, spec.max_ctx);
    let model = DecoderModel::load_with_backend(
        SynthModel::build(&spec),
        Box::new(cautreo_kernels::scalar::Scalar),
    )
    .unwrap();
    let sink = Arc::new(MemorySink::default());
    let server = Server::new(
        Arc::new(model),
        Arc::new(ByteTokenizer { vocab }),
        Arc::new(chatml),
        sink.clone(),
        ServerConfig {
            model_name: "synth-test".into(),
            model_sha256: "ab".repeat(32),
            ..cfg
        },
    );
    Fixture {
        handle: server.bind("127.0.0.1:0").unwrap(),
        sink,
        max_ctx,
    }
}

fn start() -> Fixture {
    start_with(ServerConfig::default())
}

struct Resp {
    status: u16,
    headers: String,
    body: String,
}

fn raw(fx: &Fixture, bytes: &[u8]) -> Resp {
    let mut s = TcpStream::connect(fx.handle.local_addr()).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let _ = s.write_all(bytes);
    let mut out = Vec::new();
    let _ = s.read_to_end(&mut out);
    let text = String::from_utf8_lossy(&out).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    Resp {
        status,
        headers: head.to_string(),
        body: body.to_string(),
    }
}

fn get(fx: &Fixture, path: &str) -> Resp {
    raw(
        fx,
        format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes(),
    )
}

fn post(fx: &Fixture, path: &str, body: &str) -> Resp {
    raw(
        fx,
        format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    )
}

fn json(r: &Resp) -> Json {
    Json::parse(&r.body).unwrap_or_else(|e| panic!("bad JSON {e}: {}", r.body))
}

fn sse_events(r: &Resp) -> Vec<String> {
    r.body
        .split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| {
            e.strip_prefix("data: ")
                .unwrap_or_else(|| panic!("bad SSE frame {e:?}"))
                .to_string()
        })
        .collect()
}

#[test]
fn health_reports_model() {
    let fx = start();
    let r = get(&fx, "/health");
    assert_eq!(r.status, 200);
    assert!(r.headers.to_lowercase().contains("application/json"));
    let j = json(&r);
    assert_eq!(j.get("status").and_then(Json::as_str), Some("ok"));
    assert_eq!(j.get("model").and_then(Json::as_str), Some("synth-test"));
    assert!(
        fx.sink.events().is_empty(),
        "health must not hit the ledger"
    );
}

#[test]
fn completion_shape_and_usage() {
    let fx = start();
    let r = post(
        &fx,
        "/v1/completions",
        r#"{"prompt":"hello","max_tokens":7,"temperature":0}"#,
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let j = json(&r);
    assert!(j
        .get("id")
        .and_then(Json::as_str)
        .unwrap()
        .starts_with("cmpl-"));
    assert_eq!(
        j.get("object").and_then(Json::as_str),
        Some("text_completion")
    );
    let c0 = &j.get("choices").and_then(Json::as_arr).unwrap()[0];
    let text = c0.get("text").and_then(Json::as_str).unwrap();
    assert_eq!(text.chars().count(), 7);
    assert_eq!(
        c0.get("finish_reason").and_then(Json::as_str),
        Some("length")
    );
    let u = j.get("usage").unwrap();
    assert_eq!(u.get("prompt_tokens").and_then(Json::as_f64), Some(5.0));
    assert_eq!(u.get("completion_tokens").and_then(Json::as_f64), Some(7.0));
    assert_eq!(u.get("total_tokens").and_then(Json::as_f64), Some(12.0));
}

#[test]
fn token_id_prompt_matches_text_prompt() {
    let fx = start();
    let tok = ByteTokenizer { vocab: 48 };
    let ids: Vec<String> = cautreo_server::Tokenizer::encode(&tok, "hello")
        .iter()
        .map(|t| t.to_string())
        .collect();
    let a = post(
        &fx,
        "/v1/completions",
        &format!(
            r#"{{"prompt":[{}],"max_tokens":6,"temperature":0}}"#,
            ids.join(",")
        ),
    );
    let b = post(
        &fx,
        "/v1/completions",
        r#"{"prompt":"hello","max_tokens":6,"temperature":0}"#,
    );
    assert_eq!(a.status, 200);
    let t = |r: &Resp| {
        json(r).get("choices").and_then(Json::as_arr).unwrap()[0]
            .get("text")
            .and_then(Json::as_str)
            .unwrap()
            .to_string()
    };
    assert_eq!(t(&a), t(&b));
    let bad = post(
        &fx,
        "/v1/completions",
        r#"{"prompt":[1,999],"max_tokens":2}"#,
    );
    assert_eq!(bad.status, 400);
}

#[test]
fn fixed_seed_is_deterministic() {
    let fx = start();
    let body = |seed: u32| {
        format!(
            r#"{{"prompt":"abc","max_tokens":20,"temperature":1.2,"top_p":0.95,"top_k":30,"seed":{seed}}}"#
        )
    };
    let text = |r: Resp| {
        assert_eq!(r.status, 200, "{}", r.body);
        json(&r).get("choices").and_then(Json::as_arr).unwrap()[0]
            .get("text")
            .and_then(Json::as_str)
            .unwrap()
            .to_string()
    };
    let a = text(post(&fx, "/v1/completions", &body(42)));
    let b = text(post(&fx, "/v1/completions", &body(42)));
    assert_eq!(a, b);
    let others: Vec<String> = (1..6)
        .map(|s| text(post(&fx, "/v1/completions", &body(s))))
        .collect();
    assert!(others.iter().any(|o| *o != a), "seeds should change output");
}

#[test]
fn chat_completion_shape() {
    let fx = start();
    let r = post(
        &fx,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Hi é"}]}],"max_tokens":5,"temperature":0}"#,
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let j = json(&r);
    assert!(j
        .get("id")
        .and_then(Json::as_str)
        .unwrap()
        .starts_with("chatcmpl-"));
    assert_eq!(
        j.get("object").and_then(Json::as_str),
        Some("chat.completion")
    );
    let c0 = &j.get("choices").and_then(Json::as_arr).unwrap()[0];
    let m = c0.get("message").unwrap();
    assert_eq!(m.get("role").and_then(Json::as_str), Some("assistant"));
    assert_eq!(
        m.get("content")
            .and_then(Json::as_str)
            .unwrap()
            .chars()
            .count(),
        5
    );
    let u = j.get("usage").unwrap();
    // ChatML prompt is longer than the raw messages: tokens are counted from the template.
    assert!(u.get("prompt_tokens").and_then(Json::as_f64).unwrap() > 20.0);
    assert_eq!(u.get("completion_tokens").and_then(Json::as_f64), Some(5.0));
}

#[test]
fn completion_stream_sse_framing_and_equivalence() {
    let fx = start();
    let req = |stream: bool| {
        format!(r#"{{"prompt":"xyz","max_tokens":9,"temperature":0.7,"seed":3,"stream":{stream}}}"#)
    };
    let plain = post(&fx, "/v1/completions", &req(false));
    let want = json(&plain).get("choices").and_then(Json::as_arr).unwrap()[0]
        .get("text")
        .and_then(Json::as_str)
        .unwrap()
        .to_string();
    let r = post(&fx, "/v1/completions", &req(true));
    assert_eq!(r.status, 200);
    assert!(r.headers.contains("text/event-stream"));
    assert!(r.body.ends_with("\n\n"));
    let ev = sse_events(&r);
    assert_eq!(ev.last().map(String::as_str), Some("[DONE]"));
    let mut got = String::new();
    let mut finish = None;
    for e in &ev[..ev.len() - 1] {
        let j = Json::parse(e).unwrap();
        let c = &j.get("choices").and_then(Json::as_arr).unwrap()[0];
        got.push_str(c.get("text").and_then(Json::as_str).unwrap());
        if let Some(f) = c.get("finish_reason").and_then(Json::as_str) {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(got, want);
    assert_eq!(finish.as_deref(), Some("length"));
    assert!(ev.len() >= 11, "one chunk per token plus the final chunk");
}

#[test]
fn chat_stream_sse_has_role_then_content_then_done() {
    let fx = start();
    let r = post(
        &fx,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"stream":true}"#,
    );
    assert_eq!(r.status, 200);
    let ev = sse_events(&r);
    assert_eq!(ev.last().map(String::as_str), Some("[DONE]"));
    let first = Json::parse(&ev[0]).unwrap();
    assert_eq!(
        first.get("object").and_then(Json::as_str),
        Some("chat.completion.chunk")
    );
    let d0 = first.get("choices").and_then(Json::as_arr).unwrap()[0]
        .get("delta")
        .unwrap()
        .clone();
    assert_eq!(d0.get("role").and_then(Json::as_str), Some("assistant"));
    let mut content = String::new();
    for e in &ev[1..ev.len() - 1] {
        let j = Json::parse(e).unwrap();
        if let Some(c) = j.get("choices").and_then(Json::as_arr).unwrap()[0]
            .get("delta")
            .and_then(|d| d.get("content"))
            .and_then(Json::as_str)
        {
            content.push_str(c);
        }
    }
    assert_eq!(content.chars().count(), 4);
}

#[test]
fn context_overflow_is_400_with_counts_and_never_truncates() {
    let fx = start();
    let prompt = "a".repeat(fx.max_ctx - 2);
    let r = post(
        &fx,
        "/v1/completions",
        &format!(r#"{{"prompt":"{prompt}","max_tokens":10}}"#),
    );
    assert_eq!(r.status, 400, "{}", r.body);
    let e = json(&r);
    let e = e.get("error").unwrap();
    assert_eq!(
        e.get("type").and_then(Json::as_str),
        Some("context_length_exceeded")
    );
    assert_eq!(
        e.get("prompt_tokens").and_then(Json::as_f64),
        Some((fx.max_ctx - 2) as f64)
    );
    assert_eq!(e.get("max_tokens").and_then(Json::as_f64), Some(10.0));
    assert_eq!(
        e.get("max_context").and_then(Json::as_f64),
        Some(fx.max_ctx as f64)
    );
    assert!(e
        .get("message")
        .and_then(Json::as_str)
        .unwrap()
        .contains(&format!("{}", fx.max_ctx - 2)));
    // Exactly at the limit still works.
    let ok = post(
        &fx,
        "/v1/completions",
        &format!(
            r#"{{"prompt":"{}","max_tokens":10}}"#,
            "a".repeat(fx.max_ctx - 10)
        ),
    );
    assert_eq!(ok.status, 200, "{}", ok.body);
    // Chat goes through the same guard (ChatML template alone is long).
    let chat = post(
        &fx,
        "/v1/chat/completions",
        &format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":4}}"#,
            "b".repeat(fx.max_ctx)
        ),
    );
    assert_eq!(chat.status, 400);
    let ev = fx.sink.events();
    assert_eq!(ev.iter().filter(|e| e.verdict == Verdict::Block).count(), 2);
}

#[test]
fn bad_requests_get_proper_statuses() {
    let fx = start();
    for body in [
        "{not json",
        "[]",
        "",
        r#"{"prompt":5}"#,
        r#"{"prompt":"a","max_tokens":"3"}"#,
        r#"{"prompt":"a","max_tokens":0}"#,
        r#"{"prompt":"a","temperature":-1}"#,
        r#"{"prompt":"a","top_p":0}"#,
        r#"{"prompt":"a","stream":"yes"}"#,
        r#"{"prompt":"a","n":2}"#,
        r#"{"prompt":""}"#,
        r#"{"prompt":"bad \q escape"}"#,
    ] {
        let r = post(&fx, "/v1/completions", body);
        assert_eq!(r.status, 400, "body {body:?} -> {}", r.body);
        assert!(json(&r).get("error").is_some());
    }
    for body in [
        r#"{"messages":[]}"#,
        r#"{"messages":"hi"}"#,
        r#"{"messages":[{"content":"x"}]}"#,
        r#"{"messages":[{"role":"user","content":5}]}"#,
    ] {
        assert_eq!(
            post(&fx, "/v1/chat/completions", body).status,
            400,
            "{body}"
        );
    }
    assert_eq!(get(&fx, "/nope").status, 404);
    assert_eq!(get(&fx, "/v1/completions").status, 405);
    let r = post(&fx, "/health", "{}");
    assert_eq!(r.status, 405);
    assert!(r.headers.contains("Allow: GET"));
    assert_eq!(raw(&fx, b"GARBAGE\r\n\r\n").status, 400);
    assert_eq!(
        raw(
            &fx,
            b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        )
        .status,
        501
    );
}

#[test]
fn size_limits() {
    let fx = start_with(ServerConfig {
        max_body_bytes: 256,
        max_header_bytes: 512,
        ..ServerConfig::default()
    });
    let big = format!(r#"{{"prompt":"{}"}}"#, "a".repeat(400));
    assert_eq!(post(&fx, "/v1/completions", &big).status, 413);
    let r = raw(
        &fx,
        format!(
            "GET /health HTTP/1.1\r\nX-Big: {}\r\n\r\n",
            "a".repeat(2000)
        )
        .as_bytes(),
    );
    assert_eq!(r.status, 431);
    assert_eq!(
        get(&fx, "/health").status,
        200,
        "server survives oversize requests"
    );
}

#[test]
fn survives_hostile_input() {
    let fx = start_with(ServerConfig {
        io_timeout: Duration::from_millis(500),
        ..ServerConfig::default()
    });
    let inputs: Vec<Vec<u8>> = vec![
        vec![0xff, 0xfe, 0x00, 0x01],
        b"POST /v1/completions HTTP/1.1\r\nContent-Length: -5\r\n\r\n".to_vec(),
        b"POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n".to_vec(),
        b"POST /v1/completions HTTP/1.1\r\nContent-Length: 4\r\n\r\n\xff\xff\xff\xff".to_vec(),
        format!(
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 64\r\n\r\n{}",
            "[".repeat(64)
        )
        .into_bytes(),
        b"GET\r\n\r\n".to_vec(),
        Vec::new(),
    ];
    for i in inputs {
        let _ = raw(&fx, &i);
    }
    assert_eq!(get(&fx, "/health").status, 200);
}

#[test]
fn metrics_and_ledger_events() {
    let fx = start();
    let _ = post(
        &fx,
        "/v1/completions",
        r#"{"prompt":"abc","max_tokens":5,"temperature":0}"#,
    );
    let _ = post(&fx, "/v1/completions", "{bad");
    let m = get(&fx, "/metrics");
    assert_eq!(m.status, 200);
    assert!(m.headers.contains("text/plain"));
    let value = |name: &str| -> f64 {
        m.body
            .lines()
            .find(|l| l.starts_with(name) && !l.starts_with('#'))
            .unwrap_or_else(|| panic!("missing {name} in {}", m.body))
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    };
    assert_eq!(value("cautreo_tokens_generated_total"), 5.0);
    assert_eq!(value("cautreo_prompt_tokens_total"), 3.0);
    assert_eq!(value("cautreo_requests_total"), 3.0);
    assert_eq!(value("cautreo_request_errors_total"), 1.0);
    assert!(value("cautreo_last_tokens_per_second") > 0.0);
    assert!(m.body.contains("# TYPE cautreo_requests_total counter"));

    let ev = fx.sink.events();
    assert_eq!(
        ev.len(),
        2,
        "one event per inference request, not per token"
    );
    assert_eq!(ev[0].kind, "serve.request");
    assert_eq!(ev[0].verdict, Verdict::Allow);
    assert_eq!(ev[0].model_sha256, "ab".repeat(32));
    assert!(ev[0].detail.contains("completion_tokens=5"));
    assert!(ev[0].detail.contains("status=200"));
    assert_eq!(ev[1].verdict, Verdict::Warn);
    assert!(ev[1].detail.contains("status=400"));
}

#[test]
fn concurrent_requests_agree() {
    let fx = start();
    let addr = fx.handle.local_addr();
    let body = r#"{"prompt":"par","max_tokens":8,"temperature":0}"#;
    let threads: Vec<_> = (0..6)
        .map(|_| {
            std::thread::spawn(move || {
                let mut s = TcpStream::connect(addr).unwrap();
                s.write_all(
                    format!(
                        "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .unwrap();
                let mut out = String::new();
                s.read_to_string(&mut out).unwrap();
                out.split_once("\r\n\r\n").unwrap().1.to_string()
            })
        })
        .collect();
    let bodies: Vec<String> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let text = |b: &String| {
        Json::parse(b)
            .unwrap()
            .get("choices")
            .and_then(Json::as_arr)
            .unwrap()[0]
            .get("text")
            .and_then(Json::as_str)
            .unwrap()
            .to_string()
    };
    assert!(bodies.iter().all(|b| text(b) == text(&bodies[0])));
}

#[test]
fn models_ledger_tail_and_admin_without_provider() {
    let fx = start();
    let r = get(&fx, "/v1/models");
    assert_eq!(r.status, 200);
    let j = Json::parse(&r.body).unwrap();
    assert_eq!(j.get("active").and_then(Json::as_str), Some("synth-test"));
    assert_eq!(
        j.get("data").and_then(Json::as_arr).map(<[_]>::len),
        Some(1)
    );
    // No UI configured and no provider: clean errors, not panics.
    assert_eq!(get(&fx, "/").status, 404);
    let body = r#"{"id":"x"}"#;
    let req = format!(
        "POST /admin/load HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    assert_eq!(raw(&fx, req.as_bytes()).status, 501);
    // The MemorySink keeps events, so the tail shows the requests; `n` bounds it.
    let chat = r#"{"messages":[{"role":"user","content":"a"}],"max_tokens":1}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{chat}",
        chat.len()
    );
    for _ in 0..3 {
        assert_eq!(raw(&fx, req.as_bytes()).status, 200);
    }
    let all = Json::parse(&get(&fx, "/ledger/tail?n=50").body).unwrap();
    assert_eq!(
        all.get("events").and_then(Json::as_arr).map(<[_]>::len),
        Some(3)
    );
    let one = Json::parse(&get(&fx, "/ledger/tail?n=1").body).unwrap();
    assert_eq!(
        one.get("events").and_then(Json::as_arr).map(<[_]>::len),
        Some(1)
    );
    assert_eq!(get(&fx, "/ledger/tail?n=oops").status, 200);
}

#[test]
fn ring_sink_is_bounded() {
    use cautreo_server::{EventSink, RingSink};
    let ring = RingSink::new(3);
    for i in 0..5 {
        ring.record(nps_core::Event {
            kind: "t",
            model_sha256: String::new(),
            verdict: Verdict::Allow,
            detail: i.to_string(),
        });
    }
    let t: Vec<String> = ring.tail(10).into_iter().map(|e| e.detail).collect();
    assert_eq!(t, ["2", "3", "4"]);
    assert_eq!(ring.tail(1)[0].detail, "4");
}

#[test]
fn shared_prefix_is_reused_and_changes_nothing() {
    let warm = start();
    let cold = start();
    let ask = |fx: &Fixture, prompt: &str, n: usize| {
        let r = post(
            fx,
            "/v1/completions",
            &format!(r#"{{"prompt":"{prompt}","max_tokens":{n},"temperature":0}}"#),
        );
        assert_eq!(r.status, 200, "{}", r.body);
        let j = json(&r);
        let text = j.get("choices").and_then(Json::as_arr).unwrap()[0]
            .get("text")
            .and_then(Json::as_str)
            .unwrap()
            .to_string();
        let cached = j
            .get("usage")
            .and_then(|u| u.get("prompt_tokens_details"))
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Json::as_f64)
            .unwrap() as usize;
        (text, cached)
    };
    let head = "shared block for lanes. ";
    // one token: the request leaves its state exactly at the end of the prompt
    assert_eq!(ask(&warm, head, 1).1, 0);
    let (t, c) = ask(&warm, &format!("{head}q one"), 6);
    assert_eq!(c, head.len());
    assert_eq!((t, 0), ask(&cold, &format!("{head}q one"), 6));
    let m = get(&warm, "/metrics");
    assert!(m.body.contains(&format!("cautreo_prompt_cached_tokens_total {}", head.len())), "{}", m.body);
}
