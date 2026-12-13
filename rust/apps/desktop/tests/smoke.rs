//! Headless smoke test: the desktop logic runs in-process (`--synth --no-open` equivalent) on a
//! random loopback port and is driven with raw HTTP.
use cautreo_desktop::{start, Options};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

fn http(addr: SocketAddr, req: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut out = Vec::new();
    let _ = s.read_to_end(&mut out);
    let text = String::from_utf8_lossy(&out).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (status, body.to_string())
}

fn get(addr: SocketAddr, path: &str) -> (u16, String) {
    http(addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n"))
}

fn post(addr: SocketAddr, path: &str, body: &str, extra: &str) -> (u16, String) {
    http(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

#[test]
fn desktop_serves_ui_models_chat_and_ledger() {
    let d = start(&Options {
        synth: true,
        open_browser: false,
        ..Options::default()
    })
    .unwrap();
    let addr = d.addr();
    assert!(addr.ip().is_loopback());
    assert_ne!(addr.port(), 0);

    let (st, html) = get(addr, "/");
    assert_eq!(st, 200);
    assert!(html.contains("<title>Cautreo</title>"));
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "no external assets"
    );

    let (st, models) = get(addr, "/v1/models");
    assert_eq!(st, 200);
    assert!(models.contains("\"synth-llama\"") && models.contains("\"synth-qwen3\""));
    assert!(models.contains("\"active\":\"synth-llama\""));

    let (st, chat) = post(
        addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#,
        "",
    );
    assert_eq!(st, 200, "{chat}");
    assert!(chat.contains("\"chat.completion\""));

    let (st, tail) = get(addr, "/ledger/tail?n=50");
    assert_eq!(st, 200);
    assert!(
        tail.contains("serve.request") && tail.contains("/v1/chat/completions"),
        "{tail}"
    );

    let (st, metrics) = get(addr, "/metrics");
    assert_eq!(st, 200);
    assert!(
        metrics.contains("cautreo_tokens_generated_total 4"),
        "{metrics}"
    );

    // Model switch through the picker endpoint, and its ledger event.
    let (st, body) = post(addr, "/admin/load", r#"{"id":"synth-qwen2"}"#, "");
    assert_eq!(st, 200, "{body}");
    let (_, models) = get(addr, "/v1/models");
    assert!(models.contains("\"active\":\"synth-qwen2\""), "{models}");
    let (_, tail) = get(addr, "/ledger/tail?n=1");
    assert!(tail.contains("serve.load"), "{tail}");
    let (st, _) = post(addr, "/admin/load", r#"{"id":"/etc/passwd"}"#, "");
    assert_eq!(st, 400);
    // Cross-origin browsers are refused.
    let (st, _) = post(
        addr,
        "/admin/load",
        r#"{"id":"synth-llama"}"#,
        "Origin: http://evil.example\r\n",
    );
    assert_eq!(st, 403);

    d.shutdown();
}
