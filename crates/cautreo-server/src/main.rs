//! `cautreo-server --synth [--addr 127.0.0.1:8080] [--arch llama|qwen2|qwen3]`
//! Serves a synthetic random-weight model with a byte tokenizer (real models arrive with WS1).
use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::DecoderModel;
use cautreo_server::{chatml, ByteTokenizer, NullSink, Server, ServerConfig};
use std::net::TcpListener;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name);
    let value = |name: &str, default: &str| {
        flag(name)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    if flag("--synth").is_none() {
        eprintln!("usage: cautreo-server --synth [--addr HOST:PORT] [--arch llama|qwen2|qwen3]");
        eprintln!("real model loading lands with WS1; only --synth is available now");
        std::process::exit(2);
    }
    let addr = value("--addr", "127.0.0.1:8080");
    let arch = value("--arch", "llama");
    let spec = SynthSpec::tiny(&arch);
    let vocab = spec.vocab;
    let model = match DecoderModel::load_with_backend(
        SynthModel::build(&spec),
        Box::new(cautreo_kernels::scalar::Scalar),
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot build synthetic model: {e}");
            std::process::exit(1);
        }
    };
    let cfg = ServerConfig {
        model_name: format!("synth-{arch}"),
        ..ServerConfig::default()
    };
    let server = Server::new(
        Arc::new(model),
        Arc::new(ByteTokenizer { vocab }),
        Arc::new(chatml),
        Arc::new(NullSink),
        cfg,
    );
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("cautreo-server listening on http://{addr} (synthetic {arch} model)");
    server.serve(listener, &AtomicBool::new(false));
}
