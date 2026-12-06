//! `cargo run --release -p cautreo-memory --example longctx -- --tokens 1000000 --seed 1 --out <file>`
use cautreo_memory::longctx::{result_json, run_harness, HarnessConfig};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let tokens: u64 = get("--tokens")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000_000);
    let seed: u64 = get("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let date = get("--date").unwrap_or_else(|| "2026-12-06".into());
    let r = run_harness(&HarnessConfig::new(tokens, seed)).expect("harness failed");
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let cpu = std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let command = format!(
        "cargo run --release -p cautreo-memory --example longctx -- {}",
        args.join(" ")
    );
    let json = result_json(
        &r,
        &format!("longctx_{tokens}"),
        &date,
        &commit,
        &command,
        threads,
        &cpu,
    );
    print!("{json}");
    if let Some(out) = get("--out") {
        std::fs::write(&out, &json).expect("write result");
    }
}
