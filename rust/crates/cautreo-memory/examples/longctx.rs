//! `cargo run --release -p cautreo-memory --example longctx -- --tokens 1000000 --seed 1 --out <file>`
use cautreo_memory::longctx::{result_json, run_harness, HarnessConfig, RunInfo};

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
    let mut cfg = HarnessConfig::new(tokens, seed);
    if args.iter().any(|a| a == "--no-summaries") {
        cfg.summaries = false;
    }
    let r = run_harness(&cfg).expect("harness failed");
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let cpu = std::env::var("PROCESSOR_IDENTIFIER")
        .ok()
        .or_else(|| {
            std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|v| v.trim().to_string())
            })
        })
        .unwrap_or_else(|| "unknown".into());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let command = format!(
        "cargo run --release -p cautreo-memory --example longctx -- {}",
        args.join(" ")
    );
    let kind = get("--runner").unwrap_or_else(|| "local-dev".into());
    let name = format!("longctx_{tokens}");
    let json = result_json(
        &r,
        &RunInfo {
            name: &name,
            date: &date,
            commit: &commit,
            command: &command,
            threads,
            cpu: &cpu,
            runner_kind: &kind,
        },
    );
    print!("{json}");
    if let Some(out) = get("--out") {
        std::fs::write(&out, &json).expect("write result");
    }
}
