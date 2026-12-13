# Cautreo

Rust inference engine for small machines, by **91sLab - Công ty TNHH 199X Ngọc Châu**. Licensed under MIT or Apache-2.0, at your option.

Status: **research prototype** (13/12/2026). Measured results against llama.cpp, wins and losses, are in
[`docs/benchmarks/2026-12-rust-engine-vs-llama-cpp.md`](../docs/benchmarks/2026-12-rust-engine-vs-llama-cpp.md).
Goals below that the report does not cover are not measured yet.

Goals
1. Run common model formats (GGUF, safetensors) on common hardware. Windows + Linux x86-64 first.
2. Mixed-precision compression to ~3.5 bits/weight; dense -> tiny MoE splitting (research).
3. Deeper MoE splitting with expert link keys to cut RAM.
4. Heat-based weight loading; NPS auditor core; context-overflow guard; neuron / zero-state freezing.
5. Teacher traces from 8/16-bit runs, shareable, so compressed copies can improve.

Build: `cargo build --release -p cautreo-cli`. Test: `cargo test --workspace --release`.
RAM budget: `cautreo-cli run model.gguf --prompt "..." --ram-limit 4G` (or `CAUTREO_RAM_LIMIT`).
Server: `cautreo-server` (OpenAI-compatible, used by the desktop app). It shares a prompt prefix
cache across requests: `CAUTREO_PREFIX_CACHE_MB` (default 512, `0` = off). Only exact prefixes
are reused, so keep the system prompt byte-for-byte the same between requests.
Qwen4 (`qwen4exp`): context up to 32768 with QSA (`CAUTREO_Q4_MAX_CTX`, `CAUTREO_Q4_DENSE=1`).
Threads: `CAUTREO_THREADS`.
Contributing and agent rules: `AGENTS.md`.
