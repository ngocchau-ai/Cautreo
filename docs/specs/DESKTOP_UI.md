# Desktop UI stack decision (W11-2)

Status: decided for week 2. Owner: WS11. Goal: plan/01 goal D (model picker, chat with streaming, live tok/s and RAM, ledger tail) on Windows and Linux.

## Options compared

Figures are from general knowledge of each project, not measured here (unknown until a spike is approved).

| | Local web UI (served by cautreo-server) | egui / eframe | Tauri | Slint |
|---|---|---|---|---|
| New deps | none (std only) | eframe + egui + winit + glow/wgpu, about 150 transitive crates | tauri + tao + wry, about 400 transitive crates, plus a JS/HTML front end | slint + backend (winit, femtovg or skia), about 200 crates |
| Licences | ours (MIT OR Apache-2.0) | MIT/Apache-2.0 (plus font and GL licences to audit) | MIT/Apache-2.0 | GPL-3 / royalty-free / commercial: licence choice needed |
| Binary size delta | about 0 (HTML is include_str!) | +6 to 12 MB | +3 to 10 MB (uses system WebView) | +4 to 8 MB |
| Windows | yes (browser already present) | yes | yes, needs WebView2 (present on Win 10/11) | yes |
| Linux | yes via xdg-open | yes (X11/Wayland libs) | needs webkit2gtk and GTK dev packages to build and run | yes (X11/Wayland, fontconfig) |
| GPU / driver needs | none beyond the browser | OpenGL 2+/3 or wgpu; software fallback is poor on headless or VM | none beyond WebView | OpenGL or software renderer |
| Effort | done: about 1 day | 3 to 5 days (custom SSE and plots) | 4 to 6 days plus front-end build tooling | 4 to 6 days, new DSL |
| CI headless smoke | trivial (HTTP) | needs a display or virtual framebuffer | needs display | needs display |
| Rule 9 (AGENTS.md) | allowed | needs approval | needs approval | needs approval and licence review |

## Decision

Ship the zero-dependency local web UI now. `cautreo-desktop` starts `cautreo-server` on `127.0.0.1:<random port>`, serves one embedded page (HTML, CSS, vanilla JS; no CDN, no external assets) and opens the system browser (`cmd /c start "" URL` on Windows, `xdg-open URL` on Linux, `--no-open` for CI). It works on both OSes today, adds no dependency, keeps the UI testable over plain HTTP, and the same endpoints serve any later native shell.

Security notes: the server binds loopback only; `/admin/load` accepts only ids from the provider's list (never a path) and refuses requests whose `Origin` host differs from `Host` (cross-site and DNS-rebinding guard).

## Later option: native shell (OPEN REQUEST to owner / WS0)

A native window (eframe for a pure-Rust single binary, or Tauri if a richer UI is wanted) needs a dependency approval under AGENTS.md rule 9. Requested, not yet granted: approve one of `eframe` (with `egui`) or `tauri` for `apps/desktop-native`, after a one-day spike measuring binary size, build time on both OSes and software-rendering behaviour on the CI runners. Until approved, nothing here depends on it. The web UI stays as the fallback and the shell would reuse the same HTTP API.

## API surface added to cautreo-server (additive)

- `GET /v1/models`: list of selectable models with the active one marked.
- `POST /admin/load` with `{"id": "..."}`: hot-swap the active model (in-flight requests finish on the old one).
- `GET /ledger/tail?n=50`: latest `nps` events from the sink (`RingSink` keeps the last 500).
- `GET /`: the embedded page, only when the host application supplies one.
- `/metrics` now reports resident memory on Windows too (working set via `K32GetProcessMemoryInfo`).

## Run

```
cargo run -p cautreo-desktop -- --synth                       # demo, random weights
cargo run -p cautreo-desktop -- --models-dir D:\models        # picker over *.gguf and HF dirs
cargo run -p cautreo-desktop -- --model model.gguf --no-open  # headless
```

Limits: one model resident at a time; real models run on the backend chosen by `cautreo_kernels::detect()` without the CLI's thread pool (not wired in yet).
