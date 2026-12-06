# Tasks ws9 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W9-1: crate skeleton + chunk store + BM25 index (pure Rust) with tests
- [x] W9-2: context composer: system + task state + retrieved + recent, always within max_ctx (property test)
- [x] W9-3: KV snapshot format (8-bit) write/read/resume with a fake Model
- [x] W9-4: seeded long-context generator + 1M-token harness (recall, RSS, overflow count)
- [x] W9-5: hierarchical summaries tier (summary.rs, ExtractiveSummarizer, mixed retrieval) + multi-hop questions + 5M run. [MEASURED] local-dev Windows, release: 1M single 1.00 / multi-hop 1.00; 5M single 1.00 / multi-hop 0.98 (98/100), overflow 0, 9 s, store-size proxy 75 MB (peak_rss_gb is the proxy, rss_source=store_proxy; VmHWM only on Linux); an external poll of PeakWorkingSet64 gave 119 MB. Results: bench/results/2026-12-06_longctx_{1M,5M}.json. Not a cloud run: the 5M fits locally. Synthetic fake-reader harness, no model.
