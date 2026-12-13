# WS9 memory  (new crate: cautreo-memory)
Goal: 4 tiers (live KV window, KV snapshots on disk, hierarchical summaries, BM25 retrieval over raw chunks) + context composer that always fits the window; every eviction logged through nps-core `Event`.
Gate: seeded long-context generator; 1M then 5M tokens: zero overflow, RSS under cap, recall measured. Pure logic unit-tested without a model (fake `Model`).
