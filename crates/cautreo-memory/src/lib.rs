//! cautreo-memory: tiers for long context (goal C). Pure logic, no model needed.
//! T0 live window is the composer output; T1 KV snapshots; T3 chunk store + BM25.

pub mod bm25;
pub mod chunk;
pub mod compose;
pub mod longctx;
pub mod snapshot;
pub mod summary;
