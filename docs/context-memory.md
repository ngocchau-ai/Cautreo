# ContextMemory foundation

`context_memory` is an engine- and agent-independent warm/cold memory foundation. Items are
typed as hard facts, tasks, constraints, or summaries. Content is stored with an explicit
byte length so code, paths, and numbers are not normalized or summarized on write.

Every item carries a message ID, optional tool-call ID, exact source byte span, and a
caller-supplied source hash. The module preserves this provenance but does not claim to
calculate or verify a cryptographic hash; ingestion must calculate the hash over the cited
source bytes.

Updates and deletes require the current version. A stale expected version returns
`CT_MEMORY_CONFLICT`, preventing silent last-writer-wins contradictions. Deletes are
versioned tombstones. TTL is evaluated at read/retrieval time: `expires_at_ms == 0` never
expires, otherwise the item is unavailable when `now_ms >= expires_at_ms`.

`CT_MEMORY_PERSIST_COLD_LOG` uses a local append-only binary event log. Each event includes
a checksum and replay requires a complete, valid, monotonic version chain. Truncation,
checksum mismatch, invalid lengths, or version gaps fail closed with `CT_MEMORY_CORRUPT`.
`checkpoint` flushes the log; it does not compact it. `CT_MEMORY_PERSIST_NONE` never opens or
creates the supplied path, and a new instance starts empty.

The cold-log path is used exactly as supplied by the caller. Sandboxing, allow-listing, and
prevention of traversal or symlink redirection belong at the application boundary. A failed
append attempts to truncate back to the previous record boundary and never mutates the live
in-memory item. The log is single-process only: opening the same path in multiple processes
or writers is unsupported and requires an external lock.

Retrieval is deliberately labeled a deterministic lexical baseline. It returns at most the
caller-provided capacity, ordered by query-term match count and then stable item ID. There
is no vector database, embedding model, network call, semantic contradiction resolver, log
compaction, encryption, or built-in multi-process locking in this foundation.
