# Memory ledger

`ct_memory_ledger` is an explicit accounting boundary for allocations that CAUTREO components
opt into. It is not a malloc interceptor and must not be presented as total process memory.
Callers reserve a region and byte count, perform the allocation, then commit the transaction; on
allocation failure they release the still-reserved transaction. The same transaction ID releases
committed storage when its owner frees it. Stale and double commit/release operations fail closed.

Regions cover protected weights, matrix cache, KV, scratch, prefetch, tokenizer, context, durable
task state, and server buffers. Reports expose current, peak, committed and reserved totals, each
region's current bytes, budget and availability. `rss_bytes` is an independent OS observation;
`untracked_rss_bytes=max(RSS-tracked,0)` explicitly distinguishes memory outside the ledger.
Region totals always sum to tracked current bytes while holding the ledger lock. A reset is allowed
only with zero live transactions. A zero budget means unlimited accounting, not zero availability.

The ledger is thread-safe and enforces checked arithmetic, a fixed live-transaction ceiling, and
budget admission atomically. It does not infer allocator overhead, mapped files, shared pages,
backend-owned device memory, or allocations not registered by their owning component.
