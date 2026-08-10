# Durable task runtime

`task_runtime` is a hermetic versioned state machine. It performs no tool or
network execution. Callers provide monotonic millisecond timestamps.

Checkpoints encode fixed fields explicitly in little-endian order with magic,
schema version, payload length, and an FNV-1a corruption checksum. They never
persist compiler struct layout. Saves for one checkpoint path are serialized by a persistent
`.lock` file (Windows byte-range lock or POSIX `flock`). While holding that lock, save rejects
an older generation, treats an identical generation and payload as a duplicate, and rejects a
divergent payload at the same generation. Equality is an exact encoded-payload comparison,
not a checksum comparison. A missing checkpoint may be created and a checksum-corrupt or
truncated checkpoint may be replaced; an existing checkpoint that cannot be read because of
an I/O or permission error is never treated as missing. It then exclusively creates and flushes a temporary
file scoped by process, task generation, and task address, then uses
Windows `MoveFileEx(REPLACE_EXISTING|WRITE_THROUGH)` or POSIX `rename`.
The checksum detects accidental corruption; it is not authentication.

Identical repeated tool results are idempotent. Reuse of a result key with a
different payload checksum fails closed. Retry, deadline, cancellation, and
terminal transitions are persisted for deterministic resume.

Checkpoint paths reject `..` components, control bytes, and directory-only paths. Callers
must still choose an application-owned storage root; this API does not provide a sandbox.
Temporary creation is exclusive and uses `O_NOFOLLOW` where available. State invariants are
checked before save and after load, and generation overflow fails closed without mutation.
An unsupported newer checkpoint version is never overwritten. A corrupt or truncated target
may be replaced by a valid checkpoint while the writer lock is held. The lock file intentionally
remains in the application-owned directory so concurrent processes always lock the same inode.

Tool-result idempotency is scoped to one task. A durable registry must separately enforce
uniqueness of `idempotency_key` across tasks and requests.
