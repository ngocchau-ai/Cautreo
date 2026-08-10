# Durable agent orchestrator

`durable_agent` is an opt-in, server-independent workflow façade. It composes the task state
machine, ContextMemory, ContextManager, CCE planner/runner, and a loaded engine adapter. It
does not modify or replace the legacy agent API.

The caller supplies an ordered immutable step array for the lifetime of the handle. A step
is either a model prompt or a declared tool action. Tool actions return
`CT_DURABLE_NEEDS_TOOL` and an idempotency key; this module never executes tools. The caller
later submits byte-exact result data with `ct_durable_agent_apply_tool_result`.

For cold-log workflows, a deterministic workflow fingerprint binds the ordered prompts,
tool IDs, and profile to the checkpoint lineage. Resume fails closed if these inputs change.
Tool IDs must fit both task and memory keys and are rejected rather than truncated. With
`PERSIST_NONE`, the fingerprint cannot survive process restart; the caller remains
responsible for resuming with the identical immutable workflow.

Each successful action is prepared on a copy of `ct_task_t`. Result bytes are appended to
ContextMemory under a deterministic step/tool ID, then the copied task generation and cursor
are atomically published through `ct_task_checkpoint_save`; only after checkpoint success is
the live in-memory task advanced. On restart, the task checkpoint is authoritative. A memory
event ahead of that cursor is treated as an idempotent prepared projection and must match
byte-for-byte when retried; disagreement fails closed. An exact tool-result projection ahead
of a waiting-task checkpoint is replayed into a new checkpoint rather than returning a
duplicate forever.

The optional persistence hook exposes four deterministic test boundaries: before memory,
after memory, before task checkpoint, and after task checkpoint. Model output already present
as a prepared memory projection is reused on resume, so checkpoint retries do not call the
model adapter again. A failure before memory is injected before model invocation. These hooks
test process-crash ordering; they do not emulate storage-controller or sudden-power-loss
behavior.

This ordering protects process-crash resume and prevents a partially written task checkpoint
from advancing the cursor. It is not a single-file power-loss transaction across the task
checkpoint and ContextMemory log: the current ContextMemory checkpoint provides `fflush`,
not filesystem sync. A unified WAL remains required before claiming power-failure atomicity
or safe multi-process writers.

Normal prompts use ContextManager. When it reports overflow/truncation, the façade splits
the canonical input into provenance-preserving byte spans, plans bounded CCE chains, and
runs real chain generations plus final synthesis. Model execution is hermetic when a
scripted adapter is supplied; there are no network calls in the integration tests.

`CT_MEMORY_PERSIST_NONE` keeps the projection in RAM and never creates the configured memory
path. The task checkpoint is still durable. Resume can recover the workflow cursor, but old
model output context is intentionally unavailable in NONE mode.
