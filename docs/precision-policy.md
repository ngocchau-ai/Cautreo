# Mixed-precision and elastic active-set policy

## DS4 observe-only bridge

The runtime observer supports `DISABLED` and `OBSERVE`. `ENFORCE` is reserved and
initialization fails closed; no observer API returns a routing or precision decision.
DS4 emits only after its existing top-k and cache lookup. Events carry layer, expert,
rank, router score, WVS hotness score, observed storage precision, cache hit, resident
bytes, and optional projected MAC/latency fields (zero means unavailable).

Events use a bounded overwrite-oldest ring identified by validated model, policy, and
tensor-manifest hashes. Emit, snapshot, and metrics operations serialize through a C11
mutex; counters saturate instead of wrapping. Configuration is immutable after init and a
guard makes mutation fail closed. DS4 only attaches a validated `OBSERVE` sink; disabled,
invalid, or reserved `ENFORCE` sinks detach. The observer pointer is borrowed: attach/detach
and destroy must occur while DS4 forward calls are quiesced, and it must outlive its attachment.
Observation cannot change top-k, cache
admission, expert precision, or tensor math.

`precision_policy` is a hermetic C11 contract layer. It does not select model
tensors or execute kernels. Architecture adapters may consume an accepted
decision only after their own correctness and performance baselines exist.

## Invariants

- A policy is bound to a schema version, model hash, policy hash, and tensor
  manifest checksum. Identity fields are deterministic lowercase hexadecimal.
- Protected tensors are exact manifest names and must never be precision-
  changed by an adapter. Typical protected tensors include embeddings, output
  heads, norms, and routers; the caller owns the model-specific list.
- Active-set budgets are expressed independently as experts per layer,
  projected MAC per token, resident bytes, and latency in microseconds. The
  architecture adapter supplies base costs plus a required per-precision
  permille coefficient table; this policy does not guess kernel costs. Zero
  resource ceilings mean "not enforced"; expert bounds are always enforced.
- Projection uses checked arithmetic. A candidate outside any configured
  ceiling is rejected rather than clamped silently.
- Promotion requires a positive external quality signal, consecutive
  observations of the same candidate identity, and an optional quality-gate
  callback. Demotion has separate hysteresis. Accepted changes enter cooldown.
- `changed` is emitted on the returned decision for an accepted transition; it
  is not persistent state. A monotonic generation identifies accepted events.
- The last accepted state is retained for one explicit rollback only. A second
  rollback is rejected until another transition is accepted. Persistence and
  crash consistency belong to the future durable-policy owner, not this module.

## Integration gate

Do not wire this policy into `ds4_forward` until a reference model and hardware
manifest provide: logit/top-k parity, a quality-vs-active-set curve, peak RSS,
decode latency distributions, and cold/warm cache measurements. This module
does not assert any tokens-per-second target.
