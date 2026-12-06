# Contract change log and proposals

## Proposed (not applied; needs reviewer on a `contract:` PR)
- P1 `State`: add `fn as_any_mut(&mut self) -> &mut dyn std::any::Any`. Why: WS3 currently maps a state's
  heap address to its KV cache in a registry inside `DecoderModel` (no unsafe, works, but indirect).
  A downcast hook removes the registry. Impact: every `State` impl adds one line. [DESIGN]
- P2 `Backend`: add `matmul(w, xs: &[f32], n: usize, ys: &mut [f32])` with a default impl looping `matvec`.
  Why: W3-5 prefill is layer-major but still one matvec per position; a batched kernel reads each weight
  row once per batch (goal B: bytes per token). Default impl keeps all backends valid. [DESIGN]
