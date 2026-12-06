# WS7 teacher traces  (crate: cautreo-teach)
Goal: binary trace format (header + top-k logprobs per position), recorder hooked on the 8/16-bit run, verifier that replays a sample against local weights.
Gate: spec in docs/specs/TRACE_FORMAT.md; corrupt or wrong-SHA trace rejected; size per token reported.
