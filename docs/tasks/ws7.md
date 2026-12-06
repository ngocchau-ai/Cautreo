# Tasks ws7 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W7-1: docs/specs/TRACE_FORMAT.md + binary writer/reader for TraceHeader/TraceStep with corrupt-input tests
- [x] W7-2: verifier API: given a trace and a `logits(tokens)` callback, sample N positions and compare top-1/top-k overlap
- [x] W7-3: trace recorder `record_trace` (per-position log-softmax, top-k sorted) + `<trace>.docs` sidecar (doc_id, start_step, len, first_token; binary step format unchanged), documented in TRACE_FORMAT.md; `DecoderModel::forward_all_with_hidden` added (logits identical to forward_all). Real-model recording pending.
