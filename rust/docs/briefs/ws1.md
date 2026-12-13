# WS1 formats + tokenizer  (crate: cautreo-formats)
Goal: read GGUF v3 and safetensors (single + sharded) through `ModelSource`; BPE tokenizer from tokenizer.json / GGUF vocab.
Keep: `ModelSource`, `TensorInfo`, `MetaValue`. Allowed deps (ask WS0 first): memmap2, sha2, serde_json.
Gate: round-trip tests on synthetic files built in tests (no downloads in unit tests); malformed input returns Err, never panics (fuzz-style test with truncated headers); tokenizer encode/decode equals reference vectors in `bench/vectors/`.
