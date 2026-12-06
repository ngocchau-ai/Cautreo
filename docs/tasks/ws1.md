# Tasks ws1 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W1-1: GGUF v3 header + metadata KV parser with synthetic-file tests
- [x] W1-2: GGUF tensor infos, alignment, dtype mapping, `ModelSource` impl over a byte slice
- [x] W1-3: safetensors single-file reader implementing `ModelSource`
- [x] W1-4: GGUF writer (F32/F16/Q8_0/QG) + round-trip test
- [x] W1-5: BPE tokenizer (byte-level) from GGUF vocab/merges with encode/decode tests
- [x] W1-6: GGUF k-quant dequantisation to f32 (Q4_K, Q5_K, Q6_K, Q4_0) so common community files load; transcode-at-load into QG/F16
- [x] W1-7: SentencePiece-style BPE tokenizer path (Gemma, Mistral, Phi) from GGUF vocab + scores
- [x] W1-8: chat templates as a fixed table per family (ChatML, Llama-3, Gemma, Mistral, Phi); no Jinja engine
- [x] W1-9: HfDir ModelSource (sharded safetensors, HF->GGUF names, config.json metadata, tokenizer.json)
