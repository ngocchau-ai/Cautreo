# Tasks ws3 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W3-1: ModelConfig from GGUF metadata (llama, qwen2, qwen3 keys) with tests on synthetic metadata
- [x] W3-2: attention (GQA, RoPE, KV cache) on the Backend trait with a tiny random-weight test vs a naive implementation
- [x] W3-3: decoder block + full forward + greedy generation on a synthetic 2-layer model
- [x] W3-4: sampler top-k/top-p/temperature with deterministic seed
- [x] W3-0: WALKING SKELETON first: load synthetic GGUF -> forward -> greedy text through cautreo-cli using only scalar F32 (DONE on a synthetic in-process model: `cautreo synth [arch] [n]`; real GGUF loading = DecoderModel::load(gguf_source) once WS1 lands, not yet exercised)
- [x] W3-5: prompt processing in batches (matmul over positions) so long prompts are not one matvec per token (layer-major chunks via DecoderModel::with_prefill_batch; per-position matvec until Backend gains a matmul)
- [x] W3-6: per-layer attention type from config: full / sliding-window (Gemma 4, OLMo 3) / linear Gated DeltaNet (Qwen3.5+ hybrid); naive-reference tests per type (layers.rs: AttnKind per layer from metadata, attend_window, Gated DeltaNet recurrent step; [HYPOTHESIS until HF parity] for linear layers)
- [x] W3-7: real-file wiring: load GGUF/safetensors through cautreo-formats in CLI (`cautreo run <file>`), HF-name -> GGUF-name tensor map for safetensors ; config-driven scalars: attention scale (Granite attention_multiplier=1/64), embedding_multiplier, residual_multiplier, logits_scaling; parity vs bench/vectors/granite-4.2-3b -- DONE (parts A+B): `cautreo run|parity` wired to GGUF and HfDir via open_source; scalars config-driven; real-model parity pending on Kaggle (notebooks/ref/parity_kaggle.py)
