# Tasks ws3 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [ ] W3-1: ModelConfig from GGUF metadata (llama, qwen2, qwen3 keys) with tests on synthetic metadata
- [ ] W3-2: attention (GQA, RoPE, KV cache) on the Backend trait with a tiny random-weight test vs a naive implementation
- [ ] W3-3: decoder block + full forward + greedy generation on a synthetic 2-layer model
- [ ] W3-4: sampler top-k/top-p/temperature with deterministic seed
- [ ] W3-0: WALKING SKELETON first: load synthetic GGUF -> forward -> greedy text through cautreo-cli using only scalar F32
- [ ] W3-5: prompt processing in batches (matmul over positions) so long prompts are not one matvec per token
