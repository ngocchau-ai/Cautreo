# WS3 models + runtime  (crates: cautreo-models, cautreo-runtime)
Goal: one generic pre-norm decoder (RMSNorm, RoPE, GQA attention, SwiGLU; optional qk-norm, tied embeddings) configured from GGUF/HF metadata; KV cache; greedy + top-k/top-p sampler; threads via std scoped threads.
Gate: logits parity vs Hugging Face reference dumps in `bench/vectors/<model>/` (top-1 agreement >= 99% over 512 tokens, max abs logit diff reported) for Qwen3-0.6B and Llama-3.2-1B first.
