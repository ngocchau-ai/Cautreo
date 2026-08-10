# Gemma4 native metadata audit and work packages

Source artifact: Ollama blob `sha256-4c27e0f5b5adf02ac956c7322bd2ee7636fe3f45a8512c9aba5385242cb6e09a`
(9,608,338,848 bytes). The audit opens only GGUF metadata and tensor indexes.

The artifact is Gemma4, GGUF file type 15 (Q4_K_M), with 2,131 tensors and
7,996,157,674 total parameters. Its text stack has 42 dense layers, 2,560 embedding,
10,240 FFN, 8 query heads, 2 KV heads, 512-dimensional K/V, 131,072 context,
512 sliding window, and 18 shared-KV layers. Global/SWA RoPE dimensions are 512/256
with bases 1,000,000/10,000. There are no expert, router, top-k, or shared-expert
tensors: this artifact is dense multimodal, not MoE.

The metadata parser estimates 7,518,069,290 text-active parameters and
4,671,406,080 matrix MACs per decoded text token (including the tied embedding
logit projection; excluding elementwise, attention score, and modality encoders).
Indexed tensor storage is 9,592,421,288 bytes. The conservative protected set
(embeddings, norms, RoPE and multimodal projectors) is 6,205,162,112 bytes across
417 tensors. Thus all indexed weights fit inside 10 GiB by about 1.14 GiB, but a
10 GiB total runtime budget cannot keep all weights plus KV/scratch resident.
Keeping the protected set leaves about 3.79 GiB decimal (4.25 GiB binary) for streamed
matrix cache, KV and scratch; placement must budget these separately.

## Native backend work packages

1. Tensor contract: freeze all 42 text-layer names/shapes/types and tied-output behavior;
   reject missing/duplicate tensors and unsupported quant blocks.
2. Quant kernels: golden Q4_K/Q6_K/BF16 dequant-matvec tests, bounds tests, and scalar parity.
3. Attention: implement 8Q/2KV GQA, alternating global/SWA dimensions, shared-KV schedule,
   dual RoPE bases and 512 sliding window; compare logits with a reference runtime.
4. Dense FFN/input gating: implement gate/up/down plus `inp_gate`, `proj`, residual scales and
   all pre/post norms. Do not introduce MoE routing.
5. Storage planner: protected residency, aligned lazy reads, bounded matrix cache and measured
   KV/scratch accounting under the 10 GiB policy.
6. Tokenizer/chat: use the exact Gemma4 tokenizer/template and add Unicode/stop parity.
7. Register `ct_arch_ops` only after load, one-token logits, multi-token decode, reset and
   failure-atomicity gates pass. No placeholder generate registration.

Acceptance requires metadata validation on the real SHA256 artifact, tensor coverage 42/42,
reference logit/top-token parity, deterministic reset, ASan/overflow tests, RSS below the declared
budget, and the real release benchmark (warmup plus at least five measured runs). Throughput is
reported from measured native decode only; no 15 tok/s claim exists until the release gate passes.
