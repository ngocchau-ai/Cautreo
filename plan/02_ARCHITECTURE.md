# 02 — Architecture

```
cautreo-cli / cautreo-server (OpenAI-compatible) / cautreo-desktop (UI)
        |
cautreo-runtime   session, sampler, context guard  <-> cautreo-memory (4 tiers)
        |                                           <-> nps-core (ledger, gates, metrics)
cautreo-models    generic decoder + MoE block       <-> cautreo-pager (heat residency, link keys)
        |
cautreo-kernels   scalar (reference) | AVX2 | AVX-512, runtime dispatch, row-parallel
        |
cautreo-tensor    DType (F32,F16,BF16,Q8_0,QG{bits,group}), WeightView
cautreo-formats   GGUF read/write (incl. k-quant decode), safetensors, tokenizers, chat templates
Tools: cautreo-quant (mixed-bit packer), cautreo-teach (traces, learner), cautreo-moefy (research)
```

## Contracts (change only via `contract:` PR)
`DType`, `WeightView` · `Backend` · `ModelSource`, `TensorInfo`, `MetaValue` · `ModelConfig`,
`Model`, `State` · `ResidencyPolicy` · `Signer`, `Store`, `Event`, `Verdict` · `TraceHeader`,
`TraceStep` · `OverflowPolicy`, `plan_context`.

## Design decisions
1. Scalar backend is the single source of truth; it uses f64 accumulation and is never optimised.
2. Policy code (pager, context, bit allocation) is pure: no I/O, deterministic, unit-tested.
3. A residency miss loads synchronously. Policy may change what is resident, never the logits.
4. "Bits per weight" always includes scale/zero overhead.
5. nps-core measures, scores, logs, gates. It never learns and never selects training data.
   Signing and storage are injected (`Signer`, `Store`), so it runs on any OS.
6. Dependencies stay minimal; each new one needs a line in `plan/reports/DEPS.md` (name, licence, why).
   Pre-approved: memmap2, sha2, serde, serde_json. Ask-first: everything else.

## cautreo-memory (goal C), 4 tiers
T0 live KV window (in RAM) -> T1 KV segment snapshots on disk (8-bit, resumable) -> T2 hierarchical
summaries written by the model -> T3 retrieval index over raw text chunks (BM25 first, no deps).
A context composer builds each prompt inside the window: system + task state + retrieved + recent.
Honest limit: the model's attention window does not grow; quality at millions of tokens depends on
T2/T3 and is measured, not assumed.

## Learning (goal A), three rounds
R1 no backprop: low-rank corrector on the final hidden state -> logits, solved in closed form
   (ridge regression) from teacher top-k logprobs. Sufficient statistics (X^T X, X^T Y) are additive,
   so traces from many users merge by summation. [HYPOTHESIS: size of gain unknown]
R2 per-group scale/zero refit against teacher layer outputs (coordinate descent, no backprop).
R3 low-rank adapters trained with backprop in Python on a GPU runner, exported to the Rust format.
Every round: learn on split L, select on split V, report on split H (held-out, never touched).

## Teacher traces
Binary: header (format version, teacher weights SHA-256, tokenizer SHA-256, dtype, top_k, licence)
+ per position (token, top-k ids + logprobs). Shared through Hugging Face datasets; git only holds
an index with signatures. A trace is accepted only if its SHAs match the local model and a random
sample replays within tolerance on the local 8-bit weights.
