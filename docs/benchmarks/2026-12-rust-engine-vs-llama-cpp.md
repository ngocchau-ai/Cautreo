# Cautreo Rust engine vs llama.cpp: benchmark report (December 2026)

Status: research prototype. All numbers below were measured on one shared cloud VM between
11 and 13 December 2026. They are not product claims, and nothing here has been measured on
ARM, on a laptop, or on a GPU.

The engine under test is the Rust workspace in [`rust/`](../../rust/) (91sLab Cautreo). It is a
separate code base from the C11 engine at the root of this repository.

## 1. Method

- **Criteria first.** For every round, the pass/fail thresholds were written down *before* the
  measurement ran. The main goal was: Cautreo must be at least 15% better than llama.cpp
  (lighter, faster, more stable or more efficient) at the same memory budget.
- **Interleaved runs.** Cautreo and llama.cpp were run alternately (3 to 10 repetitions), and
  the median is reported. Wall-clock time on this VM varies by about ±15–20% between runs, so a
  single run means little.
- **Same memory.** llama.cpp repacks weights into a second in-RAM copy by default. Where the
  comparison says "same RAM", llama.cpp was run with repacking off. Where a memory cap is given
  (4, 6 or 12 GB), both engines ran inside the same Linux memory cgroup, which also counts the
  page cache of the model file.
- **Correctness.** Every speed change was checked to give bit-identical logits or tokens against
  the engine's own reference path before it was timed.
- **Opponent.** llama.cpp built from source (commit 2fff9e6 for the Qwen4 rounds), `llama-cli` or
  `llama-server`, 4 threads.

Hardware: 4 vCPU Intel Xeon (AVX-512 VNNI, AVX512-BF16, AMX), 15 GB RAM, no swap, network disk.

## 2. Models

| Round | Model | File | Notes |
|---|---|---|---|
| 5–6 | Qwen2.5-0.5B shape, Q8_0 | 531 MB | Synthetic random weights: speed and memory only, no quality |
| 7–11 | Qwen3.5-4B Q4_K_M | 2.78 GB | Real weights, hybrid Gated DeltaNet + attention |
| 12–14 | Qwen4-35B-A3B i1-IQ1_S (third-party quant) | 20.75 GB | Real weights, 256-expert MoE, 1-bit experts |

## 3. Results: where Cautreo is ahead

| Test | Cautreo | llama.cpp | Ratio |
|---|---|---|---|
| Install size (round 5) | 1.5 MB | 9.2 MB | 0.17x |
| Token generation, 4B, 4 threads, same RAM (round 7) | 8.45 tok/s | 6.75 tok/s | **1.25x** |
| Private (anonymous) RAM, 4B (round 7) | 97 MB | 176 MB | 0.55x |
| CPU time for the same job, 4B (round 7) | 17.6 s | 22.6 s | 0.78x |
| 8-request chat script with prompt-state reuse, 4B (round 9) | 44.8 s | 73.7 s | **1.65x** |
| New chat with the same system prompt (round 9) | 1.02 s | 6.59 s | 6.5x |
| 8 generation streams from one model, same RAM (round 10) | 20.5 tok/s | 12.4 tok/s | **1.65x** |
| n-gram speculative decoding, repetitive tasks, vs best llama-server n-gram mode (round 12) | 15.7–17.3 tok/s | 7.6–15.8 tok/s | 1.09x / 2.07x / 1.87x |
| Qwen4-35B generation in a 12 GB cap (round 12) | 9.37 tok/s | 6.88 tok/s | **1.36x** |
| Qwen4-35B generation in a 6 GB cap (round 13) | 8.11–8.27 tok/s | 5.46–6.05 tok/s | **1.36–1.48x** |
| Qwen4-35B generation in a 4 GB cap, 3 prompts (round 14) | 8.29 / 10.02 / 9.46 tok/s | 5.77 / 6.90 / 5.06 tok/s | **1.44 / 1.45 / 1.87x** |
| Same, 512 generated tokens (round 14) | 9.94 tok/s | 6.89 tok/s | 1.44x |
| Disk bytes read in the 4 GB cap (round 14, LRU) | | | 0.34–0.71x |
| Peak memory in the 4 GB cap (round 14) | 3.3–4.05 GB, never hit the cap | hit the cap on every run | |

How the 35B model fits in 4 GB: Cautreo keeps the always-used weights resident (1.57 GB), and
fills the rest of the budget with the most recently used experts (3286 of 10240). Experts that
are pushed out are released with `madvise`, and new ones are read on demand. In round 14, 87–93%
of expert reads were already in RAM. The 10.7 GB per-layer embedding table is read row by row
from the memory-mapped file, never as a whole.

Users set the budget with `cautreo-cli ... --ram-limit 4G`, with the "RAM limit" field in the
desktop app, or with `CAUTREO_RAM_LIMIT`.

## 4. Results: where Cautreo is behind or unproven

| Test | Result | Status |
|---|---|---|
| Prompt processing (prefill), Qwen4-35B, 6 GB cap (round 14) | 0.98x / 0.77x / 0.69x llama.cpp on 187 / 246 / 620-token prompts | **Slower** |
| vs llama.cpp *with* weight repacking (its default, 2.6 GB more RAM), 4B (round 7) | generation 8.45 vs 8.14 tok/s (about equal), prefill 63.4 vs 72.6 tok/s (0.87x) | Not ahead when llama.cpp may use extra RAM |
| 16 generation streams (round 10) | 1.22x llama.cpp, target was 1.5x | Missed |
| Speed jitter (coefficient of variation), 4B | 5.2% vs 1.6% | Worse |
| Dense-model "hot/cold" weights (rounds 10–11, 4B) | Dropping the 11% coldest FFN blocks cut first-token agreement to 76–88%; 3-bit cold blocks were only 7–10% better than uniform quantization | **Did not work** on this dense model |
| Hotness-aware expert policy (EMA) vs plain LRU (round 14) | EMA read less disk but was faster on only 1 of 3 prompts | Missed |
| Token agreement with llama.cpp on the 1-bit model (round 12) | 67% top-1 | Not a fair quality test: llama.cpp agrees with itself only 66% when its batch size changes |
| Rare batched-prefill mismatch | 1 in 25 runs in round 13; 0 in about 70 runs since; cause not found | Open |
| Context length on Qwen4 | Max 2048 tokens in round 14. Fixed later the same day: the sparse-attention selector is ported and 32k works (section 9) | Fixed |

## 5. Post-review fixes (13 December 2026)

A code review after round 14 found and fixed these bugs. Logits stayed bit-identical
(hashes `2154436622680215` for the 187-token prompt and `40685fcf5ebb7c52` for the 620-token prompt).

- A prompt whose last batch was, for example, 17 tokens long crashed the Q8_0 token-split path
  (a 145-token prompt reproduced it). Fixed.
- The per-expert parallel MoE path never ran with more than one thread, because the thread
  pool wrapper did not forward a capability flag. Fixed. In 2–3 interleaved runs without a
  memory cap, this made prefill 5–11% faster than the round 14 binary (187 tokens: 3.66–3.84 s
  vs 4.02–4.17 s; 620 tokens: 12.9–13.2 s vs 14.6–14.8 s). It has not yet been re-measured
  against llama.cpp.
- `CAUTREO_RAM_LIMIT=none` turned the limit on instead of off; `CAUTREO_RAM_RESERVE=0`
  overflowed; tiny MoE models could panic when sizing the expert cache; IQ1_S kernels did not
  compile on non-x86 targets; a CPU feature check (F16C) was missing. All fixed.

## 6. Open items, with the planned fix

These were found in the review and are **not fixed** in this commit.

| # | Problem | Risk | Planned fix |
|---|---|---|---|
| 1 | Batched prefill (`layers.rs`, `linear_prefill`) hands out output slices to threads in a way that can overlap. This is the main suspect for the rare mismatch in section 4. | Possible wrong output, rarely | Split the output buffer with `chunks_mut` so each thread owns a disjoint slice, then re-run the 70-run mismatch test. |
| 2 | Under a RAM limit, experts are fetched per token inside a prefill chunk, so the same expert can be read, evicted and read again. | Slower prefill under tight caps | Collect the experts a whole chunk needs, fetch each once, pin them until the chunk ends. |
| 3 | A failed step (for example an I/O error mid-token) can leave a session's KV and recurrent state half-updated. | Wrong output after an error | Commit state only after the step succeeds, or reset the session on error. |
| 4 | `CAUTREO_EVICT=dontneed` is only safe when the model is memory-mapped from a file; on a heap copy it discards real data. | Corrupt weights if misused | Refuse the setting (fall back to the default) when the source is not file-backed. |
| 5 | Some `CAUTREO_*` environment flags, including the RAM limit in the per-layer embedding path, are re-read on hot paths. | Small overhead, and a mid-run change is half-applied | Read all flags once into a config struct at model load. |

Other limits that are design gaps rather than bugs: prefill is still slower than llama.cpp, and nothing outside the inference path (the server,
`cautreo-learn`, `cautreo-teach`, the desktop app) was benchmarked here.

## 7. Limits of these results

- One cloud VM, one CPU family (Xeon with AVX-512 and AMX). With AMX turned off on the same VM
  (closer to an AVX-512 laptop), 4B first-turn prefill was about 0.9–1.0x llama.cpp (round 9).
- The Qwen4-35B file is a 1-bit third-party quantization. It shows memory and speed behaviour;
  it does not show answer quality.
- Rounds 5–6 used random weights.
- No ARM, GPU or Windows numbers yet.
- Not measured at all: answer quality on real tasks (section 9 has one needle test, not a quality test),
  power use, and the improved prefill (section 5) against llama.cpp.
- Only 3 to 10 repetitions per test, on a shared VM. Differences under about 15% should be read
  as "about equal".

## 8. Reproducing

Build: `cd rust && cargo build --release -p cautreo-cli`. Run, for example:

```
cautreo-cli run model.gguf --prompt "..." -n 128 --threads 4 --ram-limit 4G
```

`CAUTREO_TIMING=1` prints prefill and decode time as JSON on stderr. The llama.cpp side used
`llama-server` with `cache_prompt: false`, greedy sampling and `ignore_eos`. The memory caps
were Linux cgroup v1 `memory.limit_in_bytes` groups that held both engines in turn.

## 9. Follow-up (13 December 2026): 32k context, parallel requests, shared prompt cache

Setup for everything in this section: 4 vCPU of the same VM, Qwen4-35B-A3B **IQ2_XXS**
(mradermacher i1, 22.75 GB file), a real 6 GB cgroup v1 cap, and the model's page cache evicted
(`posix_fadvise` DONTNEED) before each run so earlier runs could not leak cached pages in.
llama.cpp was commit `6790357`. One run per point, so read the timings as rough.

### 9.1 32k context with QSA sparse attention

The QSA block selector is ported from llama.cpp (`build_qsa_sel`): each full-attention layer
keeps a small indexer key per token and attends to the top 512 pooled blocks of 4 tokens.
Max context is 32768 when the model has an indexer (`CAUTREO_Q4_MAX_CTX` to change it,
`CAUTREO_Q4_DENSE=1` to turn selection off). KV costs about 26.5 KB per token.

Needle test (a code hidden early in a long prompt, asked for at the end):

| Prompt | IQ2_XXS | IQ1_S |
|---|---|---|
| 1.6k tokens | correct, 87 s | partly correct |
| 4k tokens | correct, 231 s | wrong |
| 32k tokens (32,172) | correct, 2265 s (about 38 min, about 14 tok/s); anonymous memory peak 1.43 GB | wrong |

The 1-bit file fails because the model is too weak at that size, not because of the selector:
at 4k the question tokens picked 93% of the needle's blocks, against 52% for random ones.

### 9.2 Parallel requests: memory per request vs llama-server

Cautreo allocates a request's state on demand and frees it when the request ends. llama-server
allocates its whole `-c` pool at start and repacks weights for AMX (about 1 GB anonymous memory).
Per sequence both need the same recurrent state (63 MiB) and per-token KV (20 + 5 KB).

| Engine | Idle anonymous memory | Per extra request | 1 request, 420 tokens | 4 parallel |
|---|---|---|---|---|
| Cautreo | 0.38 GB | about 70–90 MB + 26.5 KB/token | 32 s | 96 s |
| llama-server | 1.86 GB (`-np 4 -c 16384`) to 2.53 GB (`-np 8 -c 32768`) | already reserved | 13 s | 35 s |

So Cautreo uses about 1.5–2 GB less memory at idle, and llama.cpp is about 2.5x faster at prefill
here.

### 9.3 Shared prompt prefix cache in `cautreo-server`

Hybrid models (DeltaNet + attention) cannot rewind their state, so the cache only reuses an
exact token prefix. It keeps copies of the state at message starts (end of the system prompt,
start of the last user message, start of the reply) and the end state of each finished request,
shared by all connections. It evicts end states first, then the least recently used copies.
Budget: `CAUTREO_PREFIX_CACHE_MB` (default 512; `0` turns it off). Responses report
`usage.prompt_tokens_details.cached_tokens`; `/metrics` has `cautreo_prompt_cached_tokens_total`
and `cautreo_prefix_cache_bytes`.

Six chat requests sharing a 1.35k-token system prompt (one first turn, three in parallel, a
second turn, an edited second turn):

| | Cache off | Cache on |
|---|---|---|
| Total time | 464 s | 97 s |
| Parallel requests | about 232 s each | 10–11 s each (1346 tokens reused) |
| Second turn | 78 s | 5.4 s |
| Anonymous memory peak | 0.84 GB | 1.49 GB |

All six replies were identical with and without the cache. The cache only helps when the
client sends the same bytes again: a system prompt that changes (a clock, a counter) misses
every time.

