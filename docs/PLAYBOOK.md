# Field playbook: what to do when it happens

Living document. Each entry is a situation seen in real use, how to recognise it, the fix that fits
Cautreo, and how to verify the fix. Add an entry when a new situation is solved; keep entries short.

First version 2026-12-07 (WS0). Source of the field cases: a private port of a 35B MoE model
(256 experts, top-8, 40 layers, mixed 3/4/8-bit GGUF) on a 6-core AVX-512 laptop with 24 GB RAM.
Numbers taken from that port are labelled [FIELD]: measured there, no JSON in `bench/results/` here,
so treat them as [HYPOTHESIS] until re-measured in this repo. Other labels follow `AGENTS.md` rule 4.

Tóm tắt (VI): sổ tay xử lý tình huống thực tế. Bốn nhóm: (1) parity trượt vì tham chiếu nhiễu,
(2) decode chậm, (3) RAM tăng khi nạp trọng số, (4) job dài bị treo hoặc vượt RAM. Nguyên tắc chung:
mọi giới hạn lấy theo thiết bị, không ghi cứng trong mã (mục 0).

## 0. Rule for every limit: per device, never hard-coded

Owner decision 2026-12-07: limits must adapt to the device so code is not edited per machine.
A RAM cap such as "6 GB" is a property of one workstation on one day, not of Cautreo.

Resolution order (first wins): CLI flag, `CAUTREO_*` environment variable, device profile file
(`CAUTREO_DEVICE=path/to/device.toml`), auto-detect.

| Key | Meaning | Auto-detect [DESIGN] |
|---|---|---|
| `threads` | compute threads | physical cores |
| `job_workers` | independent sequences run side by side | = `threads` |
| `ram_private_max` | cap on private memory of the process tree | 50% of physical RAM |
| `working_set_max` | cap including mmap pages | min(free RAM at start - `reserve`, 75% of physical) |
| `reserve` | RAM left for everything else | 3 GB |
| `prefill_batch` | tokens per GEMM block | from L2 size: L2 / (2 x hidden x 4 B), max 64 |
| `prefetch` | prefetch expert pages after routing | on when the OS supports it |
| `kernel` | `auto`, `avx512`, `avx2`, `scalar` | CPU feature detection |
| `activation` | `f32` or `q16` (no `q8`, see 1.3) | `f32` |

Start-up checks (fail with a clear message, never run slowly in silence):
- `working_set_max` >= always-hot bytes of the model (computed from the model manifest) + 1 GB;
- `ram_private_max` >= `job_workers` x per-sequence state (computed from the model config);
  otherwise lower `job_workers` and log it.

Every result JSON records the resolved values and where each came from.

Verify:
- same binary, two profiles: logs show both sets, the RAM cap follows the profile;
- logits SHA-256 over 64 tokens identical between the two profiles (limits change speed only);
- a gate scan finds no literal caps (`6GB`, `num_threads(6)`, ...) in `crates/` or `tools/`.

## 1. Parity against llama.cpp fails although the code looks right

### 1.1 Recognise
- Per-layer relative L2 against llama.cpp is 0.5-2% already at layer 0 and grows with depth
  (cosine about 0.98 at the last hidden state) [FIELD].
- An independent f64 computation on the same quantized weights agrees with our engine to about 1e-6
  [FIELD].
- The error is unstructured (looks like noise), not concentrated in one tensor or one head.

### 1.2 Cause
llama.cpp quantizes the input vector to 8 bits before each quantized matrix product (blocks of 32
for Q8_0 weights, blocks of 256 for K-quant and IQ weights). Uniform quantization noise is
step/sqrt(12) with step = max/127: about 0.5% for blocks of 32 and 1-2% for blocks of 256 with
heavy-tailed activations, which matches the field numbers. llama.cpp is therefore a noisy reference,
not an exact one.

### 1.3 Decision (owner, 2026-12-07)
- Cautreo keeps **f32 activations** as the default. Once decode is memory-bandwidth bound, 8-bit
  activations do not read fewer weight bytes, so they are not faster, and their noise adds to the
  compression noise that goal A is trying to remove.
- `q16` activations (int16, `pmaddwd`) are allowed for backends without a 16-entry float lookup
  (AVX2, NEON), expected error about 5e-5 [HYPOTHESIS]; build them only if a measurement shows the
  f32 path is compute-bound on that device.
- `q8` activations are not offered on the serving path.

### 1.4 How to measure correctly (three separate questions)
1. **Implementation fidelity** (main gate): engine vs an independent f64 reference (numpy on
   dequantized weights) at a small fixed set of positions (20 is enough). Proposed thresholds
   [DESIGN]: KL <= 1e-3, top-1 identical, hidden relative L2 <= 1e-3 at every layer.
2. **Ecosystem cross-check** (catches spec misreadings such as a norm offset or a head ordering):
   report three edges, KL(f64 || ours), KL(f64 || llama.cpp), KL(llama.cpp || ours). Pass when ours
   is closer to f64 than llama.cpp is, and KL(llama.cpp || ours) <= 2 x KL(f64 || llama.cpp).
   A real spec bug is structured and many times above that noise floor.
3. **Compression loss** (what users feel): packed model vs the BF16 or 8/16-bit teacher: KL, top-1,
   task score. This belongs to the quant/learn work streams, not to the engine.

Rules: thresholds are registered before the run; when a gate fails, report it as is and never tune
code to match a reference. `cautreo-cli parity` should grow the three-edge report (task for WS1/WS3).

Verify the playbook entry itself: on one model <= 8B, the f64 reference at layer 0 agrees with the
scalar backend to <= 1e-6 relative, and llama.cpp shows the predicted 0.5-2% gap.

## 2. Decode is far slower than llama.cpp on the same machine

### 2.1 Checklist, most common cause first
1. **Single-threaded decode.** Parallelism over tokens does nothing when T = 1. In the field case
   this alone explained 0.8-1 tok/s against 7.4 tok/s for llama.cpp [FIELD]. Cautreo's
   `cautreo-kernels::parallel` already splits rows and is bit-identical for any thread count
   [IMPLEMENTED]; check that every call site on the decode path uses it: matvec, each selected expert,
   and the output head (often the largest single matrix).
2. **Scalar work per quantization group.** Decoding an f16 scale, a division and a format `match`
   for every 32 weights costs more than the multiply-adds. Decode scales with vector instructions
   (`vcvtph2ps`), build the row's scale array before the inner loop.
3. **One accumulator.** A single FMA chain is limited by FMA latency; use 4 independent accumulators.
   This changes summation order (about 1e-6 relative), so it needs the tolerance test against scalar.
4. **Allocation or map lookups per call.** Resolve tensor slices once at load.
5. **Prefill re-reads each matrix once per token.** Block it: for each tile of weight rows loop over
   the T input vectors (bit-identical per (row, token) pair).

### 2.2 Know the ceiling before optimising
Decode streams a fixed number of weight bytes per token. Ceiling = B / bytes_per_token, where B is
the measured read bandwidth with `threads` threads. The speed gate is >= 85% of that ceiling.
- Compute bytes_per_token from the manifest (always-read tensors + top-k experts + output head).
  Field case: about 3.0 GB/token, of which 62% was 8-bit attention weights, 18% experts, 17% output
  head [FIELD]. So look at where the bytes are before choosing which kernel to tune.
- Measure B with a read-only sum over a 2 GB buffer at 1, half and all physical cores (median of 5).
- If tok/s with all cores < 1.6 x tok/s with half the cores, you are bandwidth-bound: stop tuning
  compute, the only lever left is fewer bytes per token (lower bit width, under the accuracy gate).

### 2.3 A long evaluation is needed now and decode is still slow
Run **one sequence per worker** instead of batching all sequences in one forward pass:
- no change to the forward code, results bit-identical to the sequential run by construction;
- memory = `job_workers` x per-sequence state, not N x state (field case: 85 sequences at once would
  have needed about 6.4 GB of state, 6 workers needed about 0.5 GB [FIELD]);
- write one JSONL line per finished item so a killed run resumes.
Expected gain: close to the thread count until bandwidth saturates [HYPOTHESIS].

Verify: 3 items run with 1 worker and with N workers give identical token sequences; record
aggregate tok/s; pick the worker count from the measurement and store it in the device profile.

## 3. RAM grows by gigabytes when the model loads

### 3.1 Recognise
Private bytes jump at load although the file is mmapped. Field case: llama.cpp's load-time CPU repack
took 6.9 GB private; 1.3 GB with `--no-repack` [FIELD].

### 3.2 Rule
**Repack once at conversion time; the on-disk layout is the kernel layout.** Kernels read the mapping
directly, one contiguous slice per expert. No load-time copy of quantized tensors. Small raw tensors
(norms, routers) may be copied; budget them (field case about 0.15 GB [FIELD]).

### 3.3 Make mmap fast and bounded
1. **The pager only advises.** Compute always reads the same mapping; policy issues prefetch and
   release hints. Then "pager on" equals "pager off" bit for bit by construction (matches the
   `cautreo-pager` rule: policy changes what is resident, never the logits).
2. **Prefetch after routing.** The router runs before the expert FFN: as soon as the top-k indices are
   known, issue one batched prefetch for their slices (`PrefetchVirtualMemory` on Windows,
   `madvise(MADV_WILLNEED)` on Linux; declare the call directly, no new dependency). Without it a cold
   expert arrives through many small synchronous page faults.
3. **Prefetch for the next token by heat** using the EMA policy already in `cautreo-pager`. Advice
   only, so a wrong guess costs time, never correctness.
4. **Cap the working set from the device profile** (section 0). Never set it below the always-hot
   bytes of the model or every token soft-faults hundreds of thousands of pages.

Verify:
- peak private memory of a decode run <= raw-tensor budget + state (target <= 0.5 GB for the field
  model);
- logits SHA-256 identical with prefetch on and off;
- cold cache: p95 token time drops >= 30% with prefetch on, hard page faults drop accordingly;
- with the working-set cap active, warm tok/s loses <= 10%.

## 4. A long job hangs, outlives its runner, or overshoots RAM

### 4.1 Hang with flat CPU and empty stderr (Windows PowerShell 5.1)
Cause: calling a native exe with `& exe ... 2>> file` (or `2>&1`) under
`$ErrorActionPreference = 'Stop'`. PowerShell wraps stderr lines as error records, the pipeline stops
on the first one, nobody drains the pipe and the child blocks on a full pipe buffer (mechanism
inferred from the symptoms). Reproduced in the field: old style hung with 0 bytes of stderr, new
style finished with 3000 stderr lines [FIELD].

Fix: start children as processes with file redirection (`Start-Process -RedirectStandardOutput/
-RedirectStandardError`, or `std::process::Command` with `Stdio::from(File)`), never through a
PowerShell pipeline. In PS 5.1 read `$p.Handle` right after `Start-Process -PassThru`, or `ExitCode`
comes back empty. Keep `.ps1` files ASCII-only (non-BOM UTF-8 is misread).

### 4.2 Requirements for any long-job runner
| Need | Mechanism | Verify |
|---|---|---|
| Hard timeout per step | kill the whole process tree | planted sleeper is killed, no child left |
| RAM cap that cannot be overshot | Windows Job Object `JOB_OBJECT_LIMIT_JOB_MEMORY` (cgroup v2 `memory.max` on Linux), value from the device profile; polling every few seconds is too late and misses grandchildren | a test program allocating cap + 1 GB (itself and via a grandchild) is refused at the cap |
| No orphans when the runner dies | Job Object `KILL_ON_JOB_CLOSE` (cgroup kill on Linux) | kill the runner: children gone within 2 s |
| Visible liveness | heartbeat file with step name, elapsed time, child CPU seconds, private GB | stuck child shows flat CPU in the heartbeat |
| Resumable | per-item output + done markers | kill mid-run, rerun, no item recomputed |
| Machine lock that cannot go stale | lease with heartbeat: holder pid + process start time + heartbeat every 60 s; stale when the heartbeat is older than 3 min or the pid is gone; eta is information only | kill the holder: another job gets the lock within 3 min; a live job past its eta is not evicted |

Target [DESIGN]: one `cautreo job run` command implementing this table on Windows and Linux, so long
runs do not depend on a shell version. Until it exists, scripts must follow 4.1 and the table.

Gate scan (add to `tools/gate.sh`): reject `& <exe> ... 2>` on native commands and non-ASCII bytes in
`*.ps1`. Verify by planting an old-style script: the scan must catch it.

## Adding an entry
Situation, how to recognise it (with a number), cause, fix that fits Cautreo, verification that can be
run. Label every number. If the fix needs a contract change, open a `contract:` PR and link it here.
