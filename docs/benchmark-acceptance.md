# Real-model benchmark acceptance

`bench_real_gate` requires an explicitly supplied GGUF model and has no synthetic fallback.
Synthetic benchmarks are diagnostics and cannot satisfy a real-model throughput gate.

```sh
./build/bench/bench_real_gate.exe --model model.gguf --prompt "Hello" --gen-tokens 32 \
  --required-tps 15 --warmup 1 --runs 5 --threads 8 --p10-tps 12
```

It writes one `cautreo.benchmark.v2` JSON manifest. Release mode requires at least one warmup
and five measured runs. Exit `0` means all samples are valid and the median plus any configured
P10/worst-case policies pass. Percentiles are calculated from per-run decode TPS using linear
interpolation; decode duration comes from the monotonic engine clock. The manifest records the
model path and streaming FNV-1a identity hash calculated before and after the run, thread
count, RAM/hardware metadata, warm/cold classification, per-run values, and whether cache
counters are actually available. A changed/unreadable model hash or missing architecture/
quantization metadata invalidates the release result.

Warmup heats model/weight caches. The KV session is reset after warmup and between measured
runs, so repeated prompts do not accumulate prior token positions. Samples are labeled
`weight_cache_warm_kv_reset_each_run`. Cache counters currently report unavailable because
the engine exposes configuration state but does not yet update hit/miss counters; zeroes must
not be presented as observed cache behavior.

`--smoke --runs 1` preserves a single-run diagnostic path, but emits
`mode: smoke_non_release` and cannot be treated as release evidence. Exit `0` means a valid sample meeting the
gate; `1` a valid sample below it; `2` invalid CLI; `3` load failure; `4` generation or
measurement failure. Record model checksum/quantization, commit, hardware, RAM/storage,
threads, prompt/context, generation count, temperature, and cache state. Use at least five
runs and report median plus p95 inter-token latency before a production claim. Initial JSON
separates prefill/decode wall time and reports process RSS plus available cache counters;
inter-token percentiles are not yet implemented.

## Provider orchestration boundary

Deployment orchestration is API-first: `mimo`, `fpt`, then `agentroute`; `ollama` is only a
fallback/smoke provider. Endpoints and credentials must come only from explicit configuration
or documented environment-variable names. A localhost proxy must not be used to infer or
rename the upstream provider. JSON output must record the explicit provider and a non-secret
endpoint identity, while never printing or persisting API keys.

The model-runtime gate in this work package accepts only `--provider local`; it will never
fall back to a hosted provider because network/provider latency would invalidate direct engine
runtime comparisons. API-provider availability and latency require a separate benchmark
schema with provider, retry, queue, network, and server-reported inference timing fields.

AgentRoute orchestration must use a finite retry limit, exponential backoff with jitter, and
a circuit breaker. Provider retries, queue time, and network time must be reported separately
from model prefill/decode. A provider failure may produce a separate availability result, but
must never silently substitute another provider into the same benchmark sample.
