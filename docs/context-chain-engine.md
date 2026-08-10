# Context Chain Engine (CCE) — Module C trong CAUTREO Server

> **Planner status (P0-P1):** `src/context_chain/planner.h` is a pure, typed-message
> planning API. It requires a caller-provided exact token counter and produces one
> provenance/accounting record per input message (`included`, `summarized`, `deferred`,
> or `dropped`). Empty or invalid inputs are explicitly dropped; oversized inputs and
> chain-limit overflow are explicitly deferred. Rendering is bounded and rechecks the
> exact token budget. The planner does not perform inference, and the older
> `ct_context_chain_infer()` function remains an unfinished placeholder.

The engine integration should supply a token-count callback backed by
`ct_engine_tokenize()`. The planner itself intentionally has no dependency on the engine,
agent, server, JSON request format, or model adapter.

`ct_cce_plan_t` borrows the typed-message array, message strings, token callback, and
callback userdata through the final render call. Exact rendered counts are available in
`chain_token_counts`; `planned_tokens` is their aggregate, not the sum of isolated segment
estimates. Provenance IDs that do not fit are rejected rather than truncated. The
`summarized` status is reserved for a later provenance-preserving summarizer and is never
emitted by P0-P1; oversized content is `deferred`.

## Engine-native runner (P2)

`src/context_chain/runner.h` executes an immutable plan directly through `ct_engine_t`.
For every chain it renders canonical text, tokenizes with the active engine/model adapter,
checks `prompt + max_output <= max_context`, generates, detokenizes, and injects the
accumulated ordered outputs into the next chain. After all chains it performs a separate
model generation for final synthesis; returning a synthesis prompt alone is not success.

The runner supports progress callbacks, cooperative cancellation, and an absolute deadline
using a caller-provided clock. Cancellation, deadline, budget, allocation, or model failure
returns an explicit status and an inspectable partial result. Call
`ct_cce_run_result_free()` for both complete and partial results. Callbacks are synchronous
and must not destroy the engine, plan, or result while `ct_cce_run()` is active.

P2 does not provide retries, parallel chain execution, hierarchical reduction when
accumulated state exceeds the context window, or server/agent wiring. Those remain later
integration work. The hermetic runner test uses an in-process scripted model adapter; it
does not use a network endpoint or external model artifact.

## Sai lầm ban đầu

CCE ban đầu được thiết kế như Python middleware giữa Agent và Ollama.
Nhưng CAUTREO đã có server C độc lập với inference pipeline hoàn chỉnh.

```
SAI:   Agent → Python CCE → Ollama API → Model
ĐÚNG:  Agent → CAUTREO Server → CCE (C module) → CAUTREO Engine → Response
```

CCE là một **module C native** chạy bên trong CAUTREO server.
Không cần adapter, không cần Python, không cần Ollama.

## Vị trí trong kiến trúc CAUTREO

```
CAUTREO Server (C, standalone)
├── Core Reasoning
│   ├── contracts, hypothesis, verification...
│   └── [NEW] context_chain  ← CCE ở đây
│
├── Inference Engine
│   ├── engine (vtable dispatch)
│   ├── streaming (SSD expert cache)
│   ├── quant (asymmetric quantization)
│   └── [uses context_chain for progressive inference]
│
└── Server Protocol (MCP / HTTP / stdio)
    └── Agent connects directly to CAUTREO
```

## Luồng dữ liệu mới

```
Agent context (OpenAI format JSON)
  │
  ▼
┌─────────────────────────────────────────────┐
│  ct_context_chain_decompose()               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ segment() │→│ score()  │→│ pack()   │ │
│  │ tách theo │  │ W(s) =   │  │ greedy   │ │
│  │ role/para │  │ α·task + │  │ bin-pack │ │
│  │ boundaries│  │ β·recency│  │ vào chain │ │
│  └──────────┘  └──────────┘  └────┬─────┘ │
└────────────────────────────────────┘        │
  │                                           │
  │  chains[] = [{segments, state_inject}]    │
  │                                           │
  ▼                                           │
┌─────────────────────────────────────────────┐
│  ct_context_chain_infer()                   │
│                                             │
│  for each chain:                            │
│    1. ct_engine_forward(chain_prompt)       │
│       └→ CAUTREO engine xử lý (C native)  │
│    2. ct_context_chain_extract(response)    │
│       └→ Rule-based: entities, facts,      │
│          decisions, open_questions          │
│    3. ct_context_chain_state_merge()        │
│       └→ Accumulate vào ChainState          │
│    4. inject ChainState vào chain tiếp       │
│                                             │
│  Final: ct_context_chain_synthesize()       │
│    └→ Combine all chain outputs + state     │
└─────────────────────────────────────────────┘
  │
  ▼
Final Response
```

## API C

```c
// context_chain.h — Public API

#ifndef CT_CONTEXT_CHAIN_H
#define CT_CONTEXT_CHAIN_H

#include "engine/engine.h"  // ct_engine, ct_token

// ── Types ──────────────────────────────────────────

typedef struct ct_chain_state {
    // Accumulated entities (up to 256)
    struct { char name[64]; char info[128]; } entities[256];
    int entity_count;

    // Accumulated decisions (up to 64)
    char decisions[64][256];
    int decision_count;

    // Accumulated facts (up to 128)
    char facts[128][256];
    int fact_count;

    // Open questions (up to 32)
    char open_questions[32][256];
    int question_count;

    // Chain outputs (up to 16 chains)
    char chain_outputs[16][512];
    int chain_output_count;
} ct_chain_state;

typedef struct ct_context_segment {
    char  id[16];
    char  role[16];       // "system", "user", "assistant", "tool"
    char *content;
    int   content_len;
    int   token_estimate;
    int   position;
    float weight;         // composite score
    char  priority[8];    // "HIGH", "MEDIUM", "LOW", "DEAD"
} ct_context_segment;

typedef struct ct_chain {
    int  id;
    ct_context_segment *segments;
    int  segment_count;
    int  token_estimate;
    char *prompt;         // serialized prompt for engine
    int   prompt_len;
} ct_chain;

typedef struct ct_context_chain_ctx {
    ct_chain       *chains;
    int             chain_count;
    ct_chain_state  state;

    // Config
    int   max_chain_tokens;   // model's context window
    float alpha, beta, gamma, delta, epsilon;  // scoring weights

    // Stats
    int   total_input_tokens;
    int   total_chains;
    float peak_memory_ratio;
} ct_context_chain_ctx;

// ── Lifecycle ──────────────────────────────────────

ct_context_chain_ctx *ct_context_chain_create(int max_chain_tokens);
void ct_context_chain_free(ct_context_chain_ctx *ctx);

// ── Phase 1: Decompose ─────────────────────────────

int ct_context_chain_decompose(
    ct_context_chain_ctx *ctx,
    const char          *json_context,   // OpenAI format JSON array
    int                  json_len,
    const char          *task_prompt,
    int                  task_len
);

// ── Phase 2: Progressive Inference ─────────────────

int ct_context_chain_infer(
    ct_context_chain_ctx *ctx,
    ct_engine           *engine        // CAUTREO engine handle
);

// ── Phase 3: Synthesize ────────────────────────────

int ct_context_chain_synthesize(
    ct_context_chain_ctx *ctx,
    char                *output,
    int                  output_max
);

// ── State Management ───────────────────────────────

void ct_context_chain_state_merge(
    ct_chain_state       *dst,
    const ct_chain_state *src
);

int ct_context_chain_state_serialize(
    const ct_chain_state *state,
    char                *output,
    int                  output_max
);

// ── Scoring ────────────────────────────────────────

float ct_context_chain_score_segment(
    const ct_context_segment *seg,
    const char               *task_prompt,
    int                       total_segments,
    const ct_context_chain_ctx *ctx
);

#endif
```

## Component C cần triển khai

| File | Vai trò | LOC estimate |
|------|---------|-------------|
| `context_chain.h` | Public API header | ~120 |
| `context_chain.c` | Orchestrator: decompose → infer → synthesize | ~400 |
| `chain_scorer.c` | Weight scoring: α·task + β·recency + γ·dep + δ·density | ~250 |
| `chain_segmenter.c` | Parse JSON context → segments by role/paragraph | ~200 |
| `chain_state.c` | ChainState serialize/merge/extract | ~300 |
| `chain_packer.c` | Greedy bin-packing segments into chains | ~150 |
| **Total** | | **~1420** |

## Test plan

```bash
# Unit tests
./test_context_chain          # Core API tests
./test_scorer                 # Scoring correctness
./test_packer                 # Bin-packing edge cases
./test_state                  # State merge + serialize

# Integration test (CAUTREO server)
./test_cce_integration        # Full pipeline: decompose → infer → synthesize
```

## So sánh trước/sau

| | Trước (Python + Ollama) | Sau (C native trong CAUTREO) |
|---|---|---|
| Dependency | Python 3.11, requests, Ollama | Không (self-contained C) |
| Latency overhead | ~50ms (HTTP to Ollama) | ~0ms (in-process) |
| Memory overhead | Python VM (~30MB) + Ollama process | ~0 (chung process) |
| Thread safety | Cần locking | CAUTREO engine đã thread-safe |
| Deployment | 2 process (Python + Ollama) | 1 process (CAUTREO server) |
| Portability | Cần cả Python + Ollama | Chỉ cần CAUTREO binary |
