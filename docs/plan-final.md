# CAUTREO — Final Development Plan

> **Ngày tạo:** 2026-08-10
> **Mục tiêu:** Hợp nhất plan new (tầm nhìn kiến trúc) + implementation thực tế (Codex đã xây) thành một kế hoạch tiếp tục duy nhất.
> **Nguyên tắc:** Không xây lại những gì đã có. Chỉ bổ sung những gì còn thiếu để hoàn thành kiến trúc CAUTREO.

---

## 1. Trạng thái hiện tại

### 1.1. Đã hoàn thành (Phase 1-5 + v2 modules)

| Nhóm | Module | Trạng thái | Ghi chú |
|---|---|---|---|
| **Reasoning Core** | contracts, hypothesis, verification, memory, observer, planner, router, gateway, grassmann, hdc, causal, core | ✅ Production | 13 module WASTE, 37 unit tests |
| **Inference Engine** | engine, gguf, kv_cache, attention, transformer, model | ✅ Production | GGUF v3, lazy tensor, GQA |
| **SSD Streaming** | streaming, distributed | ✅ Production | LRU + prefetch, tensor/pipeline parallelism |
| **Steering/Speculative** | steering, speculative, quant | ✅ Production | Activation editing, draft/verify, Q1-Q8 |
| **Server + Agent** | server, agent | ✅ Production | OpenAI-compat HTTP, multi-turn WASTE agent |
| **Arch Abstraction** | arch (vtable dispatch) | ✅ Production | deepseek4, glm_5_2, kimi_k3, gemma4 backends |
| **Hardware** | hal | ✅ Production | CPU/GPU/SSD detection, strategy suggestion |
| **Weight Intelligence** | wvs, awm, profiler | ✅ Production | Hotness scoring, placement, heatmap |
| **Task Runtime** | task_runtime | ✅ Production | 7-state machine, binary checkpoint, fault injection |
| **Context Chain** | context_chain (planner + runner) | ✅ Production | Progressive multi-chain inference |
| **Context Manager** | context_manager | ✅ Production | Budget-aware truncation, stop matcher |
| **Context Memory** | context_memory | ✅ Production | Cold-log persistence, provenance, TTL |
| **Durable Agent** | durable_agent | ✅ Production | Crash-resumable workflow, fault injection |
| **Precision Policy** | precision_policy | ✅ Production | Observer ring buffer, promote/demote hysteresis |
| **Memory Ledger** | memory_ledger | ✅ Production | Thread-safe budget enforcement |
| **Model Adapter** | model_adapter (remote_text) | ✅ Production | Ollama/OpenAI HTTP bridge |
| **Agent Profile** | agent_profile | ✅ Production | JSON profile, stop matcher |
| **Telemetry** | telemetry | ✅ Production | Benchmark utilities (wall clock, RSS, TPS gate) |

### 1.2. Chưa hoàn thành (còn thiếu)

| Nhóm | Module | Lý do thiếu |
|---|---|---|
| **Bootstrap Core Map** | Chưa có | Cần kết hợp model metadata + calibration + workspace + task |
| **Runtime Score Graph** | Chưa có | Cần score + confidence cho mọi quyết định runtime |
| **Expert Transition Graph** | Chưa có | WVS chỉ track hotness, chưa track expert→expert transitions |
| **Runtime Governor** | Chưa có | Các subsystem hoạt động độc lập, chưa có orchestrator |
| **Adaptation State Machine** | Chưa có | Không có COLD→WARMING→ADAPTED lifecycle |
| **Self-Improvement Loop** | Chưa có | Không có candidate policy → verify → accept/reject |
| **User Preference Modes** | Chưa có | Không có Quality/Balanced/Speed/LowRAM presets |
| **ETUR Metric** | Chưa có | Không có north-star metric |

### 1.3. Nợ kỹ thuật cần dọn dẹp

| Vấn đề | Vị trí | Hành động |
|---|---|---|
| Python CCE PoC chưa xóa | `src/context_chain_engine/cce.py` | Xóa — đã bị thay thế bởi C implementation |
| `ct_context_chain_infer()` là stub | `src/context_chain.c:884` | Xóa hoặc redirect sang `ct_cce_run()` |
| Telemetry chỉ có benchmark | `src/telemetry/` | Mở rộng thành operational metrics |

---

## 2. Sơ đồ kiến trúc mục tiêu

```
                         USER
                           │
                 Goal / Preferences
                           │
                           ▼
                   WORKSPACE SCAN
                           │
                     MODEL INSPECT        ← M1 ✅ đã có
                           │
                           ▼
                  BOOTSTRAP CORE MAP      ← M2 cần xây
                           │
           ┌───────────────┼───────────────┐
           │               │               │
       Model Map      Workload Map     Task Map
           │               │               │
           └───────────────┼───────────────┘
                           ▼
                    RUNTIME GOVERNOR       ← M3 cần xây
                           │
              ┌────────────┴────────────┐
              │                         │
        Agent Selector            Task Planner    ← M4 ✅ đã có
              │                         │
        Agent Compiler            Task Graph
              │                         │
              └────────────┬────────────┘
                           ▼
                    CONTEXT COMPILER      ← M5 ✅ đã có
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
    Memory Map        Evidence Map      Context Map
         │                 │                 │
         └─────────────────┼─────────────────┘
                           ▼
                          LLM
                        (Engine)            ← ✅ đã có
                           │
                         Router
                           │
                           ▼
                     WASTE ENGINE          ← ✅ đã có
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
   Weight Map         Expert Map         Precision Map
   (WVS ✅)           (cần mở rộng)      (precision_policy ✅)
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
                       Stream Map
                       (streaming ✅)
                           │
                           ▼
                    CPU / RAM / SSD
                           │
                           ▼
                       OUTCOME
                       VERIFIER            ← ✅ đã có
                           │
                       TELEMETRY           ← cần mở rộng
                           │
                       SCORE ENGINE        ← M6 cần xây
                           │
                     UPDATE MAPS
                           │
                     ADAPTATION            ← M7 cần xây
                           │
                   SELF-IMPROVEMENT        ← M8 cần xây
```

---

## 3. Kế hoạch triển khai — 8 Work Packages

### WP0 — Dọn dẹp nợ kỹ thuật

**Ưu tiên:** Làm ngay trước khi bắt đầu WP mới.

| # | Hành động | Chi tiết |
|---|---|---|
| 0.1 | Xóa `src/context_chain_engine/` | Python PoC đã bị thay thế bởi `src/context_chain/` (C). Docs ghi "SAI". Xóa hoàn toàn |
| 0.2 | Dọn `ct_context_chain_infer()` | Trong `src/context_chain.c` — hàm stub có TODO comment. Chuyển hướng sang `ct_cce_run()` hoặc xóa |
| 0.3 | Cập nhật Makefile | Đảm bảo build không phụ thuộc file đã xóa |
| 0.4 | Chạy full test suite | Xác nhận không regression sau khi dọn dẹp |

**Đầu ra:** Repo sạch, không có dead code.

---

### WP1 — Bootstrap Core Map

**Milestone tương ứng:** M2 trong plan new
**Ưu tiên:** CAO — nền tảng cho mọi adaptation phía sau
**Nền tảng hiện có:** `model_source` (metadata parsing), `model_adapter` (info struct), `hal` (hardware detection), `wvs` (hotness)

**Mục tiêu:** Tạo một bản đồ thô nhưng hữu ích về model + hardware + workload ngay từ lần chạy đầu tiên, không cần benchmark dài.

**Thành phần:**

#### 1a. Model Core Map
- Parse từ `model_source`: architecture, layers, experts, attention type, context length, tokenizer, quantization
- Tạo struct `ct_core_map_model_t` chứa tất cả thông tin model
- Nguồn: GGUF metadata đã có sẵn trong `model_source`

#### 1b. Hardware Core Map
- Lấy từ `hal`: CPU cores, SIMD level, RAM total/available, SSD type/speed, GPU presence
- Tạo struct `ct_core_map_hardware_t`
- Nguồn: `ct_hal_detect()` đã có sẵn

#### 1c. Small Calibration
- Chạy 5-10 prompt ngắn trên model thực
- Đo: TTFT, tok/s, RAM usage, SSD IO
- Tạo struct `ct_core_map_calibration_t`
- **Không chạy benchmark dài** — chỉ đo lường nhanh để ước tính capability

#### 1d. Workspace Fingerprint
- Quét thư mục hiện tại: file types, language distribution, repo structure
- Tạo struct `ct_core_map_workspace_t`
- Phát hiện: C/Rust/Python/JS, repo-based hay standalone

#### 1e. Bootstrap Orchestrator
- Kết hợp 1a+1b+1c+1d thành `ct_bootstrap_core_map_t`
- Tự động chạy khi khởi động lần đầu
- Persist vào `.cautreo/maps/core/`
- API: `ct_bootstrap_core_map_create()`, `ct_bootstrap_core_map_save()`, `ct_bootstrap_core_map_load()`

**Files mới:**
```
src/core_map/
├── core_map.h          # Public API
├── core_map.c          # Bootstrap orchestrator
├── model_map.c         # Model metadata extraction
├── hardware_map.c      # Hardware integration
├── calibration.c       # Small calibration runner
└── workspace_map.c     # Workspace fingerprint
```

**Tests:** `tests/unit/core_map_test.c` — verify bootstrap từ synthetic model, persist/load, calibration accuracy

**LOC ước tính:** ~800-1200

---

### WP2 — Runtime Score Graph

**Milestone tương ứng:** M7 trong plan new
**Ưu tiên:** CAO — cần cho governor và adaptation
**Nền tảng hiện có:** WASTE verification (confidence trong hypothesis), telemetry (benchmark samples), precision_policy (observer events)

**Mục tiêu:** Mọi quyết định runtime quan trọng đều có score + confidence. Không heuristic rời rạc.

**Thành phần:**

#### 2a. Score Types
```c
typedef enum {
    CT_SCORE_MODEL_CAPABILITY,   // model capability score
    CT_SCORE_AGENT_FIT,          // agent-task compatibility
    CT_SCORE_TASK_PROGRESS,      // task completion likelihood
    CT_SCORE_MEMORY_QUALITY,     // memory retrieval relevance
    CT_SCORE_CONTEXT_EFFICIENCY, // context utilization
    CT_SCORE_PRECISION_FIT,      // precision selection quality
    CT_SCORE_STREAM_EFFICIENCY,  // SSD streaming efficiency
    CT_SCORE_OUTCOME,            // task outcome quality
    CT_SCORE_COUNT,
} ct_score_type_t;

typedef struct {
    ct_score_type_t type;
    float           score;       // 0.0 - 1.0
    float           confidence;  // 0.0 - 1.0 (bằng chứng nhiều hay ít)
    uint64_t        evidence_count;
    uint64_t        last_update_ms;
} ct_score_entry_t;
```

#### 2b. Score Graph
- Maintains scores cho tất cả score types
- Cập nhật từ: task outcomes, memory retrieval, context truncation, precision changes, streaming stats
- Persist cross-session
- API: `ct_score_graph_update()`, `ct_score_graph_get()`, `ct_score_graph_confidence()`

#### 2c. Core Map vs Learned Map separation
- Core Map: prior từ bootstrap (ít evidence)
- Learned Map: evidence thực tế từ runtime
- Blend ratio tự động thay đổi theo confidence: ban đầu 80% Core / 20% Learned → dần đảo ngược

**Files mới:**
```
src/score/
├── score_graph.h       # Public API
├── score_graph.c       # Score graph implementation
└── score_blend.c       # Core/Learned blending
```

**Tests:** `tests/unit/score_graph_test.c`

**LOC ước tính:** ~400-600

---

### WP3 — Expert Transition Graph

**Milestone tương ứng:** M8 (mở rộng) trong plan new
**Ưu tiên:** TRUNG BÌNH — cải thiện prefetch cho MoE models
**Nền tảng hiện có:** WVS (expert hotness), AWM (placement), streaming (SSD cache)

**Mục tiêu:** Theo dõi expert→expert transitions để dự đoán prefetch chính xác hơn.

**Thành phần:**

#### 3a. Transition Tracking
- Khi expert E7 được activate, ghi nhận expert tiếp theo được activate (E12)
- Tạo transition matrix: `E7 → E12: .68, E7 → E4: .17, E7 → E31: .07`
- Lưu trong WVS hoặc module riêng

#### 3b. Predictive Prefetch
- Dựa vào transition graph, prefetch expert tiếp theo trước khi nó được activate
- Kết hợp với WVS hotness để ưu tiên prefetch

#### 3c. Integration với Streaming
- Truyền predicted experts vào streaming engine
- Streaming engine ưu tiên load predicted experts vào cache

**Files mới hoặc mở rộng:**
```
src/wvs/wvs.c           # Mở rộng: thêm transition tracking
hoặc
src/expert_map/
├── expert_map.h        # Transition graph API
└── expert_map.c        # Transition tracking + prediction
```

**Tests:** `tests/unit/expert_map_test.c`

**LOC ước tính:** ~300-500

---

### WP4 — Runtime Governor

**Milestone tương ứng:** M10 trong plan new
**Ưu tiên:** TRUNG BÌNH — kết nối tất cả map thành policy
**Nền tảng hiện có:** WVS, AWM, precision_policy, streaming, hal, core_map (WP1), score_graph (WP2)

**Mục tiêu:** Governor nhận tất cả map và tạo Runtime Policy. Không matmul, không tokenize — chỉ ra quyết định.

**Thành phần:**

#### 4a. Governor Struct
```c
typedef struct {
    ct_core_map_t        *core_map;        // từ WP1
    ct_score_graph_t     *score_graph;     // từ WP2
    ct_wvs_t             *wvs;
    ct_awm_t             *awm;
    ct_precision_policy_t *precision;
    ct_streamer_t        *streamer;
    ct_hardware_scorecard_t *hardware;

    // Current policy
    ct_runtime_policy_t   policy;
} ct_governor_t;
```

#### 4b. Runtime Policy
- Context budget allocation
- Precision distribution (Q8: 7%, Q4: 24%, Q2: 25%, W1: 44%)
- Agent selection recommendation
- Prefetch aggressiveness
- Memory retention policy

#### 4c. Policy Update Loop
- Sau mỗi task completion: cập nhật score graph → recalculate policy
- Khi hardware thay đổi (RAM pressure, thermal): adjust policy
- Khi workload thay đổi: adjust policy

**Files mới:**
```
src/governor/
├── governor.h          # Public API
├── governor.c          # Governor implementation
└── policy.c            # Policy calculation
```

**Tests:** `tests/unit/governor_test.c`

**LOC ước tính:** ~600-900

---

### WP5 — Adaptation State Machine

**Milestone tươngứng:** M11 trong plan new
**Ưu tiên:** THẤP-TRUNG BÌNH — cần governor (WP4) trước
**Nền tảng hiện có:** score_graph (WP2), governor (WP4), WVS, precision_policy

**Mục tiêu:** Runtime tự chuyển trạng thái COLD → WARMING → ADAPTED dựa trên confidence, không hardcode số session.

**Thành phần:**

#### 5a. States
```c
typedef enum {
    CT_ADAPT_COLD,      // Bootstrap core map, low confidence, conservative
    CT_ADAPT_WARMING,   // Collecting outcomes, updating scores, reducing uncertainty
    CT_ADAPT_ADAPTED,   // Smaller context, smaller high-precision set, better prefetch
} ct_adaptation_state_t;
```

#### 5b. Transition Criteria
- COLD → WARMING: confidence > 0.3 trên ít nhất 3 score types
- WARMING → ADAPTED: confidence > 0.7 trên ít nhất 5 score types, convergence detected
- ADAPTED → WARMING: outcome quality giảm liên tục 3 lần

#### 5c. State-Dependent Behavior
- COLD: large safety margin, conservative optimization, default precision
- WARMING: gradually specialize, reduce working set, improve prefetch
- ADAPTED: minimum sufficient context, optimized precision, aggressive prefetch

**Files mới:**
```
src/adaptation/
├── adaptation.h        # Public API
└── adaptation.c        # State machine + transition logic
```

**Tests:** `tests/unit/adaptation_test.c`

**LOC ước tính:** ~300-500

---

### WP6 — Outcome Hooks + Telemetry Expansion

**Milestone tương ứng:** M0 (mở rộng) trong plan new
**Ưu tiên:** TRUNG BÌNH — cần cho self-improvement (WP7)
**Nền tảng hiện có:** telemetry (benchmark), durable_agent (checkpoint), verification (WASTE)

**Mục tiêu:** Mọi task completion đều có outcome verification. Telemetry mở rộng thành operational metrics.

**Thành phần:**

#### 6a. Outcome Verification Hooks
- Thêm vào `durable_agent`: sau mỗi step, verify outcome
- Outcome types: compile success, test pass, benchmark correctness, constraint satisfaction
- Lưu outcome vào score graph (WP2)

#### 6b. Telemetry Expansion
- Per-request timing spans (prefill, decode, total)
- Cache hit/miss counters thực (hiện tại chỉ report "unavailable")
- Memory region usage từ memory_ledger
- Context truncation stats (bao nhiêu message bị drop, bao nhiêu token bị cắt)
- Task completion stats (success rate, retry rate, average duration)

#### 6c. ETUR Metric
```c
typedef struct {
    double verified_task_utility;   // outcome quality
    double cpu_cost;
    double ram_cost;
    double io_cost;
    double token_cost;
    double time_cost;
    double etur;                    // utility / (cpu * ram * io * tokens * time)
} ct_etur_t;
```

**Files mới hoặc mở rộng:**
```
src/telemetry/telemetry.c    # Mở rộng: operational metrics
src/durable_agent/            # Mở rộng: outcome hooks
src/outcome/
├── outcome.h                 # Outcome verification API
└── outcome.c                 # ETUR calculation
```

**Tests:** `tests/unit/outcome_test.c`, mở rộng `telemetry_test.c`

**LOC ước tính:** ~400-600

---

### WP7 — User Preference Modes

**Milestone tương ứng:** plan new §43
**Ưu tiên:** THẤP — cần governor (WP4) trước
**Nền tảng hiện có:** governor (WP4), score_graph (WP2)

**Mục tiêu:** User chọn chế độ đơn giản (Quality/Balanced/Speed/LowRAM), governor tự điều chỉnh tất cả tham số.

**Thành phần:**

#### 7a. Preference Presets
```c
typedef enum {
    CT_PREF_QUALITY,        // max quality, high RAM, slow
    CT_PREF_BALANCED,       // default
    CT_PREF_SPEED,          // max tok/s, may reduce quality
    CT_PREF_LOW_RAM,        // minimum RAM usage
    CT_PREF_LOW_POWER,      // minimum energy
    CT_PREF_LONG_RUNNING,   // optimize for sustained operation
    CT_PREF_PRIVACY_FIRST,  // no external calls, local only
} ct_preference_t;
```

#### 7b. Governor Integration
- Preference → governor policy constraints
- Quality: high precision threshold, large context, deep verification
- Speed: aggressive quantization, smaller context, skip verification
- LowRAM: aggressive eviction, minimal resident weights

**Files mới:**
```
src/preference/
├── preference.h        # Public API
└── preference.c        # Preset definitions + governor binding
```

**Tests:** `tests/unit/preference_test.c`

**LOC ước tính:** ~200-300

---

### WP8 — Controlled Self-Improvement

**Milestone tương ứng:** M12 trong plan new
**Ưu tiên:** THẤP — cần tất cả WP trước
**Nền tảng hiện có:** score_graph (WP2), outcome verification (WP6), adaptation (WP5)

**Mục tiêu:** Runtime tự đề xuất policy mới, verify bằng outcome thực, accept/reject dựa trên evidence.

**Thành phần:**

#### 8a. Candidate Policy Generation
- Khi outcome quality ổn định → đề xuất policy mới (thay đổi precision, context, prefetch)
- Candidate = copy current policy + 1 mutation

#### 8b. A/B Evaluation
- Chạy candidate policy trong N tasks
- So sánh outcome quality với baseline
- Điều kiện accept: Resource Efficiency ↑ AND Outcome Quality >= Baseline

#### 8c. Accept/Reject
- Accept: candidate tốt hơn → replace current policy
- Reject: candidate tệ hơn → revert, tăng cooldown
- Cooldown: không thử lại quá nhanh

**Files mới:**
```
src/self_improve/
├── self_improve.h      # Public API
└── self_improve.c      # Candidate generation + evaluation
```

**Tests:** `tests/unit/self_improve_test.c`

**LOC ước tính:** ~400-600

---

## 4. Thứ tự thực thi

```
WP0 (Dọn dẹp)          ← làm ngay, 1 ngày
 │
 ▼
WP1 (Bootstrap Core Map) ← nền tảng, 3-5 ngày
 │
 ▼
WP2 (Score Graph)        ← cần cho WP4-8, 2-3 ngày
 │
 ├──────────────────┐
 ▼                  ▼
WP3 (Expert Map)   WP6 (Outcome + Telemetry)  ← song song, 2-3 ngày mỗi cái
 │                  │
 └──────────────────┘
          │
          ▼
WP4 (Runtime Governor)   ← kết nối tất cả, 3-5 ngày
          │
          ▼
WP5 (Adaptation)         ← cần governor, 2-3 ngày
          │
          ▼
WP7 (User Preference)    ← cần governor, 1-2 ngày
          │
          ▼
WP8 (Self-Improvement)   ← cuối cùng, 3-5 ngày
```

**Tổng ước tính:** 20-35 ngày làm việc

---

## 5. Nguyên tắc thiết kế (giữ nguyên từ plan new)

1. **Context:** Không dùng context lớn hơn nếu context nhỏ hơn hoàn thành công việc tốt như nhau.
2. **Weights:** Không giữ weight ở precision cao hơn nếu precision thấp hơn vẫn tạo kết quả đúng.
3. **Memory:** Không giữ memory vì nó từng xuất hiện; giữ vì nó có khả năng hữu ích trở lại.
4. **Agent:** Không ép cùng một agent runtime lên mọi model.
5. **Continuity:** Không để model phải dựa vào conversation history để biết nhiệm vụ đang ở đâu.
6. **Learning:** Không coi benchmark tài nguyên là cải thiện nếu kết quả thực tế trở nên tệ hơn.

---

## 6. North-Star Metric: ETUR

```
                 Verified Task Utility
ETUR = ─────────────────────────────────────────
       CPU × RAM × IO × Tokens × Execution Time
```

Mọi optimization phải chứng minh ETUR cải thiện, không chỉ resource metric.

---

## 7. Điều kiện chấp nhận mỗi optimization

Ví dụ: giảm Q4 → Q2:

```
RAM        -18%
SSD IO     -11%
tok/s       +7%

BUT
Task Success  92% → 78%

→ REJECT
```

Ngược lại:

```
RAM        -14%
SSD IO     -17%
tok/s       +3%

Task Success  92% → 92%
Retries       1.7 → 1.4

→ ACCEPT
```

---

## 8. Kết luận

CAUTREO đã có phần "xương sống" vững chắc (58 .c files, 51 .h files, 52 test files). Phần còn thiếu là "bộ não" — Bootstrap Core Map, Score Graph, Governor, Adaptation, Self-Improvement — chính là phần tạo nên giá trị khác biệt so với các inference engine khác.

Kế hoạch này hợp nhất toàn bộ kiến trúc từ plan new với thực tế implementation, giữ nguyên những gì Codex đã xây tốt và chỉ bổ sung những gì còn thiếu.
