#ifndef CT_CORE_MAP_H
#define CT_CORE_MAP_H

/*
 * core_map.h — Bootstrap Core Map (CAUTREO)
 *
 * Tạo bản đồ thô nhưng hữu ích về model + hardware + workload + task
 * ngay từ lần chạy đầu tiên. Không cần benchmark dài.
 *
 * Nguồn dữ liệu:
 *   - Model metadata (từ model_source / GGUF)
 *   - Hardware scorecard (từ HAL)
 *   - Small calibration (5-10 prompt ngắn)
 *   - Workspace fingerprint (quét thư mục)
 *
 * Bootstrap Core Map là nền tảng cho:
 *   - Runtime Score Graph
 *   - Runtime Governor
 *   - Adaptation State Machine
 */

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Model Core Map ──────────────────────────────────────────────────── */

typedef struct {
    char    architecture[64];     /* "deepseek4", "gemma4", "llama", etc. */
    bool    is_moe;               /* MoE model? */
    uint32_t n_layers;            /* số transformer layers */
    uint32_t n_experts;           /* tổng experts (0 nếu dense) */
    uint32_t n_active_experts;    /* experts được activate mỗi token */
    uint32_t n_heads;             /* query heads */
    uint32_t n_kv_heads;          /* KV heads (GQA) */
    uint32_t embedding_dim;       /* embedding dimension */
    uint32_t ffn_dim;             /* FFN intermediate dimension */
    uint32_t context_length;      /* max context window */
    uint32_t vocab_size;          /* vocabulary size */
    char    tokenizer_type[32];   /* "sentencepiece", "bpe" */
    char    quantization[16];     /* "Q4_K_M", "FP16", etc. */
    uint64_t model_size_bytes;    /* tổng kích thước model */
    uint64_t n_params;            /* tổng số tham số */
} ct_core_map_model_t;

/* ── Hardware Core Map ───────────────────────────────────────────────── */

typedef struct {
    /* CPU */
    uint32_t cpu_cores_physical;
    uint32_t cpu_cores_logical;
    char     cpu_simd[16];        /* "AVX2", "AVX-512", "NEON" */
    double   cpu_ghz;

    /* RAM */
    uint64_t ram_total_bytes;
    uint64_t ram_avail_bytes;
    uint64_t ram_model_budget;

    /* GPU */
    bool     gpu_present;
    char     gpu_type[16];        /* "CUDA", "Metal", "ROCm", "None" */
    uint64_t gpu_vram_bytes;

    /* SSD */
    char     ssd_type[16];        /* "NVMe", "SATA", "USB", "HDD" */
    double   ssd_read_mbps;
    double   ssd_read_iops;

    /* Strategy */
    char     suggested_strategy[16]; /* "resident", "stream", "offload" */
} ct_core_map_hardware_t;

/* ── Calibration Results ─────────────────────────────────────────────── */

typedef struct {
    double   ttft_ms;             /* time to first token (ms) */
    double   tok_per_sec;         /* decode throughput */
    uint64_t ram_used_bytes;      /* RAM usage during inference */
    uint64_t ssd_read_bytes;      /* SSD IO during inference */
    double   prefill_tps;         /* prefill tokens/sec */
    uint32_t n_samples;           /* số calibration samples đã chạy */
    bool     valid;               /* calibration thành công? */
} ct_core_map_calibration_t;

/* ── Workspace Fingerprint ───────────────────────────────────────────── */

typedef enum {
    CT_WORKLOAD_UNKNOWN = 0,
    CT_WORKLOAD_SYSTEMS_CODING,   /* C, Rust, low-level */
    CT_WORKLOAD_WEB_CODING,       /* JS, TS, Python, HTML */
    CT_WORKLOAD_RESEARCH,         /* reading, summarizing */
    CT_WORKLOAD_GENERAL,          /* mixed */
    CT_WORKLOAD_COUNT,
} ct_workload_type_t;

typedef struct {
    ct_workload_type_t primary_workload;
    float   workload_confidence;  /* 0.0 - 1.0 */
    char    primary_language[32]; /* "C", "Rust", "Python", etc. */
    bool    is_repo_based;        /* có .git không? */
    uint32_t file_count;          /* số files trong workspace */
    uint64_t total_size_bytes;    /* tổng kích thước workspace */
} ct_core_map_workspace_t;

/* ── Bootstrap Core Map (tổng hợp) ───────────────────────────────────── */

typedef struct {
    ct_core_map_model_t      model;
    ct_core_map_hardware_t   hardware;
    ct_core_map_calibration_t calibration;
    ct_core_map_workspace_t  workspace;

    uint64_t created_at_ms;       /* timestamp tạo */
    uint64_t fingerprint;         /* hash của model + hardware + workspace */
    bool     valid;               /* tất cả component hợp lệ? */
} ct_bootstrap_core_map_t;

/* ── API ─────────────────────────────────────────────────────────────── */

/* Tạo Bootstrap Core Map từ model metadata + hardware + calibration.
 * Model info được cung cấp bởi caller (từ model_source).
 * Hardware tự detect từ HAL.
 * Calibration chạy 5-10 prompt ngắn nếu engine khả dụng.
 * Workspace quét thư mục hiện tại.
 *
 * Returns NULL on failure. Caller phải gọi ct_core_map_destroy(). */
ct_bootstrap_core_map_t *ct_core_map_create(
    const char *model_path,       /* đường dẫn đến model file */
    const char *workspace_path,   /* đường dẫn đến workspace (NULL = cwd) */
    void       *engine            /* ct_engine* nếu có (cho calibration), NULL nếu không */
);

/* Tạo core map từ các component riêng lẻ (cho testing). */
ct_bootstrap_core_map_t *ct_core_map_create_from(
    const ct_core_map_model_t      *model,
    const ct_core_map_hardware_t   *hardware,
    const ct_core_map_calibration_t *calibration,
    const ct_core_map_workspace_t  *workspace
);

/* Giải phóng core map. */
void ct_core_map_destroy(ct_bootstrap_core_map_t *map);

/* ── Persist / Load ──────────────────────────────────────────────────── */

/* Lưu core map ra file (binary). Returns 0 on success. */
int ct_core_map_save(const ct_bootstrap_core_map_t *map, const char *path);

/* Load core map từ file. Returns NULL on failure. */
ct_bootstrap_core_map_t *ct_core_map_load(const char *path);

/* ── Utilities ───────────────────────────────────────────────────────── */

/* Tính fingerprint từ model + hardware + workspace. */
uint64_t ct_core_map_fingerprint(
    const ct_core_map_model_t    *model,
    const ct_core_map_hardware_t *hardware,
    const ct_core_map_workspace_t *workspace
);

/* In core map ra stdout (debug). */
void ct_core_map_print(const ct_bootstrap_core_map_t *map);

/* Lấy tên workload type. */
const char *ct_workload_type_name(ct_workload_type_t type);

#ifdef __cplusplus
}
#endif

#endif /* CT_CORE_MAP_H */
