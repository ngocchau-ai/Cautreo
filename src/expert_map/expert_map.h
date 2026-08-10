#ifndef CT_EXPERT_MAP_H
#define CT_EXPERT_MAP_H

/*
 * expert_map.h — Expert Transition Graph (CAUTREO)
 *
 * Theo dõi expert→expert transitions để dự đoán prefetch chính xác hơn.
 * Khi expert E7 được activate, ghi nhận expert tiếp theo (E12).
 * Tạo transition matrix: E7 → E12: .68, E7 → E4: .17
 *
 * Dùng cho:
 *   - Predictive prefetch (load expert tiếp theo trước khi cần)
 *   - Expert retention (giữ expert có xác suất cao sẽ được dùng)
 *   - Runtime Governor (tối ưu placement dựa trên transition pattern)
 */

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Constants ───────────────────────────────────────────────────────── */

#define CT_EXPERT_MAP_MAX_EXPERTS    256
#define CT_EXPERT_MAP_MAX_TOPK       8    /* top-K transitions per expert */

/* ── Transition Entry ────────────────────────────────────────────────── */

typedef struct {
    uint32_t target_expert;       /* expert ID đích */
    float    probability;         /* xác suất chuyển tiếp (0.0-1.0) */
    uint64_t transition_count;    /* số lần observe transition này */
} ct_expert_transition_t;

/* ── Expert Node ─────────────────────────────────────────────────────── */

typedef struct {
    uint32_t expert_id;
    uint64_t activation_count;    /* tổng số lần expert này được activate */
    uint64_t last_activation_ms;  /* timestamp activate cuối */

    /* Top-K transitions từ expert này */
    ct_expert_transition_t topk[CT_EXPERT_MAP_MAX_TOPK];
    uint32_t               topk_count;
} ct_expert_node_t;

/* ── Expert Map ──────────────────────────────────────────────────────── */

typedef struct ct_expert_map_s ct_expert_map_t;

/* Tạo expert map với số experts tối đa. */
ct_expert_map_t *ct_expert_map_create(uint32_t max_experts);

/* Giải phóng expert map. */
void ct_expert_map_destroy(ct_expert_map_t *map);

/* ── Constants ───────────────────────────────────────────────────────── */

#define CT_EXPERT_NONE  UINT32_MAX  /* sentinel: no previous expert */

/* ── Record Transitions ──────────────────────────────────────────────── */

/* Ghi nhận một expert activation.
 * Tự động tạo node nếu chưa tồn tại.
 * Nếu previous_expert != CT_EXPERT_NONE, ghi nhận transition previous → current.
 * Returns 0 on success. */
int ct_expert_map_record(
    ct_expert_map_t *map,
    uint32_t         current_expert,
    uint32_t         previous_expert   /* CT_EXPERT_NONE nếu không có previous */
);

/* ── Query ───────────────────────────────────────────────────────────── */

/* Lấy node cho một expert. Returns NULL nếu chưa biết. */
const ct_expert_node_t *ct_expert_map_get(
    const ct_expert_map_t *map,
    uint32_t               expert_id
);

/* Lấy top-K predicted experts tiếp theo sau current_expert.
 * Returns số predictions thực tế (0 nếu không có data). */
int ct_expert_map_predict(
    const ct_expert_map_t *map,
    uint32_t               current_expert,
    ct_expert_transition_t *out_predictions,  /* array, caller allocate */
    uint32_t               max_predictions
);

/* Lấy probability của transition from → to.
 * Returns 0.0 nếu chưa observe. */
float ct_expert_map_transition_prob(
    const ct_expert_map_t *map,
    uint32_t               from_expert,
    uint32_t               to_expert
);

/* ── Statistics ──────────────────────────────────────────────────────── */

/* Đếm số experts đã observe. */
uint32_t ct_expert_map_count(const ct_expert_map_t *map);

/* Đếm tổng số transitions đã observe. */
uint64_t ct_expert_map_total_transitions(const ct_expert_map_t *map);

/* ── Persist / Load ──────────────────────────────────────────────────── */

/* Lưu expert map ra file (binary). Returns 0 on success. */
int ct_expert_map_save(const ct_expert_map_t *map, const char *path);

/* Load expert map từ file. Returns NULL on failure. */
ct_expert_map_t *ct_expert_map_load(const char *path);

/* ── Utilities ───────────────────────────────────────────────────────── */

/* In expert map ra stdout (debug). */
void ct_expert_map_print(const ct_expert_map_t *map);

/* Reset tất cả data. */
void ct_expert_map_reset(ct_expert_map_t *map);

#ifdef __cplusplus
}
#endif

#endif /* CT_EXPERT_MAP_H */
