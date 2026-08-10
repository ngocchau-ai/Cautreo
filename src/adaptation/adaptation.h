#ifndef CT_ADAPTATION_H
#define CT_ADAPTATION_H

/*
 * adaptation.h — WP5 Adaptation State Machine (CAUTREO)
 *
 * Manages system adaptation lifecycle through three states:
 *   COLD    → chưa có đủ evidence, dùng core priors
 *   WARMING → đang tích lũy evidence, blend core + learned
 *   ADAPTED → fully adapted, chủ yếu dùng learned scores
 *
 * Transitions driven by score_graph confidence:
 *   COLD    → WARMING:  confidence > 0.3 on 3+ score types
 *   WARMING → ADAPTED:  confidence > 0.7 on 5+ score types
 *   ADAPTED → WARMING:  outcome drops 3 consecutive times
 */

#include "../score/score_graph.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── States ───────────────────────────────────────────────────────────── */

typedef enum {
    CT_ADAPT_COLD = 0,
    CT_ADAPT_WARMING,
    CT_ADAPT_ADAPTED,
    CT_ADAPT_STATE_COUNT
} ct_adapt_state_t;

/* ── Adaptation Context ───────────────────────────────────────────────── */

typedef struct ct_adaptation_s ct_adaptation_t;

/* Tạo adaptation context, liên kết với score graph.
 * graph phải tồn tại suốt đời adaptation. */
ct_adaptation_t *ct_adaptation_create(ct_score_graph_t *graph);

/* Giải phóng adaptation context. */
void ct_adaptation_destroy(ct_adaptation_t *adapt);

/* ── State Query ──────────────────────────────────────────────────────── */

/* Lấy trạng thái hiện tại. */
ct_adapt_state_t ct_adaptation_state(const ct_adaptation_t *adapt);

/* Lấy tên trạng thái. */
const char *ct_adaptation_state_name(ct_adapt_state_t state);

/* ── Tick (Evaluate Transitions) ──────────────────────────────────────── */

/* Đánh giá và thực hiện transition nếu thỏa điều kiện.
 * Gọi mỗi cycle / sau khi score graph cập nhật.
 * Returns trạng thái sau khi evaluate. */
ct_adapt_state_t ct_adaptation_tick(ct_adaptation_t *adapt);

/* ── Outcome Recording ────────────────────────────────────────────────── */

/* Ghi nhận kết quả task. Dùng để kiểm tra điều kiện ADAPTED → WARMING.
 * success=true: reset failure streak. success=false: tăng failure count. */
void ct_adaptation_record_outcome(ct_adaptation_t *adapt, bool success);

/* ── Reset ────────────────────────────────────────────────────────────── */

/* Reset về COLD, xóa failure streak. */
void ct_adaptation_reset(ct_adaptation_t *adapt);

/* ── Query ────────────────────────────────────────────────────────────── */

/* Số lần outcome fail liên tiếp. */
uint32_t ct_adaptation_consecutive_failures(const ct_adaptation_t *adapt);

/* Số tick đã chạy. */
uint32_t ct_adaptation_total_ticks(const ct_adaptation_t *adapt);

#ifdef __cplusplus
}
#endif

#endif /* CT_ADAPTATION_H */
