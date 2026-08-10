#ifndef CT_OUTCOME_H
#define CT_OUTCOME_H

/*
 * outcome.h — Outcome Verification + ETUR Metric (CAUTREO)
 *
 * Mọi task completion đều có outcome verification.
 * ETUR = Verified Task Utility / (CPU × RAM × IO × Tokens × Time)
 *
 * Outcome là ground truth quan trọng nhất:
 *   - Không chấp nhận "model nói đã fix" → phải verify bằng build/test
 *   - Không chấp nhận benchmark đẹp nếu outcome tệ hơn
 */

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Outcome Types ───────────────────────────────────────────────────── */

typedef enum {
    CT_OUTCOME_SUCCESS = 0,      /* task hoàn thành thành công */
    CT_OUTCOME_PARTIAL,          /* task hoàn thành một phần */
    CT_OUTCOME_FAILURE,          /* task thất bại */
    CT_OUTCOME_SKIPPED,          /* task bị bỏ qua */
    CT_OUTCOME_COUNT,
} ct_outcome_status_t;

typedef enum {
    CT_VERIFY_NONE = 0,          /* chưa verify */
    CT_VERIFY_COMPILE,           /* compile success */
    CT_VERIFY_TEST,              /* test pass */
    CT_VERIFY_BENCHMARK,         /* benchmark correctness */
    CT_VERIFY_CONSTRAINT,        /* constraint satisfaction */
    CT_VERIFY_MANUAL,            /* manual verification */
    CT_VERIFY_COUNT,
} ct_verify_method_t;

/* ── Outcome Record ──────────────────────────────────────────────────── */

typedef struct {
    /* Task identity */
    char     task_id[64];
    char     task_type[32];       /* "coding", "research", "general" */

    /* Outcome */
    ct_outcome_status_t  status;
    ct_verify_method_t   verify_method;
    float                quality;         /* 0.0-1.0 */
    float                confidence;      /* 0.0-1.0 */

    /* Resource usage */
    double   cpu_seconds;
    uint64_t ram_peak_bytes;
    uint64_t ssd_read_bytes;
    uint64_t tokens_prompt;
    uint64_t tokens_generated;
    double   wall_time_seconds;

    /* Context */
    uint32_t retry_count;
    uint32_t context_truncated_messages;
    uint32_t context_truncated_tokens;

    /* Timestamp */
    uint64_t timestamp_ms;
} ct_outcome_record_t;

/* ── ETUR ────────────────────────────────────────────────────────────── */

typedef struct {
    double verified_task_utility;   /* outcome quality × confidence */
    double cpu_cost;
    double ram_cost;
    double io_cost;
    double token_cost;
    double time_cost;
    double etur;                    /* utility / (cpu * ram * io * tokens * time) */
} ct_etur_t;

/* ── Outcome Tracker ─────────────────────────────────────────────────── */

typedef struct ct_outcome_tracker_s ct_outcome_tracker_t;

/* Tạo outcome tracker. */
ct_outcome_tracker_t *ct_outcome_tracker_create(uint32_t max_records);

/* Giải phóng tracker. */
void ct_outcome_tracker_destroy(ct_outcome_tracker_t *tracker);

/* ── Record Outcome ──────────────────────────────────────────────────── */

/* Ghi nhận một task outcome.
 * Tự động tính ETUR.
 * Returns 0 on success. */
int ct_outcome_record(
    ct_outcome_tracker_t     *tracker,
    const ct_outcome_record_t *record
);

/* ── Query ───────────────────────────────────────────────────────────── */

/* Lấy record theo index. Returns NULL nếu out of range. */
const ct_outcome_record_t *ct_outcome_get(
    const ct_outcome_tracker_t *tracker,
    uint32_t                    index
);

/* Đếm số records. */
uint32_t ct_outcome_count(const ct_outcome_tracker_t *tracker);

/* Tính ETUR cho record gần nhất. */
ct_etur_t ct_outcome_calc_etur(const ct_outcome_record_t *record);

/* Tính average quality của N record gần nhất. */
float ct_outcome_avg_quality(
    const ct_outcome_tracker_t *tracker,
    uint32_t                    n
);

/* Tính success rate (0.0-1.0). */
float ct_outcome_success_rate(const ct_outcome_tracker_t *tracker);

/* Tính average retry count. */
float ct_outcome_avg_retries(const ct_outcome_tracker_t *tracker);

/* ── Utilities ───────────────────────────────────────────────────────── */

/* Lấy tên outcome status. */
const char *ct_outcome_status_name(ct_outcome_status_t status);

/* Lấy tên verify method. */
const char *ct_verify_method_name(ct_verify_method_t method);

/* In outcome tracker ra stdout (debug). */
void ct_outcome_print(const ct_outcome_tracker_t *tracker);

/* Reset tracker. */
void ct_outcome_reset(ct_outcome_tracker_t *tracker);

#ifdef __cplusplus
}
#endif

#endif /* CT_OUTCOME_H */
