/*
 * outcome.c — Outcome Verification + ETUR Metric implementation
 */

#include "outcome.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ── Internal ────────────────────────────────────────────────────────── */

struct ct_outcome_tracker_s {
    ct_outcome_record_t *records;
    uint32_t             max_records;
    uint32_t             count;
    uint32_t             head;      /* circular buffer */
};

/* ── Helpers ─────────────────────────────────────────────────────────── */

static uint64_t now_ms(void) {
    return (uint64_t)time(NULL) * 1000;
}

/* ── Create / Destroy ────────────────────────────────────────────────── */

ct_outcome_tracker_t *ct_outcome_tracker_create(uint32_t max_records) {
    if (max_records == 0) max_records = 1000;

    ct_outcome_tracker_t *t = calloc(1, sizeof(ct_outcome_tracker_t));
    if (!t) return NULL;

    t->records = calloc(max_records, sizeof(ct_outcome_record_t));
    if (!t->records) {
        free(t);
        return NULL;
    }

    t->max_records = max_records;
    t->count = 0;
    t->head = 0;

    return t;
}

void ct_outcome_tracker_destroy(ct_outcome_tracker_t *tracker) {
    if (!tracker) return;
    free(tracker->records);
    free(tracker);
}

/* ── Record ──────────────────────────────────────────────────────────── */

int ct_outcome_record(
    ct_outcome_tracker_t     *tracker,
    const ct_outcome_record_t *record
) {
    if (!tracker || !record) return -1;

    /* Copy record */
    uint32_t idx = tracker->head;
    tracker->records[idx] = *record;
    tracker->records[idx].timestamp_ms = now_ms();

    /* Advance circular buffer */
    tracker->head = (tracker->head + 1) % tracker->max_records;
    if (tracker->count < tracker->max_records) {
        tracker->count++;
    }

    return 0;
}

/* ── Query ───────────────────────────────────────────────────────────── */

const ct_outcome_record_t *ct_outcome_get(
    const ct_outcome_tracker_t *tracker,
    uint32_t                    index
) {
    if (!tracker || index >= tracker->count) return NULL;

    /* Convert logical index to physical index (circular buffer) */
    uint32_t phys;
    if (tracker->count < tracker->max_records) {
        phys = index;
    } else {
        phys = (tracker->head + index) % tracker->max_records;
    }

    return &tracker->records[phys];
}

uint32_t ct_outcome_count(const ct_outcome_tracker_t *tracker) {
    return tracker ? tracker->count : 0;
}

/* ── ETUR Calculation ────────────────────────────────────────────────── */

ct_etur_t ct_outcome_calc_etur(const ct_outcome_record_t *record) {
    ct_etur_t etur = {0};
    if (!record) return etur;

    /* Verified Task Utility = quality × confidence */
    etur.verified_task_utility = (double)record->quality * (double)record->confidence;

    /* Resource costs (normalize to avoid division by zero) */
    etur.cpu_cost  = record->cpu_seconds > 0 ? record->cpu_seconds : 0.001;
    etur.ram_cost  = record->ram_peak_bytes > 0 ? (double)record->ram_peak_bytes / (1024.0*1024.0*1024.0) : 0.001;
    etur.io_cost   = record->ssd_read_bytes > 0 ? (double)record->ssd_read_bytes / (1024.0*1024.0) : 0.001;
    etur.token_cost = (record->tokens_prompt + record->tokens_generated) > 0 ?
                      (double)(record->tokens_prompt + record->tokens_generated) : 1.0;
    etur.time_cost = record->wall_time_seconds > 0 ? record->wall_time_seconds : 0.001;

    /* ETUR = utility / (cpu × ram × io × tokens × time) */
    double denominator = etur.cpu_cost * etur.ram_cost * etur.io_cost *
                         (etur.token_cost / 1000.0) * etur.time_cost;

    if (denominator > 0) {
        etur.etur = etur.verified_task_utility / denominator;
    } else {
        etur.etur = 0;
    }

    return etur;
}

/* ── Aggregate ───────────────────────────────────────────────────────── */

float ct_outcome_avg_quality(
    const ct_outcome_tracker_t *tracker,
    uint32_t                    n
) {
    if (!tracker || tracker->count == 0) return 0.0f;

    if (n > tracker->count) n = tracker->count;

    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        const ct_outcome_record_t *r = ct_outcome_get(tracker, tracker->count - 1 - i);
        if (r) sum += r->quality;
    }

    return sum / (float)n;
}

float ct_outcome_success_rate(const ct_outcome_tracker_t *tracker) {
    if (!tracker || tracker->count == 0) return 0.0f;

    uint32_t success = 0;
    for (uint32_t i = 0; i < tracker->count; i++) {
        const ct_outcome_record_t *r = ct_outcome_get(tracker, i);
        if (r && r->status == CT_OUTCOME_SUCCESS) success++;
    }

    return (float)success / (float)tracker->count;
}

float ct_outcome_avg_retries(const ct_outcome_tracker_t *tracker) {
    if (!tracker || tracker->count == 0) return 0.0f;

    uint32_t total = 0;
    for (uint32_t i = 0; i < tracker->count; i++) {
        const ct_outcome_record_t *r = ct_outcome_get(tracker, i);
        if (r) total += r->retry_count;
    }

    return (float)total / (float)tracker->count;
}

/* ── Utilities ───────────────────────────────────────────────────────── */

const char *ct_outcome_status_name(ct_outcome_status_t status) {
    switch (status) {
        case CT_OUTCOME_SUCCESS:  return "success";
        case CT_OUTCOME_PARTIAL:  return "partial";
        case CT_OUTCOME_FAILURE:  return "failure";
        case CT_OUTCOME_SKIPPED:  return "skipped";
        default:                  return "unknown";
    }
}

const char *ct_verify_method_name(ct_verify_method_t method) {
    switch (method) {
        case CT_VERIFY_NONE:      return "none";
        case CT_VERIFY_COMPILE:   return "compile";
        case CT_VERIFY_TEST:      return "test";
        case CT_VERIFY_BENCHMARK: return "benchmark";
        case CT_VERIFY_CONSTRAINT: return "constraint";
        case CT_VERIFY_MANUAL:    return "manual";
        default:                  return "unknown";
    }
}

void ct_outcome_print(const ct_outcome_tracker_t *tracker) {
    if (!tracker) {
        printf("(null outcome tracker)\n");
        return;
    }

    printf("╔══════════════════════════════════════════════╗\n");
    printf("║         CAUTREO — Outcome Tracker           ║\n");
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║ Records: %u / %u\n", tracker->count, tracker->max_records);
    printf("║ Success rate: %.1f%%\n", ct_outcome_success_rate(tracker) * 100);
    printf("║ Avg quality: %.3f\n", ct_outcome_avg_quality(tracker, tracker->count));
    printf("║ Avg retries: %.1f\n", ct_outcome_avg_retries(tracker));
    printf("║\n");

    /* Show last 5 records */
    uint32_t show = tracker->count < 5 ? tracker->count : 5;
    for (uint32_t i = 0; i < show; i++) {
        const ct_outcome_record_t *r = ct_outcome_get(tracker, tracker->count - 1 - i);
        if (r) {
            ct_etur_t etur = ct_outcome_calc_etur(r);
            printf("║ [%s] %s  quality=%.2f  etur=%.6f\n",
                   ct_outcome_status_name(r->status),
                   r->task_id[0] ? r->task_id : "(no id)",
                   r->quality,
                   etur.etur);
        }
    }

    printf("╚══════════════════════════════════════════════╝\n");
}

void ct_outcome_reset(ct_outcome_tracker_t *tracker) {
    if (!tracker) return;
    memset(tracker->records, 0, tracker->max_records * sizeof(ct_outcome_record_t));
    tracker->count = 0;
    tracker->head = 0;
}
