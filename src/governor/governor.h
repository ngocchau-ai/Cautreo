#ifndef CT_GOVERNOR_H
#define CT_GOVERNOR_H

/*
 * governor.h — Runtime Governor (CAUTREO WP4)
 *
 * Unifies core_map, score_graph, wvs, awm, precision_policy,
 * streamer, hardware into a single Runtime Policy that drives
 * all runtime decisions.
 *
 * Policy dimensions:
 *   - context_budget:          max tokens for context window
 *   - precision_distribution:  Q8/Q4/Q2/Q1/SSD percentages (sum = 100)
 *   - prefetch_aggressiveness: 0.0 (off) – 1.0 (max)
 *   - memory_retention:        0.0 (evict eagerly) – 1.0 (keep everything)
 */

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#include "core_map/core_map.h"
#include "score/score_graph.h"
#include "wvs/wvs.h"
#include "awm/awm.h"
#include "precision_policy/precision_policy.h"
#include "streaming/streaming.h"
#include "hal/hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── Runtime Policy ───────────────────────────────────────────────────── */

typedef struct {
    /* Context budget (tokens) */
    uint32_t context_budget;

    /* Precision distribution — percentages summing to 100 */
    uint8_t  pct_q8;           /* Q8 8-bit (semi-hot) */
    uint8_t  pct_q4;           /* Q4 4-bit (warm) */
    uint8_t  pct_q2;           /* Q2 2-bit (cold) */
    uint8_t  pct_q1;           /* Q1 1-bit (rare) */
    uint8_t  pct_ssd;          /* SSD streamed */

    /* Prefetch aggressiveness: 0.0 – 1.0 */
    float    prefetch_aggressiveness;

    /* Memory retention: 0.0 (evict eagerly) – 1.0 (keep everything) */
    float    memory_retention;
} ct_runtime_policy_t;

/* ── Governor ─────────────────────────────────────────────────────────── */

typedef struct ct_governor_s ct_governor_t;

/* Create governor. All subsystem pointers are borrowed (not owned).
 * Any subsystem may be NULL — the governor will use defaults for it. */
ct_governor_t *ct_governor_create(
    const ct_bootstrap_core_map_t *core_map,
    ct_score_graph_t              *score_graph,
    ct_wvs_t                      *wvs,
    ct_awm_t                      *awm,
    ct_precision_policy_t         *prec_policy,
    ct_streamer_t                 *streamer,
    const ct_hardware_scorecard_t *hw
);

/* Destroy governor (does NOT destroy subsystems). */
void ct_governor_destroy(ct_governor_t *gov);

/* ── Policy computation ───────────────────────────────────────────────── */

/* Recompute the runtime policy from current subsystem state.
 * Returns the computed policy (also cached internally). */
const ct_runtime_policy_t *ct_governor_recompute(ct_governor_t *gov);

/* Get the last computed policy (no recomputation). */
const ct_runtime_policy_t *ct_governor_policy(const ct_governor_t *gov);

/* ── Context budget ───────────────────────────────────────────────────── */

/* Compute context budget from hardware + model metadata. */
uint32_t ct_governor_compute_context_budget(
    const ct_hardware_scorecard_t *hw,
    const ct_core_map_model_t     *model
);

/* ── Precision distribution ───────────────────────────────────────────── */

/* Compute precision distribution from WVS hotness histogram.
 * Writes to pct_q8, pct_q4, pct_q2, pct_q1, pct_ssd (must sum to 100).
 * Returns 0 on success. */
int ct_governor_compute_precision_dist(
    const ct_wvs_t *wvs,
    const ct_hardware_scorecard_t *hw,
    uint8_t *pct_q8, uint8_t *pct_q4,
    uint8_t *pct_q2, uint8_t *pct_q1, uint8_t *pct_ssd
);

/* ── Prefetch aggressiveness ──────────────────────────────────────────── */

/* Compute prefetch aggressiveness from score_graph + streamer stats.
 * Returns 0.0 – 1.0. */
float ct_governor_compute_prefetch(
    const ct_score_graph_t *scores,
    const ct_streamer_t    *streamer,
    const ct_hardware_scorecard_t *hw
);

/* ── Memory retention ─────────────────────────────────────────────────── */

/* Compute memory retention from AWM state + hardware budget.
 * Returns 0.0 – 1.0. */
float ct_governor_compute_retention(
    const ct_awm_t *awm,
    const ct_hardware_scorecard_t *hw
);

/* ── Utilities ────────────────────────────────────────────────────────── */

/* Print policy to stdout (debug). */
void ct_governor_print_policy(const ct_runtime_policy_t *p);

/* Validate policy (percentages sum to 100, values in range). */
bool ct_governor_validate_policy(const ct_runtime_policy_t *p);

#ifdef __cplusplus
}
#endif

#endif /* CT_GOVERNOR_H */
