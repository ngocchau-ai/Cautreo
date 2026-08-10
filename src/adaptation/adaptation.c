/*
 * adaptation.c — WP5 Adaptation State Machine implementation
 */

#include "adaptation.h"
#include <stdlib.h>

/* ── Transition thresholds ────────────────────────────────────────────── */

#define COLD_TO_WARMING_CONFIDENCE    0.3f
#define COLD_TO_WARMING_MIN_TYPES     3
#define WARMING_TO_ADAPTED_CONFIDENCE 0.7f
#define WARMING_TO_ADAPTED_MIN_TYPES  5
#define ADAPTED_TO_WARMING_FAILURES   3

/* ── Internal ────────────────────────────────────────────────────────── */

struct ct_adaptation_s {
    ct_score_graph_t *graph;           /* borrowed, not owned */
    ct_adapt_state_t  state;
    uint32_t          consecutive_failures;
    uint32_t          total_ticks;
};

/* ── Create / Destroy ────────────────────────────────────────────────── */

ct_adaptation_t *ct_adaptation_create(ct_score_graph_t *graph) {
    if (!graph) return NULL;

    ct_adaptation_t *a = calloc(1, sizeof(ct_adaptation_t));
    if (!a) return NULL;

    a->graph = graph;
    a->state = CT_ADAPT_COLD;
    a->consecutive_failures = 0;
    a->total_ticks = 0;

    return a;
}

void ct_adaptation_destroy(ct_adaptation_t *adapt) {
    free(adapt);
}

/* ── State Query ──────────────────────────────────────────────────────── */

ct_adapt_state_t ct_adaptation_state(const ct_adaptation_t *adapt) {
    if (!adapt) return CT_ADAPT_COLD;
    return adapt->state;
}

const char *ct_adaptation_state_name(ct_adapt_state_t state) {
    switch (state) {
        case CT_ADAPT_COLD:    return "COLD";
        case CT_ADAPT_WARMING: return "WARMING";
        case CT_ADAPT_ADAPTED: return "ADAPTED";
        default:               return "UNKNOWN";
    }
}

/* ── Tick ─────────────────────────────────────────────────────────────── */

ct_adapt_state_t ct_adaptation_tick(ct_adaptation_t *adapt) {
    if (!adapt || !adapt->graph) return CT_ADAPT_COLD;

    adapt->total_ticks++;

    switch (adapt->state) {
    case CT_ADAPT_COLD:
        if (ct_score_graph_has_minimum_confidence(
                adapt->graph,
                COLD_TO_WARMING_MIN_TYPES,
                COLD_TO_WARMING_CONFIDENCE)) {
            adapt->state = CT_ADAPT_WARMING;
        }
        break;

    case CT_ADAPT_WARMING:
        if (ct_score_graph_has_minimum_confidence(
                adapt->graph,
                WARMING_TO_ADAPTED_MIN_TYPES,
                WARMING_TO_ADAPTED_CONFIDENCE)) {
            adapt->state = CT_ADAPT_ADAPTED;
        }
        break;

    case CT_ADAPT_ADAPTED:
        if (adapt->consecutive_failures >= ADAPTED_TO_WARMING_FAILURES) {
            adapt->state = CT_ADAPT_WARMING;
            adapt->consecutive_failures = 0;
        }
        break;

    default:
        break;
    }

    return adapt->state;
}

/* ── Outcome Recording ────────────────────────────────────────────────── */

void ct_adaptation_record_outcome(ct_adaptation_t *adapt, bool success) {
    if (!adapt) return;

    if (success) {
        adapt->consecutive_failures = 0;
    } else {
        adapt->consecutive_failures++;
    }
}

/* ── Reset ────────────────────────────────────────────────────────────── */

void ct_adaptation_reset(ct_adaptation_t *adapt) {
    if (!adapt) return;

    adapt->state = CT_ADAPT_COLD;
    adapt->consecutive_failures = 0;
    adapt->total_ticks = 0;
}

/* ── Query ────────────────────────────────────────────────────────────── */

uint32_t ct_adaptation_consecutive_failures(const ct_adaptation_t *adapt) {
    if (!adapt) return 0;
    return adapt->consecutive_failures;
}

uint32_t ct_adaptation_total_ticks(const ct_adaptation_t *adapt) {
    if (!adapt) return 0;
    return adapt->total_ticks;
}
