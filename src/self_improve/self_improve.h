#ifndef CT_SELF_IMPROVE_H
#define CT_SELF_IMPROVE_H

/*
 * self_improve.h — WP8 Controlled Self-Improvement (CAUTREO)
 *
 * Evolutionary mutation engine: propose small behavioral mutations (precision,
 * context window, prefetch strategy, verification depth), trial them against
 * live outcome data, and accept/reject based on quality + success-rate gates.
 *
 * Safety: never mutate faster than CT_SI_COOLDOWN_S seconds apart.
 */

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#include "outcome/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── Constants ─────────────────────────────────────────────────────────── */

#define CT_SI_COOLDOWN_S          60     /* minimum seconds between mutations */
#define CT_SI_ACCEPT_SR_THRESHOLD  0.0f  /* success_rate >= baseline */
#define CT_SI_ACCEPT_Q_FACTOR      0.95f /* quality >= baseline * 0.95 */
#define CT_SI_REJECT_Q_FACTOR      0.90f /* quality < baseline * 0.90 → reject */
#define CT_SI_MAX_CANDIDATES       16
#define CT_SI_DEFAULT_TRIALS       5

/* ── Mutation Types ────────────────────────────────────────────────────── */

typedef enum {
    CT_MUTATE_PRECISION    = 0,   /* adjust quantization / precision level */
    CT_MUTATE_CONTEXT      = 1,   /* adjust context window size */
    CT_MUTATE_PREFETCH     = 2,   /* adjust prefetch / speculative look-ahead */
    CT_MUTATE_VERIFICATION = 3,   /* adjust verification depth */
    CT_MUTATE_COUNT,
} ct_mutation_type_t;

/* ── Candidate Status ──────────────────────────────────────────────────── */

typedef enum {
    CT_CANDIDATE_PROPOSED  = 0,   /* freshly created, not yet trialed */
    CT_CANDIDATE_TRIALING  = 1,   /* trials in progress */
    CT_CANDIDATE_ACCEPTED  = 2,   /* passed quality gates → promote */
    CT_CANDIDATE_REJECTED  = 3,   /* failed quality gates → discard */
} ct_candidate_status_t;

/* ── Mutation Candidate ────────────────────────────────────────────────── */

typedef struct {
    uint32_t               id;
    ct_mutation_type_t     mutation_type;

    /* Numeric parameter being mutated (interpretation depends on type). */
    float                  param_value;
    float                  param_delta;   /* signed change from baseline */

    /* Trial statistics — updated by ct_si_record_trial(). */
    uint32_t               trial_count;
    uint32_t               success_count;
    float                  avg_quality_delta; /* avg (mutated_quality - baseline_quality) */

    /* Gate outcome. */
    ct_candidate_status_t  status;

    /* Timestamps (epoch seconds). */
    uint64_t               created_at;
    uint64_t               decided_at;    /* 0 while undecided */
} ct_si_candidate_t;

/* ── Self-Improvement Engine ───────────────────────────────────────────── */

typedef struct ct_si_engine_s ct_si_engine_t;

/* Create a self-improvement engine.
 * - outcome_tracker: shared outcome tracker (not owned; caller keeps it alive).
 * - baseline_quality: quality score the current config achieves (0.0-1.0).
 * - baseline_success_rate: success rate of current config (0.0-1.0).
 * - required_trials: how many trials per candidate before decision (default 5). */
ct_si_engine_t *ct_si_create(
    ct_outcome_tracker_t *outcome_tracker,
    float                 baseline_quality,
    float                 baseline_success_rate,
    uint32_t              required_trials
);

/* Destroy engine. */
void ct_si_destroy(ct_si_engine_t *engine);

/* ── Propose ───────────────────────────────────────────────────────────── */

/* Propose a new mutation candidate.  Returns the candidate ID (>= 0) or
 * negative on error.  Enforces cooldown. */
int ct_si_propose(
    ct_si_engine_t    *engine,
    ct_mutation_type_t type,
    float              param_value,
    float              param_delta
);

/* ── Trial Recording ───────────────────────────────────────────────────── */

/* Record one trial outcome for a candidate.
 * - quality: observed quality with this mutation (0.0-1.0).
 * - success: whether this trial succeeded.
 * Automatically transitions candidate to ACCEPTED / REJECTED when enough
 * trials have been collected. */
int ct_si_record_trial(
    ct_si_engine_t *engine,
    uint32_t        candidate_id,
    float           quality,
    bool            success
);

/* ── Query ─────────────────────────────────────────────────────────────── */

/* Get candidate by ID. Returns NULL if not found. */
const ct_si_candidate_t *ct_si_get_candidate(
    const ct_si_engine_t *engine,
    uint32_t              candidate_id
);

/* Get number of candidates in all states. */
uint32_t ct_si_candidate_count(const ct_si_engine_t *engine);

/* Get number of accepted candidates. */
uint32_t ct_si_accepted_count(const ct_si_engine_t *engine);

/* Get number of rejected candidates. */
uint32_t ct_si_rejected_count(const ct_si_engine_t *engine);

/* Get the most recently accepted candidate, or NULL. */
const ct_si_candidate_t *ct_si_last_accepted(const ct_si_engine_t *engine);

/* Update baseline values (e.g. after promoting a mutation). */
void ct_si_update_baseline(
    ct_si_engine_t *engine,
    float           new_quality,
    float           new_success_rate
);

/* Get seconds remaining in cooldown, or 0 if ready. */
uint32_t ct_si_cooldown_remaining(const ct_si_engine_t *engine);

/* ── Utilities ─────────────────────────────────────────────────────────── */

const char *ct_mutation_type_name(ct_mutation_type_t type);
const char *ct_candidate_status_name(ct_candidate_status_t status);

/* Print engine state to stdout (debug). */
void ct_si_print(const ct_si_engine_t *engine);

/* Reset engine (clear all candidates, keep baselines). */
void ct_si_reset(ct_si_engine_t *engine);

/* Reset cooldown timer (e.g. after config change). */
void ct_si_reset_cooldown(ct_si_engine_t *engine);

#ifdef __cplusplus
}
#endif

#endif /* CT_SELF_IMPROVE_H */
