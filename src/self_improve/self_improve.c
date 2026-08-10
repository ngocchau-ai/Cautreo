/*
 * self_improve.c — WP8 Controlled Self-Improvement implementation
 */

#include "self_improve.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ── Internal ──────────────────────────────────────────────────────────── */

struct ct_si_engine_s {
    ct_outcome_tracker_t *outcome_tracker;   /* shared, not owned */
    float                 baseline_quality;
    float                 baseline_success_rate;
    uint32_t              required_trials;

    ct_si_candidate_t     candidates[CT_SI_MAX_CANDIDATES];
    uint32_t              candidate_count;
    uint32_t              next_id;

    uint64_t              last_mutation_ts;  /* epoch seconds */
};

/* ── Helpers ───────────────────────────────────────────────────────────── */

static uint64_t now_sec(void) {
    return (uint64_t)time(NULL);
}

/* ── Create / Destroy ──────────────────────────────────────────────────── */

ct_si_engine_t *ct_si_create(
    ct_outcome_tracker_t *outcome_tracker,
    float                 baseline_quality,
    float                 baseline_success_rate,
    uint32_t              required_trials
) {
    ct_si_engine_t *e = calloc(1, sizeof(ct_si_engine_t));
    if (!e) return NULL;

    e->outcome_tracker      = outcome_tracker;
    e->baseline_quality     = baseline_quality;
    e->baseline_success_rate = baseline_success_rate;
    e->required_trials      = required_trials > 0 ? required_trials : CT_SI_DEFAULT_TRIALS;
    e->candidate_count      = 0;
    e->next_id              = 1;
    e->last_mutation_ts     = 0;

    return e;
}

void ct_si_destroy(ct_si_engine_t *engine) {
    free(engine);
}

/* ── Propose ───────────────────────────────────────────────────────────── */

int ct_si_propose(
    ct_si_engine_t    *engine,
    ct_mutation_type_t type,
    float              param_value,
    float              param_delta
) {
    if (!engine) return -1;
    if (type >= CT_MUTATE_COUNT) return -1;

    /* Enforce cooldown. */
    uint64_t now = now_sec();
    if (engine->last_mutation_ts > 0) {
        uint64_t elapsed = now - engine->last_mutation_ts;
        if (elapsed < CT_SI_COOLDOWN_S) {
            return -1;  /* still in cooldown */
        }
    }

    if (engine->candidate_count >= CT_SI_MAX_CANDIDATES) return -1;

    ct_si_candidate_t *c = &engine->candidates[engine->candidate_count];
    c->id                = engine->next_id++;
    c->mutation_type     = type;
    c->param_value       = param_value;
    c->param_delta       = param_delta;
    c->trial_count       = 0;
    c->success_count     = 0;
    c->avg_quality_delta = 0.0f;
    c->status            = CT_CANDIDATE_PROPOSED;
    c->created_at        = now;
    c->decided_at        = 0;

    engine->candidate_count++;
    engine->last_mutation_ts = now;

    return (int)c->id;
}

/* ── Evaluate (internal) ───────────────────────────────────────────────── */

static void ct_si_evaluate(ct_si_engine_t *engine, ct_si_candidate_t *c) {
    if (c->trial_count < engine->required_trials) return;

    float success_rate = (float)c->success_count / (float)c->trial_count;
    float quality      = engine->baseline_quality + c->avg_quality_delta;

    /* Accept: success_rate >= baseline AND quality >= baseline * 0.95 */
    if (success_rate >= engine->baseline_success_rate &&
        quality >= engine->baseline_quality * CT_SI_ACCEPT_Q_FACTOR) {
        c->status     = CT_CANDIDATE_ACCEPTED;
        c->decided_at = now_sec();
        return;
    }

    /* Reject: quality < baseline * 0.90 */
    if (quality < engine->baseline_quality * CT_SI_REJECT_Q_FACTOR) {
        c->status     = CT_CANDIDATE_REJECTED;
        c->decided_at = now_sec();
        return;
    }

    /* Edge case: enough trials but in the dead zone (>= 0.90 but < 0.95
     * with insufficient success rate). Conservative: reject. */
    c->status     = CT_CANDIDATE_REJECTED;
    c->decided_at = now_sec();
}

/* ── Trial Recording ───────────────────────────────────────────────────── */

int ct_si_record_trial(
    ct_si_engine_t *engine,
    uint32_t        candidate_id,
    float           quality,
    bool            success
) {
    if (!engine) return -1;

    ct_si_candidate_t *c = NULL;
    for (uint32_t i = 0; i < engine->candidate_count; i++) {
        if (engine->candidates[i].id == candidate_id) {
            c = &engine->candidates[i];
            break;
        }
    }
    if (!c) return -1;
    if (c->status != CT_CANDIDATE_PROPOSED && c->status != CT_CANDIDATE_TRIALING)
        return -1;  /* already decided */

    c->status = CT_CANDIDATE_TRIALING;

    /* Update running average of quality delta. */
    float delta = quality - engine->baseline_quality;
    float n     = (float)c->trial_count;
    c->avg_quality_delta = (c->avg_quality_delta * n + delta) / (n + 1.0f);

    c->trial_count++;
    if (success) c->success_count++;

    /* Check if we have enough trials to decide. */
    ct_si_evaluate(engine, c);

    return 0;
}

/* ── Query ─────────────────────────────────────────────────────────────── */

const ct_si_candidate_t *ct_si_get_candidate(
    const ct_si_engine_t *engine,
    uint32_t              candidate_id
) {
    if (!engine) return NULL;
    for (uint32_t i = 0; i < engine->candidate_count; i++) {
        if (engine->candidates[i].id == candidate_id)
            return &engine->candidates[i];
    }
    return NULL;
}

uint32_t ct_si_candidate_count(const ct_si_engine_t *engine) {
    return engine ? engine->candidate_count : 0;
}

uint32_t ct_si_accepted_count(const ct_si_engine_t *engine) {
    if (!engine) return 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < engine->candidate_count; i++) {
        if (engine->candidates[i].status == CT_CANDIDATE_ACCEPTED) n++;
    }
    return n;
}

uint32_t ct_si_rejected_count(const ct_si_engine_t *engine) {
    if (!engine) return 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < engine->candidate_count; i++) {
        if (engine->candidates[i].status == CT_CANDIDATE_REJECTED) n++;
    }
    return n;
}

const ct_si_candidate_t *ct_si_last_accepted(const ct_si_engine_t *engine) {
    if (!engine) return NULL;
    const ct_si_candidate_t *found = NULL;
    for (uint32_t i = 0; i < engine->candidate_count; i++) {
        if (engine->candidates[i].status == CT_CANDIDATE_ACCEPTED)
            found = &engine->candidates[i];
    }
    return found;
}

void ct_si_update_baseline(
    ct_si_engine_t *engine,
    float           new_quality,
    float           new_success_rate
) {
    if (!engine) return;
    engine->baseline_quality      = new_quality;
    engine->baseline_success_rate = new_success_rate;
}

uint32_t ct_si_cooldown_remaining(const ct_si_engine_t *engine) {
    if (!engine || engine->last_mutation_ts == 0) return 0;
    uint64_t now     = now_sec();
    uint64_t elapsed = now - engine->last_mutation_ts;
    if (elapsed >= CT_SI_COOLDOWN_S) return 0;
    return (uint32_t)(CT_SI_COOLDOWN_S - elapsed);
}

/* ── Utilities ─────────────────────────────────────────────────────────── */

const char *ct_mutation_type_name(ct_mutation_type_t type) {
    switch (type) {
        case CT_MUTATE_PRECISION:    return "precision";
        case CT_MUTATE_CONTEXT:      return "context";
        case CT_MUTATE_PREFETCH:     return "prefetch";
        case CT_MUTATE_VERIFICATION: return "verification";
        default:                     return "unknown";
    }
}

const char *ct_candidate_status_name(ct_candidate_status_t status) {
    switch (status) {
        case CT_CANDIDATE_PROPOSED:  return "proposed";
        case CT_CANDIDATE_TRIALING:  return "trialing";
        case CT_CANDIDATE_ACCEPTED:  return "accepted";
        case CT_CANDIDATE_REJECTED:  return "rejected";
        default:                     return "unknown";
    }
}

void ct_si_print(const ct_si_engine_t *engine) {
    if (!engine) {
        printf("(null self-improve engine)\n");
        return;
    }

    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║       CAUTREO — Self-Improvement Engine             ║\n");
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║ Baseline: quality=%.3f  success_rate=%.1f%%\n",
           engine->baseline_quality, engine->baseline_success_rate * 100.0f);
    printf("║ Required trials: %u\n", engine->required_trials);
    printf("║ Candidates: %u total, %u accepted, %u rejected\n",
           engine->candidate_count,
           ct_si_accepted_count(engine),
           ct_si_rejected_count(engine));
    printf("║ Cooldown remaining: %us\n", ct_si_cooldown_remaining(engine));
    printf("║\n");

    for (uint32_t i = 0; i < engine->candidate_count; i++) {
        const ct_si_candidate_t *c = &engine->candidates[i];
        printf("║ [%u] %s %s  param=%.3f delta=%+.3f  trials=%u/%u  sr=%.0f%%  status=%s\n",
               c->id,
               ct_mutation_type_name(c->mutation_type),
               "",
               c->param_value,
               c->param_delta,
               c->success_count,
               c->trial_count,
               c->trial_count > 0 ? (100.0f * (float)c->success_count / (float)c->trial_count) : 0.0f,
               ct_candidate_status_name(c->status));
    }

    printf("╚══════════════════════════════════════════════════════╝\n");
}

void ct_si_reset(ct_si_engine_t *engine) {
    if (!engine) return;
    engine->candidate_count  = 0;
    engine->next_id          = 1;
    engine->last_mutation_ts = 0;
    memset(engine->candidates, 0, sizeof(engine->candidates));
}

void ct_si_reset_cooldown(ct_si_engine_t *engine) {
    if (!engine) return;
    engine->last_mutation_ts = 0;
}
