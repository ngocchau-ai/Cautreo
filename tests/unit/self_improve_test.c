/*
 * self_improve_test.c — Unit tests for WP8 Controlled Self-Improvement
 */

#include "../../src/self_improve/self_improve.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)

/* Helper: build a default engine with baseline quality=0.8, success_rate=0.7 */
static ct_si_engine_t *make_engine(void) {
    return ct_si_create(NULL, 0.8f, 0.7f, 5);
}

int main(void) {
    printf("=== WP8 Self-Improvement Unit Tests ===\n\n");

    int npass = 0, nfail = 0;

    /* ── Test 1: Create / Destroy ───────────────────────────────────────── */
    printf("[Test 1] Create / Destroy\n");
    {
        ct_si_engine_t *e = make_engine();
        assert(e != NULL);
        PASS("create returns non-NULL");

        assert(ct_si_candidate_count(e) == 0);
        PASS("empty after create");

        ct_si_destroy(e);
        PASS("destroy does not crash");
    }

    /* ── Test 2: Propose mutation ───────────────────────────────────────── */
    printf("\n[Test 2] Propose mutation\n");
    {
        ct_si_engine_t *e = make_engine();

        int id = ct_si_propose(e, CT_MUTATE_PRECISION, 4.0f, 0.5f);
        assert(id > 0);
        PASS("propose returns positive id");

        assert(ct_si_candidate_count(e) == 1);
        PASS("candidate count = 1");

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c != NULL);
        PASS("get_candidate returns non-NULL");

        assert(c->mutation_type == CT_MUTATE_PRECISION);
        PASS("mutation type is PRECISION");

        assert(c->status == CT_CANDIDATE_PROPOSED);
        PASS("initial status is PROPOSED");

        assert(c->trial_count == 0);
        PASS("trial_count starts at 0");

        ct_si_destroy(e);
    }

    /* ── Test 3: All mutation types ─────────────────────────────────────── */
    printf("\n[Test 3] All mutation types\n");
    {
        ct_si_engine_t *e = make_engine();

        int id1 = ct_si_propose(e, CT_MUTATE_PRECISION,    1.0f, 0.1f);
        ct_si_reset_cooldown(e);
        int id2 = ct_si_propose(e, CT_MUTATE_CONTEXT,      2048.0f, 512.0f);
        ct_si_reset_cooldown(e);
        int id3 = ct_si_propose(e, CT_MUTATE_PREFETCH,     8.0f, 2.0f);
        ct_si_reset_cooldown(e);
        int id4 = ct_si_propose(e, CT_MUTATE_VERIFICATION, 3.0f, 1.0f);

        assert(id1 > 0 && id2 > 0 && id3 > 0 && id4 > 0);
        PASS("all 4 mutation types propose successfully");

        ct_si_destroy(e);
    }

    /* ── Test 4: Mutation type names ────────────────────────────────────── */
    printf("\n[Test 4] Mutation type names\n");
    {
        assert(strcmp(ct_mutation_type_name(CT_MUTATE_PRECISION), "precision") == 0);
        PASS("PRECISION name");

        assert(strcmp(ct_mutation_type_name(CT_MUTATE_CONTEXT), "context") == 0);
        PASS("CONTEXT name");

        assert(strcmp(ct_mutation_type_name(CT_MUTATE_PREFETCH), "prefetch") == 0);
        PASS("PREFETCH name");

        assert(strcmp(ct_mutation_type_name(CT_MUTATE_VERIFICATION), "verification") == 0);
        PASS("VERIFICATION name");
    }

    /* ── Test 5: Candidate status names ─────────────────────────────────── */
    printf("\n[Test 5] Candidate status names\n");
    {
        assert(strcmp(ct_candidate_status_name(CT_CANDIDATE_PROPOSED), "proposed") == 0);
        PASS("PROPOSED name");

        assert(strcmp(ct_candidate_status_name(CT_CANDIDATE_TRIALING), "trialing") == 0);
        PASS("TRIALING name");

        assert(strcmp(ct_candidate_status_name(CT_CANDIDATE_ACCEPTED), "accepted") == 0);
        PASS("ACCEPTED name");

        assert(strcmp(ct_candidate_status_name(CT_CANDIDATE_REJECTED), "rejected") == 0);
        PASS("REJECTED name");
    }

    /* ── Test 6: Record trials → ACCEPT (good quality, good success rate) ── */
    printf("\n[Test 6] Accept candidate (high quality, high success)\n");
    {
        ct_si_engine_t *e = make_engine();  /* baseline q=0.8, sr=0.7 */

        int id = ct_si_propose(e, CT_MUTATE_PRECISION, 4.0f, 0.5f);
        assert(id > 0);

        /* 5 trials: all success, quality 0.82 (delta +0.02) */
        for (int i = 0; i < 5; i++) {
            int rc = ct_si_record_trial(e, (uint32_t)id, 0.82f, true);
            assert(rc == 0);
        }

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_ACCEPTED);
        PASS("accepted: sr=100% >= 70%, quality=0.82 >= 0.8*0.95=0.76");

        assert(c->trial_count == 5);
        PASS("trial_count = 5");

        assert(c->success_count == 5);
        PASS("success_count = 5");

        ct_si_destroy(e);
    }

    /* ── Test 7: Record trials → REJECT (low quality) ───────────────────── */
    printf("\n[Test 7] Reject candidate (low quality)\n");
    {
        ct_si_engine_t *e = make_engine();  /* baseline q=0.8, sr=0.7 */

        int id = ct_si_propose(e, CT_MUTATE_CONTEXT, 2048.0f, 512.0f);
        assert(id > 0);

        /* 5 trials: all success, but quality 0.68 (delta -0.12) */
        for (int i = 0; i < 5; i++) {
            int rc = ct_si_record_trial(e, (uint32_t)id, 0.68f, true);
            assert(rc == 0);
        }

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_REJECTED);
        PASS("rejected: quality=0.68 < 0.8*0.90=0.72");

        ct_si_destroy(e);
    }

    /* ── Test 8: Record trials → REJECT (low success rate) ──────────────── */
    printf("\n[Test 8] Reject candidate (low success rate)\n");
    {
        ct_si_engine_t *e = make_engine();  /* baseline q=0.8, sr=0.7 */

        int id = ct_si_propose(e, CT_MUTATE_PREFETCH, 8.0f, 2.0f);
        assert(id > 0);

        /* 5 trials: quality OK (0.80) but only 2/5 success (sr=0.4 < 0.7) */
        ct_si_record_trial(e, (uint32_t)id, 0.80f, true);
        ct_si_record_trial(e, (uint32_t)id, 0.80f, false);
        ct_si_record_trial(e, (uint32_t)id, 0.80f, true);
        ct_si_record_trial(e, (uint32_t)id, 0.80f, false);
        ct_si_record_trial(e, (uint32_t)id, 0.80f, false);

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_REJECTED);
        PASS("rejected: success_rate=40% < baseline 70%");

        ct_si_destroy(e);
    }

    /* ── Test 9: Cooldown enforcement ───────────────────────────────────── */
    printf("\n[Test 9] Cooldown enforcement\n");
    {
        ct_si_engine_t *e = make_engine();

        int id1 = ct_si_propose(e, CT_MUTATE_PRECISION, 1.0f, 0.1f);
        assert(id1 > 0);
        PASS("first propose succeeds");

        /* Second propose should fail (within 60s cooldown). */
        int id2 = ct_si_propose(e, CT_MUTATE_CONTEXT, 1024.0f, 256.0f);
        assert(id2 < 0);
        PASS("second propose blocked by cooldown");

        uint32_t remaining = ct_si_cooldown_remaining(e);
        assert(remaining > 0 && remaining <= CT_SI_COOLDOWN_S);
        PASS("cooldown_remaining > 0");

        ct_si_destroy(e);
    }

    /* ── Test 10: Pending (mid-trial) state ─────────────────────────────── */
    printf("\n[Test 10] Trialing (mid-trial) state\n");
    {
        ct_si_engine_t *e = make_engine();

        int id = ct_si_propose(e, CT_MUTATE_VERIFICATION, 3.0f, 1.0f);
        assert(id > 0);

        /* 3 of 5 required trials */
        ct_si_record_trial(e, (uint32_t)id, 0.82f, true);
        ct_si_record_trial(e, (uint32_t)id, 0.81f, true);
        ct_si_record_trial(e, (uint32_t)id, 0.79f, true);

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_TRIALING);
        PASS("status = TRIALING after 3/5 trials");

        assert(c->trial_count == 3);
        PASS("trial_count = 3");

        assert(c->success_count == 3);
        PASS("success_count = 3");

        ct_si_destroy(e);
    }

    /* ── Test 11: Accepted / Rejected counts ────────────────────────────── */
    printf("\n[Test 11] Accepted / Rejected counts\n");
    {
        ct_si_engine_t *e = make_engine();

        /* Candidate A: accept (good quality + success) */
        int idA = ct_si_propose(e, CT_MUTATE_PRECISION, 1.0f, 0.1f);
        for (int i = 0; i < 5; i++)
            ct_si_record_trial(e, (uint32_t)idA, 0.82f, true);

        ct_si_reset_cooldown(e);

        /* Candidate B: reject (low quality) */
        int idB = ct_si_propose(e, CT_MUTATE_CONTEXT, 512.0f, -256.0f);
        for (int i = 0; i < 5; i++)
            ct_si_record_trial(e, (uint32_t)idB, 0.60f, true);

        assert(ct_si_accepted_count(e) == 1);
        PASS("accepted_count = 1");

        assert(ct_si_rejected_count(e) == 1);
        PASS("rejected_count = 1");

        const ct_si_candidate_t *last = ct_si_last_accepted(e);
        assert(last != NULL && last->id == (uint32_t)idA);
        PASS("last_accepted is candidate A");

        ct_si_destroy(e);
    }

    /* ── Test 12: Update baseline ───────────────────────────────────────── */
    printf("\n[Test 12] Update baseline\n");
    {
        ct_si_engine_t *e = make_engine();

        ct_si_update_baseline(e, 0.9f, 0.85f);

        /* Now propose with tighter baseline. Accept if quality >= 0.9*0.95=0.855 */
        int id = ct_si_propose(e, CT_MUTATE_PRECISION, 2.0f, 0.2f);
        for (int i = 0; i < 5; i++)
            ct_si_record_trial(e, (uint32_t)id, 0.88f, true);

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_ACCEPTED);
        PASS("accepted under updated baseline (0.88 >= 0.855)");

        ct_si_destroy(e);
    }

    /* ── Test 13: Record trial on invalid candidate ─────────────────────── */
    printf("\n[Test 13] Invalid candidate ID\n");
    {
        ct_si_engine_t *e = make_engine();

        int rc = ct_si_record_trial(e, 999, 0.8f, true);
        assert(rc == -1);
        PASS("record_trial returns -1 for unknown ID");

        assert(ct_si_get_candidate(e, 999) == NULL);
        PASS("get_candidate returns NULL for unknown ID");

        ct_si_destroy(e);
    }

    /* ── Test 14: Cannot record trial on already-decided candidate ──────── */
    printf("\n[Test 14] Cannot trial decided candidate\n");
    {
        ct_si_engine_t *e = make_engine();

        int id = ct_si_propose(e, CT_MUTATE_PRECISION, 1.0f, 0.1f);
        for (int i = 0; i < 5; i++)
            ct_si_record_trial(e, (uint32_t)id, 0.82f, true);

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_ACCEPTED);

        int rc = ct_si_record_trial(e, (uint32_t)id, 0.50f, false);
        assert(rc == -1);
        PASS("record_trial returns -1 for accepted candidate");

        ct_si_destroy(e);
    }

    /* ── Test 15: Dead-zone rejection (quality 0.72-0.76, low SR) ───────── */
    printf("\n[Test 15] Dead-zone rejection\n");
    {
        ct_si_engine_t *e = make_engine();  /* baseline q=0.8, sr=0.7 */

        int id = ct_si_propose(e, CT_MUTATE_PREFETCH, 4.0f, -2.0f);
        /* quality = 0.74 (>= 0.72 but < 0.76), sr = 0.4 */
        ct_si_record_trial(e, (uint32_t)id, 0.74f, true);
        ct_si_record_trial(e, (uint32_t)id, 0.74f, false);
        ct_si_record_trial(e, (uint32_t)id, 0.74f, true);
        ct_si_record_trial(e, (uint32_t)id, 0.74f, false);
        ct_si_record_trial(e, (uint32_t)id, 0.74f, false);

        const ct_si_candidate_t *c = ct_si_get_candidate(e, (uint32_t)id);
        assert(c->status == CT_CANDIDATE_REJECTED);
        PASS("dead-zone: quality OK but sr too low → rejected");

        ct_si_destroy(e);
    }

    /* ── Test 16: Print (visual check) ──────────────────────────────────── */
    printf("\n[Test 16] Print\n");
    {
        ct_si_engine_t *e = make_engine();

        int id1 = ct_si_propose(e, CT_MUTATE_PRECISION, 4.0f, 0.5f);
        for (int i = 0; i < 5; i++)
            ct_si_record_trial(e, (uint32_t)id1, 0.82f, true);

        ct_si_print(e);
        PASS("print does not crash");

        ct_si_destroy(e);
    }

    /* ── Test 17: Reset ─────────────────────────────────────────────────── */
    printf("\n[Test 17] Reset\n");
    {
        ct_si_engine_t *e = make_engine();

        ct_si_propose(e, CT_MUTATE_PRECISION, 1.0f, 0.1f);
        assert(ct_si_candidate_count(e) == 1);

        ct_si_reset(e);
        assert(ct_si_candidate_count(e) == 0);
        PASS("reset clears candidates");

        /* Can propose again after reset (cooldown also cleared). */
        int id = ct_si_propose(e, CT_MUTATE_CONTEXT, 1024.0f, 256.0f);
        assert(id > 0);
        PASS("propose works after reset");

        ct_si_destroy(e);
    }

    /* ── Summary ────────────────────────────────────────────────────────── */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
