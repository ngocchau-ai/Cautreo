/*
 * adaptation_test.c — Unit tests for WP5 Adaptation State Machine
 */

#include "../../src/adaptation/adaptation.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)
#define FAIL(name, msg) do { printf("  FAIL %s: %s\n", name, msg); nfail++; } while(0)

static int npass = 0, nfail = 0;

int main(void) {
    printf("=== WP5 Adaptation State Machine Unit Tests ===\n\n");

    /* Test 1: Create / Destroy */
    printf("[Test 1] Create / Destroy\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);
        assert(a != NULL);
        PASS("create returns non-NULL");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 2: Initial state is COLD */
    printf("\n[Test 2] Initial state is COLD\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        assert(ct_adaptation_state(a) == CT_ADAPT_COLD);
        PASS("initial state is COLD");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 3: State name lookup */
    printf("\n[Test 3] State name lookup\n");
    {
        assert(strcmp(ct_adaptation_state_name(CT_ADAPT_COLD), "COLD") == 0);
        PASS("COLD name");

        assert(strcmp(ct_adaptation_state_name(CT_ADAPT_WARMING), "WARMING") == 0);
        PASS("WARMING name");

        assert(strcmp(ct_adaptation_state_name(CT_ADAPT_ADAPTED), "ADAPTED") == 0);
        PASS("ADAPTED name");
    }

    /* Test 4: COLD stays COLD with insufficient confidence */
    printf("\n[Test 4] COLD stays COLD with insufficient confidence\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Only 2 types with confidence > 0.3, need 3 */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
        }

        ct_adapt_state_t s = ct_adaptation_tick(a);
        assert(s == CT_ADAPT_COLD);
        PASS("remains COLD with only 2 confident types");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 5: COLD → WARMING transition */
    printf("\n[Test 5] COLD -> WARMING transition\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Build confidence on 3 types */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
        }

        ct_adapt_state_t s = ct_adaptation_tick(a);
        assert(s == CT_ADAPT_WARMING);
        PASS("transitions to WARMING with 3 types confident");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 6: WARMING stays WARMING with insufficient confidence */
    printf("\n[Test 6] WARMING stays WARMING with insufficient confidence\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Get to WARMING first */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
        }
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);
        PASS("now in WARMING");

        /* Tick again without more evidence — stays WARMING (need 5 types at 0.7) */
        ct_adapt_state_t s = ct_adaptation_tick(a);
        assert(s == CT_ADAPT_WARMING);
        PASS("stays WARMING with only 3 confident types");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 7: WARMING → ADAPTED transition */
    printf("\n[Test 7] WARMING -> ADAPTED transition\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Get to WARMING */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
        }
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);
        PASS("now in WARMING");

        /* Build confidence on 5 types total */
        for (int i = 0; i < 10; i++) {
            ct_score_graph_update(g, CT_SCORE_MEMORY_QUALITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_CONTEXT_EFFICIENCY, 0.7f, 0.5f);
        }

        ct_adapt_state_t s = ct_adaptation_tick(a);
        assert(s == CT_ADAPT_ADAPTED);
        PASS("transitions to ADAPTED with 5 types confident");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 8: ADAPTED → WARMING on 3 consecutive failures */
    printf("\n[Test 8] ADAPTED -> WARMING on 3 consecutive failures\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Build up to ADAPTED (need 2 ticks: COLD→WARMING→ADAPTED) */
        for (int i = 0; i < 10; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_MEMORY_QUALITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_CONTEXT_EFFICIENCY, 0.7f, 0.5f);
        }
        ct_adaptation_tick(a);  /* COLD → WARMING */
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);
        ct_adaptation_tick(a);  /* WARMING → ADAPTED */
        assert(ct_adaptation_state(a) == CT_ADAPT_ADAPTED);
        PASS("reached ADAPTED");

        /* Record 2 failures — should stay ADAPTED */
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_ADAPTED);
        PASS("stays ADAPTED after 2 failures");

        /* 3rd failure triggers demotion */
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);
        PASS("demoted to WARMING after 3 consecutive failures");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 9: Success resets failure streak */
    printf("\n[Test 9] Success resets failure streak\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Build up to ADAPTED */
        for (int i = 0; i < 10; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_MEMORY_QUALITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_CONTEXT_EFFICIENCY, 0.7f, 0.5f);
        }
        ct_adaptation_tick(a);  /* COLD → WARMING */
        ct_adaptation_tick(a);  /* WARMING → ADAPTED */
        assert(ct_adaptation_state(a) == CT_ADAPT_ADAPTED);
        PASS("reached ADAPTED");

        /* 2 failures, then success */
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_record_outcome(a, true);

        assert(ct_adaptation_consecutive_failures(a) == 0);
        PASS("failure streak reset to 0 after success");

        /* 2 more failures should not trigger demotion (streak was reset) */
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_ADAPTED);
        PASS("stays ADAPTED because streak was reset");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 10: Total ticks counter */
    printf("\n[Test 10] Total ticks counter\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        assert(ct_adaptation_total_ticks(a) == 0);
        PASS("initial ticks is 0");

        ct_adaptation_tick(a);
        ct_adaptation_tick(a);
        ct_adaptation_tick(a);

        assert(ct_adaptation_total_ticks(a) == 3);
        PASS("ticks incremented correctly");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 11: Reset returns to COLD */
    printf("\n[Test 11] Reset returns to COLD\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        /* Get to WARMING */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
        }
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);

        ct_adaptation_reset(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_COLD);
        PASS("state reset to COLD");

        assert(ct_adaptation_consecutive_failures(a) == 0);
        PASS("failures reset to 0");

        assert(ct_adaptation_total_ticks(a) == 0);
        PASS("ticks reset to 0");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Test 12: NULL safety */
    printf("\n[Test 12] NULL safety\n");
    {
        assert(ct_adaptation_create(NULL) == NULL);
        PASS("create with NULL graph returns NULL");

        ct_adaptation_destroy(NULL);
        PASS("destroy NULL does not crash");

        assert(ct_adaptation_state(NULL) == CT_ADAPT_COLD);
        PASS("state of NULL returns COLD");

        assert(ct_adaptation_tick(NULL) == CT_ADAPT_COLD);
        PASS("tick of NULL returns COLD");

        ct_adaptation_record_outcome(NULL, false);
        PASS("record_outcome NULL does not crash");

        assert(ct_adaptation_consecutive_failures(NULL) == 0);
        PASS("consecutive_failures NULL returns 0");

        assert(ct_adaptation_total_ticks(NULL) == 0);
        PASS("total_ticks NULL returns 0");

        ct_adaptation_reset(NULL);
        PASS("reset NULL does not crash");
    }

    /* Test 13: Full lifecycle COLD → WARMING → ADAPTED → WARMING → ADAPTED */
    printf("\n[Test 13] Full lifecycle\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        ct_adaptation_t *a = ct_adaptation_create(g);

        assert(ct_adaptation_state(a) == CT_ADAPT_COLD);
        PASS("start: COLD");

        /* COLD → WARMING */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.6f, 0.5f);
        }
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);
        PASS("COLD -> WARMING");

        /* WARMING → ADAPTED */
        for (int i = 0; i < 10; i++) {
            ct_score_graph_update(g, CT_SCORE_MEMORY_QUALITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_CONTEXT_EFFICIENCY, 0.7f, 0.5f);
        }
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_ADAPTED);
        PASS("WARMING -> ADAPTED");

        /* ADAPTED → WARMING (failures) */
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_record_outcome(a, false);
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_WARMING);
        PASS("ADAPTED -> WARMING (3 failures)");

        /* WARMING → ADAPTED again (confidence still high) */
        ct_adaptation_tick(a);
        assert(ct_adaptation_state(a) == CT_ADAPT_ADAPTED);
        PASS("WARMING -> ADAPTED again");

        ct_adaptation_destroy(a);
        ct_score_graph_destroy(g);
    }

    /* Summary */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
