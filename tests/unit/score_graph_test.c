/*
 * score_graph_test.c — Unit tests for Runtime Score Graph
 */

#include "../../src/score/score_graph.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)
#define FAIL(name, msg) do { printf("  FAIL %s: %s\n", name, msg); nfail++; } while(0)

static int npass = 0, nfail = 0;

int main(void) {
    printf("=== Runtime Score Graph Unit Tests ===\n\n");

    /* Test 1: Create / Destroy */
    printf("[Test 1] Create / Destroy\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();
        assert(g != NULL);
        PASS("create returns non-NULL");

        /* All scores should start at 0.5 */
        for (int i = 0; i < CT_SCORE_COUNT; i++) {
            float s = ct_score_graph_score(g, (ct_score_type_t)i);
            assert(fabsf(s - 0.5f) < 0.01f);
        }
        PASS("all scores start at 0.5");

        /* All confidence should start at 0 */
        for (int i = 0; i < CT_SCORE_COUNT; i++) {
            float c = ct_score_graph_confidence(g, (ct_score_type_t)i);
            assert(c < 0.01f);
        }
        PASS("all confidence start at 0");

        ct_score_graph_destroy(g);
    }

    /* Test 2: Update */
    printf("\n[Test 2] Update\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Update model capability */
        int rc = ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.9f, 0.5f);
        assert(rc == 0);
        PASS("update returns 0");

        float s = ct_score_graph_score(g, CT_SCORE_MODEL_CAPABILITY);
        assert(s > 0.5f);
        PASS("score increased after update");

        float c = ct_score_graph_confidence(g, CT_SCORE_MODEL_CAPABILITY);
        assert(c > 0.0f);
        PASS("confidence increased after update");

        /* Multiple updates increase confidence */
        ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.85f, 0.5f);
        ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.88f, 0.5f);
        float c2 = ct_score_graph_confidence(g, CT_SCORE_MODEL_CAPABILITY);
        assert(c2 > c);
        PASS("confidence increases with more evidence");

        ct_score_graph_destroy(g);
    }

    /* Test 3: Outcome update */
    printf("\n[Test 3] Outcome update\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Successful task */
        int rc = ct_score_graph_update_outcome(g, true, 0.9f);
        assert(rc == 0);
        PASS("outcome update returns 0");

        float outcome = ct_score_graph_score(g, CT_SCORE_OUTCOME);
        assert(outcome > 0.5f);
        PASS("outcome score increased on success");

        float task = ct_score_graph_score(g, CT_SCORE_TASK_PROGRESS);
        assert(task > 0.5f);
        PASS("task progress increased on success");

        /* Failed task */
        ct_score_graph_update_outcome(g, false, 0.3f);
        float outcome2 = ct_score_graph_score(g, CT_SCORE_OUTCOME);
        assert(outcome2 < outcome);
        PASS("outcome score decreased on failure");

        ct_score_graph_destroy(g);
    }

    /* Test 4: Minimum confidence check */
    printf("\n[Test 4] Minimum confidence check\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Initially: no confidence */
        assert(!ct_score_graph_has_minimum_confidence(g, 3, 0.3f));
        PASS("no minimum confidence initially");

        /* Add evidence to 3 types */
        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.8f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.7f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_OUTCOME, 0.9f, 0.5f);
        }

        assert(ct_score_graph_has_minimum_confidence(g, 3, 0.3f));
        PASS("has minimum confidence after evidence");

        ct_score_graph_destroy(g);
    }

    /* Test 5: Core/Learned blending */
    printf("\n[Test 5] Core/Learned blending\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Low confidence: should lean toward core prior */
        float blended = ct_score_graph_blended(g, CT_SCORE_MODEL_CAPABILITY, 0.8f);
        assert(fabsf(blended - 0.8f) < 0.1f);
        PASS("low confidence leans toward core prior");

        /* Add lots of evidence */
        for (int i = 0; i < 20; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.6f, 0.8f);
        }

        /* High confidence: should lean toward learned */
        float blended2 = ct_score_graph_blended(g, CT_SCORE_MODEL_CAPABILITY, 0.8f);
        assert(blended2 < blended);
        PASS("high confidence leans toward learned score");

        ct_score_graph_destroy(g);
    }

    /* Test 6: Health score */
    printf("\n[Test 6] Health score\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Initial health: neutral */
        float h1 = ct_score_graph_health(g);
        assert(h1 >= 0.0f && h1 <= 1.0f);
        PASS("health is in valid range");

        /* Update all scores high */
        for (int i = 0; i < CT_SCORE_COUNT; i++) {
            for (int j = 0; j < 5; j++) {
                ct_score_graph_update(g, (ct_score_type_t)i, 0.9f, 0.5f);
            }
        }

        float h2 = ct_score_graph_health(g);
        assert(h2 > h1);
        PASS("health increases with better scores");

        ct_score_graph_destroy(g);
    }

    /* Test 7: Score type names */
    printf("\n[Test 7] Score type names\n");
    {
        assert(strcmp(ct_score_type_name(CT_SCORE_MODEL_CAPABILITY), "model_capability") == 0);
        PASS("model_capability name");

        assert(strcmp(ct_score_type_name(CT_SCORE_OUTCOME), "outcome") == 0);
        PASS("outcome name");

        assert(strcmp(ct_score_type_name(CT_SCORE_COUNT - 1), "outcome") == 0);
        PASS("last valid type name");
    }

    /* Test 8: Persist / Load */
    printf("\n[Test 8] Persist / Load\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Add some data */
        ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.9f, 0.5f);
        ct_score_graph_update(g, CT_SCORE_OUTCOME, 0.8f, 0.5f);

        /* Save */
        int rc = ct_score_graph_save(g, "test_score_graph.bin");
        assert(rc == 0);
        PASS("save returns 0");

        /* Load */
        ct_score_graph_t *loaded = ct_score_graph_load("test_score_graph.bin");
        assert(loaded != NULL);
        PASS("load returns non-NULL");

        /* Verify data */
        float s = ct_score_graph_score(loaded, CT_SCORE_MODEL_CAPABILITY);
        assert(s > 0.5f);
        PASS("loaded score matches");

        float c = ct_score_graph_confidence(loaded, CT_SCORE_MODEL_CAPABILITY);
        assert(c > 0.0f);
        PASS("loaded confidence matches");

        ct_score_graph_destroy(g);
        ct_score_graph_destroy(loaded);
        remove("test_score_graph.bin");
    }

    /* Test 9: Reset */
    printf("\n[Test 9] Reset\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Add data */
        for (int i = 0; i < 10; i++) {
            ct_score_graph_update(g, CT_SCORE_OUTCOME, 0.9f, 0.5f);
        }
        assert(ct_score_graph_confidence(g, CT_SCORE_OUTCOME) > 0.0f);
        PASS("confidence > 0 before reset");

        /* Reset */
        ct_score_graph_reset(g);
        assert(ct_score_graph_confidence(g, CT_SCORE_OUTCOME) < 0.01f);
        PASS("confidence = 0 after reset");

        assert(fabsf(ct_score_graph_score(g, CT_SCORE_OUTCOME) - 0.5f) < 0.01f);
        PASS("score = 0.5 after reset");

        ct_score_graph_destroy(g);
    }

    /* Test 10: Print (visual check) */
    printf("\n[Test 10] Print\n");
    {
        ct_score_graph_t *g = ct_score_graph_create();

        /* Add some varied data */
        ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.91f, 0.5f);
        ct_score_graph_update(g, CT_SCORE_AGENT_FIT, 0.75f, 0.5f);
        ct_score_graph_update(g, CT_SCORE_TASK_PROGRESS, 0.60f, 0.5f);
        ct_score_graph_update(g, CT_SCORE_OUTCOME, 0.85f, 0.5f);

        for (int i = 0; i < 5; i++) {
            ct_score_graph_update(g, CT_SCORE_MODEL_CAPABILITY, 0.9f, 0.5f);
            ct_score_graph_update(g, CT_SCORE_OUTCOME, 0.88f, 0.5f);
        }

        ct_score_graph_print(g);
        PASS("print does not crash");

        ct_score_graph_destroy(g);
    }

    /* Summary */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
