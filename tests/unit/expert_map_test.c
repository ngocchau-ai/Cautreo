/*
 * expert_map_test.c — Unit tests for Expert Transition Graph
 */

#include "../../src/expert_map/expert_map.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)

int main(void) {
    printf("=== Expert Transition Graph Unit Tests ===\n\n");

    int npass = 0, nfail = 0;

    /* Test 1: Create / Destroy */
    printf("[Test 1] Create / Destroy\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);
        assert(m != NULL);
        PASS("create returns non-NULL");

        assert(ct_expert_map_count(m) == 0);
        PASS("empty after create");

        ct_expert_map_destroy(m);
    }

    /* Test 2: Record activations */
    printf("\n[Test 2] Record activations\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        /* Record E7 */
        int rc = ct_expert_map_record(m, 7, CT_EXPERT_NONE);
        assert(rc == 0);
        PASS("record E7 returns 0");

        assert(ct_expert_map_count(m) == 1);
        PASS("count = 1");

        /* Record E12 after E7 */
        rc = ct_expert_map_record(m, 12, 7);
        assert(rc == 0);
        PASS("record E12 after E7");

        assert(ct_expert_map_count(m) == 2);
        PASS("count = 2");

        assert(ct_expert_map_total_transitions(m) == 1);
        PASS("1 transition recorded");

        ct_expert_map_destroy(m);
    }

    /* Test 3: Transition probabilities */
    printf("\n[Test 3] Transition probabilities\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        /* Simple case: E0 → E1 (80 times), E0 → E2 (20 times) */
        ct_expert_map_record(m, 0, CT_EXPERT_NONE);  /* Create E0 first */
        for (int i = 0; i < 80; i++) ct_expert_map_record(m, 1, 0);
        for (int i = 0; i < 20; i++) ct_expert_map_record(m, 2, 0);

        assert(ct_expert_map_total_transitions(m) == 100);
        PASS("total transitions = 100");

        float p1 = ct_expert_map_transition_prob(m, 0, 1);
        assert(p1 > 0.78f && p1 < 0.82f);
        PASS("E0→E1 probability ~0.80");

        float p2 = ct_expert_map_transition_prob(m, 0, 2);
        assert(p2 > 0.18f && p2 < 0.22f);
        PASS("E0→E2 probability ~0.20");

        /* Unknown transition */
        float p_unknown = ct_expert_map_transition_prob(m, 0, 99);
        assert(p_unknown == 0.0f);
        PASS("unknown transition = 0.0");

        ct_expert_map_destroy(m);
    }

    /* Test 4: Predict */
    printf("\n[Test 4] Predict\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        /* Build transitions: E0 → E1 (80), E0 → E2 (20) */
        ct_expert_map_record(m, 0, CT_EXPERT_NONE);  /* Create E0 */
        for (int i = 0; i < 80; i++) ct_expert_map_record(m, 1, 0);
        for (int i = 0; i < 20; i++) ct_expert_map_record(m, 2, 0);

        ct_expert_transition_t preds[4];
        int n = ct_expert_map_predict(m, 0, preds, 4);
        assert(n == 2);
        PASS("predict returns 2 transitions");

        assert(preds[0].target_expert == 1);
        PASS("first prediction is E1");

        assert(preds[1].target_expert == 2);
        PASS("second prediction is E2");

        /* Unknown expert */
        n = ct_expert_map_predict(m, 99, preds, 4);
        assert(n == 0);
        PASS("predict unknown expert returns 0");

        ct_expert_map_destroy(m);
    }

    /* Test 5: Get node */
    printf("\n[Test 5] Get node\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        ct_expert_map_record(m, 5, CT_EXPERT_NONE);
        ct_expert_map_record(m, 5, CT_EXPERT_NONE);
        ct_expert_map_record(m, 5, CT_EXPERT_NONE);

        const ct_expert_node_t *node = ct_expert_map_get(m, 5);
        assert(node != NULL);
        PASS("get returns non-NULL");

        assert(node->activation_count == 3);
        PASS("activation count = 3");

        assert(node->expert_id == 5);
        PASS("expert_id = 5");

        /* Unknown expert */
        const ct_expert_node_t *unknown = ct_expert_map_get(m, 99);
        assert(unknown == NULL);
        PASS("get unknown returns NULL");

        ct_expert_map_destroy(m);
    }

    /* Test 6: Persist / Load */
    printf("\n[Test 6] Persist / Load\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        /* Build some data */
        ct_expert_map_record(m, 0, CT_EXPERT_NONE);  /* Create E0 */
        for (int i = 0; i < 50; i++) ct_expert_map_record(m, 1, 0);
        for (int i = 0; i < 30; i++) ct_expert_map_record(m, 2, 0);

        /* Save */
        int rc = ct_expert_map_save(m, "test_expert_map.bin");
        assert(rc == 0);
        PASS("save returns 0");

        /* Load */
        ct_expert_map_t *loaded = ct_expert_map_load("test_expert_map.bin");
        assert(loaded != NULL);
        PASS("load returns non-NULL");

        assert(ct_expert_map_count(loaded) == 3);  /* E0, E1, E2 */
        PASS("loaded count matches");

        assert(ct_expert_map_total_transitions(loaded) == 80);
        PASS("loaded transitions match");

        /* Verify probabilities */
        float p = ct_expert_map_transition_prob(loaded, 0, 1);
        assert(p > 0.6f);
        PASS("loaded probability matches");

        ct_expert_map_destroy(m);
        ct_expert_map_destroy(loaded);
        remove("test_expert_map.bin");
    }

    /* Test 7: Reset */
    printf("\n[Test 7] Reset\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        ct_expert_map_record(m, 1, CT_EXPERT_NONE);
        ct_expert_map_record(m, 2, 1);
        assert(ct_expert_map_count(m) == 2);
        PASS("count = 2 before reset");

        ct_expert_map_reset(m);
        assert(ct_expert_map_count(m) == 0);
        PASS("count = 0 after reset");

        assert(ct_expert_map_total_transitions(m) == 0);
        PASS("transitions = 0 after reset");

        ct_expert_map_destroy(m);
    }

    /* Test 8: Print (visual check) */
    printf("\n[Test 8] Print\n");
    {
        ct_expert_map_t *m = ct_expert_map_create(64);

        /* Build realistic pattern */
        ct_expert_map_record(m, 7, CT_EXPERT_NONE);  /* Create E7 */
        for (int i = 0; i < 68; i++) ct_expert_map_record(m, 12, 7);
        for (int i = 0; i < 17; i++) ct_expert_map_record(m, 4, 7);
        for (int i = 0; i < 7; i++)  ct_expert_map_record(m, 31, 7);
        for (int i = 0; i < 50; i++) ct_expert_map_record(m, 5, 12);
        for (int i = 0; i < 30; i++) ct_expert_map_record(m, 8, 12);

        ct_expert_map_print(m);
        PASS("print does not crash");

        ct_expert_map_destroy(m);
    }

    /* Summary */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
