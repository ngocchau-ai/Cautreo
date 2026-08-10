/*
 * outcome_test.c — Unit tests for Outcome Verification + ETUR
 */

#include "../../src/outcome/outcome.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)

int main(void) {
    printf("=== Outcome Verification + ETUR Unit Tests ===\n\n");

    int npass = 0, nfail = 0;

    /* Test 1: Create / Destroy */
    printf("[Test 1] Create / Destroy\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(100);
        assert(t != NULL);
        PASS("create returns non-NULL");

        assert(ct_outcome_count(t) == 0);
        PASS("empty after create");

        ct_outcome_tracker_destroy(t);
    }

    /* Test 2: Record outcome */
    printf("\n[Test 2] Record outcome\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(100);

        ct_outcome_record_t r = {0};
        strncpy(r.task_id, "T1", sizeof(r.task_id) - 1);
        strncpy(r.task_type, "coding", sizeof(r.task_type) - 1);
        r.status = CT_OUTCOME_SUCCESS;
        r.verify_method = CT_VERIFY_COMPILE;
        r.quality = 0.9f;
        r.confidence = 0.8f;
        r.cpu_seconds = 2.5;
        r.ram_peak_bytes = 1024ULL * 1024 * 1024;  /* 1 GB */
        r.tokens_prompt = 500;
        r.tokens_generated = 200;
        r.wall_time_seconds = 3.0;

        int rc = ct_outcome_record(t, &r);
        assert(rc == 0);
        PASS("record returns 0");

        assert(ct_outcome_count(t) == 1);
        PASS("count = 1");

        ct_outcome_tracker_destroy(t);
    }

    /* Test 3: ETUR calculation */
    printf("\n[Test 3] ETUR calculation\n");
    {
        ct_outcome_record_t r = {0};
        r.quality = 0.9f;
        r.confidence = 0.8f;
        r.cpu_seconds = 2.5;
        r.ram_peak_bytes = 1024ULL * 1024 * 1024;  /* 1 GB */
        r.ssd_read_bytes = 100ULL * 1024 * 1024;    /* 100 MB */
        r.tokens_prompt = 500;
        r.tokens_generated = 200;
        r.wall_time_seconds = 3.0;

        ct_etur_t etur = ct_outcome_calc_etur(&r);

        assert(etur.verified_task_utility > 0);
        PASS("utility > 0");

        assert(etur.etur > 0);
        PASS("etur > 0");

        /* Higher quality → higher ETUR */
        r.quality = 0.5f;
        ct_etur_t etur2 = ct_outcome_calc_etur(&r);
        assert(etur2.etur < etur.etur);
        PASS("lower quality → lower ETUR");

        /* Higher resource cost → lower ETUR */
        r.quality = 0.9f;
        r.cpu_seconds = 10.0;
        ct_etur_t etur3 = ct_outcome_calc_etur(&r);
        assert(etur3.etur < etur.etur);
        PASS("higher cost → lower ETUR");
    }

    /* Test 4: Success rate */
    printf("\n[Test 4] Success rate\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(100);

        /* Add 3 successes, 1 failure */
        for (int i = 0; i < 3; i++) {
            ct_outcome_record_t r = {0};
            r.status = CT_OUTCOME_SUCCESS;
            r.quality = 0.8f;
            r.confidence = 0.7f;
            ct_outcome_record(t, &r);
        }
        {
            ct_outcome_record_t r = {0};
            r.status = CT_OUTCOME_FAILURE;
            r.quality = 0.2f;
            r.confidence = 0.5f;
            ct_outcome_record(t, &r);
        }

        float rate = ct_outcome_success_rate(t);
        assert(fabsf(rate - 0.75f) < 0.01f);
        PASS("success rate = 75%");

        ct_outcome_tracker_destroy(t);
    }

    /* Test 5: Average quality */
    printf("\n[Test 5] Average quality\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(100);

        ct_outcome_record_t r1 = {0}; r1.quality = 0.8f; r1.confidence = 0.7f;
        ct_outcome_record_t r2 = {0}; r2.quality = 0.6f; r2.confidence = 0.7f;
        ct_outcome_record_t r3 = {0}; r3.quality = 0.9f; r3.confidence = 0.7f;

        ct_outcome_record(t, &r1);
        ct_outcome_record(t, &r2);
        ct_outcome_record(t, &r3);

        float avg = ct_outcome_avg_quality(t, 3);
        assert(fabsf(avg - 0.7667f) < 0.01f);
        PASS("avg quality ~0.767");

        /* Last 2 only */
        float avg2 = ct_outcome_avg_quality(t, 2);
        assert(fabsf(avg2 - 0.75f) < 0.01f);
        PASS("avg last 2 ~0.75");

        ct_outcome_tracker_destroy(t);
    }

    /* Test 6: Average retries */
    printf("\n[Test 6] Average retries\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(100);

        ct_outcome_record_t r1 = {0}; r1.retry_count = 0; r1.quality = 0.8f; r1.confidence = 0.7f;
        ct_outcome_record_t r2 = {0}; r2.retry_count = 2; r2.quality = 0.6f; r2.confidence = 0.7f;
        ct_outcome_record_t r3 = {0}; r3.retry_count = 1; r3.quality = 0.9f; r3.confidence = 0.7f;

        ct_outcome_record(t, &r1);
        ct_outcome_record(t, &r2);
        ct_outcome_record(t, &r3);

        float avg = ct_outcome_avg_retries(t);
        assert(fabsf(avg - 1.0f) < 0.01f);
        PASS("avg retries = 1.0");

        ct_outcome_tracker_destroy(t);
    }

    /* Test 7: Status names */
    printf("\n[Test 7] Status names\n");
    {
        assert(strcmp(ct_outcome_status_name(CT_OUTCOME_SUCCESS), "success") == 0);
        PASS("success name");

        assert(strcmp(ct_outcome_status_name(CT_OUTCOME_FAILURE), "failure") == 0);
        PASS("failure name");

        assert(strcmp(ct_verify_method_name(CT_VERIFY_COMPILE), "compile") == 0);
        PASS("compile verify name");

        assert(strcmp(ct_verify_method_name(CT_VERIFY_TEST), "test") == 0);
        PASS("test verify name");
    }

    /* Test 8: Circular buffer */
    printf("\n[Test 8] Circular buffer\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(3);  /* Small buffer */

        ct_outcome_record_t r1 = {0}; r1.quality = 0.5f; r1.confidence = 0.7f;
        ct_outcome_record_t r2 = {0}; r2.quality = 0.6f; r2.confidence = 0.7f;
        ct_outcome_record_t r3 = {0}; r3.quality = 0.7f; r3.confidence = 0.7f;
        ct_outcome_record_t r4 = {0}; r4.quality = 0.8f; r4.confidence = 0.7f;

        ct_outcome_record(t, &r1);
        ct_outcome_record(t, &r2);
        ct_outcome_record(t, &r3);
        ct_outcome_record(t, &r4);  /* Overwrites r1 */

        assert(ct_outcome_count(t) == 3);
        PASS("count stays at max (3)");

        /* Latest record should be r4 */
        const ct_outcome_record_t *latest = ct_outcome_get(t, 2);
        assert(latest != NULL);
        assert(fabsf(latest->quality - 0.8f) < 0.01f);
        PASS("latest record is r4");

        ct_outcome_tracker_destroy(t);
    }

    /* Test 9: Print (visual check) */
    printf("\n[Test 9] Print\n");
    {
        ct_outcome_tracker_t *t = ct_outcome_tracker_create(100);

        ct_outcome_record_t r1 = {0};
        strncpy(r1.task_id, "fix_scheduler", sizeof(r1.task_id) - 1);
        r1.status = CT_OUTCOME_SUCCESS;
        r1.verify_method = CT_VERIFY_COMPILE;
        r1.quality = 0.95f;
        r1.confidence = 0.9f;
        r1.cpu_seconds = 5.0;
        r1.ram_peak_bytes = 2ULL * 1024 * 1024 * 1024;
        r1.tokens_prompt = 1000;
        r1.tokens_generated = 500;
        r1.wall_time_seconds = 8.0;

        ct_outcome_record_t r2 = {0};
        strncpy(r2.task_id, "add_feature_x", sizeof(r2.task_id) - 1);
        r2.status = CT_OUTCOME_FAILURE;
        r2.verify_method = CT_VERIFY_TEST;
        r2.quality = 0.3f;
        r2.confidence = 0.7f;
        r2.cpu_seconds = 10.0;
        r2.retry_count = 2;

        ct_outcome_record_t r3 = {0};
        strncpy(r3.task_id, "refactor_module", sizeof(r3.task_id) - 1);
        r3.status = CT_OUTCOME_SUCCESS;
        r3.verify_method = CT_VERIFY_TEST;
        r3.quality = 0.85f;
        r3.confidence = 0.8f;
        r3.cpu_seconds = 3.0;

        ct_outcome_record(t, &r1);
        ct_outcome_record(t, &r2);
        ct_outcome_record(t, &r3);

        ct_outcome_print(t);
        PASS("print does not crash");

        ct_outcome_tracker_destroy(t);
    }

    /* Summary */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
