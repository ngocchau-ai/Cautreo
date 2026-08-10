/*
 * preference_test.c — Unit tests for WP7 User Preference Modes (CAUTREO v2)
 */
#include "preference/preference.h"
#include <stdio.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) \
    do { if (cond) { g_pass++; printf("  [PASS] %s\n", msg); } \
         else      { g_fail++; printf("  [FAIL] %s\n", msg); } } while (0)

#define CHECK_EQ(a, b, msg) \
    do { if ((a) == (b)) { g_pass++; printf("  [PASS] %s\n", msg); } \
         else { g_fail++; printf("  [FAIL] %s (%d != %d)\n", msg, (int)(a), (int)(b)); } } while (0)

#define CHECK_FLOAT_EQ(a, b, msg) \
    do { float _da = (a), _db = (b); \
         if (_da == _db) { g_pass++; printf("  [PASS] %s\n", msg); } \
         else { g_fail++; printf("  [FAIL] %s (%f != %f)\n", msg, (double)_da, (double)_db); } } while (0)

/* ── Tests ───────────────────────────────────────────────────────────── */

static void test_quality_preset(void) {
    printf("[Test 1] QUALITY preset — max precision, high RAM\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_QUALITY);
    CHECK(c != NULL, "QUALITY config not NULL");
    CHECK_EQ(c->max_precision_level, 4, "max_precision_level == 4 (FP32 tier)");
    CHECK_FLOAT_EQ(c->context_multiplier, 2.0f, "context_multiplier == 2.0");
    CHECK(c->prefetch_aggressiveness >= 2, "prefetch >= 2");
    CHECK_EQ(c->verification_depth, 3, "verification_depth == 3 (deep)");
    CHECK(c->max_ram_ratio >= 0.8f, "max_ram_ratio >= 0.80");
}

static void test_speed_preset(void) {
    printf("[Test 2] SPEED preset — aggressive quant, small context\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_SPEED);
    CHECK(c != NULL, "SPEED config not NULL");
    CHECK(c->max_precision_level <= 2, "max_precision_level <= 2 (Q4 tier or below)");
    CHECK(c->context_multiplier <= 0.5f, "context_multiplier <= 0.5");
    CHECK_EQ(c->prefetch_aggressiveness, 3, "prefetch_aggressiveness == 3 (aggressive)");
    CHECK(c->max_ram_ratio <= 0.5f, "max_ram_ratio <= 0.50");
}

static void test_low_ram_preset(void) {
    printf("[Test 3] LOW_RAM preset — minimal resident\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_LOW_RAM);
    CHECK(c != NULL, "LOW_RAM config not NULL");
    CHECK_EQ(c->max_precision_level, 1, "max_precision_level == 1 (minimal quant)");
    CHECK_FLOAT_EQ(c->context_multiplier, 0.25f, "context_multiplier == 0.25");
    CHECK_EQ(c->prefetch_aggressiveness, 0, "prefetch == 0 (none)");
    CHECK_EQ(c->verification_depth, 0, "verification == 0 (skip)");
    CHECK(c->max_ram_ratio <= 0.30f, "max_ram_ratio <= 0.30");
}

static void test_balanced_preset(void) {
    printf("[Test 4] BALANCED preset — middle-ground defaults\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_BALANCED);
    CHECK(c != NULL, "BALANCED config not NULL");
    CHECK_EQ(c->max_precision_level, 2, "max_precision_level == 2");
    CHECK_FLOAT_EQ(c->context_multiplier, 1.0f, "context_multiplier == 1.0");
    CHECK_EQ(c->verification_depth, 2, "verification_depth == 2 (standard)");
}

static void test_low_power_preset(void) {
    printf("[Test 5] LOW_POWER preset — battery / thermal\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_LOW_POWER);
    CHECK(c != NULL, "LOW_POWER config not NULL");
    CHECK(c->prefetch_aggressiveness <= 1, "prefetch <= 1 (conservative)");
    CHECK(c->context_multiplier < 1.0f, "context < 1.0 (reduced compute)");
}

static void test_long_running_preset(void) {
    printf("[Test 6] LONG_RUNNING preset — sustained throughput\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_LONG_RUNNING);
    CHECK(c != NULL, "LONG_RUNNING config not NULL");
    CHECK(c->context_multiplier >= 1.0f, "context >= 1.0 (larger window)");
    CHECK_EQ(c->verification_depth, 2, "verification_depth == 2");
}

static void test_privacy_first_preset(void) {
    printf("[Test 7] PRIVACY_FIRST preset — no remote calls\n");
    const ct_pref_config_t *c = ct_pref_get_config(CT_PREF_PRIVACY_FIRST);
    CHECK(c != NULL, "PRIVACY_FIRST config not NULL");
    CHECK_EQ(c->prefetch_aggressiveness, 0, "prefetch == 0 (no remote)");
    CHECK_EQ(c->verification_depth, 3, "verification_depth == 3 (deep — extra checks)");
}

static void test_apply_roundtrip(void) {
    printf("[Test 8] ct_pref_apply roundtrip\n");
    ct_pref_config_t out;
    memset(&out, 0, sizeof(out));
    bool ok = ct_pref_apply(CT_PREF_QUALITY, &out);
    CHECK(ok, "apply QUALITY returns true");
    CHECK_EQ(out.max_precision_level, 4, "copied max_precision_level == 4");
    CHECK_FLOAT_EQ(out.max_ram_ratio, 0.85f, "copied max_ram_ratio == 0.85");

    memset(&out, 0, sizeof(out));
    ok = ct_pref_apply(CT_PREF_LOW_RAM, &out);
    CHECK(ok, "apply LOW_RAM returns true");
    CHECK_EQ(out.max_precision_level, 1, "copied max_precision_level == 1");
}

static void test_apply_null_out(void) {
    printf("[Test 9] ct_pref_apply with NULL out\n");
    bool ok = ct_pref_apply(CT_PREF_QUALITY, NULL);
    CHECK(!ok, "apply with NULL out returns false");
}

static void test_get_config_out_of_range(void) {
    printf("[Test 10] ct_pref_get_config out-of-range\n");
    const ct_pref_config_t *c = ct_pref_get_config((ct_pref_mode_t)99);
    CHECK(c == NULL, "out-of-range mode returns NULL");
    c = ct_pref_get_config((ct_pref_mode_t)-1);
    CHECK(c == NULL, "negative mode returns NULL");
}

static void test_mode_names(void) {
    printf("[Test 11] ct_pref_mode_name\n");
    CHECK(strcmp(ct_pref_mode_name(CT_PREF_QUALITY), "QUALITY") == 0, "name QUALITY");
    CHECK(strcmp(ct_pref_mode_name(CT_PREF_SPEED), "SPEED") == 0, "name SPEED");
    CHECK(strcmp(ct_pref_mode_name(CT_PREF_LOW_RAM), "LOW_RAM") == 0, "name LOW_RAM");
    CHECK(strcmp(ct_pref_mode_name(CT_PREF_PRIVACY_FIRST), "PRIVACY_FIRST") == 0, "name PRIVACY_FIRST");
    CHECK(strcmp(ct_pref_mode_name((ct_pref_mode_t)99), "UNKNOWN") == 0, "name UNKNOWN for bad mode");
}

static void test_validate_good_configs(void) {
    printf("[Test 12] ct_pref_config_validate — all presets valid\n");
    for (int i = 0; i < CT_PREF_MODE_COUNT; i++) {
        const ct_pref_config_t *c = ct_pref_get_config((ct_pref_mode_t)i);
        char buf[64];
        snprintf(buf, sizeof(buf), "preset %d (%s) validates", i, ct_pref_mode_name((ct_pref_mode_t)i));
        CHECK(ct_pref_config_validate(c), buf);
    }
}

static void test_validate_bad_configs(void) {
    printf("[Test 13] ct_pref_config_validate — bad values rejected\n");

    ct_pref_config_t bad;
    memset(&bad, 0, sizeof(bad));
    bad.max_precision_level = 0;
    bad.context_multiplier = 1.0f;
    bad.max_ram_ratio = 0.5f;
    CHECK(!ct_pref_config_validate(&bad), "precision_level 0 rejected");

    bad.max_precision_level = 5;
    CHECK(!ct_pref_config_validate(&bad), "precision_level 5 rejected");

    bad.max_precision_level = 2;
    bad.context_multiplier = 0.01f;
    CHECK(!ct_pref_config_validate(&bad), "context_multiplier 0.01 rejected");

    bad.context_multiplier = 10.0f;
    CHECK(!ct_pref_config_validate(&bad), "context_multiplier 10.0 rejected");

    bad.context_multiplier = 1.0f;
    bad.prefetch_aggressiveness = 4;
    CHECK(!ct_pref_config_validate(&bad), "prefetch_aggressiveness 4 rejected");

    bad.prefetch_aggressiveness = 2;
    bad.verification_depth = 4;
    CHECK(!ct_pref_config_validate(&bad), "verification_depth 4 rejected");

    bad.verification_depth = 2;
    bad.max_ram_ratio = 0.01f;
    CHECK(!ct_pref_config_validate(&bad), "max_ram_ratio 0.01 rejected");

    CHECK(!ct_pref_config_validate(NULL), "NULL config rejected");
}

static void test_all_modes_distinct(void) {
    printf("[Test 14] All mode presets are distinct\n");
    int distinct = 1;
    for (int i = 0; i < CT_PREF_MODE_COUNT && distinct; i++) {
        const ct_pref_config_t *a = ct_pref_get_config((ct_pref_mode_t)i);
        for (int j = i + 1; j < CT_PREF_MODE_COUNT; j++) {
            const ct_pref_config_t *b = ct_pref_get_config((ct_pref_mode_t)j);
            if (a->max_precision_level    == b->max_precision_level &&
                a->context_multiplier     == b->context_multiplier &&
                a->prefetch_aggressiveness== b->prefetch_aggressiveness &&
                a->verification_depth     == b->verification_depth &&
                a->max_ram_ratio          == b->max_ram_ratio) {
                printf("  modes %d and %d have identical configs\n", i, j);
                distinct = 0;
                break;
            }
        }
    }
    CHECK(distinct, "all 7 presets have distinct parameter sets");
}

/* ── Main ────────────────────────────────────────────────────────────── */

int main(void) {
    printf("=== CAUTREO v2 Preference Mode Tests ===\n\n");

    test_quality_preset();
    test_speed_preset();
    test_low_ram_preset();
    test_balanced_preset();
    test_low_power_preset();
    test_long_running_preset();
    test_privacy_first_preset();
    test_apply_roundtrip();
    test_apply_null_out();
    test_get_config_out_of_range();
    test_mode_names();
    test_validate_good_configs();
    test_validate_bad_configs();
    test_all_modes_distinct();

    printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
