/*
 * governor_test.c — Unit tests for Runtime Governor (WP4)
 */

#include "../../src/governor/governor.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)
#define FAIL(name, msg) do { printf("  FAIL %s: %s\n", name, msg); nfail++; } while(0)

static int npass = 0, nfail = 0;

/* ── Test helpers ─────────────────────────────────────────────────────── */

static ct_hardware_scorecard_t make_hw(uint64_t ram_total, uint64_t ram_avail,
                                       double ssd_mbps, bool gpu, uint64_t vram)
{
    ct_hardware_scorecard_t hw;
    memset(&hw, 0, sizeof(hw));
    hw.ram_total_bytes  = ram_total;
    hw.ram_avail_bytes  = ram_avail;
    hw.ram_model_budget = ram_avail * 80 / 100;
    hw.cpu_cores_physical = 8;
    hw.cpu_cores_logical  = 16;
    hw.cpu_simd = CT_SIMD_AVX2;
    hw.cpu_ghz = 3.5;
    hw.gpu_present  = gpu;
    hw.gpu_vram_bytes = vram;
    hw.ssd_type = (ssd_mbps > 2000) ? CT_SSD_NVME :
                  (ssd_mbps > 400)  ? CT_SSD_SATA :
                  (ssd_mbps > 0)    ? CT_SSD_USB   : CT_SSD_UNKNOWN;
    hw.ssd_read_mbps = ssd_mbps;
    hw.ssd_read_iops = ssd_mbps * 10;
    hw.suggested_strategy = CT_STRATEGY_STREAM;
    hw.model_size_bytes = 4ULL * 1024 * 1024 * 1024; /* 4 GB */
    hw.model_n_params   = 7000000000ULL;
    hw.model_is_moe     = false;
    return hw;
}

static ct_core_map_model_t make_model(uint32_t ctx, uint32_t layers,
                                      uint32_t embed, uint32_t kv_heads)
{
    ct_core_map_model_t m;
    memset(&m, 0, sizeof(m));
    strcpy(m.architecture, "llama");
    m.is_moe          = false;
    m.n_layers        = layers;
    m.n_kv_heads      = kv_heads;
    m.embedding_dim   = embed;
    m.context_length  = ctx;
    m.vocab_size      = 32000;
    m.model_size_bytes = 4ULL * 1024 * 1024 * 1024;
    m.n_params        = 7000000000ULL;
    return m;
}

/* ── Tests ────────────────────────────────────────────────────────────── */

int main(void) {
    printf("=== Runtime Governor Unit Tests ===\n\n");

    /* Test 1: Create / Destroy */
    printf("[Test 1] Create / Destroy\n");
    {
        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 3000, false, 0);
        ct_governor_t *gov = ct_governor_create(NULL, NULL, NULL, NULL, NULL, NULL, &hw);
        assert(gov != NULL);
        PASS("create with only hw returns non-NULL");

        const ct_runtime_policy_t *p = ct_governor_policy(gov);
        assert(p == NULL); /* not yet computed */
        PASS("policy is NULL before first recompute");

        ct_governor_destroy(gov);
        PASS("destroy does not crash");
    }

    /* Test 2: Create with all NULL */
    printf("\n[Test 2] Create with all NULL subsystems\n");
    {
        ct_governor_t *gov = ct_governor_create(NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        assert(gov != NULL);
        PASS("create with all NULL returns non-NULL");

        const ct_runtime_policy_t *p = ct_governor_recompute(gov);
        assert(p != NULL);
        PASS("recompute with all NULL returns non-NULL");

        assert(p->context_budget >= 512);
        PASS("context budget has sensible default");

        ct_governor_destroy(gov);
    }

    /* Test 3: Context budget — RAM-constrained */
    printf("\n[Test 3] Context budget — RAM-constrained\n");
    {
        /* 2 GB RAM, model has 32 layers, 4096 embed, 32 KV heads */
        ct_hardware_scorecard_t hw = make_hw(2ULL<<30, 1ULL<<30, 500, false, 0);
        ct_core_map_model_t model = make_model(32768, 32, 4096, 32);

        uint32_t budget = ct_governor_compute_context_budget(&hw, &model);
        /* kv_per_token = 4 * 32 * 4096 = 524288 bytes
         * kv_budget = 1GB * 40% = 400MB
         * max_ctx = 400MB / 524288 = ~762 → clamped to 512 minimum
         * Actually: 1073741824 * 40 / 100 = 429496729 / 524288 ≈ 819
         * 819 < 32768, so budget = 819 */
        assert(budget >= 512);
        assert(budget <= 32768);
        PASS("RAM-constrained budget is reasonable");

        ct_governor_print_policy(NULL); /* should not crash */
        PASS("print NULL policy does not crash");
    }

    /* Test 4: Context budget — ample RAM */
    printf("\n[Test 4] Context budget — ample RAM\n");
    {
        /* 128 GB RAM → budget should be model's full context */
        ct_hardware_scorecard_t hw = make_hw(128ULL<<30, 64ULL<<30, 5000, false, 0);
        ct_core_map_model_t model = make_model(32768, 32, 4096, 32);

        uint32_t budget = ct_governor_compute_context_budget(&hw, &model);
        assert(budget == 32768);
        PASS("ample RAM gives full model context");
    }

    /* Test 5: Context budget — NULL inputs */
    printf("\n[Test 5] Context budget — NULL inputs\n");
    {
        uint32_t b1 = ct_governor_compute_context_budget(NULL, NULL);
        assert(b1 == 4096);
        PASS("both NULL → 4096 default");

        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 1000, false, 0);
        uint32_t b2 = ct_governor_compute_context_budget(&hw, NULL);
        assert(b2 == 4096);
        PASS("NULL model → 4096 default");
    }

    /* Test 6: Precision distribution — no WVS data */
    printf("\n[Test 6] Precision distribution — no WVS data\n");
    {
        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 1000, false, 0);
        uint8_t q8, q4, q2, q1, ssd;
        int rc = ct_governor_compute_precision_dist(NULL, &hw, &q8, &q4, &q2, &q1, &ssd);
        assert(rc == 0);
        PASS("no WVS returns 0");

        assert((int)q8 + (int)q4 + (int)q2 + (int)q1 + (int)ssd == 100);
        PASS("percentages sum to 100");

        assert(q4 >= 40); /* should be conservative */
        PASS("default is Q4-heavy");
    }

    /* Test 7: Precision distribution — with WVS data */
    printf("\n[Test 7] Precision distribution — with WVS data\n");
    {
        ct_wvs_t *wvs = ct_wvs_create(256, CT_WVS_GRAN_EXPERT);
        assert(wvs != NULL);

        /* Simulate: 60% hot, 20% warm, 10% cold, 10% rare */
        for (int i = 0; i < 60; i++) {
            char key[32];
            snprintf(key, sizeof(key), "hot_%d", i);
            ct_wvs_record_access(wvs, key);
            for (int j = 0; j < 20; j++) ct_wvs_record_access(wvs, key);
        }
        for (int i = 0; i < 20; i++) {
            char key[32];
            snprintf(key, sizeof(key), "warm_%d", i);
            ct_wvs_record_access(wvs, key);
            for (int j = 0; j < 5; j++) ct_wvs_record_access(wvs, key);
        }
        for (int i = 0; i < 10; i++) {
            char key[32];
            snprintf(key, sizeof(key), "cold_%d", i);
            ct_wvs_record_access(wvs, key);
        }
        for (int i = 0; i < 10; i++) {
            char key[32];
            snprintf(key, sizeof(key), "rare_%d", i);
            /* only 1 access → rare */
        }

        /* Run update_all to compute hotness */
        ct_wvs_update_all(wvs);

        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 3000, false, 0);
        uint8_t q8, q4, q2, q1, ssd;
        int rc = ct_governor_compute_precision_dist(wvs, &hw, &q8, &q4, &q2, &q1, &ssd);
        assert(rc == 0);
        PASS("WVS-based distribution returns 0");

        assert((int)q8 + (int)q4 + (int)q2 + (int)q1 + (int)ssd == 100);
        PASS("WVS-based percentages sum to 100");

        ct_wvs_destroy(wvs);
    }

    /* Test 8: Precision distribution — NULL output pointers */
    printf("\n[Test 8] Precision distribution — NULL output pointers\n");
    {
        int rc = ct_governor_compute_precision_dist(NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        assert(rc == -1);
        PASS("NULL pointers returns -1");
    }

    /* Test 9: Prefetch — no subsystems */
    printf("\n[Test 9] Prefetch — no subsystems\n");
    {
        float pf = ct_governor_compute_prefetch(NULL, NULL, NULL);
        assert(pf >= 0.0f && pf <= 1.0f);
        PASS("no subsystems → valid range");

        assert(fabsf(pf - 0.3f) < 0.01f);
        PASS("no subsystems → 0.3 default");
    }

    /* Test 10: Prefetch — fast NVMe SSD */
    printf("\n[Test 10] Prefetch — fast NVMe SSD\n");
    {
        ct_hardware_scorecard_t hw = make_hw(32ULL<<30, 16ULL<<30, 5000, false, 0);
        float pf = ct_governor_compute_prefetch(NULL, NULL, &hw);
        assert(pf > 0.3f);
        PASS("NVMe boosts prefetch");
    }

    /* Test 11: Prefetch — slow HDD */
    printf("\n[Test 11] Prefetch — slow HDD\n");
    {
        ct_hardware_scorecard_t hw = make_hw(8ULL<<30, 4ULL<<30, 50, false, 0);
        float pf = ct_governor_compute_prefetch(NULL, NULL, &hw);
        assert(pf < 0.3f);
        PASS("HDD reduces prefetch");
    }

    /* Test 12: Prefetch — low RAM pressure */
    printf("\n[Test 12] Prefetch — low RAM pressure reduces prefetch\n");
    {
        /* Only 10% RAM free */
        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, (uint64_t)(1.6*(1<<30)), 1000, false, 0);
        float pf = ct_governor_compute_prefetch(NULL, NULL, &hw);
        assert(pf < 0.3f);
        PASS("low RAM reduces prefetch");
    }

    /* Test 13: Memory retention — no AWM */
    printf("\n[Test 13] Memory retention — no AWM\n");
    {
        float ret = ct_governor_compute_retention(NULL, NULL);
        assert(fabsf(ret - 0.5f) < 0.01f);
        PASS("no AWM → 0.5 default");
    }

    /* Test 14: Memory retention — with AWM */
    printf("\n[Test 14] Memory retention — with AWM\n");
    {
        /* 8 GB budget */
        ct_awm_t *awm = ct_awm_create(64, 8ULL * 1024 * 1024 * 1024);
        assert(awm != NULL);

        /* Register some regions to use RAM */
        for (int i = 0; i < 32; i++) {
            char name[32];
            snprintf(name, sizeof(name), "blk.%d.weight", i);
            ct_awm_register(awm, name, 64*1024*1024, 0, CT_AWM_RAM_Q4);
        }

        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 1000, false, 0);
        float ret = ct_governor_compute_retention(awm, &hw);
        assert(ret >= 0.0f && ret <= 1.0f);
        PASS("retention with AWM is in valid range");

        ct_awm_destroy(awm);
    }

    /* Test 15: Full recompute — all subsystems */
    printf("\n[Test 15] Full recompute — all subsystems\n");
    {
        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 3000, false, 0);
        ct_core_map_model_t model = make_model(8192, 32, 4096, 32);
        ct_bootstrap_core_map_t cmap;
        memset(&cmap, 0, sizeof(cmap));
        cmap.model = model;
        cmap.hardware = *(ct_core_map_hardware_t *)&hw; /* overlapping fields */
        cmap.valid = true;

        ct_score_graph_t *scores = ct_score_graph_create();
        ct_score_graph_update(scores, CT_SCORE_STREAM_EFFICIENCY, 0.7f, 0.5f);
        ct_score_graph_update(scores, CT_SCORE_MEMORY_QUALITY, 0.8f, 0.5f);

        ct_wvs_t *wvs = ct_wvs_create(128, CT_WVS_GRAN_EXPERT);
        for (int i = 0; i < 10; i++) {
            char key[32];
            snprintf(key, sizeof(key), "expert_%d", i);
            for (int j = 0; j < 10; j++) ct_wvs_record_access(wvs, key);
        }
        ct_wvs_update_all(wvs);

        ct_awm_t *awm = ct_awm_create(64, 8ULL * 1024 * 1024 * 1024);
        for (int i = 0; i < 16; i++) {
            char name[32];
            snprintf(name, sizeof(name), "blk.%d.attn_q", i);
            ct_awm_register(awm, name, 32*1024*1024, 0, CT_AWM_RAM_Q4);
        }

        ct_governor_t *gov = ct_governor_create(
            &cmap, scores, wvs, awm, NULL, NULL, &hw);
        assert(gov != NULL);

        const ct_runtime_policy_t *p = ct_governor_recompute(gov);
        assert(p != NULL);
        PASS("recompute returns non-NULL");

        assert(p->context_budget >= 512);
        PASS("context budget is valid");

        int sum = (int)p->pct_q8 + (int)p->pct_q4 + (int)p->pct_q2 +
                  (int)p->pct_q1 + (int)p->pct_ssd;
        assert(sum == 100);
        PASS("precision dist sums to 100");

        assert(p->prefetch_aggressiveness >= 0.0f && p->prefetch_aggressiveness <= 1.0f);
        PASS("prefetch in valid range");

        assert(p->memory_retention >= 0.0f && p->memory_retention <= 1.0f);
        PASS("retention in valid range");

        /* Policy should be retrievable */
        const ct_runtime_policy_t *p2 = ct_governor_policy(gov);
        assert(p2 == p);
        PASS("policy() returns same pointer as recompute()");

        /* Print */
        ct_governor_print_policy(p);
        PASS("print does not crash");

        ct_governor_destroy(gov);
        ct_score_graph_destroy(scores);
        ct_wvs_destroy(wvs);
        ct_awm_destroy(awm);
    }

    /* Test 16: Policy validation */
    printf("\n[Test 16] Policy validation\n");
    {
        ct_runtime_policy_t p;
        memset(&p, 0, sizeof(p));

        /* Invalid: zero context budget */
        assert(!ct_governor_validate_policy(&p));
        PASS("zero context_budget is invalid");

        /* Invalid: percentages don't sum to 100 */
        p.context_budget = 4096;
        p.pct_q4 = 50;
        assert(!ct_governor_validate_policy(&p));
        PASS("non-100 sum is invalid");

        /* Valid */
        p.pct_q8 = 10; p.pct_q4 = 50; p.pct_q2 = 25;
        p.pct_q1 = 10; p.pct_ssd = 5;
        p.prefetch_aggressiveness = 0.5f;
        p.memory_retention = 0.6f;
        assert(ct_governor_validate_policy(&p));
        PASS("valid policy passes validation");

        /* Invalid: prefetch out of range */
        p.prefetch_aggressiveness = 1.5f;
        assert(!ct_governor_validate_policy(&p));
        PASS("prefetch > 1.0 is invalid");

        p.prefetch_aggressiveness = -0.1f;
        assert(!ct_governor_validate_policy(&p));
        PASS("prefetch < 0.0 is invalid");

        p.prefetch_aggressiveness = 0.5f;

        /* Invalid: retention out of range */
        p.memory_retention = 2.0f;
        assert(!ct_governor_validate_policy(&p));
        PASS("retention > 1.0 is invalid");

        /* NULL */
        assert(!ct_governor_validate_policy(NULL));
        PASS("NULL policy is invalid");
    }

    /* Test 17: Recompute is idempotent */
    printf("\n[Test 17] Recompute is idempotent\n");
    {
        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 2000, false, 0);
        ct_governor_t *gov = ct_governor_create(NULL, NULL, NULL, NULL, NULL, NULL, &hw);

        const ct_runtime_policy_t *p1 = ct_governor_recompute(gov);
        const ct_runtime_policy_t *p2 = ct_governor_recompute(gov);
        assert(p1 == p2);
        PASS("same pointer on repeated recompute");

        assert(p1->context_budget == p2->context_budget);
        assert(p1->pct_q8 == p2->pct_q8);
        assert(p1->pct_q4 == p2->pct_q4);
        assert(fabsf(p1->prefetch_aggressiveness - p2->prefetch_aggressiveness) < 0.001f);
        assert(fabsf(p1->memory_retention - p2->memory_retention) < 0.001f);
        PASS("all fields identical on re-recompute");

        ct_governor_destroy(gov);
    }

    /* Test 18: GPU presence affects retention */
    printf("\n[Test 18] GPU presence affects retention\n");
    {
        ct_awm_t *awm = ct_awm_create(64, 4ULL * 1024 * 1024 * 1024);
        ct_awm_register(awm, "test", 1024*1024, 0, CT_AWM_RAM_Q4);

        ct_hardware_scorecard_t hw_cpu = make_hw(16ULL<<30, 8ULL<<30, 1000, false, 0);
        ct_hardware_scorecard_t hw_gpu = make_hw(16ULL<<30, 8ULL<<30, 1000, true, 8ULL<<30);

        float ret_cpu = ct_governor_compute_retention(awm, &hw_cpu);
        float ret_gpu = ct_governor_compute_retention(awm, &hw_gpu);
        assert(ret_gpu < ret_cpu);
        PASS("GPU presence reduces retention");

        ct_awm_destroy(awm);
    }

    /* Test 19: Integration — score_graph drives prefetch */
    printf("\n[Test 19] Score graph drives prefetch\n");
    {
        ct_score_graph_t *scores = ct_score_graph_create();

        /* Low stream efficiency */
        ct_score_graph_update(scores, CT_SCORE_STREAM_EFFICIENCY, 0.2f, 0.8f);
        ct_hardware_scorecard_t hw = make_hw(16ULL<<30, 8ULL<<30, 1000, false, 0);
        float pf_low = ct_governor_compute_prefetch(scores, NULL, &hw);

        /* High stream efficiency */
        ct_score_graph_reset(scores);
        ct_score_graph_update(scores, CT_SCORE_STREAM_EFFICIENCY, 0.9f, 0.8f);
        float pf_high = ct_governor_compute_prefetch(scores, NULL, &hw);

        assert(pf_high > pf_low);
        PASS("higher stream efficiency → higher prefetch");

        ct_score_graph_destroy(scores);
    }

    /* Test 20: Stress — many WVS entries */
    printf("\n[Test 20] Stress — many WVS entries\n");
    {
        ct_wvs_t *wvs = ct_wvs_create(1024, CT_WVS_GRAN_TENSOR);
        for (int i = 0; i < 500; i++) {
            char key[64];
            snprintf(key, sizeof(key), "blk.%d.weight_%d", i / 50, i);
            int accesses = (i < 100) ? 50 : (i < 300) ? 10 : 2;
            for (int j = 0; j < accesses; j++) {
                ct_wvs_record_access(wvs, key);
            }
        }
        ct_wvs_update_all(wvs);

        ct_hardware_scorecard_t hw = make_hw(32ULL<<30, 16ULL<<30, 5000, false, 0);
        uint8_t q8, q4, q2, q1, ssd;
        int rc = ct_governor_compute_precision_dist(wvs, &hw, &q8, &q4, &q2, &q1, &ssd);
        assert(rc == 0);
        PASS("500-entry WVS dist returns 0");

        assert((int)q8 + (int)q4 + (int)q2 + (int)q1 + (int)ssd == 100);
        PASS("500-entry dist sums to 100");

        ct_wvs_destroy(wvs);
    }

    /* Summary */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
