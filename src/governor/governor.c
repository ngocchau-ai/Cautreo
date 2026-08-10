/*
 * governor.c — Runtime Governor (CAUTREO WP4)
 *
 * Connects core_map, score_graph, wvs, awm, precision_policy,
 * streamer, hardware into a unified Runtime Policy.
 */

#include "governor.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ── Internal state ───────────────────────────────────────────────────── */

struct ct_governor_s {
    const ct_bootstrap_core_map_t *core_map;
    ct_score_graph_t              *score_graph;
    ct_wvs_t                      *wvs;
    ct_awm_t                      *awm;
    ct_precision_policy_t         *prec_policy;
    ct_streamer_t                 *streamer;
    const ct_hardware_scorecard_t *hw;

    ct_runtime_policy_t            policy;
    bool                           has_policy;
};

/* ── Helpers ──────────────────────────────────────────────────────────── */

/* Clamp float to [lo, hi]. */
static float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* Normalize distribution to sum to 100. */
static void normalize_dist(uint8_t *q8, uint8_t *q4, uint8_t *q2,
                           uint8_t *q1, uint8_t *ssd)
{
    int total = (int)*q8 + (int)*q4 + (int)*q2 + (int)*q1 + (int)*ssd;
    if (total == 0) {
        /* Default: conservative — mostly Q4 */
        *q8 = 10; *q4 = 50; *q2 = 25; *q1 = 10; *ssd = 5;
        return;
    }
    if (total != 100) {
        /* Scale proportionally */
        float scale = 100.0f / (float)total;
        *q8  = (uint8_t)( (*q8)  * scale + 0.5f);
        *q4  = (uint8_t)( (*q4)  * scale + 0.5f);
        *q2  = (uint8_t)( (*q2)  * scale + 0.5f);
        *q1  = (uint8_t)( (*q1)  * scale + 0.5f);
        *ssd = (uint8_t)( (*ssd) * scale + 0.5f);
        /* Fix rounding: adjust the largest bucket */
        int diff = 100 - ((int)*q8 + (int)*q4 + (int)*q2 + (int)*q1 + (int)*ssd);
        if (diff != 0) *q4 = (uint8_t)((int)*q4 + diff);
    }
}

/* ── Lifecycle ────────────────────────────────────────────────────────── */

ct_governor_t *ct_governor_create(
    const ct_bootstrap_core_map_t *core_map,
    ct_score_graph_t              *score_graph,
    ct_wvs_t                      *wvs,
    ct_awm_t                      *awm,
    ct_precision_policy_t         *prec_policy,
    ct_streamer_t                 *streamer,
    const ct_hardware_scorecard_t *hw)
{
    ct_governor_t *gov = (ct_governor_t *)calloc(1, sizeof(ct_governor_t));
    if (!gov) return NULL;

    gov->core_map     = core_map;
    gov->score_graph  = score_graph;
    gov->wvs          = wvs;
    gov->awm          = awm;
    gov->prec_policy  = prec_policy;
    gov->streamer     = streamer;
    gov->hw           = hw;
    gov->has_policy   = false;

    memset(&gov->policy, 0, sizeof(gov->policy));

    return gov;
}

void ct_governor_destroy(ct_governor_t *gov) {
    free(gov);
}

/* ── Context budget ───────────────────────────────────────────────────── */

uint32_t ct_governor_compute_context_budget(
    const ct_hardware_scorecard_t *hw,
    const ct_core_map_model_t     *model)
{
    if (!hw || !model) return 4096; /* safe default */

    /* Base budget from model's context_length, capped by available RAM */
    uint32_t model_ctx = model->context_length;
    if (model_ctx == 0) model_ctx = 4096;

    /* RAM budget: each context token ~ 2 bytes (KV cache for FP16) *
     * n_layers * n_kv_heads * embedding_dim / n_heads */
    uint64_t avail = hw->ram_avail_bytes;
    if (avail == 0) avail = hw->ram_total_bytes / 2;

    /* Rough KV bytes per token:
     *   2 * n_layers * n_kv_heads * (embedding_dim / n_heads) * 2 (K+V)
     * Simplified: 4 * n_layers * embedding_dim (conservative) */
    uint64_t kv_per_token = 4ULL * (uint64_t)model->n_layers *
                            (uint64_t)model->embedding_dim;
    if (kv_per_token == 0) kv_per_token = 4096; /* fallback */

    /* Allocate at most 40% of available RAM to KV cache */
    uint64_t kv_budget = avail * 40 / 100;
    uint32_t max_ctx = (uint32_t)(kv_budget / kv_per_token);

    /* Clamp: at least 512, at most model_ctx */
    if (max_ctx < 512) max_ctx = 512;
    if (max_ctx > model_ctx) max_ctx = model_ctx;

    return max_ctx;
}

/* ── Precision distribution ───────────────────────────────────────────── */

int ct_governor_compute_precision_dist(
    const ct_wvs_t *wvs,
    const ct_hardware_scorecard_t *hw,
    uint8_t *pct_q8, uint8_t *pct_q4,
    uint8_t *pct_q2, uint8_t *pct_q1, uint8_t *pct_ssd)
{
    if (!pct_q8 || !pct_q4 || !pct_q2 || !pct_q1 || !pct_ssd)
        return -1;

    if (!wvs) {
        /* No WVS data — conservative default */
        *pct_q8 = 10; *pct_q4 = 50; *pct_q2 = 25; *pct_q1 = 10; *pct_ssd = 5;
        return 0;
    }

    /* Count entries in each hotness bucket */
    uint32_t count = ct_wvs_count(wvs);
    if (count == 0) {
        *pct_q8 = 10; *pct_q4 = 50; *pct_q2 = 25; *pct_q1 = 10; *pct_ssd = 5;
        return 0;
    }

    uint32_t buckets[CT_HOTNESS_COUNT] = {0};
    for (uint32_t i = 0; i < count; i++) {
        const ct_wvs_entry_t *e = ct_wvs_entry(wvs, i);
        if (e && e->hotness < CT_HOTNESS_COUNT) {
            buckets[e->hotness]++;
        }
    }

    /* Map hotness buckets to precision percentages:
     *   HOT      → Q8  (kept in RAM at 8-bit, equivalent of semi-hot+)
     *   SEMI_HOT → Q8
     *   WARM     → Q4
     *   COLD     → Q2
     *   RARE     → Q1 or SSD
     */
    uint32_t total = buckets[0] + buckets[1] + buckets[2] +
                     buckets[3] + buckets[4];
    if (total == 0) {
        *pct_q8 = 10; *pct_q4 = 50; *pct_q2 = 25; *pct_q1 = 10; *pct_ssd = 5;
        return 0;
    }

    float scale = 100.0f / (float)total;
    *pct_q8  = (uint8_t)(((buckets[CT_HOTNESS_HOT] + buckets[CT_HOTNESS_SEMI_HOT]) * scale) + 0.5f);
    *pct_q4  = (uint8_t)((buckets[CT_HOTNESS_WARM] * scale) + 0.5f);
    *pct_q2  = (uint8_t)((buckets[CT_HOTNESS_COLD] * scale) + 0.5f);

    /* Split RARE between Q1 and SSD based on SSD speed */
    uint32_t rare = buckets[CT_HOTNESS_RARE];
    if (hw && hw->ssd_read_mbps > 500) {
        /* Fast SSD: can stream more aggressively */
        *pct_q1  = (uint8_t)((rare * scale * 0.3f) + 0.5f);
        *pct_ssd = (uint8_t)((rare * scale * 0.7f) + 0.5f);
    } else {
        /* Slow or no SSD: keep more in Q1 */
        *pct_q1  = (uint8_t)((rare * scale * 0.6f) + 0.5f);
        *pct_ssd = (uint8_t)((rare * scale * 0.4f) + 0.5f);
    }

    /* Ensure minimums so the policy is always actionable */
    if (*pct_q8 == 0 && *pct_q4 == 0 && *pct_q2 == 0 &&
        *pct_q1 == 0 && *pct_ssd == 0) {
        *pct_q8 = 10; *pct_q4 = 50; *pct_q2 = 25; *pct_q1 = 10; *pct_ssd = 5;
    }

    normalize_dist(pct_q8, pct_q4, pct_q2, pct_q1, pct_ssd);
    return 0;
}

/* ── Prefetch aggressiveness ──────────────────────────────────────────── */

float ct_governor_compute_prefetch(
    const ct_score_graph_t *scores,
    const ct_streamer_t    *streamer,
    const ct_hardware_scorecard_t *hw)
{
    float base = 0.3f; /* moderate default */

    /* Factor 1: Stream efficiency score (higher → more aggressive) */
    if (scores) {
        float stream_eff = ct_score_graph_score(
            scores, CT_SCORE_STREAM_EFFICIENCY);
        /* blend: 50% base + 50% stream efficiency */
        base = 0.5f * base + 0.5f * stream_eff;
    }

    /* Factor 2: SSD speed (faster → more aggressive) */
    if (hw) {
        if (hw->ssd_read_mbps > 3000) {
            base += 0.15f; /* NVMe: boost */
        } else if (hw->ssd_read_mbps > 500) {
            base += 0.05f; /* SATA: slight boost */
        } else if (hw->ssd_read_mbps < 100) {
            base -= 0.15f; /* HDD/USB: reduce */
        }
    }

    /* Factor 3: Cache hit rate (high → prefetch is working, keep it up) */
    if (streamer) {
        ct_stream_stats_t stats = ct_streamer_stats(streamer);
        uint64_t total_access = stats.cache_hits + stats.cache_misses;
        if (total_access > 10) {
            float hit_rate = (float)stats.cache_hits / (float)total_access;
            /* High hit rate validates aggressive prefetching */
            base = base * 0.7f + hit_rate * 0.3f;
        }
    }

    /* Factor 4: RAM pressure (low RAM → reduce prefetch to avoid thrashing) */
    if (hw && hw->ram_avail_bytes > 0 && hw->ram_total_bytes > 0) {
        float ram_ratio = (float)hw->ram_avail_bytes / (float)hw->ram_total_bytes;
        if (ram_ratio < 0.15f) {
            base *= 0.5f; /* under 15% free: halve prefetch */
        } else if (ram_ratio > 0.6f) {
            base += 0.1f; /* plenty of RAM: boost */
        }
    }

    return clampf(base, 0.0f, 1.0f);
}

/* ── Memory retention ─────────────────────────────────────────────────── */

float ct_governor_compute_retention(
    const ct_awm_t *awm,
    const ct_hardware_scorecard_t *hw)
{
    float retention = 0.5f; /* moderate default */

    if (!awm || !hw) return retention;

    uint64_t used  = ct_awm_ram_used(awm);
    uint64_t avail = ct_awm_ram_avail(awm);
    uint64_t total_budget = used + avail;

    if (total_budget == 0) return retention;

    /* RAM utilization ratio */
    float util = (float)used / (float)total_budget;

    if (util > 0.9f) {
        /* Nearly full: evict eagerly */
        retention = 0.2f;
    } else if (util > 0.75f) {
        /* Getting tight: reduce retention */
        retention = 0.35f;
    } else if (util < 0.3f) {
        /* Plenty of room: keep everything */
        retention = 0.9f;
    } else if (util < 0.5f) {
        /* Comfortable */
        retention = 0.7f;
    }

    /* If there's a GPU, we can afford lower RAM retention */
    if (hw->gpu_present && hw->gpu_vram_bytes > 0) {
        retention -= 0.1f;
    }

    /* If SSD is fast, lower retention is less costly */
    if (hw->ssd_read_mbps > 3000) {
        retention -= 0.05f;
    }

    return clampf(retention, 0.0f, 1.0f);
}

/* ── Policy recomputation ─────────────────────────────────────────────── */

const ct_runtime_policy_t *ct_governor_recompute(ct_governor_t *gov) {
    if (!gov) return NULL;

    ct_runtime_policy_t *p = &gov->policy;

    /* Context budget */
    if (gov->core_map && gov->hw) {
        p->context_budget = ct_governor_compute_context_budget(
            gov->hw, &gov->core_map->model);
    } else if (gov->hw) {
        /* No model info: use a reasonable default based on RAM */
        p->context_budget = ct_governor_compute_context_budget(gov->hw, NULL);
    } else {
        p->context_budget = 4096;
    }

    /* Precision distribution */
    ct_governor_compute_precision_dist(
        gov->wvs, gov->hw,
        &p->pct_q8, &p->pct_q4, &p->pct_q2, &p->pct_q1, &p->pct_ssd);

    /* Prefetch aggressiveness */
    p->prefetch_aggressiveness = ct_governor_compute_prefetch(
        gov->score_graph, gov->streamer, gov->hw);

    /* Memory retention */
    p->memory_retention = ct_governor_compute_retention(gov->awm, gov->hw);

    gov->has_policy = true;
    return p;
}

const ct_runtime_policy_t *ct_governor_policy(const ct_governor_t *gov) {
    if (!gov || !gov->has_policy) return NULL;
    return &gov->policy;
}

/* ── Utilities ────────────────────────────────────────────────────────── */

void ct_governor_print_policy(const ct_runtime_policy_t *p) {
    if (!p) { printf("(null policy)\n"); return; }
    printf("=== Runtime Policy ===\n");
    printf("  context_budget:          %u tokens\n", p->context_budget);
    printf("  precision_distribution:  Q8=%u%% Q4=%u%% Q2=%u%% Q1=%u%% SSD=%u%%\n",
           p->pct_q8, p->pct_q4, p->pct_q2, p->pct_q1, p->pct_ssd);
    printf("  prefetch_aggressiveness: %.3f\n", p->prefetch_aggressiveness);
    printf("  memory_retention:        %.3f\n", p->memory_retention);
}

bool ct_governor_validate_policy(const ct_runtime_policy_t *p) {
    if (!p) return false;

    /* Context budget must be > 0 */
    if (p->context_budget == 0) return false;

    /* Percentages must sum to 100 */
    int sum = (int)p->pct_q8 + (int)p->pct_q4 + (int)p->pct_q2 +
              (int)p->pct_q1 + (int)p->pct_ssd;
    if (sum != 100) return false;

    /* Floats in range */
    if (p->prefetch_aggressiveness < 0.0f || p->prefetch_aggressiveness > 1.0f)
        return false;
    if (p->memory_retention < 0.0f || p->memory_retention > 1.0f)
        return false;

    return true;
}
