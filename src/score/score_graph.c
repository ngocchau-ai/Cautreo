/*
 * score_graph.c — Runtime Score Graph implementation
 *
 * Mọi quyết định runtime quan trọng đều có score + confidence.
 */

#include "score_graph.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ── Magic & Version ─────────────────────────────────────────────────── */

#define CT_SCORE_MAGIC   "CTSCORE1"
#define CT_SCORE_VERSION 1

/* ── Internal ────────────────────────────────────────────────────────── */

struct ct_score_graph_s {
    ct_score_entry_t entries[CT_SCORE_COUNT];
    uint64_t         created_at_ms;
    uint64_t         total_updates;
};

/* ── FNV-1a ──────────────────────────────────────────────────────────── */

static uint32_t fnv1a(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 0x811c9dc5u;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 0x01000193u;
    }
    return h;
}

/* ── Helpers ─────────────────────────────────────────────────────────── */

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static uint64_t now_ms(void) {
    return (uint64_t)time(NULL) * 1000;
}

/* Exponential moving average với confidence weighting */
static float ema_update(float current, float new_val, float confidence, float weight) {
    float alpha = confidence * weight;
    if (alpha > 1.0f) alpha = 1.0f;
    return current * (1.0f - alpha) + new_val * alpha;
}

/* Confidence tăng logarithmically với evidence count */
static float confidence_from_evidence(uint64_t evidence_count, float weight) {
    if (evidence_count == 0) return 0.0f;
    /* log2(evidence_count + 1) * weight, capped at 1.0 */
    float c = (float)log2((double)(evidence_count + 1)) * weight;
    return c > 1.0f ? 1.0f : c;
}

/* ── Create / Destroy ────────────────────────────────────────────────── */

ct_score_graph_t *ct_score_graph_create(void) {
    ct_score_graph_t *g = calloc(1, sizeof(ct_score_graph_t));
    if (!g) return NULL;

    g->created_at_ms = now_ms();

    /* Initialize all entries */
    for (int i = 0; i < CT_SCORE_COUNT; i++) {
        g->entries[i].type = (ct_score_type_t)i;
        g->entries[i].score = 0.5f;       /* neutral starting point */
        g->entries[i].confidence = 0.0f;   /* no evidence yet */
        g->entries[i].evidence_count = 0;
        g->entries[i].last_update_ms = 0;
    }

    return g;
}

void ct_score_graph_destroy(ct_score_graph_t *graph) {
    free(graph);
}

/* ── Update ──────────────────────────────────────────────────────────── */

int ct_score_graph_update(
    ct_score_graph_t *graph,
    ct_score_type_t   type,
    float             score,
    float             evidence_weight
) {
    if (!graph || type >= CT_SCORE_COUNT) return -1;

    score = clampf(score, 0.0f, 1.0f);
    evidence_weight = clampf(evidence_weight, 0.0f, 1.0f);

    ct_score_entry_t *e = &graph->entries[type];

    /* Update score với EMA */
    e->score = ema_update(e->score, score, e->confidence + 0.1f, evidence_weight);

    /* Update evidence count và confidence */
    e->evidence_count++;
    e->confidence = confidence_from_evidence(e->evidence_count, evidence_weight);

    e->last_update_ms = now_ms();
    graph->total_updates++;

    return 0;
}

int ct_score_graph_update_outcome(
    ct_score_graph_t *graph,
    bool              success,
    float             quality
) {
    if (!graph) return -1;

    quality = clampf(quality, 0.0f, 1.0f);

    /* Update outcome score */
    float outcome_score = success ? quality : (quality * 0.3f);
    ct_score_graph_update(graph, CT_SCORE_OUTCOME, outcome_score, 0.5f);

    /* Update task progress */
    float task_score = success ? 0.8f : 0.2f;
    ct_score_graph_update(graph, CT_SCORE_TASK_PROGRESS, task_score, 0.3f);

    /* Update agent fit nếu task thất bại */
    if (!success) {
        ct_score_entry_t *agent = &graph->entries[CT_SCORE_AGENT_FIT];
        if (agent->confidence > 0.3f) {
            /* Giảm agent fit nhẹ khi task fail */
            agent->score *= 0.95f;
        }
    }

    return 0;
}

/* ── Query ───────────────────────────────────────────────────────────── */

const ct_score_entry_t *ct_score_graph_get(
    const ct_score_graph_t *graph,
    ct_score_type_t         type
) {
    if (!graph || type >= CT_SCORE_COUNT) return NULL;
    return &graph->entries[type];
}

float ct_score_graph_score(
    const ct_score_graph_t *graph,
    ct_score_type_t         type
) {
    if (!graph || type >= CT_SCORE_COUNT) return 0.0f;
    return graph->entries[type].score;
}

float ct_score_graph_confidence(
    const ct_score_graph_t *graph,
    ct_score_type_t         type
) {
    if (!graph || type >= CT_SCORE_COUNT) return 0.0f;
    return graph->entries[type].confidence;
}

bool ct_score_graph_has_minimum_confidence(
    const ct_score_graph_t *graph,
    uint32_t                min_types,
    float                   min_confidence
) {
    if (!graph) return false;

    uint32_t count = 0;
    for (int i = 0; i < CT_SCORE_COUNT; i++) {
        if (graph->entries[i].confidence >= min_confidence) {
            count++;
        }
    }
    return count >= min_types;
}

/* ── Core/Learned Blending ───────────────────────────────────────────── */

float ct_score_graph_blended(
    const ct_score_graph_t *graph,
    ct_score_type_t         type,
    float                   core_prior
) {
    if (!graph || type >= CT_SCORE_COUNT) return core_prior;

    const ct_score_entry_t *e = &graph->entries[type];

    /* Alpha: 80% core khi confidence thấp, 25% core khi confidence cao */
    float alpha;
    if (e->confidence < 0.3f) {
        alpha = 0.8f;
    } else if (e->confidence > 0.7f) {
        alpha = 0.25f;
    } else {
        /* Linear interpolation: 0.3→0.8, 0.7→0.25 */
        alpha = 0.8f - (e->confidence - 0.3f) * (0.8f - 0.25f) / (0.7f - 0.3f);
    }

    return alpha * core_prior + (1.0f - alpha) * e->score;
}

/* ── Aggregate ───────────────────────────────────────────────────────── */

float ct_score_graph_health(const ct_score_graph_t *graph) {
    if (!graph) return 0.0f;

    float total_weight = 0.0f;
    float weighted_sum = 0.0f;

    /* Weight mỗi score type theo importance */
    static const float weights[CT_SCORE_COUNT] = {
        [CT_SCORE_MODEL_CAPABILITY] = 0.15f,
        [CT_SCORE_AGENT_FIT]        = 0.15f,
        [CT_SCORE_TASK_PROGRESS]    = 0.20f,
        [CT_SCORE_MEMORY_QUALITY]   = 0.10f,
        [CT_SCORE_CONTEXT_EFFICIENCY] = 0.10f,
        [CT_SCORE_PRECISION_FIT]    = 0.10f,
        [CT_SCORE_STREAM_EFFICIENCY] = 0.05f,
        [CT_SCORE_OUTCOME]          = 0.15f,
    };

    for (int i = 0; i < CT_SCORE_COUNT; i++) {
        const ct_score_entry_t *e = &graph->entries[i];
        /* Chỉ tính score có confidence > 0 */
        if (e->confidence > 0.0f) {
            float w = weights[i] * e->confidence;
            weighted_sum += e->score * w;
            total_weight += w;
        }
    }

    return (total_weight > 0.0f) ? (weighted_sum / total_weight) : 0.5f;
}

uint32_t ct_score_graph_confident_count(
    const ct_score_graph_t *graph,
    float                   threshold
) {
    if (!graph) return 0;

    uint32_t count = 0;
    for (int i = 0; i < CT_SCORE_COUNT; i++) {
        if (graph->entries[i].confidence >= threshold) {
            count++;
        }
    }
    return count;
}

/* ── Persist / Load ──────────────────────────────────────────────────── */

int ct_score_graph_save(const ct_score_graph_t *graph, const char *path) {
    if (!graph || !path) return -1;

    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    /* Header */
    char magic[8];
    memcpy(magic, CT_SCORE_MAGIC, 8);
    uint32_t version = CT_SCORE_VERSION;
    uint32_t payload_size = (uint32_t)sizeof(ct_score_graph_t);
    uint32_t checksum = fnv1a(graph, sizeof(ct_score_graph_t));

    fwrite(magic, 8, 1, f);
    fwrite(&version, sizeof(version), 1, f);
    fwrite(&payload_size, sizeof(payload_size), 1, f);
    fwrite(&checksum, sizeof(checksum), 1, f);

    /* Payload */
    fwrite(graph, sizeof(ct_score_graph_t), 1, f);

    fclose(f);
    return 0;
}

ct_score_graph_t *ct_score_graph_load(const char *path) {
    if (!path) return NULL;

    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    /* Read header */
    char magic[8];
    uint32_t version, payload_size, checksum;

    if (fread(magic, 8, 1, f) != 1 ||
        fread(&version, sizeof(version), 1, f) != 1 ||
        fread(&payload_size, sizeof(payload_size), 1, f) != 1 ||
        fread(&checksum, sizeof(checksum), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    /* Validate */
    if (memcmp(magic, CT_SCORE_MAGIC, 8) != 0) {
        fclose(f);
        return NULL;
    }
    if (version != CT_SCORE_VERSION) {
        fclose(f);
        return NULL;
    }

    /* Read payload */
    ct_score_graph_t *graph = calloc(1, sizeof(ct_score_graph_t));
    if (!graph) {
        fclose(f);
        return NULL;
    }

    if (fread(graph, sizeof(ct_score_graph_t), 1, f) != 1) {
        free(graph);
        fclose(f);
        return NULL;
    }

    fclose(f);

    /* Verify checksum */
    if (fnv1a(graph, sizeof(ct_score_graph_t)) != checksum) {
        free(graph);
        return NULL;
    }

    return graph;
}

/* ── Utilities ───────────────────────────────────────────────────────── */

const char *ct_score_type_name(ct_score_type_t type) {
    switch (type) {
        case CT_SCORE_MODEL_CAPABILITY:  return "model_capability";
        case CT_SCORE_AGENT_FIT:         return "agent_fit";
        case CT_SCORE_TASK_PROGRESS:     return "task_progress";
        case CT_SCORE_MEMORY_QUALITY:    return "memory_quality";
        case CT_SCORE_CONTEXT_EFFICIENCY: return "context_efficiency";
        case CT_SCORE_PRECISION_FIT:     return "precision_fit";
        case CT_SCORE_STREAM_EFFICIENCY: return "stream_efficiency";
        case CT_SCORE_OUTCOME:           return "outcome";
        default:                         return "unknown";
    }
}

void ct_score_graph_print(const ct_score_graph_t *graph) {
    if (!graph) {
        printf("(null score graph)\n");
        return;
    }

    printf("╔══════════════════════════════════════════════╗\n");
    printf("║          CAUTREO — Runtime Score Graph      ║\n");
    printf("╠══════════════════════════════════════════════╣\n");

    for (int i = 0; i < CT_SCORE_COUNT; i++) {
        const ct_score_entry_t *e = &graph->entries[i];
        printf("║ %-20s  score=%.3f  conf=%.3f  n=%llu\n",
               ct_score_type_name(e->type),
               e->score,
               e->confidence,
               (unsigned long long)e->evidence_count);
    }

    printf("║\n");
    printf("║ Health: %.3f\n", ct_score_graph_health(graph));
    printf("║ Confident types (>=0.5): %u/%d\n",
           ct_score_graph_confident_count(graph, 0.5f), CT_SCORE_COUNT);
    printf("║ Total updates: %llu\n", (unsigned long long)graph->total_updates);
    printf("╚══════════════════════════════════════════════╝\n");
}

void ct_score_graph_reset(ct_score_graph_t *graph) {
    if (!graph) return;

    for (int i = 0; i < CT_SCORE_COUNT; i++) {
        graph->entries[i].score = 0.5f;
        graph->entries[i].confidence = 0.0f;
        graph->entries[i].evidence_count = 0;
        graph->entries[i].last_update_ms = 0;
    }
    graph->total_updates = 0;
}
