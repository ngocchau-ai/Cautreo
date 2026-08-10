/*
 * expert_map.c — Expert Transition Graph implementation
 *
 * Theo dõi expert→expert transitions để dự đoán prefetch.
 */

#include "expert_map.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ── Magic & Version ─────────────────────────────────────────────────── */

#define CT_EXPERT_MAP_MAGIC   "CTEXPM01"
#define CT_EXPERT_MAP_VERSION 1

/* ── Internal ────────────────────────────────────────────────────────── */

struct ct_expert_map_s {
    ct_expert_node_t *nodes;          /* array of expert nodes */
    uint32_t          max_experts;
    uint32_t          count;          /* số experts đã observe */
    uint64_t          total_transitions;
};

/* ── Helpers ─────────────────────────────────────────────────────────── */

static uint64_t now_ms(void) {
    return (uint64_t)time(NULL) * 1000;
}

/* Tìm hoặc tạo node cho expert_id */
static ct_expert_node_t *find_or_create_node(ct_expert_map_t *map, uint32_t expert_id) {
    /* Tìm existing */
    for (uint32_t i = 0; i < map->count; i++) {
        if (map->nodes[i].expert_id == expert_id) {
            return &map->nodes[i];
        }
    }

    /* Tạo mới nếu còn slot */
    if (map->count >= map->max_experts) return NULL;

    ct_expert_node_t *node = &map->nodes[map->count];
    memset(node, 0, sizeof(ct_expert_node_t));
    node->expert_id = expert_id;
    map->count++;

    return node;
}

/* Tìm node (không tạo mới) */
static const ct_expert_node_t *find_node(const ct_expert_map_t *map, uint32_t expert_id) {
    for (uint32_t i = 0; i < map->count; i++) {
        if (map->nodes[i].expert_id == expert_id) {
            return &map->nodes[i];
        }
    }
    return NULL;
}

/* Thêm hoặc update transition vào topk của node */
static void update_topk(ct_expert_node_t *node, uint32_t target_expert) {
    /* Tìm existing transition */
    for (uint32_t i = 0; i < node->topk_count; i++) {
        if (node->topk[i].target_expert == target_expert) {
            node->topk[i].transition_count++;
            return;
        }
    }

    /* Thêm mới nếu còn slot */
    if (node->topk_count < CT_EXPERT_MAP_MAX_TOPK) {
        node->topk[node->topk_count].target_expert = target_expert;
        node->topk[node->topk_count].transition_count = 1;
        node->topk[node->topk_count].probability = 0.0f;
        node->topk_count++;
    }
}

/* Recalculate probabilities cho tất cả transitions của node */
static void recalc_probabilities(ct_expert_node_t *node) {
    if (node->activation_count == 0) return;

    uint64_t total = 0;
    for (uint32_t i = 0; i < node->topk_count; i++) {
        total += node->topk[i].transition_count;
    }

    if (total == 0) return;

    for (uint32_t i = 0; i < node->topk_count; i++) {
        node->topk[i].probability = (float)node->topk[i].transition_count / (float)total;
    }
}

/* ── Create / Destroy ────────────────────────────────────────────────── */

ct_expert_map_t *ct_expert_map_create(uint32_t max_experts) {
    if (max_experts == 0) max_experts = CT_EXPERT_MAP_MAX_EXPERTS;

    ct_expert_map_t *map = calloc(1, sizeof(ct_expert_map_t));
    if (!map) return NULL;

    map->nodes = calloc(max_experts, sizeof(ct_expert_node_t));
    if (!map->nodes) {
        free(map);
        return NULL;
    }

    map->max_experts = max_experts;
    map->count = 0;
    map->total_transitions = 0;

    return map;
}

void ct_expert_map_destroy(ct_expert_map_t *map) {
    if (!map) return;
    free(map->nodes);
    free(map);
}

/* ── Record ──────────────────────────────────────────────────────────── */

int ct_expert_map_record(
    ct_expert_map_t *map,
    uint32_t         current_expert,
    uint32_t         previous_expert
) {
    if (!map) return -1;

    /* Tạo hoặc tìm current node */
    ct_expert_node_t *current = find_or_create_node(map, current_expert);
    if (!current) return -1;

    current->activation_count++;
    current->last_activation_ms = now_ms();

    /* Ghi nhận transition nếu có previous */
    if (previous_expert != CT_EXPERT_NONE) {
        ct_expert_node_t *prev = find_or_create_node(map, previous_expert);
        if (!prev) return -1;

        update_topk(prev, current_expert);
        recalc_probabilities(prev);
        map->total_transitions++;
    }

    return 0;
}

/* ── Query ───────────────────────────────────────────────────────────── */

const ct_expert_node_t *ct_expert_map_get(
    const ct_expert_map_t *map,
    uint32_t               expert_id
) {
    if (!map) return NULL;
    return find_node(map, expert_id);
}

int ct_expert_map_predict(
    const ct_expert_map_t *map,
    uint32_t               current_expert,
    ct_expert_transition_t *out_predictions,
    uint32_t               max_predictions
) {
    if (!map || !out_predictions || max_predictions == 0) return 0;

    const ct_expert_node_t *node = find_node(map, current_expert);
    if (!node) return 0;

    /* Copy top-K transitions, sorted by probability */
    uint32_t count = node->topk_count < max_predictions ? node->topk_count : max_predictions;

    /* Copy and sort by probability descending */
    for (uint32_t i = 0; i < count; i++) {
        out_predictions[i] = node->topk[i];
    }
    /* Insertion sort (small K, efficient enough) */
    for (uint32_t i = 1; i < count; i++) {
        ct_expert_transition_t key = out_predictions[i];
        int j = (int)i - 1;
        while (j >= 0 && out_predictions[j].probability < key.probability) {
            out_predictions[j + 1] = out_predictions[j];
            j--;
        }
        out_predictions[j + 1] = key;
    }

    return (int)count;
}

float ct_expert_map_transition_prob(
    const ct_expert_map_t *map,
    uint32_t               from_expert,
    uint32_t               to_expert
) {
    if (!map) return 0.0f;

    const ct_expert_node_t *node = find_node(map, from_expert);
    if (!node) return 0.0f;

    for (uint32_t i = 0; i < node->topk_count; i++) {
        if (node->topk[i].target_expert == to_expert) {
            return node->topk[i].probability;
        }
    }

    return 0.0f;
}

/* ── Statistics ──────────────────────────────────────────────────────── */

uint32_t ct_expert_map_count(const ct_expert_map_t *map) {
    return map ? map->count : 0;
}

uint64_t ct_expert_map_total_transitions(const ct_expert_map_t *map) {
    return map ? map->total_transitions : 0;
}

/* ── Persist / Load ──────────────────────────────────────────────────── */

int ct_expert_map_save(const ct_expert_map_t *map, const char *path) {
    if (!map || !path) return -1;

    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    /* Header */
    char magic[8];
    memcpy(magic, CT_EXPERT_MAP_MAGIC, 8);
    uint32_t version = CT_EXPERT_MAP_VERSION;

    fwrite(magic, 8, 1, f);
    fwrite(&version, sizeof(version), 1, f);
    fwrite(&map->max_experts, sizeof(map->max_experts), 1, f);
    fwrite(&map->count, sizeof(map->count), 1, f);
    fwrite(&map->total_transitions, sizeof(map->total_transitions), 1, f);

    /* Nodes */
    fwrite(map->nodes, sizeof(ct_expert_node_t), map->count, f);

    fclose(f);
    return 0;
}

ct_expert_map_t *ct_expert_map_load(const char *path) {
    if (!path) return NULL;

    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    /* Read header */
    char magic[8];
    uint32_t version, max_experts, count;
    uint64_t total_transitions;

    if (fread(magic, 8, 1, f) != 1 ||
        fread(&version, sizeof(version), 1, f) != 1 ||
        fread(&max_experts, sizeof(max_experts), 1, f) != 1 ||
        fread(&count, sizeof(count), 1, f) != 1 ||
        fread(&total_transitions, sizeof(total_transitions), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    if (memcmp(magic, CT_EXPERT_MAP_MAGIC, 8) != 0 || version != CT_EXPERT_MAP_VERSION) {
        fclose(f);
        return NULL;
    }

    if (count > max_experts) {
        fclose(f);
        return NULL;
    }

    /* Create map */
    ct_expert_map_t *map = ct_expert_map_create(max_experts);
    if (!map) {
        fclose(f);
        return NULL;
    }

    /* Read nodes */
    if (fread(map->nodes, sizeof(ct_expert_node_t), count, f) != count) {
        ct_expert_map_destroy(map);
        fclose(f);
        return NULL;
    }

    map->count = count;
    map->total_transitions = total_transitions;

    fclose(f);
    return map;
}

/* ── Utilities ───────────────────────────────────────────────────────── */

void ct_expert_map_print(const ct_expert_map_t *map) {
    if (!map) {
        printf("(null expert map)\n");
        return;
    }

    printf("╔══════════════════════════════════════════════╗\n");
    printf("║       CAUTREO — Expert Transition Graph     ║\n");
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║ Experts: %u / %u\n", map->count, map->max_experts);
    printf("║ Total transitions: %llu\n", (unsigned long long)map->total_transitions);
    printf("║\n");

    for (uint32_t i = 0; i < map->count; i++) {
        const ct_expert_node_t *node = &map->nodes[i];
        printf("║ E%u  (activations: %llu)\n",
               node->expert_id, (unsigned long long)node->activation_count);

        for (uint32_t j = 0; j < node->topk_count; j++) {
            const ct_expert_transition_t *t = &node->topk[j];
            printf("║   → E%u  %.2f  (n=%llu)\n",
                   t->target_expert, t->probability,
                   (unsigned long long)t->transition_count);
        }
    }

    printf("╚══════════════════════════════════════════════╝\n");
}

void ct_expert_map_reset(ct_expert_map_t *map) {
    if (!map) return;
    memset(map->nodes, 0, map->max_experts * sizeof(ct_expert_node_t));
    map->count = 0;
    map->total_transitions = 0;
}
