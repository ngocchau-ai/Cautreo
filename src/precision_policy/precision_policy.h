#ifndef CT_PRECISION_POLICY_H
#define CT_PRECISION_POLICY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CT_POLICY_ID_MAX 65
#define CT_POLICY_MAX_PROTECTED_TENSORS 32
#define CT_PRECISION_OBSERVER_MAX_EVENTS 4096

typedef enum {
    CT_PRECISION_Q1_0 = 0,
    CT_PRECISION_MXFP4 = 1,
    CT_PRECISION_FP16 = 2,
    CT_PRECISION_FP32 = 3
} ct_precision_t;

typedef enum {
    CT_PRECISION_MODE_DISABLED = 0,
    CT_PRECISION_MODE_OBSERVE = 1,
    CT_PRECISION_MODE_ENFORCE = 2
} ct_precision_mode_t;

/* Immutable identity for a deterministic policy decision stream. Hashes and
 * checksum are caller-produced lowercase hexadecimal strings. */
typedef struct {
    uint32_t schema_version;
    char model_hash[CT_POLICY_ID_MAX];
    char policy_hash[CT_POLICY_ID_MAX];
    char tensor_manifest_checksum[CT_POLICY_ID_MAX];
} ct_precision_manifest_t;

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint32_t topk_rank;
    float routing_score;
    float hotness;
    ct_precision_t current_precision;
    bool cache_hit;
    uint64_t resident_bytes;
    uint64_t projected_mac_per_token;
    uint32_t projected_latency_us;
} ct_precision_observer_event_t;

typedef struct {
    uint64_t events_seen;
    uint64_t events_retained;
    uint64_t events_overwritten;
    uint64_t cache_hits;
} ct_precision_observer_metrics_t;

typedef struct {
    ct_precision_mode_t mode;
    ct_precision_manifest_t manifest;
    size_t capacity;
} ct_precision_observer_config_t;

typedef struct ct_precision_observer_t {
    ct_precision_observer_config_t config;
    ct_precision_observer_event_t *events;
    size_t start, count;
    ct_precision_observer_metrics_t metrics;
    void *lock;             /* private C11 mutex; do not access directly */
    uint64_t config_guard;  /* detects mutation of manifest/mode/capacity */
} ct_precision_observer_t;

bool ct_precision_observer_init(ct_precision_observer_t *observer,
                                const ct_precision_observer_config_t *config);
void ct_precision_observer_destroy(ct_precision_observer_t *observer);
bool ct_precision_observer_emit(ct_precision_observer_t *observer,
                                const ct_precision_observer_event_t *event);
size_t ct_precision_observer_snapshot(const ct_precision_observer_t *observer,
                                      ct_precision_observer_event_t *out,
                                      size_t out_capacity);
ct_precision_observer_metrics_t ct_precision_observer_metrics(
                                      const ct_precision_observer_t *observer);
bool ct_precision_observer_attachable(const ct_precision_observer_t *observer);

typedef struct {
    uint32_t min_experts_per_layer;
    uint32_t max_experts_per_layer;
    uint64_t fixed_mac_per_token;
    uint64_t mac_per_expert_per_token;
    uint64_t max_mac_per_token;
    uint64_t fixed_resident_bytes;
    uint64_t resident_bytes_per_expert;
    uint64_t max_resident_bytes;
    uint32_t fixed_latency_us;
    uint32_t latency_us_per_expert;
    uint32_t max_latency_us;
    /* Per-precision cost coefficients in permille. All entries must be > 0.
     * Adapter-provided base costs above are multiplied by the selected entry. */
    uint32_t mac_cost_permille[4];
    uint32_t resident_cost_permille[4];
    uint32_t latency_cost_permille[4];
} ct_active_set_budget_t;

typedef struct {
    uint32_t promote_observations;
    uint32_t demote_observations;
    uint32_t cooldown_observations;
} ct_policy_hysteresis_t;

typedef struct {
    uint32_t requested_experts_per_layer;
    ct_precision_t requested_precision;
    bool quality_signal_good;
} ct_policy_observation_t;

typedef struct {
    uint32_t experts_per_layer;
    ct_precision_t precision;
    uint64_t projected_mac_per_token;
    uint64_t projected_resident_bytes;
    uint32_t projected_latency_us;
    bool changed;
} ct_policy_decision_t;

typedef bool (*ct_policy_quality_gate_fn)(const ct_policy_decision_t *candidate,
                                          void *userdata);

typedef struct {
    ct_precision_manifest_t manifest;
    ct_active_set_budget_t budget;
    ct_policy_hysteresis_t hysteresis;
    const char *protected_tensors[CT_POLICY_MAX_PROTECTED_TENSORS];
    size_t protected_tensor_count;
    ct_policy_quality_gate_fn quality_gate;
    void *quality_gate_userdata;
} ct_precision_policy_config_t;

typedef struct {
    ct_precision_policy_config_t config;
    ct_policy_decision_t current;
    ct_policy_decision_t previous;
    ct_policy_decision_t pending;
    bool has_previous;
    bool has_pending;
    uint32_t promote_count;
    uint32_t demote_count;
    uint32_t cooldown_remaining;
    uint64_t rollback_count;
    uint64_t generation;
} ct_precision_policy_t;

bool ct_precision_manifest_validate(const ct_precision_manifest_t *manifest);
bool ct_precision_policy_init(ct_precision_policy_t *policy,
                              const ct_precision_policy_config_t *config,
                              uint32_t initial_experts_per_layer,
                              ct_precision_t initial_precision);
bool ct_precision_policy_is_protected(const ct_precision_policy_t *policy,
                                      const char *tensor_name);
bool ct_precision_policy_project(const ct_precision_policy_t *policy,
                                 uint32_t experts_per_layer,
                                 ct_precision_t precision,
                                 ct_policy_decision_t *out);
bool ct_precision_policy_observe(ct_precision_policy_t *policy,
                                 const ct_policy_observation_t *observation,
                                 ct_policy_decision_t *out);
bool ct_precision_policy_rollback(ct_precision_policy_t *policy,
                                  ct_policy_decision_t *out);

#ifdef __cplusplus
}
#endif
#endif
