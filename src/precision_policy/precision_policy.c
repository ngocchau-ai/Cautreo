#include "precision_policy/precision_policy.h"
#include "utils/threads.h"

#include <ctype.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

static bool add_mul_u64(uint64_t base, uint64_t unit, uint32_t count, uint64_t *out) {
    if (!out || (count != 0 && unit > (UINT64_MAX - base) / count)) return false;
    *out = base + unit * count;
    return true;
}

static bool add_mul_u32(uint32_t base, uint32_t unit, uint32_t count, uint32_t *out) {
    uint64_t value = (uint64_t)base + (uint64_t)unit * count;
    if (!out || value > UINT32_MAX) return false;
    *out = (uint32_t)value;
    return true;
}

static bool hex_id(const char s[CT_POLICY_ID_MAX]) {
    const char *nul;
    size_t n;
    if (!s) return false;
    nul = (const char *)memchr(s, '\0', CT_POLICY_ID_MAX);
    if (!nul) return false;
    n = (size_t)(nul - s);
    if (n == 0) return false;
    for (size_t i = 0; i < n; i++)
        if (!isdigit((unsigned char)s[i]) && !(s[i] >= 'a' && s[i] <= 'f')) return false;
    return true;
}

static bool scale_u64(uint64_t value, uint32_t permille, uint64_t *out) {
    if (!out || permille == 0 || value > UINT64_MAX / permille) return false;
    *out = value * permille / 1000u;
    return true;
}

static bool scale_u32(uint32_t value, uint32_t permille, uint32_t *out) {
    uint64_t scaled = (uint64_t)value * permille / 1000u;
    if (!out || permille == 0 || scaled > UINT32_MAX) return false;
    *out = (uint32_t)scaled;
    return true;
}

bool ct_precision_manifest_validate(const ct_precision_manifest_t *manifest) {
    return manifest && manifest->schema_version > 0 &&
           hex_id(manifest->model_hash) && hex_id(manifest->policy_hash) &&
           hex_id(manifest->tensor_manifest_checksum);
}

static uint64_t observer_guard(const ct_precision_observer_config_t *c) {
    const unsigned char *p=(const unsigned char *)c; uint64_t h=UINT64_C(1469598103934665603);
    for(size_t i=0;i<sizeof(*c);i++){h^=p[i];h*=UINT64_C(1099511628211);}return h;
}
static bool observer_config_valid(const ct_precision_observer_t *o) {
    return o && o->config.mode==CT_PRECISION_MODE_OBSERVE && o->events && o->lock &&
           o->config.capacity>0 && o->config.capacity<=CT_PRECISION_OBSERVER_MAX_EVENTS &&
           ct_precision_manifest_validate(&o->config.manifest) && o->config_guard==observer_guard(&o->config);
}
bool ct_precision_observer_attachable(const ct_precision_observer_t *o){return observer_config_valid(o);}

bool ct_precision_observer_init(ct_precision_observer_t *o,
                                const ct_precision_observer_config_t *c) {
    if (!o || !c || c->mode < CT_PRECISION_MODE_DISABLED ||
        c->mode > CT_PRECISION_MODE_ENFORCE || c->mode == CT_PRECISION_MODE_ENFORCE)
        return false;
    memset(o, 0, sizeof(*o));
    o->config = *c;
    if (c->mode == CT_PRECISION_MODE_DISABLED) return true;
    if (!ct_precision_manifest_validate(&c->manifest) || !c->capacity ||
        c->capacity > CT_PRECISION_OBSERVER_MAX_EVENTS) {
        memset(o, 0, sizeof(*o)); return false;
    }
    o->events = calloc(c->capacity, sizeof(*o->events));
    if (!o->events) { memset(o, 0, sizeof(*o)); return false; }
    mtx_t *lock=(mtx_t*)malloc(sizeof(*lock));
    if(!lock||mtx_init(lock,mtx_plain)!=thrd_success){free(lock);free(o->events);memset(o,0,sizeof(*o));return false;}
    o->lock=lock;o->config_guard=observer_guard(&o->config);
    return true;
}

void ct_precision_observer_destroy(ct_precision_observer_t *o) {
    if (!o) return;
    /* Caller must first detach/quiesce all emitters; destroy cannot safely race a borrowed pointer. */
    if(o->lock){mtx_destroy((mtx_t*)o->lock);free(o->lock);}
    free(o->events); memset(o, 0, sizeof(*o));
}

bool ct_precision_observer_emit(ct_precision_observer_t *o,
                                const ct_precision_observer_event_t *e) {
    size_t pos;
    if (!o || !e || o->config.mode == CT_PRECISION_MODE_ENFORCE ||
        (int)e->current_precision < (int)CT_PRECISION_Q1_0 ||
        e->current_precision > CT_PRECISION_FP32 || !isfinite(e->routing_score) ||
        !isfinite(e->hotness)) return false;
    if (o->config.mode == CT_PRECISION_MODE_DISABLED) return true;
    if (!observer_config_valid(o)) return false;
    mtx_lock((mtx_t*)o->lock);
    if (!observer_config_valid(o)) { mtx_unlock((mtx_t*)o->lock); return false; }
    if (o->metrics.events_seen != UINT64_MAX) o->metrics.events_seen++;
    if (e->cache_hit && o->metrics.cache_hits != UINT64_MAX) o->metrics.cache_hits++;
    if (o->count < o->config.capacity) {
        pos = (o->start + o->count) % o->config.capacity; o->count++;
        o->metrics.events_retained = o->count;
    } else {
        pos = o->start; o->start = (o->start + 1) % o->config.capacity;
        if (o->metrics.events_overwritten != UINT64_MAX) o->metrics.events_overwritten++;
    }
    o->events[pos] = *e;
    mtx_unlock((mtx_t*)o->lock);
    return true;
}

size_t ct_precision_observer_snapshot(const ct_precision_observer_t *o,
                                      ct_precision_observer_event_t *out, size_t cap) {
    if (!o || (!out && cap) || !observer_config_valid(o)) return 0;
    mtx_lock((mtx_t*)o->lock);
    if(!observer_config_valid(o)){mtx_unlock((mtx_t*)o->lock);return 0;}
    size_t n=o->count<cap?o->count:cap;
    for (size_t i=0;i<n;i++) out[i]=o->events[(o->start+i)%o->config.capacity];
    mtx_unlock((mtx_t*)o->lock);
    return n;
}

ct_precision_observer_metrics_t ct_precision_observer_metrics(const ct_precision_observer_t *o) {
    ct_precision_observer_metrics_t z={0};if(!observer_config_valid(o))return z;mtx_lock((mtx_t*)o->lock);z=o->metrics;mtx_unlock((mtx_t*)o->lock);return z;
}

bool ct_precision_policy_project(const ct_precision_policy_t *policy,
                                 uint32_t experts, ct_precision_t precision,
                                 ct_policy_decision_t *out) {
    const ct_active_set_budget_t *b;
    ct_policy_decision_t d = {0};
    uint64_t base_mac, base_bytes;
    uint32_t base_latency;
    int precision_index = (int)precision;
    if (!policy || !out || precision_index < (int)CT_PRECISION_Q1_0 ||
        precision_index > (int)CT_PRECISION_FP32) return false;
    b = &policy->config.budget;
    if (experts < b->min_experts_per_layer || experts > b->max_experts_per_layer) return false;
    if (!add_mul_u64(b->fixed_mac_per_token, b->mac_per_expert_per_token,
                     experts, &base_mac) ||
        !add_mul_u64(b->fixed_resident_bytes, b->resident_bytes_per_expert,
                     experts, &base_bytes) ||
        !add_mul_u32(b->fixed_latency_us, b->latency_us_per_expert,
                     experts, &base_latency) ||
        !scale_u64(base_mac, b->mac_cost_permille[precision_index],
                   &d.projected_mac_per_token) ||
        !scale_u64(base_bytes, b->resident_cost_permille[precision_index],
                   &d.projected_resident_bytes) ||
        !scale_u32(base_latency, b->latency_cost_permille[precision_index],
                   &d.projected_latency_us)) return false;
    if ((b->max_mac_per_token && d.projected_mac_per_token > b->max_mac_per_token) ||
        (b->max_resident_bytes && d.projected_resident_bytes > b->max_resident_bytes) ||
        (b->max_latency_us && d.projected_latency_us > b->max_latency_us)) return false;
    d.experts_per_layer = experts;
    d.precision = precision;
    *out = d;
    return true;
}

bool ct_precision_policy_init(ct_precision_policy_t *policy,
                              const ct_precision_policy_config_t *config,
                              uint32_t initial_experts, ct_precision_t initial_precision) {
    ct_policy_decision_t initial;
    if (!policy || !config || !ct_precision_manifest_validate(&config->manifest) ||
        config->protected_tensor_count > CT_POLICY_MAX_PROTECTED_TENSORS ||
        config->budget.min_experts_per_layer == 0 ||
        config->budget.min_experts_per_layer > config->budget.max_experts_per_layer)
        return false;
    for (size_t i = 0; i < 4; i++)
        if (!config->budget.mac_cost_permille[i] ||
            !config->budget.resident_cost_permille[i] ||
            !config->budget.latency_cost_permille[i]) return false;
    for (size_t i = 0; i < config->protected_tensor_count; i++)
        if (!config->protected_tensors[i] || !config->protected_tensors[i][0]) return false;
    memset(policy, 0, sizeof(*policy));
    policy->config = *config;
    if (!ct_precision_policy_project(policy, initial_experts, initial_precision, &initial)) {
        memset(policy, 0, sizeof(*policy));
        return false;
    }
    policy->current = initial;
    policy->current.changed = false;
    policy->previous = initial;
    policy->generation = 1;
    return true;
}

bool ct_precision_policy_is_protected(const ct_precision_policy_t *policy,
                                      const char *tensor_name) {
    if (!policy || !tensor_name) return false;
    for (size_t i = 0; i < policy->config.protected_tensor_count; i++)
        if (strcmp(policy->config.protected_tensors[i], tensor_name) == 0) return true;
    return false;
}

bool ct_precision_policy_observe(ct_precision_policy_t *policy,
                                 const ct_policy_observation_t *obs,
                                 ct_policy_decision_t *out) {
    ct_policy_decision_t candidate;
    uint32_t threshold;
    bool promote;
    if (!policy || !obs || !out) return false;
    *out = policy->current;
    out->changed = false;
    if (policy->cooldown_remaining) {
        policy->cooldown_remaining--;
        return true;
    }
    if (!ct_precision_policy_project(policy, obs->requested_experts_per_layer,
                                     obs->requested_precision, &candidate)) return false;
    candidate.changed = candidate.experts_per_layer != policy->current.experts_per_layer ||
                        candidate.precision != policy->current.precision;
    if (!candidate.changed) {
        policy->promote_count = policy->demote_count = 0;
        policy->has_pending = false;
        return true;
    }
    if (!policy->has_pending ||
        policy->pending.experts_per_layer != candidate.experts_per_layer ||
        policy->pending.precision != candidate.precision) {
        policy->pending = candidate;
        policy->has_pending = true;
        policy->promote_count = policy->demote_count = 0;
    }
    promote = candidate.experts_per_layer > policy->current.experts_per_layer ||
              candidate.precision > policy->current.precision;
    if (promote && !obs->quality_signal_good) {
        policy->promote_count = 0;
        policy->has_pending = false;
        return true;
    }
    if (promote) {
        policy->demote_count = 0;
        threshold = policy->config.hysteresis.promote_observations;
        if (++policy->promote_count < (threshold ? threshold : 1)) return true;
    } else {
        policy->promote_count = 0;
        threshold = policy->config.hysteresis.demote_observations;
        if (++policy->demote_count < (threshold ? threshold : 1)) return true;
    }
    if (policy->config.quality_gate &&
        !policy->config.quality_gate(&candidate, policy->config.quality_gate_userdata)) {
        policy->promote_count = policy->demote_count = 0;
        policy->has_pending = false;
        return true;
    }
    policy->previous = policy->current;
    policy->previous.changed = false;
    policy->has_previous = true;
    policy->current = candidate;
    policy->current.changed = false;
    policy->promote_count = policy->demote_count = 0;
    policy->has_pending = false;
    policy->cooldown_remaining = policy->config.hysteresis.cooldown_observations;
    *out = policy->current;
    out->changed = true;
    policy->generation++;
    return true;
}

bool ct_precision_policy_rollback(ct_precision_policy_t *policy,
                                  ct_policy_decision_t *out) {
    ct_policy_decision_t old;
    if (!policy || !out || !policy->has_previous) return false;
    old = policy->current;
    policy->current = policy->previous;
    policy->previous = old;
    policy->current.changed = false;
    policy->has_previous = false;
    policy->has_pending = false;
    policy->rollback_count++;
    policy->promote_count = policy->demote_count = 0;
    policy->cooldown_remaining = policy->config.hysteresis.cooldown_observations;
    *out = policy->current;
    out->changed = true;
    policy->generation++;
    return true;
}
