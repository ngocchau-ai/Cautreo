#include "precision_policy/precision_policy.h"
#include "utils/threads.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { tests++; if (!(x)) { fails++; printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

static bool quality_gate(const ct_policy_decision_t *candidate, void *userdata) {
    uint32_t limit = *(uint32_t *)userdata;
    return candidate->experts_per_layer <= limit;
}
typedef struct { ct_precision_observer_t *observer; uint32_t id; } emit_args_t;
static int concurrent_emit(void *opaque){emit_args_t*a=(emit_args_t*)opaque;for(uint32_t i=0;i<500;i++){ct_precision_observer_event_t e={a->id,i,0,.5f,.25f,CT_PRECISION_MXFP4,(i&1)==0,64,0,0};if(!ct_precision_observer_emit(a->observer,&e))return 1;}return 0;}

static ct_precision_policy_config_t config(uint32_t *quality_limit) {
    ct_precision_policy_config_t c;
    memset(&c, 0, sizeof(c));
    c.manifest.schema_version = 1;
    strcpy(c.manifest.model_hash, "a1b2c3");
    strcpy(c.manifest.policy_hash, "d4e5f6");
    strcpy(c.manifest.tensor_manifest_checksum, "0123abcd");
    c.budget.min_experts_per_layer = 2;
    c.budget.max_experts_per_layer = 8;
    c.budget.fixed_mac_per_token = 100;
    c.budget.mac_per_expert_per_token = 10;
    c.budget.max_mac_per_token = 170;
    c.budget.fixed_resident_bytes = 1000;
    c.budget.resident_bytes_per_expert = 100;
    c.budget.max_resident_bytes = 1700;
    c.budget.fixed_latency_us = 20;
    c.budget.latency_us_per_expert = 5;
    c.budget.max_latency_us = 55;
    for (int i = 0; i < 4; i++) {
        c.budget.mac_cost_permille[i] = 1000;
        c.budget.resident_cost_permille[i] = 1000;
        c.budget.latency_cost_permille[i] = 1000;
    }
    c.budget.resident_cost_permille[CT_PRECISION_MXFP4] = 500;
    c.hysteresis.promote_observations = 2;
    c.hysteresis.demote_observations = 2;
    c.hysteresis.cooldown_observations = 1;
    c.protected_tensors[0] = "token_embd.weight";
    c.protected_tensors[1] = "output.weight";
    c.protected_tensor_count = 2;
    c.quality_gate = quality_gate;
    c.quality_gate_userdata = quality_limit;
    return c;
}

int main(void) {
    int tests = 0, fails = 0;
    uint32_t quality_limit = 6;
    ct_precision_policy_config_t cfg = config(&quality_limit);
    ct_precision_policy_t p;
    ct_policy_decision_t d;
    ct_policy_observation_t up = {6, CT_PRECISION_MXFP4, true};

    CHECK(ct_precision_manifest_validate(&cfg.manifest));
    memset(cfg.manifest.policy_hash, 'a', sizeof(cfg.manifest.policy_hash));
    CHECK(!ct_precision_manifest_validate(&cfg.manifest));
    cfg = config(&quality_limit);
    cfg.manifest.model_hash[0] = 'A';
    CHECK(!ct_precision_manifest_validate(&cfg.manifest));
    cfg = config(&quality_limit);
    CHECK(ct_precision_policy_init(&p, &cfg, 4, CT_PRECISION_Q1_0));
    CHECK(ct_precision_policy_is_protected(&p, "token_embd.weight"));
    CHECK(!ct_precision_policy_is_protected(&p, "blk.0.ffn_gate_exps.weight"));
    CHECK(ct_precision_policy_project(&p, 7, CT_PRECISION_Q1_0, &d));
    CHECK(d.projected_mac_per_token == 170 && d.projected_resident_bytes == 1700);
    CHECK(!ct_precision_policy_project(&p, 8, CT_PRECISION_Q1_0, &d));
    CHECK(!ct_precision_policy_project(&p, 4, (ct_precision_t)-1, &d));
    CHECK(ct_precision_policy_project(&p, 4, CT_PRECISION_MXFP4, &d));
    CHECK(d.projected_resident_bytes == 700);

    /* Alternating candidates do not satisfy consecutive hysteresis. */
    CHECK(ct_precision_policy_observe(&p, &up, &d));
    up.requested_experts_per_layer = 5;
    CHECK(ct_precision_policy_observe(&p, &up, &d));
    CHECK(p.current.experts_per_layer == 4);
    up.requested_experts_per_layer = 6;

    CHECK(ct_precision_policy_observe(&p, &up, &d));
    CHECK(p.current.experts_per_layer == 4);
    CHECK(ct_precision_policy_observe(&p, &up, &d));
    CHECK(p.current.experts_per_layer == 6 && p.current.precision == CT_PRECISION_MXFP4);
    CHECK(d.changed && !p.current.changed && p.generation == 2);
    CHECK(ct_precision_policy_rollback(&p, &d));
    CHECK(p.current.experts_per_layer == 4 && p.rollback_count == 1);
    CHECK(d.changed && !p.current.changed && p.generation == 3);
    CHECK(!ct_precision_policy_rollback(&p, &d));

    p.cooldown_remaining = 0;
    up.requested_experts_per_layer = 7;
    CHECK(ct_precision_policy_observe(&p, &up, &d));
    CHECK(ct_precision_policy_observe(&p, &up, &d));
    CHECK(p.current.experts_per_layer == 4); /* quality callback rejected */

    up.requested_experts_per_layer = 6;
    up.quality_signal_good = false;
    CHECK(ct_precision_policy_observe(&p, &up, &d));
    CHECK(p.current.experts_per_layer == 4);

    cfg = config(&quality_limit);
    cfg.budget.mac_cost_permille[CT_PRECISION_FP32] = 0;
    CHECK(!ct_precision_policy_init(&p, &cfg, 4, CT_PRECISION_Q1_0));

    /* Observe-only ring is bounded and never returns a policy decision. */
    cfg = config(&quality_limit);
    ct_precision_observer_config_t oc = {CT_PRECISION_MODE_OBSERVE, cfg.manifest, 2};
    ct_precision_observer_t observer;
    CHECK(ct_precision_observer_init(&observer, &oc));
    float golden_before[4]={1.0f,-2.0f,3.5f,0.0f},golden_after[4];
    memcpy(golden_after,golden_before,sizeof(golden_before));
    ct_precision_observer_event_t ev = {1, 7, 0, 0.75f, 3.0f,
        CT_PRECISION_MXFP4, true, 4096, 123, 9};
    CHECK(ct_precision_observer_emit(&observer, &ev));
    CHECK(!memcmp(golden_before,golden_after,sizeof(golden_before))); /* observer has no output/decision channel */
    ev.expert=8;CHECK(ct_precision_observer_emit(&observer, &ev));
    ev.expert=9;ev.cache_hit=false;CHECK(ct_precision_observer_emit(&observer, &ev));
    ct_precision_observer_event_t events[2];
    CHECK(ct_precision_observer_snapshot(&observer,events,2)==2&&events[0].expert==8&&events[1].expert==9);
    ct_precision_observer_metrics_t om=ct_precision_observer_metrics(&observer);
    CHECK(om.events_seen==3&&om.events_retained==2&&om.events_overwritten==1&&om.cache_hits==2);
    CHECK(!memcmp(&observer.config.manifest,&cfg.manifest,sizeof(cfg.manifest)));
    ct_precision_observer_destroy(&observer);
    oc.mode=CT_PRECISION_MODE_OBSERVE;oc.capacity=128;
    CHECK(ct_precision_observer_init(&observer,&oc)&&ct_precision_observer_attachable(&observer));
    thrd_t workers[4];emit_args_t args[4];bool threads_ok=true;uint32_t created=0;
    for(uint32_t i=0;i<4;i++){args[i].observer=&observer;args[i].id=i;if(thrd_create(&workers[i],concurrent_emit,&args[i])!=thrd_success){threads_ok=false;break;}created++;}
    for(uint32_t i=0;i<created;i++){int rc=1;thrd_join(workers[i],&rc);if(rc)threads_ok=false;}
    CHECK(threads_ok);
    om=ct_precision_observer_metrics(&observer);
    CHECK(!threads_ok||(om.events_seen==2000&&om.events_retained==128&&om.events_overwritten==1872&&om.cache_hits==1000));
    observer.config.manifest.policy_hash[0]='0';
    CHECK(!ct_precision_observer_attachable(&observer)&&!ct_precision_observer_emit(&observer,&ev));
    ct_precision_observer_destroy(&observer);
    oc.mode=CT_PRECISION_MODE_ENFORCE;
    CHECK(!ct_precision_observer_init(&observer,&oc));
    oc.mode=CT_PRECISION_MODE_DISABLED;oc.capacity=0;
    CHECK(ct_precision_observer_init(&observer,&oc)&&ct_precision_observer_emit(&observer,&ev));
    CHECK(ct_precision_observer_metrics(&observer).events_seen==0);
    ct_precision_observer_destroy(&observer);

    printf("precision_policy: %d tests, %d failures\n", tests, fails);
    return fails ? 1 : 0;
}
