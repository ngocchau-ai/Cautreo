#include "engine/engine.h"
#include "model_adapter/model_adapter.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(c,n) do { if(c) printf("  PASS %s\n",n); else {printf("  FAIL %s\n",n); failures++;}} while(0)

typedef struct { int loaded, resets; ct_model_adapter_metrics_t metrics; } mock_t;
static bool mock_open(const ct_model_adapter_spec_t *s, void *u, void **ctx) {
    (void)s; *ctx = u; return u != NULL;
}
static void mock_close(void *ctx) { (void)ctx; }
static bool mock_load(void *ctx, ct_model_adapter_info_t *i) {
    mock_t *m = ctx; m->loaded++;
    i->n_vocab=256; i->n_layers=2; i->max_context=128; return true;
}
static int32_t *mock_tok(void *ctx,const char *s,size_t *n) {
    (void)ctx; *n=strlen(s); int32_t *p=malloc(*n*sizeof(*p));
    for(size_t i=0;i<*n;i++) p[i]=(unsigned char)s[i];
    return p;
}
static char *mock_detok(void *ctx,const int32_t *t,size_t n) {
    (void)ctx; char *p=malloc(n+1); for(size_t i=0;i<n;i++)p[i]=(char)t[i];p[n]=0;return p;
}
static bool mock_gen(void *ctx,const int32_t *p,size_t np,uint32_t max,float temp,int32_t **out,size_t *n) {
    mock_t *m=ctx;(void)p;(void)np;(void)temp;*n=max;*out=malloc(max*sizeof(**out));
    if(!*out)return false;
    for(uint32_t i=0;i<max;i++)(*out)[i]=(int32_t)(42+i);
    m->metrics.prompt_tokens+=np;m->metrics.generated_tokens+=max;return true;
}
static bool mock_reset(void *ctx){((mock_t*)ctx)->resets++;return true;}
static bool mock_metrics(void *ctx,ct_model_adapter_metrics_t *m){*m=((mock_t*)ctx)->metrics;return true;}

static const ct_model_adapter_ops_t MOCK={
 CT_MODEL_ADAPTER_ABI_VERSION,sizeof(ct_model_adapter_ops_t),"mock",
 mock_open,mock_close,mock_load,mock_tok,mock_detok,mock_gen,mock_reset,mock_metrics,0};

int main(void){
 ct_model_adapter_registry_reset_for_tests();
 CHECK(ct_model_adapter_register(&MOCK),"register versioned adapter");
 CHECK(!ct_model_adapter_register(&MOCK),"reject duplicate adapter");
 CHECK(ct_model_adapter_count()==1 && ct_model_adapter_find("mock")==&MOCK,"registry lookup");
 mock_t m={0};m.metrics.decode_tps=7.5;m.metrics.memory_bytes=1234;
 ct_engine_options_t o={0};o.adapter_name="mock";o.adapter_user_data=&m;o.ctx_size=64;
 o.adapter_spec.abi_version=CT_MODEL_ADAPTER_ABI_VERSION;o.adapter_spec.struct_size=sizeof(o.adapter_spec);
 ct_engine_t *e=ct_engine_create(&o);CHECK(e!=NULL,"attach arbitrary adapter model");
 CHECK(ct_engine_load(e) && m.loaded==1,"adapter load dispatch");
 size_t n=0;int32_t *t=ct_engine_tokenize(e,"abc",&n);CHECK(t&&n==3,"adapter tokenize dispatch");
 ct_generation_t g;CHECK(ct_engine_generate(e,t,n,3,0,&g),"adapter generate dispatch");
 CHECK(g.n_tokens==3&&g.tokens[0]==42&&g.gen_tps==7.5,"adapter result and metrics");
 ct_engine_free_tokens(t);ct_engine_free_generation(&g);
 CHECK(ct_engine_kv_reset(e)&&m.resets==1,"adapter kv reset dispatch");
 mock_t m2={0};o.adapter_user_data=&m2;
 ct_engine_t *e2=ct_engine_create(&o);CHECK(e2!=NULL,"create second adapter session");
 CHECK(ct_engine_kv_reset(e2)&&m2.resets==1&&m.resets==1,"kv reset is isolated per engine session");
 CHECK(ct_engine_kv_reuse_capability(e)==CT_ENGINE_KV_REUSE_UNSUPPORTED&&
       ct_engine_kv_reuse_capability(e2)==CT_ENGINE_KV_REUSE_UNSUPPORTED,
       "reuse unsupported for both sessions");
 CHECK(ct_engine_memory_used(e)==1234,"adapter memory metric");
 CHECK(!ct_model_adapter_benchmark_gate(&m.metrics,15.0),"15 tok/s gate does not fabricate pass");
 CHECK(ct_model_adapter_benchmark_gate(&m.metrics,7.0),"measured configurable gate");
 ct_engine_destroy(e);
 ct_engine_destroy(e2);
 printf("=== Result: %d failures ===\n",failures);return failures?1:0;
}
