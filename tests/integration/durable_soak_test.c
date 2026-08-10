#include "durable_agent/durable_agent.h"
#include "model_adapter/model_adapter.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WORKERS 6
typedef struct{int id,calls,fail;} worker_t;
typedef struct{ct_durable_persist_point_t point;int fired;} fault_t;
static bool hk(ct_durable_persist_point_t p,void*u){fault_t*f=u;if(!f->fired&&p==f->point){f->fired=1;return false;}return true;}
static bool op_open(const ct_model_adapter_spec_t*s,void*u,void**c){(void)s;*c=u;return true;}static void op_close(void*c){(void)c;}
static bool op_load(void*c,ct_model_adapter_info_t*i){(void)c;i->n_vocab=256;i->max_context=1024;return true;}
static int32_t*tok(void*c,const char*s,size_t*n){(void)c;*n=strlen(s);int32_t*p=malloc((*n?*n:1)*sizeof(*p));for(size_t i=0;i<*n;i++)p[i]=(unsigned char)s[i];return p;}
static char*detok(void*c,const int32_t*t,size_t n){worker_t*w=c;(void)t;(void)n;char*p=malloc(32);if(p)snprintf(p,32,"worker-%d-call-%d",w->id,w->calls);return p;}
static bool gen(void*c,const int32_t*p,size_t n,uint32_t m,float z,int32_t**o,size_t*on){worker_t*w=c;(void)p;(void)n;(void)m;(void)z;w->calls++;*o=malloc(sizeof(**o));if(!*o)return false;**o=1;*on=1;return true;}
static const ct_model_adapter_ops_t OPS={CT_MODEL_ADAPTER_ABI_VERSION,sizeof(ct_model_adapter_ops_t),"soak-model",op_open,op_close,op_load,tok,detok,gen,NULL,NULL};
static void ck(worker_t*w,int ok){if(!ok)w->fail++;}
static DWORD WINAPI run(void*arg){worker_t*w=arg;char cp[64],mem[64],lock[72],tid[32],key[32];snprintf(cp,sizeof(cp),"build/soak-%d.chk",w->id);snprintf(mem,sizeof(mem),"build/soak-%d.mem",w->id);snprintf(lock,sizeof(lock),"%s.lock",cp);snprintf(tid,sizeof(tid),"soak-task-%d",w->id);snprintf(key,sizeof(key),"soak-key-%d",w->id);remove(cp);remove(mem);remove(lock);
 ct_engine_options_t eo={0};eo.adapter_name="soak-model";eo.adapter_user_data=w;eo.adapter_spec.abi_version=CT_MODEL_ADAPTER_ABI_VERSION;eo.adapter_spec.struct_size=sizeof(eo.adapter_spec);ct_engine_t*e=ct_engine_create(&eo);ck(w,e&&ct_engine_load(e));ct_durable_step_t steps[]={{"first",NULL},{"tool","lookup"},{"last",NULL}};fault_t f={(ct_durable_persist_point_t)(w->id%4),0};ct_durable_options_t o={0};o.task_id=tid;o.idempotency_key=key;o.checkpoint_path=cp;o.steps=steps;o.step_count=3;o.memory=(ct_memory_options_t){CT_MEMORY_PERSIST_COLD_LOG,mem,16};ct_agent_profile_default(&o.profile);o.max_output_tokens=1;o.persistence_hook=hk;o.persistence_hook_userdata=&f;ct_durable_agent_t*a=NULL;ck(w,ct_durable_agent_start(e,&o,&a)==CT_DURABLE_OK);ck(w,ct_durable_agent_step(a,1,NULL,NULL)==CT_DURABLE_IO);ct_durable_agent_close(a);f.fired=1;ck(w,ct_durable_agent_resume(e,&o,&a)==CT_DURABLE_OK);if(ct_durable_agent_completed_steps(a)==0)ck(w,ct_durable_agent_step(a,2,NULL,NULL)==CT_DURABLE_OK);ck(w,w->calls==1);
 ck(w,ct_durable_agent_step(a,3,NULL,NULL)==CT_DURABLE_NEEDS_TOOL);f.point=(ct_durable_persist_point_t)((w->id+1)%4);f.fired=0;ck(w,ct_durable_agent_apply_tool_result(a,"lookup",tid,strlen(tid),4)==CT_DURABLE_IO);ct_durable_agent_close(a);f.fired=1;ck(w,ct_durable_agent_resume(e,&o,&a)==CT_DURABLE_OK);if(ct_durable_agent_completed_steps(a)==1)ck(w,ct_durable_agent_apply_tool_result(a,"lookup",tid,strlen(tid),5)==CT_DURABLE_OK);
 if((w->id&1)==0){ck(w,ct_durable_agent_cancel(a,6)==CT_DURABLE_CANCELLED);ck(w,ct_durable_agent_step(a,7,NULL,NULL)==CT_DURABLE_CANCELLED);}else{f.point=(ct_durable_persist_point_t)((w->id+2)%4);f.fired=0;ck(w,ct_durable_agent_step(a,6,NULL,NULL)==CT_DURABLE_IO);ct_durable_agent_close(a);f.fired=1;ct_durable_status_t rs=ct_durable_agent_resume(e,&o,&a);if(rs==CT_DURABLE_OK)rs=ct_durable_agent_step(a,7,NULL,NULL);ck(w,rs==CT_DURABLE_DONE);ck(w,w->calls==2);}
 ct_durable_agent_close(a);ct_engine_destroy(e);remove(cp);remove(mem);remove(lock);return 0;}
int main(void){ct_model_adapter_registry_reset_for_tests();if(!ct_model_adapter_register(&OPS))return 1;worker_t w[WORKERS]={0};HANDLE th[WORKERS];for(int i=0;i<WORKERS;i++){w[i].id=i;th[i]=CreateThread(NULL,0,run,&w[i],0,NULL);}WaitForMultipleObjects(WORKERS,th,TRUE,INFINITE);int fails=0;for(int i=0;i<WORKERS;i++){CloseHandle(th[i]);printf("  worker %d: %s calls=%d\n",i,w[i].fail?"FAIL":"PASS",w[i].calls);fails+=w[i].fail;}printf("%s (%d failures)\n",fails?"FAIL":"PASS",fails);return fails?1:0;}
