#include "agent/agent.h"
#include "model_adapter/model_adapter.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(x,n) do{if(x)printf("  PASS %s\n",n);else{printf("  FAIL %s\n",n);failures++;}}while(0)
typedef struct { size_t calls; const char *response; bool unstable_decode; } scripted_t;
static bool op_open(const ct_model_adapter_spec_t*s,void*u,void**c){(void)s;*c=u;return u!=NULL;}
static void op_close(void*c){(void)c;}
static bool op_load(void*c,ct_model_adapter_info_t*i){(void)c;memset(i,0,sizeof(*i));i->n_vocab=256;i->max_context=512;return true;}
static int32_t*op_tok(void*c,const char*s,size_t*n){(void)c;*n=strlen(s);if(!*n)return NULL;int32_t*t=malloc(*n*sizeof(*t));if(!t)return NULL;for(size_t i=0;i<*n;i++)t[i]=(unsigned char)s[i];return t;}
static char*op_detok(void*c,const int32_t*t,size_t n){scripted_t*m=c;char*s=malloc(n+1);if(!s)return NULL;for(size_t i=0;i<n;i++)s[i]=(char)t[i];if(m->unstable_decode&&n>=2)s[0]='z';s[n]=0;return s;}
static bool op_gen(void*c,const int32_t*p,size_t np,uint32_t max,float temp,int32_t**out,size_t*n){(void)p;(void)np;(void)temp;scripted_t*m=c;m->calls++;const char*r=m->response?m->response:"x!tail";*n=strlen(r);if(*n>max)*n=max;*out=malloc(*n*sizeof(**out));if(!*out)return false;for(size_t i=0;i<*n;i++)(*out)[i]=(unsigned char)r[i];return true;}
static const ct_model_adapter_ops_t OPS={CT_MODEL_ADAPTER_ABI_VERSION,sizeof(ct_model_adapter_ops_t),"agent-context-scripted",op_open,op_close,op_load,op_tok,op_detok,op_gen,NULL,NULL};
typedef struct { char text[64]; size_t len; int terminal; ct_agent_finish_reason_t reason; bool abort_data,reject_terminal,invalid_utf8_chunk; } text_cb_t;
static bool valid_utf8(const char*s,size_t n){size_t i=0;while(i<n){unsigned char c=(unsigned char)s[i];size_t k;if(c<0x80){i++;continue;}if(c>=0xC2&&c<=0xDF)k=2;else if(c>=0xE0&&c<=0xEF)k=3;else if(c>=0xF0&&c<=0xF4)k=4;else return false;if(n-i<k)return false;for(size_t j=1;j<k;j++)if(((unsigned char)s[i+j]&0xC0)!=0x80)return false;i+=k;}return true;}
static bool text_cb(const char *text,size_t n,bool done,ct_agent_finish_reason_t reason,void*ud){text_cb_t*c=ud;if(done){c->terminal++;c->reason=reason;return !c->reject_terminal;}if(!valid_utf8(text,n))c->invalid_utf8_chunk=true;if(c->abort_data)return false;if(c->len+n>=sizeof(c->text))return false;memcpy(c->text+c->len,text,n);c->len+=n;c->text[c->len]=0;return true;}

int main(void){
 ct_model_adapter_registry_reset_for_tests();CHECK(ct_model_adapter_register(&OPS),"register scripted adapter");
 scripted_t model={0};ct_engine_options_t eo={0};eo.adapter_name="agent-context-scripted";eo.adapter_user_data=&model;eo.adapter_spec.abi_version=CT_MODEL_ADAPTER_ABI_VERSION;eo.adapter_spec.struct_size=sizeof(eo.adapter_spec);ct_engine_t*e=ct_engine_create(&eo);CHECK(e&&ct_engine_load(e),"engine load");
 ct_agent_profile_t profile;ct_agent_profile_default(&profile);profile.max_context=220;profile.reserve_output=20;strcpy(profile.stop_strings[0],"!");profile.stop_count=1;
 char system_prompt[102];memset(system_prompt,'s',100);system_prompt[100]=0;
 char user_prompt[102];memset(user_prompt,'u',100);user_prompt[100]=0;
 ct_agent_options_t opts={0};opts.profile=&profile;opts.system_prompt=system_prompt;opts.max_gen_tokens=20;opts.use_waste_core=false;opts.context_mode=CT_AGENT_CONTEXT_CCE;
 ct_agent_t*a=ct_agent_create(e,NULL,&opts);CHECK(a!=NULL,"create opt-in CCE agent");
 char*reply=ct_agent_chat(a,user_prompt);CHECK(reply&&!strcmp(reply,"x"),"CCE final response applies profile stop");
 CHECK(model.calls==3,"oversized context uses two chains plus final synthesis");
 CHECK(ct_agent_turn_count(a)==2,"CCE result follows legacy history contract");free(reply);ct_agent_destroy(a);

 strcpy(profile.id,"chatml");opts.profile=&profile;
 CHECK(ct_agent_create(e,NULL,&opts)==NULL,"CCE refuses incompatible non-legacy renderer");
 strcpy(profile.id,"legacy");

 size_t before=model.calls;opts.system_prompt=NULL;opts.context_mode=CT_AGENT_CONTEXT_MANAGER;
 a=ct_agent_create(e,NULL,&opts);reply=ct_agent_chat(a,"short");
 CHECK(reply&&!strcmp(reply,"x"),"ContextManager opt-in uses exact build and stop matcher");
 CHECK(model.calls==before+1,"ContextManager short request remains single generation");
 free(reply);ct_agent_destroy(a);ct_engine_destroy(e);

 /* Decoded stream: stop spans token callbacks, exact emitted text is committed. */
 model.calls=0;model.response="x!tail";e=ct_engine_create(&eo);CHECK(e&&ct_engine_load(e),"reload stream engine");
 opts.use_waste_core=true;
 a=ct_agent_create(e,NULL,&opts);text_cb_t stream={0};
 CHECK(ct_agent_chat_stream_text(a,"stream",text_cb,&stream),"decoded text stream completes at stop");
 CHECK(!strcmp(stream.text,"x")&&stream.terminal==1&&stream.reason==CT_AGENT_FINISH_STOP,
       "cross-chunk stop is removed with explicit finish reason");
 const ct_turn_t*turn=ct_agent_get_turn(a,1);CHECK(turn&&!strcmp(turn->content,"x"),"exact assistant text committed to history");
 CHECK(ct_agent_memory_entries(a)==1,"decoded stream updates correlative memory once");
 ct_agent_destroy(a);
 a=ct_agent_create(e,NULL,&opts);memset(&stream,0,sizeof(stream));stream.abort_data=true;
 CHECK(!ct_agent_chat_stream_text(a,"abort",text_cb,&stream),"consumer abort returns false");
 CHECK(ct_agent_turn_count(a)==0&&stream.terminal==0,"aborted partial text is not committed");
 ct_agent_destroy(a);

 model.response="A\xE2\x82\xAC!tail";model.unstable_decode=false;
 a=ct_agent_create(e,NULL,&opts);memset(&stream,0,sizeof(stream));
 CHECK(ct_agent_chat_stream_text(a,"utf8",text_cb,&stream),"UTF-8 stream completes");
 CHECK(!stream.invalid_utf8_chunk&&!strcmp(stream.text,"A\xE2\x82\xAC"),"callbacks never receive partial UTF-8 code points");
 ct_agent_destroy(a);

 model.response="xy";model.unstable_decode=true;
 a=ct_agent_create(e,NULL,&opts);memset(&stream,0,sizeof(stream));
 CHECK(!ct_agent_chat_stream_text(a,"unstable",text_cb,&stream),"non-prefix-stable detokenizer fails closed");
 CHECK(ct_agent_turn_count(a)==0,"unstable decode does not commit history");
 ct_agent_destroy(a);model.unstable_decode=false;

 model.response="!tail";a=ct_agent_create(e,NULL,&opts);memset(&stream,0,sizeof(stream));
 CHECK(ct_agent_chat_stream_text(a,"zero-stop",text_cb,&stream)&&stream.len==0&&
       stream.reason==CT_AGENT_FINISH_STOP,"stop at byte zero leaks no content");
 turn=ct_agent_get_turn(a,1);CHECK(turn&&turn->content[0]=='\0',"empty stopped assistant committed exactly");
 ct_agent_destroy(a);

 model.response="ok";a=ct_agent_create(e,NULL,&opts);memset(&stream,0,sizeof(stream));stream.reject_terminal=true;
 CHECK(!ct_agent_chat_stream_text(a,"terminal-reject",text_cb,&stream),"terminal callback rejection aborts transaction");
 CHECK(ct_agent_turn_count(a)==0,"terminal rejection commits no history");
 ct_agent_destroy(a);ct_engine_destroy(e);
 printf("%s (%d failures)\n",failures?"FAIL":"PASS",failures);return failures?1:0;
}
