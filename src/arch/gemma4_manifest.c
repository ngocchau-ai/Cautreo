#include "arch/gemma4_manifest.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static bool add(uint64_t*a,uint64_t b){if(UINT64_MAX-*a<b)return false;*a+=b;return true;}
static bool elems(const gguf_tensor_info_t*t,uint64_t*out){uint64_t n=1;if(!t||!t->n_dims||t->n_dims>4)return false;for(uint32_t i=0;i<t->n_dims;i++){if(!t->dims[i]||n>UINT64_MAX/t->dims[i])return false;n*=t->dims[i];}*out=n;return true;}
static bool storage(const gguf_tensor_info_t*t,uint64_t*out){uint64_t n;if(!elems(t,&n))return false;uint64_t blocks,bytes;switch(t->type){case GGML_TYPE_F32:bytes=4;break;case GGML_TYPE_F16:case GGML_TYPE_BF16:bytes=2;break;case GGML_TYPE_Q4_K:blocks=(n+255)/256;if(blocks>UINT64_MAX/144)return false;*out=blocks*144;return true;case GGML_TYPE_Q6_K:blocks=(n+255)/256;if(blocks>UINT64_MAX/210)return false;*out=blocks*210;return true;default:return false;}if(n>UINT64_MAX/bytes)return false;*out=n*bytes;return true;}
typedef struct {const char*tail;uint64_t d0,d1;bool matrix;} layer_spec_t;
static const layer_spec_t layer_specs[CT_GEMMA4_LAYER_TENSOR_COUNT]={
 {"attn_norm.weight",2560,0,false},{"attn_q.weight",2560,2048,true},
 {"attn_k.weight",2560,512,true},{"attn_v.weight",2560,512,true},
 {"attn_output.weight",2048,2560,true},{"attn_q_norm.weight",256,0,false},
 {"attn_k_norm.weight",256,0,false},{"post_attention_norm.weight",2560,0,false},
 {"ffn_norm.weight",2560,0,false},{"ffn_gate.weight",2560,10240,true},
 {"ffn_up.weight",2560,10240,true},{"ffn_down.weight",10240,2560,true},
 {"post_ffw_norm.weight",2560,0,false},{"inp_gate.weight",2560,256,true},
 {"proj.weight",256,2560,true},{"layer_output_scale.weight",1,0,false},
 {"post_norm.weight",2560,0,false}
};
static bool type_ok(ggml_type_t t,bool matrix){
 if(!matrix)return t==GGML_TYPE_F32||t==GGML_TYPE_F16||t==GGML_TYPE_BF16;
 return t==GGML_TYPE_F16||t==GGML_TYPE_BF16||t==GGML_TYPE_Q4_K||t==GGML_TYPE_Q6_K;
}
static bool shape_ok(const gguf_tensor_info_t*t,uint64_t d0,uint64_t d1){
 return t&&t->n_dims==(d1?2u:1u)&&t->dims[0]==d0&&(!d1||t->dims[1]==d1);
}
bool ct_gemma4_tensor_catalog_init(const gguf_file_t*g,ct_gemma4_tensor_catalog_t*out){
 if(!g||!out||g->n_tensors>SIZE_MAX/sizeof(*g->tensors)||(g->n_tensors&&!g->tensors))return false;
 ct_gemma4_tensor_catalog_t c={0};c.gguf=g;
 for(uint64_t i=0;i<g->n_tensors;i++){
  const gguf_tensor_info_t*t=&g->tensors[i];if(!t->name||!*t->name)return false;
  for(uint64_t j=0;j<i;j++)if(!strcmp(t->name,g->tensors[j].name))return false;
  if(!strcmp(t->name,"token_embd.weight")){if(!shape_ok(t,2560,262144)||!type_ok(t->type,true))return false;c.token_embedding=t;continue;}
  if(!strcmp(t->name,"output_norm.weight")){if(!shape_ok(t,2560,0)||!type_ok(t->type,false))return false;c.output_norm=t;continue;}
  if(!strcmp(t->name,"output.weight"))return false; /* Gemma4 artifact is tied. */
  unsigned l;char tail[96];if(sscanf(t->name,"blk.%u.%95s",&l,tail)==2){
   if(l>=CT_GEMMA4_TEXT_LAYERS)return false;
   bool known=false;for(uint32_t k=0;k<CT_GEMMA4_LAYER_TENSOR_COUNT;k++)if(!strcmp(tail,layer_specs[k].tail)){
    uint64_t d0=layer_specs[k].d0,d1=layer_specs[k].d1;known=true;
    if((l+1)%6==0){if(k==CT_GEMMA4_ATTN_Q)d1=4096;else if(k==CT_GEMMA4_ATTN_K||k==CT_GEMMA4_ATTN_V)d1=1024;else if(k==CT_GEMMA4_ATTN_OUTPUT)d0=4096;else if(k==CT_GEMMA4_ATTN_Q_NORM||k==CT_GEMMA4_ATTN_K_NORM)d0=512;}
    if(c.layer[l][k]||!shape_ok(t,d0,d1)||!type_ok(t->type,layer_specs[k].matrix))return false;
    c.layer[l][k]=t;break;
   }
   if(!known)return false;
  }
 }
 if(!c.token_embedding||!c.output_norm)return false;
 for(uint32_t l=0;l<CT_GEMMA4_TEXT_LAYERS;l++)for(uint32_t k=0;k<CT_GEMMA4_LAYER_TENSOR_COUNT;k++)if(!c.layer[l][k])return false;
 c.output_weight=c.token_embedding;c.output_tied=true;*out=c;return true;
}
const gguf_tensor_info_t *ct_gemma4_tensor_catalog_layer(const ct_gemma4_tensor_catalog_t*c,uint32_t l,ct_gemma4_layer_tensor_t t){return c&&c->gguf&&l<CT_GEMMA4_TEXT_LAYERS&&(unsigned)t<CT_GEMMA4_LAYER_TENSOR_COUNT?c->layer[l][t]:NULL;}
const gguf_tensor_info_t *ct_gemma4_tensor_catalog_find(const ct_gemma4_tensor_catalog_t*c,const char*n){
 if(!c||!c->gguf||!n||!*n)return NULL;if(!strcmp(n,"output.weight"))return c->output_tied?c->output_weight:NULL;
 if(!strcmp(n,"token_embd.weight"))return c->token_embedding;if(!strcmp(n,"output_norm.weight"))return c->output_norm;
 unsigned l;char tail[96];if(sscanf(n,"blk.%u.%95s",&l,tail)!=2||l>=CT_GEMMA4_TEXT_LAYERS)return NULL;
 for(uint32_t k=0;k<CT_GEMMA4_LAYER_TENSOR_COUNT;k++)if(!strcmp(tail,layer_specs[k].tail))return c->layer[l][k];return NULL;
}
bool ct_gemma4_tensor_is_protected(const char*n){if(!n||!*n)return false;return strstr(n,"norm.weight")||!strcmp(n,"token_embd.weight")||!strcmp(n,"per_layer_token_embd.weight")||!strcmp(n,"rope_freqs.weight")||!strncmp(n,"mm.",3)||strstr(n,"router")||strstr(n,"gate_inp")||strstr(n,"inp_gate");}
bool ct_gemma4_manifest_validate(const ct_gemma4_manifest_t*m){return m&&m->layers==42&&m->context&&m->embedding==2560&&m->ffn==10240&&m->heads==8&&m->kv_heads==2&&m->key_dim==512&&m->value_dim==512&&m->rope_dim==512&&m->sliding_window==512&&m->total_params&&m->active_params&&m->active_params<=m->total_params&&m->experts==0&&m->top_k==0&&!m->has_router&&!m->has_shared_expert&&m->tensor_count>0&&m->protected_tensor_count>0&&m->protected_resident_bytes<=m->total_tensor_storage_bytes;}
bool ct_gemma4_manifest_parse(const gguf_file_t*g,ct_gemma4_manifest_t*out){ct_gemma4_tensor_catalog_t catalog;if(!g||!out||strcmp(gguf_get_string(g,"general.architecture",""),"gemma4")||!ct_gemma4_tensor_catalog_init(g,&catalog))return false;ct_gemma4_manifest_t m={0};m.layers=(uint32_t)gguf_get_int(g,"gemma4.block_count",0);m.context=(uint32_t)gguf_get_int(g,"gemma4.context_length",0);m.embedding=(uint32_t)gguf_get_int(g,"gemma4.embedding_length",0);m.ffn=(uint32_t)gguf_get_int(g,"gemma4.feed_forward_length",0);m.heads=(uint32_t)gguf_get_int(g,"gemma4.attention.head_count",0);m.kv_heads=(uint32_t)gguf_get_int(g,"gemma4.attention.head_count_kv",0);m.key_dim=(uint32_t)gguf_get_int(g,"gemma4.attention.key_length",0);m.value_dim=(uint32_t)gguf_get_int(g,"gemma4.attention.value_length",0);m.swa_key_dim=(uint32_t)gguf_get_int(g,"gemma4.attention.key_length_swa",0);m.swa_value_dim=(uint32_t)gguf_get_int(g,"gemma4.attention.value_length_swa",0);m.sliding_window=(uint32_t)gguf_get_int(g,"gemma4.attention.sliding_window",0);m.shared_kv_layers=(uint32_t)gguf_get_int(g,"gemma4.attention.shared_kv_layers",0);m.rope_dim=(uint32_t)gguf_get_int(g,"gemma4.rope.dimension_count",0);m.swa_rope_dim=(uint32_t)gguf_get_int(g,"gemma4.rope.dimension_count_swa",0);m.rope_base=gguf_get_float(g,"gemma4.rope.freq_base",0);m.swa_rope_base=gguf_get_float(g,"gemma4.rope.freq_base_swa",0);m.rms_epsilon=gguf_get_float(g,"gemma4.attention.layer_norm_rms_epsilon",0);m.total_params=(uint64_t)gguf_get_int(g,"general.parameter_count",0);m.file_type=(uint32_t)gguf_get_int(g,"general.file_type",UINT32_MAX);m.tensor_count=(uint32_t)g->n_tensors;
 uint32_t core[42]={0};for(uint64_t i=0;i<g->n_tensors;i++){const gguf_tensor_info_t*t=&g->tensors[i];uint64_t sz,n;if(!storage(t,&sz)||!add(&m.total_tensor_storage_bytes,sz)||!elems(t,&n))return false;if(strncmp(t->name,"a.",2)&&strncmp(t->name,"v.",2)&&strncmp(t->name,"mm.",3))if(!add(&m.active_params,n))return false;if(ct_gemma4_tensor_is_protected(t->name)){m.protected_tensor_count++;if(!add(&m.protected_resident_bytes,sz))return false;}unsigned l;char tail[96];if(sscanf(t->name,"blk.%u.%95s",&l,tail)==2&&l<42){if(!strcmp(tail,"attn_q.weight"))core[l]|=1;if(!strcmp(tail,"attn_k.weight"))core[l]|=2;if(!strcmp(tail,"attn_v.weight"))core[l]|=4;if(!strcmp(tail,"attn_output.weight"))core[l]|=8;if(!strcmp(tail,"ffn_gate.weight"))core[l]|=16;if(!strcmp(tail,"ffn_up.weight"))core[l]|=32;if(!strcmp(tail,"ffn_down.weight"))core[l]|=64;}if(t->n_dims>=2&&!strstr(t->name,"norm")&&(!strncmp(t->name,"blk.",4)||!strcmp(t->name,"token_embd.weight")))if(!add(&m.estimated_mac_per_token,n))return false;if(strstr(t->name,"router")){m.has_router=true;} }
 for(uint32_t l=0;l<m.layers&&l<42;l++)if(core[l]!=127)return false;
 *out=m;return ct_gemma4_manifest_validate(out);}
