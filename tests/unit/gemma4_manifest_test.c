#include "arch/gemma4_manifest.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x,m) do{if(!(x)){printf("FAIL %s\n",m);f++;}}while(0)

static const char *tails[CT_GEMMA4_LAYER_TENSOR_COUNT]={
 "attn_norm.weight","attn_q.weight","attn_k.weight","attn_v.weight",
 "attn_output.weight","attn_q_norm.weight","attn_k_norm.weight",
 "post_attention_norm.weight","ffn_norm.weight","ffn_gate.weight",
 "ffn_up.weight","ffn_down.weight","post_ffw_norm.weight","inp_gate.weight",
 "proj.weight","layer_output_scale.weight","post_norm.weight"};
static const uint64_t dims[CT_GEMMA4_LAYER_TENSOR_COUNT][2]={
 {2560,0},{2560,2048},{2560,512},{2560,512},{2048,2560},{256,0},{256,0},
 {2560,0},{2560,0},{2560,10240},{2560,10240},{10240,2560},{2560,0},
 {2560,256},{256,2560},{1,0},{2560,0}};

static void fixture(gguf_file_t*g,gguf_tensor_info_t*t,char names[][64]){
 size_t n=0;memset(g,0,sizeof(*g));
 snprintf(names[n],64,"token_embd.weight");t[n]=(gguf_tensor_info_t){names[n],2,{2560,262144},GGML_TYPE_Q6_K,0};n++;
 snprintf(names[n],64,"output_norm.weight");t[n]=(gguf_tensor_info_t){names[n],1,{2560},GGML_TYPE_F32,0};n++;
 for(unsigned l=0;l<CT_GEMMA4_TEXT_LAYERS;l++)for(unsigned k=0;k<CT_GEMMA4_LAYER_TENSOR_COUNT;k++,n++){
  snprintf(names[n],64,"blk.%u.%s",l,tails[k]);t[n].name=names[n];t[n].n_dims=dims[k][1]?2:1;
  t[n].dims[0]=dims[k][0];t[n].dims[1]=dims[k][1];t[n].type=dims[k][1]?GGML_TYPE_Q4_K:GGML_TYPE_F32;
  if((l+1)%6==0){if(k==CT_GEMMA4_ATTN_Q)t[n].dims[1]=4096;else if(k==CT_GEMMA4_ATTN_K||k==CT_GEMMA4_ATTN_V)t[n].dims[1]=1024;else if(k==CT_GEMMA4_ATTN_OUTPUT)t[n].dims[0]=4096;else if(k==CT_GEMMA4_ATTN_Q_NORM||k==CT_GEMMA4_ATTN_K_NORM)t[n].dims[0]=512;}
 }
 g->n_tensors=n;g->tensors=t;
}
int main(void){
 int f=0;enum{N=2+CT_GEMMA4_TEXT_LAYERS*CT_GEMMA4_LAYER_TENSOR_COUNT};
 gguf_tensor_info_t*t=calloc(N,sizeof(*t));char(*names)[64]=calloc(N,sizeof(*names));gguf_file_t g;
 CHECK(t&&names,"fixture allocation");if(!t||!names)return 1;fixture(&g,t,names);
 ct_gemma4_tensor_catalog_t c;CHECK(ct_gemma4_tensor_catalog_init(&g,&c),"complete 42-layer catalog");
 CHECK(c.output_tied&&c.output_weight==c.token_embedding,"output aliases tied embedding");
 CHECK(ct_gemma4_tensor_catalog_find(&c,"output.weight")==c.token_embedding,"lazy tied lookup");
 CHECK(ct_gemma4_tensor_catalog_layer(&c,41,CT_GEMMA4_FFN_DOWN)==&t[2+41*CT_GEMMA4_LAYER_TENSOR_COUNT+CT_GEMMA4_FFN_DOWN],"last layer descriptor");
 CHECK(!ct_gemma4_tensor_catalog_layer(&c,42,CT_GEMMA4_FFN_DOWN),"layer bounds fail closed");
 CHECK(!ct_gemma4_tensor_catalog_find(&c,"blk.42.attn_q.weight"),"name bounds fail closed");
 t[2].name=t[3].name;CHECK(!ct_gemma4_tensor_catalog_init(&g,&c),"duplicate rejected");fixture(&g,t,names);
 g.n_tensors--;CHECK(!ct_gemma4_tensor_catalog_init(&g,&c),"missing rejected");fixture(&g,t,names);
 t[3].type=GGML_TYPE_Q5_K;CHECK(!ct_gemma4_tensor_catalog_init(&g,&c),"unsupported quant rejected");fixture(&g,t,names);
 t[3].dims[1]++;CHECK(!ct_gemma4_tensor_catalog_init(&g,&c),"wrong shape rejected");
 CHECK(ct_gemma4_tensor_is_protected("token_embd.weight"),"embedding protected");
 CHECK(!ct_gemma4_tensor_is_protected("blk.3.ffn_up.weight"),"bulk matrix streamable");
 const char*p=getenv("CT_GEMMA4_GGUF");if(p&&*p){gguf_file_t*real=gguf_open(p);CHECK(real,"real metadata open");CHECK(real&&ct_gemma4_tensor_catalog_init(real,&c),"real tensor contract");if(real)gguf_close(real);}else printf("SKIP real contract (set CT_GEMMA4_GGUF)\n");
 free(names);free(t);printf("%s (%d failures)\n",f?"FAIL":"PASS",f);return f?1:0;
}
