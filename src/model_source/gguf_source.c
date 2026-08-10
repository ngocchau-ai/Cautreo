#include "model_source/model_source.h"
#include "gguf/gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

struct ct_model_source { ct_model_source_info_t info; char **vocab; float *scores; char **merges; int32_t *token_types; unsigned char *precompiled_charsmap; };
static FILE*fopen_path(const char*p){
#ifdef _WIN32
 int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,p,-1,NULL,0);if(n<=0)return NULL;wchar_t*w=malloc((size_t)n*sizeof(*w));if(!w)return NULL;if(!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,p,-1,w,n)){free(w);return NULL;}FILE*f=_wfopen(w,L"rb");free(w);return f;
#else
 return fopen(p,"rb");
#endif
}
static bool readn(FILE*f,void*p,size_t n){return fread(p,1,n,f)==n;}
static bool read32(FILE*f,uint32_t*v){return readn(f,v,4);}
static bool read64(FILE*f,uint64_t*v){return readn(f,v,8);}
static char *read_string(FILE*f,size_t*b){uint64_t n;if(!read64(f,&n)||n>SIZE_MAX-1||n>*b)return NULL;char*s=malloc((size_t)n+1);if(!s)return NULL;if(!readn(f,s,(size_t)n)){free(s);return NULL;}s[n]=0;*b-=(size_t)n;return s;}
static size_t width(uint32_t t){return t<=1||t==7?1:t<=3?2:t<=6?4:t>=10&&t<=12?8:0;}
static void freev(char**v,size_t n){if(v){for(size_t i=0;i<n;i++)free(v[i]);free(v);}}
static bool strings(FILE*f,uint64_t n,size_t max,size_t*b,char***out){if(n>max||n>SIZE_MAX/sizeof(char*))return false;char**v=calloc((size_t)n,sizeof(*v));if(!v)return false;for(size_t i=0;i<(size_t)n;i++)if(!(v[i]=read_string(f,b))){freev(v,(size_t)n);return false;}*out=v;return true;}
static bool skip_array(FILE*f,uint32_t et,uint64_t n,size_t*b){if(et==GGUF_VALUE_STRING){for(uint64_t i=0;i<n;i++){char*s=read_string(f,b);if(!s)return false;free(s);}return true;}size_t z=width(et);if(!z||n>SIZE_MAX/z||(size_t)n*z>*b)return false;*b-=(size_t)n*z;return fseek(f,(long)((size_t)n*z),SEEK_CUR)==0;}
static bool prereqs(const char*path,ct_model_source_t*s,size_t budget,size_t maxv){FILE*f=fopen_path(path);uint32_t a,b;uint64_t nt,nk;if(!f||!read32(f,&a)||!read32(f,&b)||!read64(f,&nt)||!read64(f,&nk)){if(f)fclose(f);return false;}bool hm=false,hp=false,hbo=false,heo=false,hsp=false,hbf=false,htt=false,hcm=false,ok=true;for(uint64_t i=0;i<nk&&ok;i++){char*k=read_string(f,&budget);uint32_t t;if(!k||!read32(f,&t)){free(k);ok=false;break;}if(t==GGUF_VALUE_STRING){char*v=read_string(f,&budget);if(!v){free(k);ok=false;break;}char*dst=NULL;size_t cap=0;bool*seen=NULL;if(!strcmp(k,"tokenizer.ggml.model")){dst=s->info.tokenizer_model;cap=sizeof(s->info.tokenizer_model);seen=&hm;}else if(!strcmp(k,"tokenizer.ggml.pre")){dst=s->info.tokenizer_pre;cap=sizeof(s->info.tokenizer_pre);seen=&hp;}if(dst){if(*seen||strlen(v)>=cap)ok=false;else{strcpy(dst,v);*seen=true;}}free(v);}else if(t==GGUF_VALUE_ARRAY){uint32_t et;uint64_t n;if(!read32(f,&et)||!read64(f,&n)){free(k);ok=false;break;}if(!strcmp(k,"tokenizer.ggml.token_type")&&et==GGUF_VALUE_INT32){if(htt||n>maxv||n>SIZE_MAX/4||(size_t)n*4>budget)ok=false;else{s->token_types=malloc((size_t)n*4);ok=s->token_types&&readn(f,s->token_types,(size_t)n*4);if(ok){budget-=(size_t)n*4;s->info.token_type_count=(size_t)n;for(size_t q=0;q<(size_t)n;q++)if(s->token_types[q]==3||s->token_types[q]==4)s->info.special_token_count++;htt=true;}}}else if(!strcmp(k,"tokenizer.ggml.precompiled_charsmap")&&et==GGUF_VALUE_UINT8){if(hcm||n>budget||n>SIZE_MAX)ok=false;else{s->precompiled_charsmap=malloc((size_t)n?n:1);ok=s->precompiled_charsmap&&readn(f,s->precompiled_charsmap,(size_t)n);if(ok){budget-=(size_t)n;s->info.precompiled_charsmap_bytes=(size_t)n;hcm=true;}}}else ok=skip_array(f,et,n,&budget);}else{size_t z=width(t);unsigned char raw[8]={0};if(!z||z>budget||!readn(f,raw,z))ok=false;else{budget-=z;bool val=raw[0]!=0;if(!strcmp(k,"tokenizer.ggml.add_bos_token")){if(hbo)ok=false;else{s->info.add_bos_token=val;s->info.has_add_bos_token=hbo=true;}}else if(!strcmp(k,"tokenizer.ggml.add_eos_token")){if(heo)ok=false;else{s->info.add_eos_token=val;s->info.has_add_eos_token=heo=true;}}else if(!strcmp(k,"tokenizer.ggml.add_space_prefix")){if(hsp)ok=false;else{s->info.add_space_prefix=val;s->info.has_add_space_prefix=hsp=true;}}else if(!strcmp(k,"tokenizer.ggml.byte_fallback")){if(hbf)ok=false;else{s->info.byte_fallback=val;s->info.has_byte_fallback=hbf=true;}}}}free(k);}fclose(f);return ok;}

ct_source_status_t ct_model_source_open_gguf(const char*path,const ct_model_source_options_t*o,ct_model_source_t**out){
 if(!path||!out)return CT_SOURCE_INVALID;
 *out=NULL;size_t budget=o&&o->max_metadata_bytes?o->max_metadata_bytes:256u*1024u*1024u,maxv=o&&o->max_vocab?o->max_vocab:1000000u;FILE*f=fopen_path(path);if(!f)return CT_SOURCE_IO;
 uint32_t magic,ver;uint64_t nt,nk;if(!read32(f,&magic)||!read32(f,&ver)||!read64(f,&nt)||!read64(f,&nk)||magic!=GGUF_MAGIC||ver<1||ver>3||nk>1000000){fclose(f);return CT_SOURCE_CORRUPT;}
 ct_model_source_t*s=calloc(1,sizeof(*s));if(!s){fclose(f);return CT_SOURCE_NOMEM;}s->info.format=CT_SOURCE_GGUF;s->info.tensor_count=nt;s->info.metadata_only=true;s->info.bos_id=s->info.eos_id=s->info.unk_id=s->info.pad_id=-1;size_t score_count=0;char model_tag[32]={0};bool ok=true;
 for(uint64_t i=0;i<nk&&ok;i++){char*k=read_string(f,&budget);uint32_t t;if(!k||!read32(f,&t)){free(k);ok=false;break;}if(t==GGUF_VALUE_STRING){char*v=read_string(f,&budget);if(!v){free(k);ok=false;break;}if(!strcmp(k,"general.architecture")){if(strlen(v)>=sizeof(s->info.architecture))ok=false;else strcpy(s->info.architecture,v);}else if(!strcmp(k,"tokenizer.ggml.model")){if(strlen(v)>=sizeof(model_tag))ok=false;else strcpy(model_tag,v);}free(v);}else if(t==GGUF_VALUE_ARRAY){uint32_t et;uint64_t n;if(!read32(f,&et)||!read64(f,&n)){free(k);ok=false;break;}if(!strcmp(k,"tokenizer.ggml.tokens")&&et==GGUF_VALUE_STRING){ok=strings(f,n,maxv,&budget,&s->vocab);if(ok)s->info.vocab_size=(size_t)n;}else if(!strcmp(k,"tokenizer.ggml.merges")&&et==GGUF_VALUE_STRING){ok=strings(f,n,maxv,&budget,&s->merges);if(ok)s->info.merge_count=(size_t)n;}else if(!strcmp(k,"tokenizer.ggml.scores")&&et==GGUF_VALUE_FLOAT32){if(n>maxv||n>SIZE_MAX/sizeof(float)||(size_t)n*4>budget)ok=false;else{s->scores=malloc((size_t)n*sizeof(float));ok=s->scores&&readn(f,s->scores,(size_t)n*4);if(ok){budget-=(size_t)n*4;score_count=(size_t)n;}}}else ok=skip_array(f,et,n,&budget);}else{size_t z=width(t);unsigned char raw[8]={0};if(!z||z>budget||!readn(f,raw,z))ok=false;else{budget-=z;int64_t v=0;memcpy(&v,raw,z);if(!strcmp(k,"tokenizer.ggml.bos_token_id"))s->info.bos_id=(int32_t)v;else if(!strcmp(k,"tokenizer.ggml.eos_token_id"))s->info.eos_id=(int32_t)v;else if(!strcmp(k,"tokenizer.ggml.unknown_token_id"))s->info.unk_id=(int32_t)v;else if(!strcmp(k,"tokenizer.ggml.padding_token_id"))s->info.pad_id=(int32_t)v;}}free(k);}
 long metadata_end=ftell(f);if(fseek(f,0,SEEK_END)==0){long z=ftell(f);if(z>=0)s->info.file_bytes=(uint64_t)z;}fclose(f);
 if(ok)ok=prereqs(path,s,o&&o->max_metadata_bytes?o->max_metadata_bytes:256u*1024u*1024u,maxv);
 if(!strcmp(model_tag,"llama")||!strcmp(model_tag,"gpt2")||s->info.merge_count)s->info.tokenizer=CT_TOKENIZER_BPE;else if(strstr(model_tag,"sentencepiece")||strstr(model_tag,"unigram"))s->info.tokenizer=CT_TOKENIZER_SENTENCEPIECE;
 if(!ok||metadata_end<0||!s->info.architecture[0]||!s->vocab||!s->info.vocab_size||s->info.tokenizer==CT_TOKENIZER_UNKNOWN||(s->scores&&score_count!=s->info.vocab_size)||(s->info.tokenizer==CT_TOKENIZER_SENTENCEPIECE&&!s->scores)){ct_model_source_close(s);return CT_SOURCE_CORRUPT;}*out=s;return CT_SOURCE_OK;
}
