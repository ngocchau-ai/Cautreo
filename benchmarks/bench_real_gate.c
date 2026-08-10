#include "engine/engine.h"
#include "gguf/gguf.h"
#include "telemetry/telemetry.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

static size_t utf8_seq(const unsigned char*s){unsigned char c=s[0];if(c<0x80)return 1;if(c>=0xc2&&c<=0xdf&&s[1]&&((s[1]&0xc0)==0x80))return 2;if(c>=0xe0&&c<=0xef&&s[1]&&s[2]&&((s[1]&0xc0)==0x80)&&((s[2]&0xc0)==0x80)&&!(c==0xe0&&s[1]<0xa0)&&!(c==0xed&&s[1]>=0xa0))return 3;if(c>=0xf0&&c<=0xf4&&s[1]&&s[2]&&s[3]&&((s[1]&0xc0)==0x80)&&((s[2]&0xc0)==0x80)&&((s[3]&0xc0)==0x80)&&!(c==0xf0&&s[1]<0x90)&&!(c==0xf4&&s[1]>=0x90))return 4;return 0;}
static void json_string(const char*s){putchar('"');for(const unsigned char*p=(const unsigned char*)s;p&&*p;){unsigned char c=*p;if(c=='"'||c=='\\'){printf("\\%c",c);p++;}else if(c<0x20){printf("\\u%04x",c);p++;}else if(c<0x80){putchar(c);p++;}else{size_t n=utf8_seq(p);if(!n){printf("\\u%04x",c);p++;}else{fwrite(p,1,n,stdout);p+=n;}}}putchar('"');}
static bool parse_u32(const char*s,uint32_t*out){char*e=NULL;unsigned long v;if(!s||!*s||*s=='-')return false;errno=0;v=strtoul(s,&e,10);if(errno||!e||*e||!v||v>UINT32_MAX)return false;*out=(uint32_t)v;return true;}
static bool parse_nonnegative(const char*s,double*out){char*e=NULL;double v;if(!s||!*s)return false;errno=0;v=strtod(s,&e);if(errno||!e||*e||!isfinite(v)||v<0)return false;*out=v;return true;}
static bool parse_positive(const char*s,double*out){return parse_nonnegative(s,out)&&*out>0;}
static int usage(const char*p){fprintf(stderr,"usage: %s --provider local --model FILE.gguf [--prompt TEXT] [--gen-tokens N] [--required-tps N] [--runs N] [--warmup N] [--p10-tps N] [--worst-tps N] [--threads N] [--smoke]\nrelease mode requires >=5 measured runs; --smoke is explicitly non-release; remote/API fallback is forbidden\n",p);return 2;}
static uint64_t file_hash(const char*path,bool*ok){unsigned char b[65536];uint64_t h=UINT64_C(1469598103934665603);FILE*f=fopen(path,"rb");*ok=false;if(!f)return 0;size_t n;while((n=fread(b,1,sizeof(b),f))>0)for(size_t i=0;i<n;i++){h^=b[i];h*=UINT64_C(1099511628211);}if(ferror(f)||fclose(f)!=0)return 0;*ok=true;return h;}
static uint64_t total_ram(void){
#ifdef _WIN32
 MEMORYSTATUSEX m;memset(&m,0,sizeof(m));m.dwLength=sizeof(m);return GlobalMemoryStatusEx(&m)?(uint64_t)m.ullTotalPhys:0;
#else
 long p=sysconf(_SC_PHYS_PAGES),z=sysconf(_SC_PAGESIZE);return p>0&&z>0?(uint64_t)p*(uint64_t)z:0;
#endif
}
static const char*cpu_name(void){
#ifdef _WIN32
 const char*s=getenv("PROCESSOR_IDENTIFIER");return s&&*s?s:"unknown";
#else
 return "unknown";
#endif
}
int main(int argc,char**argv){
 const char*model=NULL,*text="Hello",*provider="local";uint32_t ng=32,runs=5,warmup=1,threads=1;double median_gate=15,p10_gate=0,worst_gate=0;bool smoke=false;
 for(int i=1;i<argc;i++){
  if(!strcmp(argv[i],"--model")&&i+1<argc)model=argv[++i];else if(!strcmp(argv[i],"--prompt")&&i+1<argc)text=argv[++i];else if(!strcmp(argv[i],"--provider")&&i+1<argc)provider=argv[++i];
  else if(!strcmp(argv[i],"--gen-tokens")&&i+1<argc){if(!parse_u32(argv[++i],&ng))return usage(argv[0]);}else if(!strcmp(argv[i],"--runs")&&i+1<argc){if(!parse_u32(argv[++i],&runs))return usage(argv[0]);}else if(!strcmp(argv[i],"--warmup")&&i+1<argc){if(!parse_u32(argv[++i],&warmup))return usage(argv[0]);}else if(!strcmp(argv[i],"--threads")&&i+1<argc){if(!parse_u32(argv[++i],&threads))return usage(argv[0]);}
  else if(!strcmp(argv[i],"--required-tps")&&i+1<argc){if(!parse_positive(argv[++i],&median_gate))return usage(argv[0]);}else if(!strcmp(argv[i],"--p10-tps")&&i+1<argc){if(!parse_nonnegative(argv[++i],&p10_gate))return usage(argv[0]);}else if(!strcmp(argv[i],"--worst-tps")&&i+1<argc){if(!parse_nonnegative(argv[++i],&worst_gate))return usage(argv[0]);}else if(!strcmp(argv[i],"--smoke"))smoke=true;else return usage(argv[0]);
 }
 if(!model||!*model||!text||!*text||strcmp(provider,"local")||(!smoke&&runs<5))return usage(argv[0]);
 bool hash_before_ok=false;uint64_t hash_before=file_hash(model,&hash_before_ok);gguf_file_t*meta=gguf_open(model);const char*arch=meta?gguf_get_string(meta,"general.architecture",NULL):NULL;int64_t quant=meta?gguf_get_int(meta,"general.file_type",-1):-1;bool metadata_ok=arch&&*arch&&quant>=0;
 ct_engine_options_t o={0};o.backend=CT_BACKEND_GGUF;o.device=CT_DEVICE_CPU;o.model_path=model;o.ctx_size=4096;o.n_threads=threads;
 ct_engine_t*e=ct_engine_create(&o);if(!e||!ct_engine_load(e)){if(e)ct_engine_destroy(e);if(meta)gguf_close(meta);fprintf(stderr,"real model load failed\n");return 3;}
 size_t np=0;int32_t*p=ct_engine_tokenize(e,text,&np);if(!p||!np){ct_engine_free_tokens(p);ct_engine_destroy(e);if(meta)gguf_close(meta);return 4;}
 bool ok=true;for(uint32_t i=0;i<warmup;i++){ct_generation_t g={0};if(!ct_engine_generate(e,p,np,ng,0,&g)||g.n_gen_tokens!=ng||g.truncated)ok=false;ct_engine_free_generation(&g);if(!ok)break;}if(ok)ok=ct_engine_kv_reset(e);
 double*rates=(double*)calloc(runs,sizeof(*rates));ct_benchmark_sample_t*sample=(ct_benchmark_sample_t*)calloc(runs,sizeof(*sample));if(!rates||!sample){free(rates);free(sample);ct_engine_free_tokens(p);ct_engine_destroy(e);if(meta)gguf_close(meta);return 6;}
 const ct_model_info_t*info=ct_engine_model_info(e);bool real_model=info&&info->is_loaded&&info->n_params>0&&info->model_bytes>0;for(uint32_t i=0;ok&&i<runs;i++){ct_generation_t g={0};ok=ct_engine_generate(e,p,np,ng,0,&g);sample[i].real_model=ok&&real_model;sample[i].prompt_tokens=g.n_prompt_tokens_processed;sample[i].generated_tokens=g.n_gen_tokens;sample[i].prefill_seconds=g.prefill_seconds;sample[i].decode_seconds=g.decode_seconds;sample[i].prefill_tps=g.prefill_tps;sample[i].decode_tps=g.gen_tps;sample[i].rss_bytes=ct_process_rss_bytes();sample[i].cache_hits=0;sample[i].cache_misses=0;ok=ok&&g.n_prompt_tokens_processed==np&&g.n_gen_tokens==ng&&!g.truncated&&ct_benchmark_sample_valid(&sample[i]);rates[i]=sample[i].decode_tps;ct_engine_free_generation(&g);if(ok&&i+1<runs)ok=ct_engine_kv_reset(e);}
 bool hash_after_ok=false;uint64_t hash=file_hash(model,&hash_after_ok);bool hash_ok=hash_before_ok&&hash_after_ok&&hash_before==hash;ct_benchmark_stats_t st={0};bool samples_ok=ok&&ct_benchmark_stats(rates,runs,&st);bool run_valid=samples_ok&&hash_ok&&metadata_ok;bool pass=run_valid&&ct_benchmark_release_passes(&st,median_gate,p10_gate,worst_gate);bool cache_available=false;
 printf("{\"schema\":\"cautreo.benchmark.v2\",\"mode\":\"%s\",\"provider\":\"local\",\"real_model\":%s,\"model\":",smoke?"smoke_non_release":"release",real_model?"true":"false");json_string(model);printf(",\"model_hash\":\"%s%016llx\",\"hash_available\":%s,\"model_unchanged_during_run\":%s,\"metadata_valid\":%s,\"architecture\":",hash_ok?"fnv1a64:":"unavailable:",(unsigned long long)(hash_ok?hash:0),hash_ok?"true":"false",hash_ok?"true":"false",metadata_ok?"true":"false");json_string(arch?arch:"unknown");printf(",\"quantization_file_type\":%lld,\"threads\":%u,\"ram_bytes\":%llu,\"hardware\":",(long long)quant,threads,(unsigned long long)total_ram());json_string(cpu_name());printf(",\"warmup_runs\":%u,\"measured_runs\":%u,\"cache_state\":\"weight_cache_warm_kv_reset_each_run\",\"cache_counters_available\":%s,\"samples\":[",warmup,runs,cache_available?"true":"false");
 for(uint32_t i=0;i<runs;i++){if(i)putchar(',');printf("{\"run\":%u,\"cold\":false,\"prompt_tokens\":%llu,\"generated_tokens\":%llu,\"prefill_seconds\":%.9f,\"decode_seconds\":%.9f,\"decode_tps\":%.6f,\"rss_bytes\":%llu,\"cache_hits\":%llu,\"cache_misses\":%llu}",i+1,(unsigned long long)sample[i].prompt_tokens,(unsigned long long)sample[i].generated_tokens,sample[i].prefill_seconds,sample[i].decode_seconds,sample[i].decode_tps,(unsigned long long)sample[i].rss_bytes,(unsigned long long)sample[i].cache_hits,(unsigned long long)sample[i].cache_misses);}
 printf("],\"decode_tps\":{\"worst\":%.6f,\"p10\":%.6f,\"p50\":%.6f,\"p95\":%.6f},\"gate\":{\"median_min\":%.6f,\"p10_min\":%.6f,\"worst_min\":%.6f},\"sample_valid\":%s,\"run_valid\":%s,\"pass\":%s}\n",st.worst,st.p10,st.p50,st.p95,median_gate,p10_gate,worst_gate,samples_ok?"true":"false",run_valid?"true":"false",pass?"true":"false");
 if(meta)gguf_close(meta);
 free(rates);free(sample);ct_engine_free_tokens(p);ct_engine_destroy(e);return !ok?4:(!run_valid?5:(pass?0:1));
}
