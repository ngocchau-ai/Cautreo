#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "telemetry/telemetry.h"
#include <math.h>
#include <stdlib.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <stdio.h>
#include <time.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
double ct_wall_time_seconds(void) {
#if defined(_WIN32)
 LARGE_INTEGER f,c;if(!QueryPerformanceFrequency(&f)||!QueryPerformanceCounter(&c))return 0;return(double)c.QuadPart/(double)f.QuadPart;
#else
 struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t)!=0)return 0;return(double)t.tv_sec+(double)t.tv_nsec/1e9;
#endif
}
uint64_t ct_process_rss_bytes(void) {
#if defined(_WIN32)
 PROCESS_MEMORY_COUNTERS_EX p;if(!GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&p,sizeof(p)))return 0;return(uint64_t)p.WorkingSetSize;
#elif defined(__linux__)
 long pages=0;FILE*f=fopen("/proc/self/statm","r");if(!f)return 0;if(fscanf(f,"%*s %ld",&pages)!=1)pages=0;fclose(f);long z=sysconf(_SC_PAGESIZE);return pages>0&&z>0?(uint64_t)pages*(uint64_t)z:0;
#elif defined(__APPLE__)
 struct rusage u;if(getrusage(RUSAGE_SELF,&u)!=0)return 0;return(uint64_t)u.ru_maxrss;
#else
 struct rusage u;if(getrusage(RUSAGE_SELF,&u)!=0||u.ru_maxrss<=0)return 0;
 if((uint64_t)u.ru_maxrss>UINT64_MAX/1024u)return 0;
 return(uint64_t)u.ru_maxrss*1024u;
#endif
}
static bool rate_matches(uint64_t tokens, double seconds, double rate) {
 double expected, tolerance;
 if (!tokens || !isfinite(seconds) || seconds <= 0.0 ||
     !isfinite(rate) || rate <= 0.0) return false;
 expected = (double)tokens / seconds;
 tolerance = fmax(1e-9, expected * 1e-6);
 return fabs(rate - expected) <= tolerance;
}
bool ct_benchmark_sample_valid(const ct_benchmark_sample_t*s){
 return s&&s->real_model&&
        rate_matches(s->prompt_tokens,s->prefill_seconds,s->prefill_tps)&&
        rate_matches(s->generated_tokens,s->decode_seconds,s->decode_tps);
}
bool ct_benchmark_sample_passes(const ct_benchmark_sample_t*s,double r){
 return isfinite(r)&&r>0.0&&ct_benchmark_sample_valid(s)&&s->decode_tps>=r;
}
static int cmp_double(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}
static double percentile(const double *v,uint32_t n,double p){double r=p*(double)(n-1);uint32_t lo=(uint32_t)r,hi=lo+1<n?lo+1:lo;double w=r-(double)lo;return v[lo]+(v[hi]-v[lo])*w;}
bool ct_benchmark_stats(const double *values,uint32_t count,ct_benchmark_stats_t *out){
 if(!out)return false;
 *out=(ct_benchmark_stats_t){0};
 if(!values||!count)return false;
#if SIZE_MAX == UINT32_MAX
 if(count>SIZE_MAX/sizeof(double))return false;
#endif
 double *v=(double*)malloc((size_t)count*sizeof(*v));if(!v)return false;
 for(uint32_t i=0;i<count;i++){if(!isfinite(values[i])||values[i]<=0.0){free(v);return false;}v[i]=values[i];}
 qsort(v,count,sizeof(*v),cmp_double);out->worst=v[0];out->p10=percentile(v,count,.10);out->p50=percentile(v,count,.50);out->p95=percentile(v,count,.95);free(v);return true;
}
bool ct_benchmark_release_passes(const ct_benchmark_stats_t*s,double median_min,double p10_min,double worst_min){
 if(!s||!isfinite(median_min)||median_min<=0.0||!isfinite(p10_min)||p10_min<0.0||!isfinite(worst_min)||worst_min<0.0)return false;
 return isfinite(s->p50)&&isfinite(s->p10)&&isfinite(s->worst)&&s->p50>=median_min&&(!p10_min||s->p10>=p10_min)&&(!worst_min||s->worst>=worst_min);
}
