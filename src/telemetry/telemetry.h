#ifndef CAUTREO_TELEMETRY_H
#define CAUTREO_TELEMETRY_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { bool real_model; uint64_t prompt_tokens, generated_tokens; double prefill_seconds, decode_seconds, prefill_tps, decode_tps; uint64_t rss_bytes, cache_hits, cache_misses; } ct_benchmark_sample_t;
double ct_wall_time_seconds(void);
uint64_t ct_process_rss_bytes(void);
bool ct_benchmark_sample_valid(const ct_benchmark_sample_t *sample);
bool ct_benchmark_sample_passes(const ct_benchmark_sample_t *sample, double required_decode_tps);
typedef struct { double worst, p10, p50, p95; } ct_benchmark_stats_t;
/* Percentiles use linear interpolation on sorted samples (rank p*(n-1)). */
bool ct_benchmark_stats(const double *values, uint32_t count, ct_benchmark_stats_t *out);
bool ct_benchmark_release_passes(const ct_benchmark_stats_t *stats,
                                 double median_min, double p10_min, double worst_min);
#ifdef __cplusplus
}
#endif
#endif
