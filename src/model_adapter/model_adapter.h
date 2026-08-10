#ifndef CAUTREO_MODEL_ADAPTER_H
#define CAUTREO_MODEL_ADAPTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CT_MODEL_ADAPTER_ABI_VERSION 1u
#define CT_MODEL_ADAPTER_MAX_REGISTERED 32u
#define CT_MODEL_ADAPTER_CAP_REMOTE_TEXT (UINT64_C(1) << 0)

typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    const char *uri;
    const char *format;
    const void *config;
    size_t config_size;
} ct_model_adapter_spec_t;

typedef struct {
    uint64_t n_params;
    uint64_t n_active_params;
    uint64_t model_bytes;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_active_experts;
    uint32_t n_vocab;
    uint32_t max_context;
    bool is_moe;
} ct_model_adapter_info_t;

typedef struct {
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    uint64_t memory_bytes;
    double prefill_tps;
    double decode_tps;
    uint32_t timing_scope; /* 0 unknown/native-defined, 1 remote end-to-end wall time */
} ct_model_adapter_metrics_t;
#define CT_MODEL_TIMING_REMOTE_END_TO_END 1u

typedef struct ct_model_adapter_ops {
    uint32_t abi_version;
    uint32_t struct_size;
    const char *name;
    /* Each successful open must return an independently owned session context.
     * Mutable generation/KV state must not be shared with another open context. */
    bool (*open)(const ct_model_adapter_spec_t *spec, void *user_data, void **ctx);
    void (*close)(void *ctx);
    bool (*load)(void *ctx, ct_model_adapter_info_t *info);
    int32_t *(*tokenize)(void *ctx, const char *text, size_t *n_tokens);
    char *(*detokenize)(void *ctx, const int32_t *tokens, size_t n_tokens);
    bool (*generate)(void *ctx, const int32_t *prompt, size_t n_prompt,
                     uint32_t max_tokens, float temperature,
                     int32_t **tokens, size_t *n_tokens);
    bool (*kv_reset)(void *ctx);
    bool (*metrics)(void *ctx, ct_model_adapter_metrics_t *metrics);
    uint64_t capabilities;
} ct_model_adapter_ops_t;

bool ct_model_adapter_register(const ct_model_adapter_ops_t *ops);
const ct_model_adapter_ops_t *ct_model_adapter_find(const char *name);
uint32_t ct_model_adapter_count(void);
void ct_model_adapter_registry_reset_for_tests(void);

/* Validates a measured decode rate against a caller-selected gate.  A zero or
 * missing measurement never passes; the library does not claim a 15 tok/s
 * target on behalf of an adapter. */
bool ct_model_adapter_benchmark_gate(const ct_model_adapter_metrics_t *metrics,
                                     double required_decode_tps);

#ifdef __cplusplus
}
#endif
#endif
