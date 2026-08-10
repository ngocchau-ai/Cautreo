#include "model_adapter/model_adapter.h"

#include <string.h>

static const ct_model_adapter_ops_t *g_adapters[CT_MODEL_ADAPTER_MAX_REGISTERED];
static uint32_t g_adapter_count;

static bool valid_ops(const ct_model_adapter_ops_t *ops) {
    return ops && ops->abi_version == CT_MODEL_ADAPTER_ABI_VERSION &&
           ops->struct_size >= offsetof(ct_model_adapter_ops_t, capabilities) &&
           ops->name && ops->name[0] && ops->open && ops->close &&
           ops->load && ops->generate;
}

bool ct_model_adapter_register(const ct_model_adapter_ops_t *ops) {
    if (!valid_ops(ops)) return false;
    for (uint32_t i = 0; i < g_adapter_count; i++) {
        if (strcmp(g_adapters[i]->name, ops->name) == 0) return false;
    }
    if (g_adapter_count >= CT_MODEL_ADAPTER_MAX_REGISTERED) return false;
    g_adapters[g_adapter_count++] = ops;
    return true;
}

const ct_model_adapter_ops_t *ct_model_adapter_find(const char *name) {
    if (!name) return NULL;
    for (uint32_t i = 0; i < g_adapter_count; i++)
        if (strcmp(g_adapters[i]->name, name) == 0) return g_adapters[i];
    return NULL;
}

uint32_t ct_model_adapter_count(void) { return g_adapter_count; }

void ct_model_adapter_registry_reset_for_tests(void) {
    memset(g_adapters, 0, sizeof(g_adapters));
    g_adapter_count = 0;
}

bool ct_model_adapter_benchmark_gate(const ct_model_adapter_metrics_t *metrics,
                                     double required_decode_tps) {
    return metrics && required_decode_tps > 0.0 &&
           metrics->decode_tps > 0.0 && metrics->decode_tps >= required_decode_tps;
}
