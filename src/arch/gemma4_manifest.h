#ifndef CAUTREO_GEMMA4_MANIFEST_H
#define CAUTREO_GEMMA4_MANIFEST_H
#include "gguf/gguf.h"
typedef struct {
 uint32_t layers,context,embedding,ffn,heads,kv_heads,key_dim,value_dim;
 uint32_t swa_key_dim,swa_value_dim,sliding_window,shared_kv_layers,rope_dim,swa_rope_dim;
 float rope_base,swa_rope_base,rms_epsilon;
 uint32_t experts,top_k; bool has_router,has_shared_expert;
 uint64_t total_params,active_params,estimated_mac_per_token;
 uint64_t protected_resident_bytes,total_tensor_storage_bytes;
 uint32_t protected_tensor_count,tensor_count,file_type;
} ct_gemma4_manifest_t;

#define CT_GEMMA4_TEXT_LAYERS 42u

typedef enum {
 CT_GEMMA4_ATTN_NORM,
 CT_GEMMA4_ATTN_Q,
 CT_GEMMA4_ATTN_K,
 CT_GEMMA4_ATTN_V,
 CT_GEMMA4_ATTN_OUTPUT,
 CT_GEMMA4_ATTN_Q_NORM,
 CT_GEMMA4_ATTN_K_NORM,
 CT_GEMMA4_POST_ATTN_NORM,
 CT_GEMMA4_FFN_NORM,
 CT_GEMMA4_FFN_GATE,
 CT_GEMMA4_FFN_UP,
 CT_GEMMA4_FFN_DOWN,
 CT_GEMMA4_POST_FFN_NORM,
 CT_GEMMA4_INP_GATE,
 CT_GEMMA4_PROJ,
 CT_GEMMA4_LAYER_OUTPUT_SCALE,
 CT_GEMMA4_POST_NORM,
 CT_GEMMA4_LAYER_TENSOR_COUNT
} ct_gemma4_layer_tensor_t;

/* Metadata-only view. All pointers are borrowed from gguf and remain valid until
 * gguf_close(). output_weight aliases token_embedding for this tied model. */
typedef struct {
 const gguf_file_t *gguf;
 const gguf_tensor_info_t *token_embedding;
 const gguf_tensor_info_t *output_norm;
 const gguf_tensor_info_t *output_weight;
 const gguf_tensor_info_t *layer[CT_GEMMA4_TEXT_LAYERS][CT_GEMMA4_LAYER_TENSOR_COUNT];
 bool output_tied;
} ct_gemma4_tensor_catalog_t;

bool ct_gemma4_tensor_catalog_init(const gguf_file_t *gguf,
                                   ct_gemma4_tensor_catalog_t *out);
const gguf_tensor_info_t *ct_gemma4_tensor_catalog_layer(
    const ct_gemma4_tensor_catalog_t *catalog, uint32_t layer,
    ct_gemma4_layer_tensor_t tensor);
const gguf_tensor_info_t *ct_gemma4_tensor_catalog_find(
    const ct_gemma4_tensor_catalog_t *catalog, const char *name);
bool ct_gemma4_tensor_is_protected(const char *name);
bool ct_gemma4_manifest_parse(const gguf_file_t *gguf,ct_gemma4_manifest_t *out);
bool ct_gemma4_manifest_validate(const ct_gemma4_manifest_t *manifest);
#endif
