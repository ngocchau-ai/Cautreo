#ifndef CAUTREO_MODEL_SOURCE_H
#define CAUTREO_MODEL_SOURCE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef enum { CT_SOURCE_UNKNOWN=0,CT_SOURCE_GGUF } ct_model_source_format_t;
typedef enum { CT_TOKENIZER_UNKNOWN=0,CT_TOKENIZER_SENTENCEPIECE,CT_TOKENIZER_BPE } ct_tokenizer_kind_t;
typedef enum { CT_SOURCE_OK=0,CT_SOURCE_INVALID=-1,CT_SOURCE_IO=-2,CT_SOURCE_CORRUPT=-3,CT_SOURCE_UNSUPPORTED=-4,CT_SOURCE_NOMEM=-5 } ct_source_status_t;
typedef struct { size_t max_metadata_bytes;size_t max_vocab; } ct_model_source_options_t;
typedef struct ct_model_source ct_model_source_t;
typedef struct { ct_model_source_format_t format;ct_tokenizer_kind_t tokenizer;char architecture[64];
 char tokenizer_model[64],tokenizer_pre[64];uint64_t file_bytes,tensor_count;size_t vocab_size,merge_count;
 size_t token_type_count,special_token_count,precompiled_charsmap_bytes;
 int32_t bos_id,eos_id,unk_id,pad_id;bool add_bos_token,add_eos_token,add_space_prefix,byte_fallback;
 bool has_add_bos_token,has_add_eos_token,has_add_space_prefix,has_byte_fallback;bool metadata_only,inference_supported; } ct_model_source_info_t;
ct_source_status_t ct_model_source_open_gguf(const char*,const ct_model_source_options_t*,ct_model_source_t**);
void ct_model_source_close(ct_model_source_t*);
const ct_model_source_info_t*ct_model_source_info(const ct_model_source_t*);
ct_source_status_t ct_model_source_tokenize(const ct_model_source_t*,const char*,int32_t**,size_t*);
char*ct_model_source_detokenize(const ct_model_source_t*,const int32_t*,size_t);
bool ct_model_source_load_weights(ct_model_source_t*); /* false: metadata-only foundation */
bool ct_model_source_generate(ct_model_source_t*,const int32_t*,size_t,int32_t**,size_t*); /* false */
#endif
