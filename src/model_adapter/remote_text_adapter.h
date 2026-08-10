#ifndef CAUTREO_REMOTE_TEXT_ADAPTER_H
#define CAUTREO_REMOTE_TEXT_ADAPTER_H
#include "model_adapter/model_adapter.h"
typedef enum { CT_REMOTE_OPENAI=1, CT_REMOTE_OLLAMA=2 } ct_remote_provider_t;
typedef struct {
 ct_remote_provider_t provider; const char *model; const char *api_key;
 const char *api_key_env; uint32_t timeout_ms; size_t max_response_bytes;
 bool allow_insecure_remote_http;
} ct_remote_text_config_t;
bool ct_remote_text_adapter_register(void);
#endif
