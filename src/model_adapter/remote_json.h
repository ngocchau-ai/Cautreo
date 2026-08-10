#ifndef CT_REMOTE_JSON_H
#define CT_REMOTE_JSON_H

#include <stdbool.h>
#include <stddef.h>

/* Strict, full-document parsers for the remote text adapter wire formats. */
bool ct_remote_json_openai_models_has_id(const char *json, size_t json_size,
                                         const char *model_id);
char *ct_remote_json_openai_chat_content(const char *json, size_t json_size,
                                         size_t *content_size);
char *ct_remote_json_ollama_chat_content(const char *json, size_t json_size,
                                         size_t *content_size);

#endif
