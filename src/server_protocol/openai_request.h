#ifndef CAUTREO_OPENAI_REQUEST_H
#define CAUTREO_OPENAI_REQUEST_H
#include "context_manager/context_manager.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define CT_OAI_MAX_MESSAGES 64
#define CT_OAI_MAX_CONTENT 16384
#define CT_OAI_MAX_NAME 128
#define CT_OAI_MAX_TOOL_ID 128
typedef struct { ct_message_role_t role; char content[CT_OAI_MAX_CONTENT]; char name[CT_OAI_MAX_NAME]; char tool_call_id[CT_OAI_MAX_TOOL_ID]; } ct_oai_message_t;
typedef struct { char prompt[CT_OAI_MAX_CONTENT]; ct_oai_message_t messages[CT_OAI_MAX_MESSAGES]; size_t message_count; uint32_t max_tokens; bool stream; bool use_context_manager; } ct_oai_request_t;
typedef enum { CT_OAI_OK=0,CT_OAI_INVALID_JSON,CT_OAI_LIMIT,CT_OAI_MISSING_FIELD,CT_OAI_INVALID_ROLE,CT_OAI_INVALID_TYPE } ct_oai_status_t;
ct_oai_status_t ct_oai_request_parse(const char *json,size_t len,ct_oai_request_t *out,char *error,size_t error_cap);
#ifdef __cplusplus
}
#endif
#endif
