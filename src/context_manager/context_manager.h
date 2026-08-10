#ifndef CAUTREO_CONTEXT_MANAGER_H
#define CAUTREO_CONTEXT_MANAGER_H
#include "agent_profile/agent_profile.h"
#include "engine/engine.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { CT_MSG_SYSTEM=0, CT_MSG_USER, CT_MSG_ASSISTANT, CT_MSG_TOOL } ct_message_role_t;
typedef struct {
    ct_message_role_t role;
    const char *content;
    const char *name;
    bool protected_content; /* tool JSON/code/exact payload: never truncate */
} ct_context_message_t;
typedef struct {
    uint32_t max_context_tokens, reserve_output_tokens, input_budget_tokens;
    size_t input_tokens, kept_messages, dropped_messages;
    bool truncated;
} ct_context_budget_report_t;
typedef struct { int32_t *tokens; size_t count; } ct_context_tokens_t;
typedef enum { CT_CONTEXT_OK=0, CT_CONTEXT_INVALID, CT_CONTEXT_RENDER_ERROR, CT_CONTEXT_TOKENIZE_ERROR, CT_CONTEXT_BUDGET_EXCEEDED } ct_context_status_t;

ct_context_status_t ct_context_build(ct_engine_t *engine, const ct_agent_profile_t *profile,
 const ct_context_message_t *messages, size_t message_count,
 ct_context_tokens_t *out, ct_context_budget_report_t *report);
void ct_context_tokens_free(ct_context_tokens_t *tokens);
#ifdef __cplusplus
}
#endif
#endif
