#ifndef CAUTREO_DURABLE_AGENT_H
#define CAUTREO_DURABLE_AGENT_H
#include "agent_profile/agent_profile.h"
#include "context_memory/context_memory.h"
#include "engine/engine.h"
#include "task_runtime/task_runtime.h"

typedef enum { CT_DURABLE_OK=0, CT_DURABLE_DONE=1, CT_DURABLE_NEEDS_TOOL=2,
 CT_DURABLE_DUPLICATE=3, CT_DURABLE_INVALID=-1, CT_DURABLE_IO=-2,
 CT_DURABLE_MODEL=-3, CT_DURABLE_CONFLICT=-4, CT_DURABLE_CANCELLED=-5 } ct_durable_status_t;
typedef struct { const char *prompt; const char *tool_id; } ct_durable_step_t;
typedef enum {
 CT_DURABLE_PERSIST_BEFORE_MEMORY=0, CT_DURABLE_PERSIST_AFTER_MEMORY,
 CT_DURABLE_PERSIST_BEFORE_CHECKPOINT, CT_DURABLE_PERSIST_AFTER_CHECKPOINT
} ct_durable_persist_point_t;
/* Returning false injects an I/O failure. Intended for deterministic tests;
 * production callbacks may provide observability but must not perform effects. */
typedef bool (*ct_durable_persist_hook_fn)(ct_durable_persist_point_t,void*);
typedef struct {
 const char *task_id,*idempotency_key,*checkpoint_path,*system_prompt;
 const ct_durable_step_t *steps; size_t step_count;
 ct_memory_options_t memory; ct_agent_profile_t profile;
 uint32_t max_output_tokens; float temperature; uint64_t deadline_ms;
 ct_durable_persist_hook_fn persistence_hook; void *persistence_hook_userdata;
} ct_durable_options_t;
typedef struct ct_durable_agent ct_durable_agent_t;

ct_durable_status_t ct_durable_agent_start(ct_engine_t*,const ct_durable_options_t*,ct_durable_agent_t**);
ct_durable_status_t ct_durable_agent_resume(ct_engine_t*,const ct_durable_options_t*,ct_durable_agent_t**);
void ct_durable_agent_close(ct_durable_agent_t*);
ct_durable_status_t ct_durable_agent_step(ct_durable_agent_t*,uint64_t now_ms,char **out_text,const char **out_tool_id);
ct_durable_status_t ct_durable_agent_apply_tool_result(ct_durable_agent_t*,const char *tool_id,const void *payload,size_t payload_len,uint64_t now_ms);
ct_durable_status_t ct_durable_agent_checkpoint(ct_durable_agent_t*);
ct_durable_status_t ct_durable_agent_cancel(ct_durable_agent_t*,uint64_t now_ms);
const ct_task_t *ct_durable_agent_task(const ct_durable_agent_t*);
size_t ct_durable_agent_completed_steps(const ct_durable_agent_t*);
#endif
