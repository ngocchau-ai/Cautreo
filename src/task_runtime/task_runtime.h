#ifndef CAUTREO_TASK_RUNTIME_H
#define CAUTREO_TASK_RUNTIME_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define CT_TASK_CHECKPOINT_VERSION 1u
#define CT_TASK_ID_MAX 64u
#define CT_TASK_KEY_MAX 96u
typedef enum { CT_TASK_CREATED=0, CT_TASK_RUNNING, CT_TASK_WAITING_TOOL,
 CT_TASK_RETRY_WAIT, CT_TASK_SUCCEEDED, CT_TASK_FAILED, CT_TASK_CANCELLED } ct_task_state_t;
typedef enum { CT_TASK_OK=0, CT_TASK_DUPLICATE=1, CT_TASK_INVALID=-1,
 CT_TASK_INVALID_TRANSITION=-2, CT_TASK_DEADLINE_EXCEEDED=-3,
 CT_TASK_RETRY_EXHAUSTED=-4, CT_TASK_IDEMPOTENCY_CONFLICT=-5,
 CT_TASK_IO_ERROR=-6, CT_TASK_CORRUPT_CHECKPOINT=-7,
 CT_TASK_UNSUPPORTED_VERSION=-8, CT_TASK_STALE_GENERATION=-9 } ct_task_status_t;
typedef struct {
 char task_id[CT_TASK_ID_MAX], idempotency_key[CT_TASK_KEY_MAX];
 ct_task_state_t state; uint32_t retry_count, max_retries;
 uint64_t deadline_ms, generation; bool cancel_requested, has_tool_result;
 char tool_result_key[CT_TASK_KEY_MAX]; uint64_t tool_result_checksum;
} ct_task_t;
ct_task_status_t ct_task_init(ct_task_t*,const char*,const char*,uint32_t,uint64_t);
ct_task_status_t ct_task_transition(ct_task_t*,ct_task_state_t,uint64_t);
ct_task_status_t ct_task_schedule_retry(ct_task_t*,uint64_t);
ct_task_status_t ct_task_request_cancel(ct_task_t*,uint64_t);
ct_task_status_t ct_task_apply_tool_result(ct_task_t*,const char*,const void*,size_t,uint64_t);
bool ct_task_is_terminal(const ct_task_t*);
ct_task_status_t ct_task_checkpoint_save(const ct_task_t*,const char*);
ct_task_status_t ct_task_checkpoint_load(ct_task_t*,const char*);
#ifdef __cplusplus
}
#endif
#endif
