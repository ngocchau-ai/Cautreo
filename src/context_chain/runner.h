#ifndef CAUTREO_CONTEXT_CHAIN_RUNNER_H
#define CAUTREO_CONTEXT_CHAIN_RUNNER_H

#include "context_chain/planner.h"
#include "engine/engine.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CT_CCE_RUN_OK = 0,
    CT_CCE_RUN_INVALID = -20,
    CT_CCE_RUN_OOM = -21,
    CT_CCE_RUN_CANCELLED = -22,
    CT_CCE_RUN_DEADLINE = -23,
    CT_CCE_RUN_BUDGET = -24,
    CT_CCE_RUN_MODEL = -25
} ct_cce_run_status_t;

typedef enum {
    CT_CCE_PROGRESS_CHAIN_BEGIN = 0,
    CT_CCE_PROGRESS_CHAIN_DONE,
    CT_CCE_PROGRESS_SYNTHESIS_BEGIN,
    CT_CCE_PROGRESS_SYNTHESIS_DONE
} ct_cce_progress_stage_t;

typedef bool (*ct_cce_cancel_fn)(void *userdata);
typedef uint64_t (*ct_cce_now_ms_fn)(void *userdata);
typedef void (*ct_cce_progress_fn)(ct_cce_progress_stage_t stage,
                                   size_t chain_index, size_t chain_count,
                                   void *userdata);

typedef struct {
    uint32_t max_context_tokens;
    uint32_t max_output_tokens;
    float temperature;
    uint64_t deadline_ms; /* absolute clock value; 0 disables */
    ct_cce_cancel_fn cancel;
    ct_cce_now_ms_fn now_ms;
    ct_cce_progress_fn progress;
    void *userdata;
} ct_cce_runner_options_t;

typedef struct {
    char **chain_outputs;
    size_t chain_output_count;
    char *final_text;
    size_t completed_chains;
    size_t failed_chain; /* SIZE_MAX when failure is not chain-specific */
    size_t total_prompt_tokens;
    size_t total_generated_tokens;
    bool complete;
    ct_cce_run_status_t status;
} ct_cce_run_result_t;

ct_cce_run_status_t ct_cce_run(ct_engine_t *engine,
                               const ct_cce_plan_t *plan,
                               const ct_cce_runner_options_t *options,
                               ct_cce_run_result_t *out_result);
void ct_cce_run_result_free(ct_cce_run_result_t *result);

#ifdef __cplusplus
}
#endif
#endif
