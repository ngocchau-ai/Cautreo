#ifndef CAUTREO_CONTEXT_CHAIN_PLANNER_H
#define CAUTREO_CONTEXT_CHAIN_PLANNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CT_CCE_ID_MAX 64
#define CT_CCE_ROLE_MAX 16

typedef struct {
    const char *id;       /* optional stable provenance id */
    const char *role;     /* system, user, assistant, or tool */
    const char *content;
    size_t      content_len; /* SIZE_MAX means strlen(content) */
} ct_cce_message_t;

typedef int (*ct_cce_count_tokens_fn)(const char *text, size_t text_len,
                                      void *userdata, size_t *out_tokens);

typedef enum {
    CT_CCE_INCLUDED = 0,
    CT_CCE_SUMMARIZED,
    CT_CCE_DEFERRED,
    CT_CCE_DROPPED
} ct_cce_segment_status_t;

typedef enum {
    CT_CCE_OK = 0,
    CT_CCE_INVALID_ARGUMENT = -1,
    CT_CCE_OUT_OF_MEMORY = -2,
    CT_CCE_TOKENIZER_ERROR = -3,
    CT_CCE_BUFFER_TOO_SMALL = -4,
    CT_CCE_BUDGET_EXCEEDED = -5
} ct_cce_status_t;

typedef struct {
    uint32_t max_context_tokens;
    uint32_t reserve_output_tokens;
    uint32_t max_chains; /* 0 means no explicit chain-count limit */
} ct_cce_plan_options_t;

typedef struct {
    char id[CT_CCE_ID_MAX];
    char role[CT_CCE_ROLE_MAX];
    size_t source_message_index;
    size_t source_offset;
    size_t source_length;
    size_t token_count;
    ct_cce_segment_status_t status;
    int chain_id; /* -1 unless included/summarized */
} ct_cce_segment_record_t;

typedef struct {
    ct_cce_segment_record_t *segments;
    size_t segment_count;
    size_t chain_count;
    size_t included_count;
    size_t summarized_count;
    size_t deferred_count;
    size_t dropped_count;
    size_t input_tokens;
    size_t planned_tokens;
    size_t *chain_token_counts; /* exact rendered count for each chain */
    uint32_t effective_chain_budget;

    /* Borrowed: messages, their strings, callback, and callback userdata must
     * remain valid until the last render call or ct_cce_plan_free(). */
    const ct_cce_message_t *messages;
    ct_cce_count_tokens_fn count_tokens;
    void *token_userdata;
} ct_cce_plan_t;

ct_cce_status_t ct_cce_plan_messages(const ct_cce_message_t *messages,
                                     size_t message_count,
                                     const ct_cce_plan_options_t *options,
                                     ct_cce_count_tokens_fn count_tokens,
                                     void *token_userdata,
                                     ct_cce_plan_t *out_plan);

void ct_cce_plan_free(ct_cce_plan_t *plan);

/* Renders one canonical legacy-format chain and verifies its exact token count. */
ct_cce_status_t ct_cce_plan_render_chain(const ct_cce_plan_t *plan,
                                         size_t chain_index,
                                         char *output, size_t output_cap,
                                         size_t *out_bytes,
                                         size_t *out_tokens);

const char *ct_cce_segment_status_name(ct_cce_segment_status_t status);

/* SUMMARIZED is reserved for a future provenance-preserving summarizer. The
 * P0-P1 planner never emits it; oversized input is DEFERRED. */

#ifdef __cplusplus
}
#endif
#endif
