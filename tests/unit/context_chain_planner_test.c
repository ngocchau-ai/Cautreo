#include "context_chain/planner.h"
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(x, n) do { if (x) printf("  PASS %s\n", n); else { printf("  FAIL %s\n", n); failures++; } } while (0)

static int byte_tokens(const char *text, size_t len, void *ud, size_t *out) {
    (void)text; (void)ud; *out = len; return 0;
}
static int fail_tokens(const char *text, size_t len, void *ud, size_t *out) {
    (void)text; (void)len; (void)ud; (void)out; return -1;
}

int main(void) {
    const ct_cce_message_t messages[] = {
        {"sys-1", "system", "rules", SIZE_MAX},
        {"user-1", "user", "question", SIZE_MAX},
        {"empty", "assistant", "", SIZE_MAX},
        {"bad-role", "invalid", "x", SIZE_MAX},
        {"large", "tool", "abcdefghijklmnopqrstuvwxyz", SIZE_MAX}
    };
    ct_cce_plan_options_t options = {24, 4, 2};
    ct_cce_plan_t plan;
    CHECK(ct_cce_plan_messages(messages, 5, &options, byte_tokens, NULL, &plan) == CT_CCE_OK,
          "typed plan succeeds");
    CHECK(plan.segment_count == 5, "every input has an accounting record");
    CHECK(plan.included_count == 2 && plan.dropped_count == 2 && plan.deferred_count == 1,
          "included dropped deferred are explicit");
    CHECK(!strcmp(plan.segments[0].id, "sys-1") &&
          plan.segments[0].source_message_index == 0 && plan.segments[0].source_length == 5,
          "provenance preserved");
    CHECK(plan.segments[4].status == CT_CCE_DEFERRED && plan.segments[4].chain_id == -1,
          "oversized input is deferred, not silently lost");
    char output[64]; size_t bytes = 0, tokens = 0;
    CHECK(ct_cce_plan_render_chain(&plan, 0, output, sizeof(output), &bytes, &tokens) == CT_CCE_OK,
          "render planned chain");
    CHECK(tokens <= plan.effective_chain_budget && bytes == strlen(output),
          "render rechecks exact token budget");
    CHECK(plan.chain_token_counts[0] == tokens &&
          plan.planned_tokens == plan.chain_token_counts[0] + plan.chain_token_counts[1],
          "plan stores exact per-chain and aggregate token counts");
    CHECK(strstr(output, "[system]\nrules\n\n") != NULL, "canonical role rendering");
    CHECK(ct_cce_plan_render_chain(&plan, 0, output, 4, NULL, NULL) == CT_CCE_BUFFER_TOO_SMALL,
          "safe buffer rejects truncation");
    ct_cce_plan_free(&plan);

    ct_cce_plan_options_t one_chain = {30, 5, 1};
    const ct_cce_message_t two[] = {
        {NULL, "user", "1234567890", SIZE_MAX},
        {NULL, "assistant", "abcdefghij", SIZE_MAX}
    };
    CHECK(ct_cce_plan_messages(two, 2, &one_chain, byte_tokens, NULL, &plan) == CT_CCE_OK,
          "chain limit plan succeeds with explicit deferral");
    CHECK(plan.chain_count == 1 && plan.included_count == 1 && plan.deferred_count == 1,
          "max chain overflow is accounted as deferred");
    ct_cce_plan_free(&plan);

    CHECK(ct_cce_plan_messages(two, 2, &one_chain, fail_tokens, NULL, &plan) == CT_CCE_TOKENIZER_ERROR,
          "tokenizer failure propagates");
    CHECK(ct_cce_plan_messages(NULL, 0, &(ct_cce_plan_options_t){10, 10, 0},
                               byte_tokens, NULL, &plan) == CT_CCE_INVALID_ARGUMENT,
          "invalid budget rejected");
    CHECK(!strcmp(ct_cce_segment_status_name(CT_CCE_SUMMARIZED), "summarized"),
          "status names are stable");

    char long_id[CT_CCE_ID_MAX + 1];
    memset(long_id, 'a', sizeof(long_id)); long_id[sizeof(long_id) - 1] = '\0';
    const ct_cce_message_t bad_id[] = {{long_id, "user", "x", SIZE_MAX}};
    memset(&plan, 0xA5, sizeof(plan));
    CHECK(ct_cce_plan_messages(bad_id, 1, &one_chain, byte_tokens, NULL, &plan) ==
          CT_CCE_INVALID_ARGUMENT, "oversized provenance id is rejected, not truncated");
    CHECK(plan.segments == NULL && plan.chain_token_counts == NULL && plan.segment_count == 0,
          "failed planning leaves a zeroed output");

    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
