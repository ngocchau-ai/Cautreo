#include "context_chain/runner.h"
#include "model_adapter/model_adapter.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(x, n) do { if (x) printf("  PASS %s\n", n); else { printf("  FAIL %s\n", n); failures++; } } while (0)

typedef struct { size_t calls; } fake_model_t;
static bool fake_open(const ct_model_adapter_spec_t *s, void *ud, void **ctx) {
    (void)s; *ctx = ud; return ud != NULL;
}
static void fake_close(void *ctx) { (void)ctx; }
static bool fake_load(void *ctx, ct_model_adapter_info_t *info) {
    (void)ctx; memset(info, 0, sizeof(*info)); info->n_vocab = 256; info->max_context = 512; return true;
}
static int32_t *fake_tokenize(void *ctx, const char *text, size_t *n) {
    (void)ctx; *n = strlen(text); if (!*n) return NULL;
    int32_t *t = (int32_t *)malloc(*n * sizeof(*t));
    if (!t) return NULL; for (size_t i = 0; i < *n; i++) t[i] = (unsigned char)text[i]; return t;
}
static char *fake_detokenize(void *ctx, const int32_t *t, size_t n) {
    (void)ctx; char *s = (char *)malloc(n + 1); if (!s) return NULL;
    for (size_t i = 0; i < n; i++) s[i] = (char)t[i]; s[n] = '\0'; return s;
}
static bool fake_generate(void *ctx, const int32_t *p, size_t np, uint32_t max,
                          float temp, int32_t **out, size_t *n) {
    (void)p; (void)np; (void)temp; fake_model_t *m = (fake_model_t *)ctx;
    const char *responses[] = {"one", "two", "final"};
    const char *r = responses[m->calls < 3 ? m->calls : 2]; m->calls++;
    *n = strlen(r); if (*n > max) *n = max;
    *out = (int32_t *)malloc(*n * sizeof(**out)); if (!*out) return false;
    for (size_t i = 0; i < *n; i++) (*out)[i] = (unsigned char)r[i]; return true;
}
static bool fake_reset(void *ctx) { (void)ctx; return true; }
static const ct_model_adapter_ops_t fake_ops = {
    CT_MODEL_ADAPTER_ABI_VERSION, sizeof(ct_model_adapter_ops_t), "cce-scripted",
    fake_open, fake_close, fake_load, fake_tokenize, fake_detokenize,
    fake_generate, fake_reset, NULL
};
static int count_bytes(const char *s, size_t n, void *ud, size_t *out) {
    (void)s; (void)ud; *out = n; return 0;
}
typedef struct { int progress; int cancel_after_calls; fake_model_t *model; uint64_t now; } control_t;
static void progress(ct_cce_progress_stage_t stage, size_t i, size_t n, void *ud) {
    (void)stage; (void)i; (void)n; ((control_t *)ud)->progress++;
}
static bool cancel(void *ud) {
    control_t *c = (control_t *)ud;
    return c->cancel_after_calls >= 0 && c->model->calls >= (size_t)c->cancel_after_calls;
}
static uint64_t now_ms(void *ud) { return ((control_t *)ud)->now; }

int main(void) {
    ct_model_adapter_registry_reset_for_tests();
    CHECK(ct_model_adapter_register(&fake_ops), "register hermetic scripted adapter");
    fake_model_t model = {0};
    ct_engine_options_t eo = {0};
    eo.adapter_name = "cce-scripted"; eo.adapter_user_data = &model;
    eo.adapter_spec.abi_version = CT_MODEL_ADAPTER_ABI_VERSION;
    eo.adapter_spec.struct_size = sizeof(eo.adapter_spec);
    ct_engine_t *engine = ct_engine_create(&eo);
    CHECK(engine && ct_engine_load(engine), "load scripted engine adapter");

    const ct_cce_message_t messages[] = {
        {"a", "user", "aaaaaaaaaaaaaaaaaaaa", SIZE_MAX},
        {"b", "assistant", "bbbbbbbbbbbbbbbbbbbb", SIZE_MAX}
    };
    ct_cce_plan_t plan;
    ct_cce_plan_options_t po = {46, 8, 0};
    CHECK(ct_cce_plan_messages(messages, 2, &po, count_bytes, NULL, &plan) == CT_CCE_OK &&
          plan.chain_count == 2, "plan two ordered chains");
    control_t ctl = {0, -1, &model, 0};
    ct_cce_runner_options_t ro = {256, 8, 0.0f, 0, cancel, now_ms, progress, &ctl};
    ct_cce_run_result_t result;
    CHECK(ct_cce_run(engine, &plan, &ro, &result) == CT_CCE_RUN_OK, "runner completes");
    CHECK(result.complete && result.completed_chains == 2 && model.calls == 3,
          "two chains plus real final synthesis generation");
    CHECK(!strcmp(result.chain_outputs[0], "one") && !strcmp(result.chain_outputs[1], "two") &&
          !strcmp(result.final_text, "final"), "chain order and final output retained");
    CHECK(ctl.progress == 6, "progress covers begin/done for chains and synthesis");
    ct_cce_run_result_free(&result);

    model.calls = 0; ctl.progress = 0; ctl.cancel_after_calls = 1;
    CHECK(ct_cce_run(engine, &plan, &ro, &result) == CT_CCE_RUN_CANCELLED,
          "cancellation returns partial result");
    CHECK(!result.complete && result.completed_chains == 1 && result.failed_chain == 1 &&
          result.chain_outputs[0] != NULL, "partial chain output remains inspectable");
    ct_cce_run_result_free(&result);

    model.calls = 0; ctl.cancel_after_calls = -1; ctl.now = 10; ro.deadline_ms = 10;
    CHECK(ct_cce_run(engine, &plan, &ro, &result) == CT_CCE_RUN_DEADLINE &&
          result.completed_chains == 0, "deadline stops before model call");
    ct_cce_run_result_free(&result);

    ctl.now = 0; ro.deadline_ms = 0; ro.max_context_tokens = 30;
    CHECK(ct_cce_run(engine, &plan, &ro, &result) == CT_CCE_RUN_BUDGET,
          "state or prompt budget fails closed before generation");
    ct_cce_run_result_free(&result);

    ct_cce_plan_free(&plan); ct_engine_destroy(engine);
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
