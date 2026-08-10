#include "context_chain/runner.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool append_text(char **buf, size_t *len, size_t *cap,
                        const char *text, size_t text_len) {
    if (text_len > SIZE_MAX - *len - 1) return false;
    size_t need = *len + text_len + 1;
    if (need > *cap) {
        size_t next = *cap ? *cap : 256;
        while (next < need) {
            if (next > SIZE_MAX / 2) { next = need; break; }
            next *= 2;
        }
        char *grown = (char *)realloc(*buf, next);
        if (!grown) return false;
        *buf = grown; *cap = next;
    }
    if (text_len) memcpy(*buf + *len, text, text_len);
    *len += text_len; (*buf)[*len] = '\0'; return true;
}

static bool stopped(const ct_cce_runner_options_t *o, ct_cce_run_status_t *why) {
    if (o->cancel && o->cancel(o->userdata)) { *why = CT_CCE_RUN_CANCELLED; return true; }
    if (o->deadline_ms && o->now_ms && o->now_ms(o->userdata) >= o->deadline_ms) {
        *why = CT_CCE_RUN_DEADLINE; return true;
    }
    return false;
}

static ct_cce_run_status_t generate_text(ct_engine_t *engine, const char *prompt,
                                         const ct_cce_runner_options_t *o,
                                         char **out_text, size_t *prompt_tokens,
                                         size_t *generated_tokens) {
    size_t n_prompt = 0;
    int32_t *tokens = ct_engine_tokenize(engine, prompt, &n_prompt);
    if (!tokens || n_prompt == 0) { ct_engine_free_tokens(tokens); return CT_CCE_RUN_MODEL; }
    if (n_prompt > o->max_context_tokens || o->max_output_tokens > o->max_context_tokens - n_prompt) {
        ct_engine_free_tokens(tokens); return CT_CCE_RUN_BUDGET;
    }
    ct_generation_t gen = {0};
    bool ok = ct_engine_generate(engine, tokens, n_prompt, o->max_output_tokens,
                                 o->temperature, &gen);
    ct_engine_free_tokens(tokens);
    if (!ok || !gen.tokens || gen.n_tokens == 0) {
        ct_engine_free_generation(&gen); return CT_CCE_RUN_MODEL;
    }
    char *text = ct_engine_detokenize(engine, gen.tokens, gen.n_tokens);
    if (!text) { ct_engine_free_generation(&gen); return CT_CCE_RUN_MODEL; }
    *prompt_tokens = n_prompt; *generated_tokens = gen.n_tokens; *out_text = text;
    ct_engine_free_generation(&gen);
    return CT_CCE_RUN_OK;
}

void ct_cce_run_result_free(ct_cce_run_result_t *r) {
    if (!r) return;
    for (size_t i = 0; i < r->chain_output_count; i++) free(r->chain_outputs[i]);
    free(r->chain_outputs); free(r->final_text); memset(r, 0, sizeof(*r));
}

ct_cce_run_status_t ct_cce_run(ct_engine_t *engine, const ct_cce_plan_t *plan,
                               const ct_cce_runner_options_t *o,
                               ct_cce_run_result_t *result) {
    if (!result) return CT_CCE_RUN_INVALID;
    memset(result, 0, sizeof(*result)); result->failed_chain = SIZE_MAX;
    if (!engine || !plan || !o || !ct_engine_is_loaded(engine) ||
        !o->max_context_tokens || !o->max_output_tokens ||
        o->max_output_tokens >= o->max_context_tokens || !plan->chain_count ||
        (o->deadline_ms && !o->now_ms)) {
        result->status = CT_CCE_RUN_INVALID; return result->status;
    }
    result->chain_outputs = (char **)calloc(plan->chain_count, sizeof(char *));
    if (!result->chain_outputs) { result->status = CT_CCE_RUN_OOM; return result->status; }
    result->chain_output_count = plan->chain_count;
    char *state = NULL; size_t state_len = 0, state_cap = 0;

    for (size_t i = 0; i < plan->chain_count; i++) {
        ct_cce_run_status_t status;
        if (stopped(o, &status)) { result->status = status; result->failed_chain = i; free(state); return status; }
        if (o->progress) o->progress(CT_CCE_PROGRESS_CHAIN_BEGIN, i, plan->chain_count, o->userdata);
        size_t base_cap = 1024;
        char *chain = NULL;
        size_t chain_bytes = 0;
        ct_cce_status_t render_status;
        for (;;) {
            char *grown = (char *)realloc(chain, base_cap);
            if (!grown) { free(chain); free(state); result->status = CT_CCE_RUN_OOM; result->failed_chain = i; return result->status; }
            chain = grown;
            render_status = ct_cce_plan_render_chain(plan, i, chain, base_cap,
                                                     &chain_bytes, NULL);
            if (render_status != CT_CCE_BUFFER_TOO_SMALL) break;
            if (base_cap > SIZE_MAX / 2) { free(chain); free(state); result->status = CT_CCE_RUN_OOM; result->failed_chain = i; return result->status; }
            base_cap *= 2;
        }
        if (render_status != CT_CCE_OK) {
            free(chain); free(state);
            result->status = render_status == CT_CCE_BUDGET_EXCEEDED
                           ? CT_CCE_RUN_BUDGET : CT_CCE_RUN_INVALID;
            result->failed_chain = i; return result->status;
        }
        char *prompt = NULL; size_t prompt_len = 0, prompt_cap = 0;
        bool built = true;
        if (state_len) built = append_text(&prompt, &prompt_len, &prompt_cap,
            "=== ACCUMULATED CHAIN OUTPUTS ===\n", 34) &&
            append_text(&prompt, &prompt_len, &prompt_cap, state, state_len) &&
            append_text(&prompt, &prompt_len, &prompt_cap, "=== NEXT CHAIN ===\n", 19);
        built = built && append_text(&prompt, &prompt_len, &prompt_cap, chain, chain_bytes);
        free(chain);
        if (!built) { free(prompt); free(state); result->status = CT_CCE_RUN_OOM; result->failed_chain = i; return result->status; }
        size_t pt = 0, gt = 0;
        status = generate_text(engine, prompt, o, &result->chain_outputs[i], &pt, &gt);
        free(prompt);
        if (status != CT_CCE_RUN_OK) { free(state); result->status = status; result->failed_chain = i; return status; }
        result->total_prompt_tokens += pt; result->total_generated_tokens += gt;
        result->completed_chains++;
        char label[64]; int ln = snprintf(label, sizeof(label), "--- Chain %zu ---\n", i);
        if (ln < 0 || !append_text(&state, &state_len, &state_cap, label, (size_t)ln) ||
            !append_text(&state, &state_len, &state_cap, result->chain_outputs[i],
                         strlen(result->chain_outputs[i])) ||
            !append_text(&state, &state_len, &state_cap, "\n", 1)) {
            free(state); result->status = CT_CCE_RUN_OOM; result->failed_chain = i; return result->status;
        }
        if (o->progress) o->progress(CT_CCE_PROGRESS_CHAIN_DONE, i, plan->chain_count, o->userdata);
    }

    ct_cce_run_status_t status;
    if (stopped(o, &status)) { free(state); result->status = status; return status; }
    if (o->progress) o->progress(CT_CCE_PROGRESS_SYNTHESIS_BEGIN,
                                 plan->chain_count, plan->chain_count, o->userdata);
    char *final_prompt = NULL; size_t final_len = 0, final_cap = 0;
    const char *instruction =
        "=== FINAL SYNTHESIS ===\nUse the chain outputs below to answer the original task. "
        "Preserve disagreements and do not invent missing facts.\n";
    if (!append_text(&final_prompt, &final_len, &final_cap, instruction, strlen(instruction)) ||
        !append_text(&final_prompt, &final_len, &final_cap, state, state_len)) {
        free(final_prompt); free(state); result->status = CT_CCE_RUN_OOM; return result->status;
    }
    free(state);
    size_t pt = 0, gt = 0;
    status = generate_text(engine, final_prompt, o, &result->final_text, &pt, &gt);
    free(final_prompt);
    if (status != CT_CCE_RUN_OK) { result->status = status; return status; }
    result->total_prompt_tokens += pt; result->total_generated_tokens += gt;
    result->complete = true; result->status = CT_CCE_RUN_OK;
    if (o->progress) o->progress(CT_CCE_PROGRESS_SYNTHESIS_DONE,
                                 plan->chain_count, plan->chain_count, o->userdata);
    return CT_CCE_RUN_OK;
}
