/*
 * agent.c — CAUTREO Agent Loop (Phase 5)
 *
 * WASTE reasoning core orchestrates multi-turn dialogue:
 *   user_msg → problem_contract → engine_solve() → reply
 *   → memory update (correlative) → KV reuse → next turn
 */

#include "agent/agent.h"
#include "agent_profile/stop_matcher.h"
#include "context_manager/context_manager.h"
#include "context_chain/planner.h"
#include "context_chain/runner.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------------------------------------------------------------------
 * Internal agent struct
 * ------------------------------------------------------------------------- */
#define CT_MAX_HISTORY 128
#define CT_PROMPT_BUF  16384
#define CT_AGENT_MEMORY_DIM 64 /* engine_create() correlative-memory dimension */

struct ct_agent {
    ct_engine_t       *engine;
    waste_engine_t    *waste;
    ct_agent_options_t opts;
    ct_agent_profile_t profile;

    /* Conversation history */
    ct_turn_t          history[CT_MAX_HISTORY];
    size_t             n_turns;

    /* Session stats */
    uint64_t           n_chats;
    double             avg_tps;
};

/* ---------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */
static uint64_t now_ms(void) {
    return (uint64_t)(clock() * 1000 / CLOCKS_PER_SEC);
}

static void turn_free(ct_turn_t *t) {
    free(t->content);
    t->content = NULL;
}

static int turn_push(ct_agent_t *agent, ct_role_t role, const char *content) {
    if (agent->n_turns >= CT_MAX_HISTORY) {
        /* Evict oldest turn */
        turn_free(&agent->history[0]);
        memmove(&agent->history[0], &agent->history[1],
                (CT_MAX_HISTORY - 1) * sizeof(ct_turn_t));
        agent->n_turns--;
    }
    ct_turn_t *t = &agent->history[agent->n_turns];
    t->role = role;
    t->content = strdup(content ? content : "");
    t->timestamp_ms = now_ms();
    if (!t->content) return 0;
    agent->n_turns++;
    return 1;
}

static int commit_exchange(ct_agent_t *agent, const char *user, const char *assistant) {
    char *u = strdup(user ? user : "");
    char *a = strdup(assistant ? assistant : "");
    if (!u || !a) { free(u); free(a); return 0; }
    while (agent->n_turns > CT_MAX_HISTORY - 2) {
        turn_free(&agent->history[0]);
        memmove(&agent->history[0], &agent->history[1],
                (agent->n_turns - 1) * sizeof(ct_turn_t));
        agent->n_turns--;
    }
    agent->history[agent->n_turns++] = (ct_turn_t){CT_ROLE_USER, u, now_ms()};
    agent->history[agent->n_turns++] = (ct_turn_t){CT_ROLE_ASSISTANT, a, now_ms()};
    return 1;
}

static void store_exchange_memory(ct_agent_t *agent, const char *user, const char *reply) {
    if (!agent->waste || agent->profile.memory_mode != CT_PROFILE_MEMORY_CORRELATIVE) return;
    correlative_memory_t *mem = engine_memory(agent->waste);
    if (!mem) return;
    double x[CT_AGENT_MEMORY_DIM] = {0}, y[CT_AGENT_MEMORY_DIM] = {0};
    size_t ulen = strlen(user ? user : ""), rlen = strlen(reply ? reply : "");
    for (size_t i = 0; i < CT_AGENT_MEMORY_DIM && i < ulen; i++)
        x[i] = (double)(unsigned char)user[i] / 255.0;
    for (size_t i = 0; i < CT_AGENT_MEMORY_DIM && i < rlen; i++)
        y[i] = (double)(unsigned char)reply[i] / 255.0;
    memory_pattern_t pat = {0};
    pat.input = x; pat.output = y; pat.weight = 1.0; pat.confidence = 1.0;
    pat.dim = CT_AGENT_MEMORY_DIM;
    memory_store_pattern(mem, &pat);
}

/* Build prompt string from history + system prompt */
static char *build_prompt(const ct_agent_t *agent, const char *user_msg) {
    char *buf = (char *)malloc(CT_PROMPT_BUF);
    if (!buf) return NULL;
    ct_profile_message_t messages[CT_MAX_HISTORY + 2];
    size_t n_messages = 0;
    if (agent->opts.system_prompt && agent->opts.system_prompt[0])
        messages[n_messages++] = (ct_profile_message_t){CT_PROFILE_ROLE_SYSTEM,
                                                        agent->opts.system_prompt};

    /* History */
    size_t start = 0;
    if (agent->n_turns > agent->opts.max_history_turns)
        start = agent->n_turns - agent->opts.max_history_turns;

    for (size_t i = start; i < agent->n_turns; i++) {
        ct_profile_role_t role = agent->history[i].role == CT_ROLE_USER
                               ? CT_PROFILE_ROLE_USER : CT_PROFILE_ROLE_ASSISTANT;
        messages[n_messages++] = (ct_profile_message_t){role, agent->history[i].content};
    }
    messages[n_messages++] = (ct_profile_message_t){CT_PROFILE_ROLE_USER, user_msg};
    if (ct_agent_profile_render(&agent->profile, messages, n_messages, true,
                                buf, CT_PROMPT_BUF) < 0) {
        free(buf); return NULL;
    }
    return buf;
}

static size_t fill_context_messages(const ct_agent_t *agent, const char *user_msg,
                                    ct_context_message_t *messages) {
    size_t n = 0;
    if (agent->opts.system_prompt && agent->opts.system_prompt[0])
        messages[n++] = (ct_context_message_t){CT_MSG_SYSTEM, agent->opts.system_prompt, NULL, true};
    size_t start = agent->n_turns > agent->opts.max_history_turns
                 ? agent->n_turns - agent->opts.max_history_turns : 0;
    for (size_t i = start; i < agent->n_turns; i++) {
        ct_message_role_t role = agent->history[i].role == CT_ROLE_USER
                               ? CT_MSG_USER : CT_MSG_ASSISTANT;
        messages[n++] = (ct_context_message_t){role, agent->history[i].content, NULL, false};
    }
    messages[n++] = (ct_context_message_t){CT_MSG_USER, user_msg, NULL, false};
    return n;
}

static int agent_count_tokens(const char *text, size_t len, void *userdata, size_t *out) {
    (void)len;
    ct_engine_t *engine = (ct_engine_t *)userdata;
    int32_t *tokens = ct_engine_tokenize(engine, text, out);
    if (!tokens || !*out) { ct_engine_free_tokens(tokens); return -1; }
    ct_engine_free_tokens(tokens); return 0;
}

static char *run_cce_agent(ct_agent_t *agent, const char *user_msg) {
    ct_context_message_t context[CT_MAX_HISTORY + 2];
    ct_cce_message_t typed[CT_MAX_HISTORY + 2];
    size_t n = fill_context_messages(agent, user_msg, context);
    for (size_t i = 0; i < n; i++) {
        const char *role = context[i].role == CT_MSG_SYSTEM ? "system" :
                           context[i].role == CT_MSG_ASSISTANT ? "assistant" :
                           context[i].role == CT_MSG_TOOL ? "tool" : "user";
        typed[i] = (ct_cce_message_t){NULL, role, context[i].content, SIZE_MAX};
    }
    ct_cce_plan_options_t po = {agent->profile.max_context,
                                agent->opts.max_gen_tokens,
                                agent->opts.cce_max_chains};
    ct_cce_plan_t plan;
    if (ct_cce_plan_messages(typed, n, &po, agent_count_tokens,
                             agent->engine, &plan) != CT_CCE_OK) return NULL;
    if (plan.deferred_count || plan.dropped_count || !plan.chain_count) {
        ct_cce_plan_free(&plan); return NULL;
    }
    ct_cce_runner_options_t ro = {agent->profile.max_context,
                                  agent->opts.max_gen_tokens,
                                  agent->opts.temperature, 0,
                                  NULL, NULL, NULL, NULL};
    ct_cce_run_result_t result;
    char *reply = NULL;
    if (ct_cce_run(agent->engine, &plan, &ro, &result) == CT_CCE_RUN_OK) {
        reply = result.final_text; result.final_text = NULL;
    }
    ct_cce_run_result_free(&result); ct_cce_plan_free(&plan);
    return reply;
}

static char *apply_profile_stops(const ct_agent_profile_t *profile, char *text) {
    if (!text || !profile || profile->stop_count == 0) return text;
    ct_stop_matcher_t matcher;
    if (!ct_stop_matcher_init(&matcher, profile)) return text;
    size_t len = strlen(text), emitted = 0, flushed = 0;
    char *clean = (char *)malloc(len + 1);
    bool stopped_at = false;
    if (!clean || !ct_stop_matcher_push(&matcher, text, len, clean, len,
                                        &emitted, &stopped_at)) {
        free(clean); return text;
    }
    if (!stopped_at && !ct_stop_matcher_flush(&matcher, clean + emitted,
                                               len - emitted, &flushed)) {
        free(clean); return text;
    }
    clean[emitted + flushed] = '\0'; free(text); return clean;
}

/* Build a problem_contract from user message */
static problem_contract_t *make_contract(const char *user_msg) {
    problem_contract_t *c = (problem_contract_t *)calloc(1, sizeof(problem_contract_t));
    if (!c) return NULL;
    c->goal = strdup(user_msg ? user_msg : "");
    c->token_budget = 4096;
    c->latency_budget_ms = 30000;
    return c;
}

/* ---------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */
ct_agent_t *ct_agent_create(ct_engine_t *engine,
                             const policy_t *policy,
                             const ct_agent_options_t *opts) {
    if (!engine) return NULL;
    ct_agent_t *agent = (ct_agent_t *)calloc(1, sizeof(ct_agent_t));
    if (!agent) return NULL;

    agent->engine = engine;

    /* Defaults */
    if (opts) {
        agent->opts = *opts;
    } else {
        agent->opts.max_history_turns = 32;
        agent->opts.max_gen_tokens    = 256;
        agent->opts.temperature       = 0.0f;
        agent->opts.use_waste_core    = true;
        agent->opts.verbose           = false;
    }
    if (agent->opts.max_history_turns == 0)
        agent->opts.max_history_turns = 32;
    if (agent->opts.max_gen_tokens == 0)
        agent->opts.max_gen_tokens = 256;
    ct_agent_profile_default(&agent->profile);
    if (agent->opts.profile) agent->profile = *agent->opts.profile;
    if (!ct_agent_profile_validate(&agent->profile, NULL, 0)) {
        free(agent);
        return NULL;
    }
    agent->opts.profile = &agent->profile;
    if (agent->opts.max_gen_tokens > agent->profile.reserve_output)
        agent->opts.max_gen_tokens = agent->profile.reserve_output;
    if (agent->opts.context_mode > CT_AGENT_CONTEXT_CCE) {
        free(agent); return NULL;
    }
    if (agent->opts.context_mode == CT_AGENT_CONTEXT_CCE &&
        strcmp(agent->profile.id, "legacy") != 0) {
        /* P2 planner has a canonical legacy renderer; do not silently apply it
         * to ChatML or another model-specific profile. */
        free(agent); return NULL;
    }

    /* WASTE engine */
    if (agent->opts.use_waste_core) {
        policy_t default_pol;
        if (!policy) {
            policy_default(&default_pol);
            policy = &default_pol;
        }
        agent->waste = engine_create(policy);
        if (!agent->waste) {
            free(agent);
            return NULL;
        }
    }

    return agent;
}

void ct_agent_destroy(ct_agent_t *agent) {
    if (!agent) return;
    for (size_t i = 0; i < agent->n_turns; i++) turn_free(&agent->history[i]);
    if (agent->waste) engine_destroy(agent->waste);
    free(agent);
}

/* ---------------------------------------------------------------------------
 * Chat
 * ------------------------------------------------------------------------- */
char *ct_agent_chat(ct_agent_t *agent, const char *user_msg) {
    if (!agent || !user_msg) return NULL;

    /* WASTE reasoning: formulate problem contract */
    char *reply_text = NULL;

    if (agent->opts.use_waste_core && agent->waste) {
        problem_contract_t *contract = make_contract(user_msg);
        if (contract) {
            if (agent->opts.verbose) {
                printf("[agent] WASTE solving: \"%s\"\n", user_msg);
            }
            /* Run WASTE reasoning core */
            size_t n_trans = 0;
            transition_record_t **transitions =
                engine_solve(agent->waste, contract, &n_trans);

            if (agent->opts.verbose && transitions) {
                printf("[agent] WASTE transitions: %zu\n", n_trans);
            }

            /* Note: transitions is engine->history (owned by waste engine).
             * Do NOT free here — engine_destroy() handles cleanup. */
            (void)transitions;
            problem_contract_free(contract);
        }
    }

    size_t n_toks = 0;
    int32_t *tokens = NULL;
    if (agent->opts.context_mode == CT_AGENT_CONTEXT_MANAGER ||
        agent->opts.context_mode == CT_AGENT_CONTEXT_CCE) {
        ct_context_message_t messages[CT_MAX_HISTORY + 2];
        size_t n_messages = fill_context_messages(agent, user_msg, messages);
        ct_context_tokens_t built = {0}; ct_context_budget_report_t report;
        ct_context_status_t context_status = ct_context_build(
            agent->engine, &agent->profile, messages, n_messages, &built, &report);
        if (agent->opts.context_mode == CT_AGENT_CONTEXT_CCE &&
            (context_status == CT_CONTEXT_BUDGET_EXCEEDED ||
             (context_status == CT_CONTEXT_OK && report.truncated))) {
            ct_context_tokens_free(&built);
            reply_text = run_cce_agent(agent, user_msg);
            if (!reply_text) return strdup("[error: context decomposition failed]");
            goto reply_ready;
        }
        if (context_status != CT_CONTEXT_OK)
            return strdup("[error: context budget exceeded]");
        tokens = built.tokens; n_toks = built.count;
    } else {
        char *prompt_str = build_prompt(agent, user_msg);
        if (!prompt_str) return strdup("[error: OOM]");
        tokens = ct_engine_tokenize(agent->engine, prompt_str, &n_toks);
        free(prompt_str);
    }

    if (!tokens || n_toks == 0) {
        return strdup("[error: tokenize failed]");
    }

    /* Generate */
    ct_generation_t gen = {0};
    bool ok = ct_engine_generate(agent->engine, tokens, n_toks,
                                  agent->opts.max_gen_tokens,
                                  agent->opts.temperature, &gen);
    ct_engine_free_tokens(tokens);

    if (!ok || gen.n_tokens == 0) {
        ct_engine_free_generation(&gen);
        return strdup("[error: generation failed]");
    }

    /* Detokenize */
    reply_text = ct_engine_detokenize(agent->engine, gen.tokens, gen.n_tokens);
    agent->avg_tps = gen.gen_tps;
    ct_engine_free_generation(&gen);

    if (!reply_text) reply_text = strdup("[error: detokenize failed]");
reply_ready:
    reply_text = apply_profile_stops(&agent->profile, reply_text);

    /* Update correlative memory with new exchange (store as pattern) */
    store_exchange_memory(agent, user_msg, reply_text);

    /* KV reuse for next turn */
    ct_engine_kv_reuse(agent->engine);

    /* Push to history */
    turn_push(agent, CT_ROLE_USER, user_msg);
    turn_push(agent, CT_ROLE_ASSISTANT, reply_text);
    agent->n_chats++;

    return reply_text;
}

/* ---------------------------------------------------------------------------
 * Streaming chat
 * ------------------------------------------------------------------------- */
bool ct_agent_chat_stream(ct_agent_t *agent,
                          const char *user_msg,
                          ct_generate_callback_t callback,
                          void *userdata) {
    if (!agent || !user_msg || !callback) return false;

    char *prompt_str = build_prompt(agent, user_msg);
    if (!prompt_str) return false;

    size_t n_toks = 0;
    int32_t *tokens = ct_engine_tokenize(agent->engine, prompt_str, &n_toks);
    free(prompt_str);
    if (!tokens) return false;

    bool ok = ct_engine_generate_stream(agent->engine, tokens, n_toks,
                                         agent->opts.max_gen_tokens,
                                         agent->opts.temperature,
                                         callback, userdata);
    ct_engine_free_tokens(tokens);

    turn_push(agent, CT_ROLE_USER, user_msg);
    turn_push(agent, CT_ROLE_ASSISTANT, "[streamed]");
    agent->n_chats++;
    return ok;
}

typedef struct {
    ct_engine_t *engine;
    ct_stop_matcher_t matcher;
    ct_agent_text_callback_t callback;
    void *userdata;
    int32_t *generated;
    size_t generated_count, generated_cap;
    char *decoded;
    char *assistant;
    size_t assistant_len, assistant_cap;
    bool stopped, aborted, failed;
} text_stream_ctx_t;

static bool stream_append(char **buf, size_t *len, size_t *cap,
                          const char *src, size_t n) {
    if (n > SIZE_MAX - *len - 1) return false;
    size_t need = *len + n + 1;
    if (need > *cap) {
        size_t next = *cap ? *cap : 64;
        while (next < need) {
            if (next > SIZE_MAX / 2) { next = need; break; }
            next *= 2;
        }
        char *grown = (char *)realloc(*buf, next);
        if (!grown) return false;
        *buf = grown; *cap = next;
    }
    if (n) memcpy(*buf + *len, src, n);
    *len += n; (*buf)[*len] = '\0'; return true;
}

static bool text_stream_deliver(text_stream_ctx_t *ctx, const char *chunk, size_t n) {
    if (n > SIZE_MAX - CT_PROFILE_STOP_MAX) { ctx->failed = true; return false; }
    size_t cap = n + CT_PROFILE_STOP_MAX;
    char *emit = (char *)malloc(cap ? cap : 1);
    size_t emitted = 0; bool stop = false;
    if (!emit || !ct_stop_matcher_push(&ctx->matcher, chunk, n, emit, cap,
                                       &emitted, &stop)) {
        free(emit); ctx->failed = true; return false;
    }
    if (emitted && !stream_append(&ctx->assistant, &ctx->assistant_len,
                                  &ctx->assistant_cap, emit, emitted)) {
        free(emit); ctx->failed = true; return false;
    }
    if (emitted && !ctx->callback(emit, emitted, false,
                                  CT_AGENT_FINISH_COMPLETE, ctx->userdata)) {
        free(emit); ctx->aborted = true; return false;
    }
    free(emit); ctx->stopped = stop;
    return !stop;
}

/* Returns the largest prefix containing only complete, valid UTF-8 sequences. */
static bool utf8_stable_prefix(const char *s, size_t n, size_t *stable) {
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i]; size_t need;
        if (c < 0x80) { i++; continue; }
        if (c >= 0xC2 && c <= 0xDF) need = 2;
        else if (c >= 0xE0 && c <= 0xEF) need = 3;
        else if (c >= 0xF0 && c <= 0xF4) need = 4;
        else return false;
        if (n - i < need) break;
        for (size_t j = 1; j < need; j++)
            if (((unsigned char)s[i + j] & 0xC0) != 0x80) return false;
        if (need == 3 && ((c == 0xE0 && (unsigned char)s[i+1] < 0xA0) ||
                          (c == 0xED && (unsigned char)s[i+1] >= 0xA0))) return false;
        if (need == 4 && ((c == 0xF0 && (unsigned char)s[i+1] < 0x90) ||
                          (c == 0xF4 && (unsigned char)s[i+1] >= 0x90))) return false;
        i += need;
    }
    *stable = i; return true;
}

static bool text_token_callback(int32_t token, bool done, void *userdata) {
    (void)done;
    text_stream_ctx_t *ctx = (text_stream_ctx_t *)userdata;
    if (token == -1) return true;
    if (ctx->generated_count == ctx->generated_cap) {
        size_t next = ctx->generated_cap ? ctx->generated_cap * 2 : 32;
        if (next < ctx->generated_cap || next > SIZE_MAX / sizeof(*ctx->generated)) {
            ctx->failed = true; return false;
        }
        int32_t *grown = (int32_t *)realloc(ctx->generated, next * sizeof(*grown));
        if (!grown) { ctx->failed = true; return false; }
        ctx->generated = grown; ctx->generated_cap = next;
    }
    ctx->generated[ctx->generated_count++] = token;
    char *decoded = ct_engine_detokenize(ctx->engine, ctx->generated,
                                         ctx->generated_count);
    if (!decoded) { ctx->failed = true; return false; }
    size_t old_len = ctx->decoded ? strlen(ctx->decoded) : 0;
    size_t new_len = strlen(decoded);
    size_t stable_len = 0;
    if (!utf8_stable_prefix(decoded, new_len, &stable_len) || stable_len < old_len ||
        (old_len && memcmp(decoded, ctx->decoded, old_len) != 0)) {
        free(decoded); ctx->failed = true; return false;
    }
    bool keep_going = text_stream_deliver(ctx, decoded + old_len, stable_len - old_len);
    char *stable = (char *)malloc(stable_len + 1);
    if (!stable) { free(decoded); ctx->failed = true; return false; }
    memcpy(stable, decoded, stable_len); stable[stable_len] = '\0';
    free(decoded); free(ctx->decoded); ctx->decoded = stable;
    return keep_going;
}

static bool finish_text_stream(text_stream_ctx_t *ctx) {
    if (!ctx->stopped) {
        /* A final incomplete UTF-8 sequence was withheld and is an error. */
        if (ctx->generated_count) {
            char *full = ct_engine_detokenize(ctx->engine, ctx->generated,
                                              ctx->generated_count);
            size_t full_len = full ? strlen(full) : 0, stable_len = 0;
            bool valid = full && utf8_stable_prefix(full, full_len, &stable_len) &&
                         stable_len == full_len;
            free(full);
            if (!valid) { ctx->failed = true; return false; }
        }
        char pending[CT_PROFILE_STOP_MAX]; size_t n = 0;
        if (!ct_stop_matcher_flush(&ctx->matcher, pending, sizeof(pending), &n)) {
            ctx->failed = true; return false;
        }
        if (n && !stream_append(&ctx->assistant, &ctx->assistant_len,
                                &ctx->assistant_cap, pending, n)) {
            ctx->failed = true; return false;
        }
        if (n && !ctx->callback(pending, n, false, CT_AGENT_FINISH_COMPLETE,
                                ctx->userdata)) {
            ctx->aborted = true; return false;
        }
    }
    ct_agent_finish_reason_t reason = ctx->stopped ? CT_AGENT_FINISH_STOP
                                                   : CT_AGENT_FINISH_COMPLETE;
    if (!ctx->callback(NULL, 0, true, reason, ctx->userdata)) {
        ctx->aborted = true; return false;
    }
    return true;
}

bool ct_agent_chat_stream_text(ct_agent_t *agent, const char *user_msg,
                               ct_agent_text_callback_t callback, void *userdata) {
    if (!agent || !user_msg || !callback) return false;
    text_stream_ctx_t ctx = {0};
    ctx.engine = agent->engine; ctx.callback = callback; ctx.userdata = userdata;
    if (!ct_stop_matcher_init(&ctx.matcher, &agent->profile)) return false;

    size_t n_toks = 0; int32_t *tokens = NULL; char *cce_reply = NULL;
    if (agent->opts.context_mode == CT_AGENT_CONTEXT_MANAGER ||
        agent->opts.context_mode == CT_AGENT_CONTEXT_CCE) {
        ct_context_message_t messages[CT_MAX_HISTORY + 2];
        size_t n_messages = fill_context_messages(agent, user_msg, messages);
        ct_context_tokens_t built = {0}; ct_context_budget_report_t report;
        ct_context_status_t status = ct_context_build(agent->engine, &agent->profile,
            messages, n_messages, &built, &report);
        if (agent->opts.context_mode == CT_AGENT_CONTEXT_CCE &&
            (status == CT_CONTEXT_BUDGET_EXCEEDED ||
             (status == CT_CONTEXT_OK && report.truncated))) {
            ct_context_tokens_free(&built); cce_reply = run_cce_agent(agent, user_msg);
            if (!cce_reply) return false;
        } else if (status == CT_CONTEXT_OK) {
            tokens = built.tokens; n_toks = built.count;
        } else return false;
    } else {
        char *prompt = build_prompt(agent, user_msg);
        if (!prompt) return false;
        tokens = ct_engine_tokenize(agent->engine, prompt, &n_toks); free(prompt);
    }

    bool ok;
    if (cce_reply) {
        ok = text_stream_deliver(&ctx, cce_reply, strlen(cce_reply));
        /* A stop match intentionally returns false from deliver. */
        if (ctx.stopped) ok = true;
        free(cce_reply);
    } else {
        if (!tokens || !n_toks) { ct_engine_free_tokens(tokens); return false; }
        ok = ct_engine_generate_stream(agent->engine, tokens, n_toks,
            agent->opts.max_gen_tokens, agent->opts.temperature,
            text_token_callback, &ctx);
        ct_engine_free_tokens(tokens);
    }
    if (!ok || ctx.failed || ctx.aborted || !finish_text_stream(&ctx)) {
        free(ctx.generated); free(ctx.decoded); free(ctx.assistant); return false;
    }
    if (!ctx.assistant) ctx.assistant = strdup("");
    if (!ctx.assistant || !commit_exchange(agent, user_msg, ctx.assistant)) {
        free(ctx.generated); free(ctx.decoded); free(ctx.assistant); return false;
    }
    store_exchange_memory(agent, user_msg, ctx.assistant);
    agent->n_chats++; ct_engine_kv_reuse(agent->engine);
    free(ctx.generated); free(ctx.decoded); free(ctx.assistant); return true;
}

/* ---------------------------------------------------------------------------
 * Session management
 * ------------------------------------------------------------------------- */
void ct_agent_reset_session(ct_agent_t *agent) {
    if (!agent) return;
    for (size_t i = 0; i < agent->n_turns; i++) turn_free(&agent->history[i]);
    agent->n_turns = 0;
    agent->n_chats = 0;
    ct_engine_kv_reset(agent->engine);
}

size_t ct_agent_turn_count(const ct_agent_t *agent) {
    return agent ? agent->n_turns : 0;
}

const ct_turn_t *ct_agent_get_turn(const ct_agent_t *agent, size_t idx) {
    if (!agent || idx >= agent->n_turns) return NULL;
    return &agent->history[idx];
}

/* ---------------------------------------------------------------------------
 * Memory inspection
 * ------------------------------------------------------------------------- */
size_t ct_agent_memory_entries(const ct_agent_t *agent) {
    if (!agent || !agent->waste) return 0;
    correlative_memory_t *mem = engine_memory(agent->waste);
    return mem ? memory_count(mem, MEM_PATTERN) : 0;
}

double ct_agent_memory_trace(const ct_agent_t *agent) {
    /* Proxy: number of pattern entries as proxy for W matrix trace. */
    return (double)ct_agent_memory_entries(agent);
}
