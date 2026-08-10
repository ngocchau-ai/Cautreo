/**
 * context_chain.c — Context Chain Engine (CCE) Implementation
 *
 * Module C native trong CAUTREO Server.
 * Segment → Score → Pack → Progressive Infer → Synthesize.
 *
 * Dependencies: <stdlib.h>, <string.h>, <math.h>, <stdio.h>, <ctype.h>
 *               context_chain.h
 *
 * Design principles:
 *   - No heap allocation in hot path (pre-allocated pools)
 *   - No floating-point in scoring (fixed-point where possible)
 *   - Thread-safe: state is per-context, no global state
 *   - No external dependencies (no JSON library — hand-parse OpenAI format)
 */

#include "context_chain.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <ctype.h>

/* ================================================================== */
/*  Helpers                                                           */
/* ================================================================== */

static int min_int(int a, int b) { return a < b ? a : b; }

static int safe_strcpy(char *dst, const char *src, int dst_size) {
    int len = (int)strlen(src);
    if (len >= dst_size) len = dst_size - 1;
    memcpy(dst, src, (size_t)len);
    dst[len] = '\0';
    return len;
}

/* Simple token estimation: ~1.3 tokens per word (English/C mix) */
static int estimate_tokens(const char *text, int len) {
    int words = 0;
    int in_word = 0;
    for (int i = 0; i < len; i++) {
        if (text[i] == ' ' || text[i] == '\n' || text[i] == '\t') {
            in_word = 0;
        } else if (!in_word) {
            words++;
            in_word = 1;
        }
    }
    return (int)(words * 1.3f + 0.5f);
}

/* ================================================================== */
/*  Lifecycle                                                         */
/* ================================================================== */

ct_context_chain_ctx *ct_context_chain_create(int max_chain_tokens) {
    ct_context_chain_ctx *ctx = (ct_context_chain_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->max_chain_tokens = max_chain_tokens;
    ctx->state_overhead   = 300;  /* reserved for ChainState injection */

    /* Default scoring weights */
    ctx->weights.alpha   = 0.40f;
    ctx->weights.beta    = 0.20f;
    ctx->weights.gamma   = 0.20f;
    ctx->weights.delta   = 0.15f;
    ctx->weights.epsilon = 0.05f;

    /* Pre-allocate segment pool */
    ctx->segments = (ct_context_segment *)calloc(
        CT_CHAIN_MAX_SEGMENTS, sizeof(ct_context_segment));
    if (!ctx->segments) { free(ctx); return NULL; }

    /* Pre-allocate chain pool */
    ctx->chains = (ct_chain *)calloc(
        CT_CHAIN_MAX_CHAINS, sizeof(ct_chain));
    if (!ctx->chains) { free(ctx->segments); free(ctx); return NULL; }

    ct_chain_state_init(&ctx->state);
    return ctx;
}

void ct_context_chain_free(ct_context_chain_ctx *ctx) {
    if (!ctx) return;
    for (int i = 0; i < ctx->segment_count; i++) {
        free(ctx->segments[i].content);
    }
    free(ctx->segments);
    for (int i = 0; i < ctx->chain_count; i++) {
        free(ctx->chains[i].prompt);
        for (int j = 0; j < ctx->chains[i].segment_count; j++) {
            /* segments in chains point into the main pool — don't double-free */
        }
    }
    free(ctx->chains);
    free(ctx);
}

/* ================================================================== */
/*  JSON Segmenter (hand-rolled, no external deps)                    */
/* ================================================================== */
/* Parses OpenAI format: [{"role":"system","content":"..."}, ...]     */
/* Extracts role + content from each message object.                  */

/* Find next occurrence of character, handling quoted strings */
static const char *find_char(const char *p, const char *end, char c) {
    int in_quote = 0;
    while (p < end) {
        if (*p == '\\' && p + 1 < end) { p += 2; continue; }
        if (*p == '"') { in_quote = !in_quote; }
        if (*p == c && !in_quote) return p;
        p++;
    }
    return NULL;
}

/* Extract string value for a given key in a JSON object */
static const char *json_get_string(const char *obj_start, const char *obj_end,
                                   const char *key, int *out_len) {
    int key_len = (int)strlen(key);
    const char *p = obj_start;

    while (p < obj_end) {
        /* Find key */
        p = find_char(p, obj_end, '"');
        if (!p) return NULL;
        p++;
        if (p + key_len <= obj_end && memcmp(p, key, (size_t)key_len) == 0) {
            p += key_len;
            p = find_char(p, obj_end, '"');
            if (!p) return NULL;
            p++;  /* skip closing " of key */
            /* Find : */
            p = find_char(p, obj_end, ':');
            if (!p) return NULL;
            p++;
            /* Find opening " of value */
            while (p < obj_end && (*p == ' ' || *p == '\n')) p++;
            if (p >= obj_end || *p != '"') return NULL;
            p++;  /* skip opening " */
            const char *val_start = p;
            p = find_char(p, obj_end, '"');
            if (!p) return NULL;
            *out_len = (int)(p - val_start);
            return val_start;
        }
        p++;
    }
    return NULL;
}

int ct_chain_segment_context(
    const char            *json_context,
    int                    json_len,
    ct_context_segment    *out_segments,
    int                    max_segments,
    int                   *out_count,
    int                    max_tokens_per_segment
) {
    const char *end = json_context + json_len;
    const char *p = json_context;
    int count = 0;
    (void)max_tokens_per_segment;  /* TODO: implement sub-segment splitting */

    /* Skip to first '{' */
    p = find_char(p, end, '{');
    if (!p) { *out_count = 0; return 0; }

    while (p < end && count < max_segments) {
        /* Find matching '}' for this object */
        const char *obj_start = p;
        int depth = 0;
        const char *obj_end = p;
        while (obj_end < end) {
            if (*obj_end == '{') depth++;
            else if (*obj_end == '}') {
                depth--;
                if (depth == 0) { obj_end++; break; }
            }
            obj_end++;
        }
        if (depth != 0) break;  /* malformed JSON */

        /* Extract role */
        int role_len = 0;
        const char *role = json_get_string(obj_start, obj_end, "role", &role_len);
        if (role && role_len > 0 && role_len < CT_CHAIN_ROLE_LEN) {
            /* Extract content */
            int content_len = 0;
            const char *content = json_get_string(obj_start, obj_end, "content", &content_len);
            if (content && content_len > 0) {
                ct_context_segment *seg = &out_segments[count];
                memset(seg, 0, sizeof(*seg));

                /* ID */
                snprintf(seg->id, CT_CHAIN_ID_LEN, "seg_%d", count);

                /* Role */
                memcpy(seg->role, role, (size_t)role_len);
                seg->role[role_len] = '\0';

                /* Content (heap copy) */
                seg->content = (char *)malloc((size_t)content_len + 1);
                if (!seg->content) break;
                memcpy(seg->content, content, (size_t)content_len);
                seg->content[content_len] = '\0';
                seg->content_len = content_len;

                /* Token estimate */
                seg->token_estimate = estimate_tokens(content, content_len);
                seg->position = count;

                /* Priority placeholder (set during scoring) */
                safe_strcpy(seg->priority, "UNSET", CT_CHAIN_PRIORITY_LEN);

                count++;
            }
        }

        /* Next object */
        p = find_char(obj_end, end, '{');
        if (!p) break;
    }

    *out_count = count;
    return 0;
}

/* ================================================================== */
/*  Scoring Engine                                                    */
/* ================================================================== */

float ct_chain_score_segment(
    const ct_context_segment  *seg,
    const char                *task_prompt,
    int                        task_len,
    int                        total_segments,
    const ct_scoring_weights  *w
) {
    float score = 0.0f;

    /* --- α: Task Relevance (keyword overlap) --- */
    {
        float relevance = 0.0f;
        if (task_len > 0 && seg->content_len > 0) {
            /* Simple: count task words appearing in segment */
            int task_words = 0;
            int overlap = 0;
            const char *tp = task_prompt;
            const char *tp_end = task_prompt + task_len;

            while (tp < tp_end) {
                /* Skip whitespace */
                while (tp < tp_end && (*tp == ' ' || *tp == '\n')) tp++;
                if (tp >= tp_end) break;

                /* Read word */
                const char *word_start = tp;
                while (tp < tp_end && *tp != ' ' && *tp != '\n') tp++;
                int word_len = (int)(tp - word_start);
                if (word_len < 3) continue;  /* skip tiny words */

                task_words++;

                /* Search in segment content (case-insensitive) */
                const char *sp = seg->content;
                const char *sp_end = seg->content + seg->content_len;
                while (sp < sp_end) {
                    if (sp + word_len <= sp_end) {
                        int match = 1;
                        for (int i = 0; i < word_len; i++) {
                            if (tolower((unsigned char)sp[i]) !=
                                tolower((unsigned char)word_start[i])) {
                                match = 0;
                                break;
                            }
                        }
                        if (match) { overlap++; break; }
                    }
                    sp++;
                }
            }
            if (task_words > 0) {
                relevance = (float)overlap / (float)task_words;
                if (relevance > 1.0f) relevance = 1.0f;
            }
        }
        score += w->alpha * relevance;
    }

    /* --- β: Recency (exponential decay) --- */
    {
        float pos_ratio = (total_segments > 1)
            ? (float)seg->position / (float)(total_segments - 1)
            : 1.0f;
        float recency = expf(-2.0f * (1.0f - pos_ratio));
        score += w->beta * recency;
    }

    /* --- γ: Dependency (placeholder — needs cross-segment analysis) --- */
    /* For now, system/assistant segments score higher on dependency */
    {
        float dep = 0.0f;
        if (strcmp(seg->role, "system") == 0) dep = 1.0f;
        else if (strcmp(seg->role, "assistant") == 0) dep = 0.5f;
        else if (strcmp(seg->role, "user") == 0) dep = 0.3f;
        else dep = 0.1f;
        score += w->gamma * dep;
    }

    /* --- δ: Information Density --- */
    {
        float density = 0.0f;
        const char *c = seg->content;
        int len = seg->content_len;

        /* Check for chatter patterns (low density) */
        int is_chatter = 0;
        const char *chatter[] = {"thanks", "ok", "sure", "yes", "no", "got it",
                                  "sounds good", "will do", "done", "perfect"};
        int n_chatter = (int)(sizeof(chatter) / sizeof(chatter[0]));
        for (int i = 0; i < n_chatter; i++) {
            int clen = (int)strlen(chatter[i]);
            if (len <= clen + 2) {
                int match = 1;
                for (int j = 0; j < min_int(clen, len); j++) {
                    if (tolower((unsigned char)c[j]) != chatter[i][j]) {
                        match = 0; break;
                    }
                }
                if (match) { is_chatter = 1; break; }
            }
        }

        if (is_chatter) {
            density = 0.1f;
        } else {
            /* High density signals */
            int signals = 0;
            int total = 4;

            /* Numbers */
            for (int i = 0; i < len; i++) {
                if (c[i] >= '0' && c[i] <= '9') { signals++; break; }
            }
            /* Technical terms */
            const char *tech[] = {"function", "module", "test", "error",
                                   "design", "algorithm", "context", "token"};
            int n_tech = (int)(sizeof(tech) / sizeof(tech[0]));
            for (int i = 0; i < n_tech; i++) {
                if (strstr(c, tech[i])) { signals++; break; }
            }
            /* Assertions */
            const char *asserts[] = {"is ", "are ", "was ", "equals"};
            int n_asserts = (int)(sizeof(asserts) / sizeof(asserts[0]));
            for (int i = 0; i < n_asserts; i++) {
                if (strstr(c, asserts[i])) { signals++; break; }
            }
            /* Quantitative */
            const char *quant[] = {"tokens", "bytes", "MB", "GB", "tests", "tok/s"};
            int n_quant = (int)(sizeof(quant) / sizeof(quant[0]));
            for (int i = 0; i < n_quant; i++) {
                if (strstr(c, quant[i])) { signals++; break; }
            }

            density = (float)signals / (float)total;
        }
        score += w->delta * density;
    }

    /* --- ε: Agent Context (role-based) --- */
    {
        float agent = 0.3f;
        if (strcmp(seg->role, "system") == 0) agent = 0.9f;
        else if (strcmp(seg->role, "user") == 0) agent = 0.7f;
        else if (strcmp(seg->role, "assistant") == 0) agent = 0.6f;
        else if (strcmp(seg->role, "tool") == 0) agent = 0.5f;
        score += w->epsilon * agent;
    }

    return score;
}

/* ================================================================== */
/*  Chain Packer (greedy bin-packing)                                 */
/* ================================================================== */

int ct_chain_pack(
    ct_context_segment   *scored,
    int                   scored_count,
    ct_chain             *out_chains,
    int                   max_chains,
    int                  *out_chain_count,
    int                   max_chain_tokens,
    int                   state_overhead
) {
    int effective_budget = max_chain_tokens - state_overhead;
    if (effective_budget < 256) effective_budget = 256;

    /* Classify priorities */
    for (int i = 0; i < scored_count; i++) {
        if (scored[i].weight >= 0.7f)
            safe_strcpy(scored[i].priority, "HIGH", CT_CHAIN_PRIORITY_LEN);
        else if (scored[i].weight >= 0.3f)
            safe_strcpy(scored[i].priority, "MEDIUM", CT_CHAIN_PRIORITY_LEN);
        else if (scored[i].weight >= 0.1f)
            safe_strcpy(scored[i].priority, "LOW", CT_CHAIN_PRIORITY_LEN);
        else
            safe_strcpy(scored[i].priority, "DEAD", CT_CHAIN_PRIORITY_LEN);
    }

    /* Sort by priority then position (stable sort) */
    /* HIGH first, then MEDIUM, then LOW, then DEAD. Within each group, by position. */
    /* Simple insertion sort — fine for ≤64 segments */
    for (int i = 1; i < scored_count; i++) {
        ct_context_segment key = scored[i];
        int j = i - 1;
        while (j >= 0) {
            /* Priority order: HIGH > MEDIUM > LOW > DEAD */
            int k = 0;
            if (strcmp(scored[j].priority, "HIGH") == 0) k = 3;
            else if (strcmp(scored[j].priority, "MEDIUM") == 0) k = 2;
            else if (strcmp(scored[j].priority, "LOW") == 0) k = 1;

            int key_k = 0;
            if (strcmp(key.priority, "HIGH") == 0) key_k = 3;
            else if (strcmp(key.priority, "MEDIUM") == 0) key_k = 2;
            else if (strcmp(key.priority, "LOW") == 0) key_k = 1;

            int should_swap = 0;
            if (key_k > k) should_swap = 1;
            else if (key_k == k && key.position < scored[j].position) should_swap = 1;

            if (should_swap) {
                scored[j + 1] = scored[j];
                j--;
            } else {
                break;
            }
        }
        scored[j + 1] = key;
    }

    /* Greedy packing */
    int chain_count = 0;
    ct_chain *cur = NULL;
    int cur_tokens = 0;

    for (int i = 0; i < scored_count; i++) {
        ct_context_segment *seg = &scored[i];

        /* Skip DEAD segments */
        if (strcmp(seg->priority, "DEAD") == 0) continue;

        /* Estimate effective tokens (LOW gets compressed) */
        int seg_tokens = seg->token_estimate;
        if (strcmp(seg->priority, "LOW") == 0) {
            seg_tokens = (int)(seg_tokens * 0.3f);
            if (seg_tokens < 10) seg_tokens = 10;
        }

        /* Need new chain? */
        if (!cur || cur_tokens + seg_tokens > effective_budget) {
            if (cur) chain_count++;
            if (chain_count >= max_chains) break;

            cur = &out_chains[chain_count];
            memset(cur, 0, sizeof(*cur));
            cur->id = chain_count;
            cur->segments = scored + i;  /* pointer into scored array */
            cur->segment_count = 0;
            cur_tokens = 0;
        }

        cur->segment_count++;
        cur_tokens += seg_tokens;
        cur->token_estimate = cur_tokens;
    }

    if (cur) chain_count++;

    /* Build prompts for each chain */
    for (int c = 0; c < chain_count; c++) {
        ct_chain *chain = &out_chains[c];

        /* Re-locate segments (they were packed contiguously) */
        chain->segments = scored + (c == 0 ? 0 :
            out_chains[c - 1].segments - scored + out_chains[c - 1].segment_count);

        /* Calculate prompt size */
        int prompt_size = 0;
        for (int s = 0; s < chain->segment_count; s++) {
            /* [ROLE] prefix + content + newlines */
            prompt_size += CT_CHAIN_ROLE_LEN + 4 + chain->segments[s].content_len + 4;
        }
        /* Add state overhead estimate */
        prompt_size += state_overhead * 4;  /* ~4 chars per token */

        if (prompt_size > CT_CHAIN_MAX_PROMPT) prompt_size = CT_CHAIN_MAX_PROMPT;

        chain->prompt = (char *)malloc((size_t)prompt_size + 1);
        if (!chain->prompt) continue;

        /* Serialize segments into prompt */
        char *w = chain->prompt;
        int remaining = prompt_size;

        for (int s = 0; s < chain->segment_count && remaining > 0; s++) {
            ct_context_segment *seg = &chain->segments[s];
            int n = snprintf(w, (size_t)remaining, "[%s]\n%.*s\n\n",
                             seg->role, seg->content_len, seg->content);
            if (n > 0) {
                w += n;
                remaining -= n;
            }
        }
        chain->prompt_len = prompt_size - remaining;
    }

    *out_chain_count = chain_count;
    return 0;
}

/* ================================================================== */
/*  Chain State Management                                             */
/* ================================================================== */

void ct_chain_state_init(ct_chain_state *state) {
    memset(state, 0, sizeof(*state));
}

void ct_chain_state_merge(ct_chain_state *dst, const ct_chain_state *src) {
    /* Merge entities */
    for (int i = 0; i < src->entity_count && dst->entity_count < CT_CHAIN_MAX_ENTITIES; i++) {
        /* Check for duplicate */
        int found = 0;
        for (int j = 0; j < dst->entity_count; j++) {
            if (strcmp(dst->entities[j].name, src->entities[i].name) == 0) {
                found = 1;
                break;
            }
        }
        if (!found) {
            dst->entities[dst->entity_count] = src->entities[i];
            dst->entity_count++;
        }
    }

    /* Merge decisions */
    for (int i = 0; i < src->decision_count && dst->decision_count < CT_CHAIN_MAX_DECISIONS; i++) {
        int found = 0;
        for (int j = 0; j < dst->decision_count; j++) {
            if (strcmp(dst->decisions[j], src->decisions[i]) == 0) { found = 1; break; }
        }
        if (!found) {
            safe_strcpy(dst->decisions[dst->decision_count], src->decisions[i], 256);
            dst->decision_count++;
        }
    }

    /* Merge facts */
    for (int i = 0; i < src->fact_count && dst->fact_count < CT_CHAIN_MAX_FACTS; i++) {
        int found = 0;
        for (int j = 0; j < dst->fact_count; j++) {
            if (strcmp(dst->facts[j], src->facts[i]) == 0) { found = 1; break; }
        }
        if (!found) {
            safe_strcpy(dst->facts[dst->fact_count], src->facts[i], 256);
            dst->fact_count++;
        }
    }

    /* Merge questions */
    for (int i = 0; i < src->question_count && dst->question_count < CT_CHAIN_MAX_QUESTIONS; i++) {
        int found = 0;
        for (int j = 0; j < dst->question_count; j++) {
            if (strcmp(dst->open_questions[j], src->open_questions[i]) == 0) { found = 1; break; }
        }
        if (!found) {
            safe_strcpy(dst->open_questions[dst->question_count], src->open_questions[i], 256);
            dst->question_count++;
        }
    }

    /* Append chain outputs */
    for (int i = 0; i < src->chain_output_count && dst->chain_output_count < CT_CHAIN_MAX_OUTPUTS; i++) {
        safe_strcpy(dst->chain_outputs[dst->chain_output_count], src->chain_outputs[i], 512);
        dst->chain_output_count++;
    }
}

int ct_chain_state_serialize(const ct_chain_state *state, char *out, int out_max) {
    char *w = out;
    int rem = out_max;
    int n;

    n = snprintf(w, (size_t)rem,
        "=== CHAIN STATE (accumulated) ===\n");
    w += n; rem -= n;

    if (state->entity_count > 0) {
        n = snprintf(w, (size_t)rem, "\nEntities:\n");
        w += n; rem -= n;
        for (int i = 0; i < state->entity_count && rem > 0; i++) {
            n = snprintf(w, (size_t)rem, "  - %s: %s\n",
                         state->entities[i].name, state->entities[i].info);
            w += n; rem -= n;
        }
    }

    if (state->decision_count > 0) {
        n = snprintf(w, (size_t)rem, "\nDecisions:\n");
        w += n; rem -= n;
        for (int i = 0; i < state->decision_count && rem > 0; i++) {
            n = snprintf(w, (size_t)rem, "  - %s\n", state->decisions[i]);
            w += n; rem -= n;
        }
    }

    if (state->fact_count > 0) {
        n = snprintf(w, (size_t)rem, "\nVerified Facts:\n");
        w += n; rem -= n;
        for (int i = 0; i < state->fact_count && rem > 0; i++) {
            n = snprintf(w, (size_t)rem, "  - %s\n", state->facts[i]);
            w += n; rem -= n;
        }
    }

    if (state->question_count > 0) {
        n = snprintf(w, (size_t)rem, "\nOpen Questions:\n");
        w += n; rem -= n;
        for (int i = 0; i < state->question_count && rem > 0; i++) {
            n = snprintf(w, (size_t)rem, "  - %s\n", state->open_questions[i]);
            w += n; rem -= n;
        }
    }

    if (state->chain_output_count > 0) {
        n = snprintf(w, (size_t)rem, "\nPrevious outputs (%d chains):\n", state->chain_output_count);
        w += n; rem -= n;
        for (int i = 0; i < state->chain_output_count && rem > 0; i++) {
            n = snprintf(w, (size_t)rem, "  Chain %d: %.200s%s\n",
                         i, state->chain_outputs[i],
                         (int)strlen(state->chain_outputs[i]) > 200 ? "..." : "");
            w += n; rem -= n;
        }
    }

    n = snprintf(w, (size_t)rem, "\n=== END CHAIN STATE ===\n");
    w += n; rem -= n;

    return (int)(w - out);
}

/* ================================================================== */
/*  State Extractor (rule-based from engine response)                 */
/* ================================================================== */



int ct_chain_state_extract(
    ct_chain_state *state,
    const char     *response,
    int             response_len
) {
    if (!state || !response) return -1;

    /* --- Extract facts (quantitative claims) --- */
    const char *quant_units[] = {"tokens", "bytes", "MB", "GB", "tests",
                                  "tok/s", "ms", "%"};
    int n_units = (int)(sizeof(quant_units) / sizeof(quant_units[0]));

    for (int i = 0; i < response_len && state->fact_count < CT_CHAIN_MAX_FACTS; i++) {
        /* Look for digit followed by unit */
        if (response[i] >= '0' && response[i] <= '9') {
            for (int u = 0; u < n_units; u++) {
                int u_len = (int)strlen(quant_units[u]);
                if (i + u_len + 5 <= response_len) {
                    /* Check if unit appears within 10 chars after digit */
                    for (int d = 0; d < 10 && i + d + u_len <= response_len; d++) {
                        if (memcmp(response + i + d, quant_units[u], (size_t)u_len) == 0) {
                            /* Found: extract surrounding context as fact */
                            int start = i > 30 ? i - 30 : 0;
                            int end = i + d + u_len + 10;
                            if (end > response_len) end = response_len;
                            int fact_len = end - start;
                            if (fact_len > 255) fact_len = 255;

                            /* Check duplicate */
                            char fact_buf[256];
                            memcpy(fact_buf, response + start, (size_t)fact_len);
                            fact_buf[fact_len] = '\0';

                            int dup = 0;
                            for (int f = 0; f < state->fact_count; f++) {
                                if (strstr(state->facts[f], fact_buf) ||
                                    strstr(fact_buf, state->facts[f])) {
                                    dup = 1; break;
                                }
                            }
                            if (!dup) {
                                safe_strcpy(state->facts[state->fact_count], fact_buf, 256);
                                state->fact_count++;
                            }
                            goto next_unit;
                        }
                    }
                }
            }
            next_unit:;
        }
    }

    /* --- Extract decisions --- */
    const char *decision_markers[] = {"decided", "concluded", "REVERTED",
                                       "APPROVED", "solution is", "approach is"};
    int n_markers = (int)(sizeof(decision_markers) / sizeof(decision_markers[0]));

    for (int m = 0; m < n_markers && state->decision_count < CT_CHAIN_MAX_DECISIONS; m++) {
        const char *found = NULL;
        const char *search = response;

        while ((found = strstr(search, decision_markers[m])) != NULL) {
            /* Extract sentence around the marker */
            int start = (found - response) > 40 ? (int)(found - response) - 40 : 0;
            const char *period = strchr(found + strlen(decision_markers[m]), '.');
            int end = period ? (int)(period - response) + 1 : (int)(found - response) + 80;
            if (end > response_len) end = response_len;
            int d_len = end - start;
            if (d_len > 255) d_len = 255;

            char dec_buf[256];
            memcpy(dec_buf, response + start, (size_t)d_len);
            dec_buf[d_len] = '\0';

            int dup = 0;
            for (int d = 0; d < state->decision_count; d++) {
                if (strcmp(state->decisions[d], dec_buf) == 0) { dup = 1; break; }
            }
            if (!dup) {
                safe_strcpy(state->decisions[state->decision_count], dec_buf, 256);
                state->decision_count++;
            }

            search = found + strlen(decision_markers[m]);
            break;  /* one per marker type */
        }
    }

    /* --- Extract open questions --- */
    for (int i = 0; i < response_len && state->question_count < CT_CHAIN_MAX_QUESTIONS; i++) {
        if (response[i] == '?') {
            int start = i > 100 ? i - 100 : 0;
            int end = i + 1;
            /* Find start of sentence */
            while (start < i && response[start] != '.' && response[start] != '\n') start++;
            if (start < i) start++;  /* skip the . or \n */

            int q_len = end - start;
            if (q_len > 255) q_len = 255;
            if (q_len > 10) {  /* skip very short questions */
                char q_buf[256];
                memcpy(q_buf, response + start, (size_t)q_len);
                q_buf[q_len] = '\0';

                int dup = 0;
                for (int q = 0; q < state->question_count; q++) {
                    if (strcmp(state->open_questions[q], q_buf) == 0) { dup = 1; break; }
                }
                if (!dup) {
                    safe_strcpy(state->open_questions[state->question_count], q_buf, 256);
                    state->question_count++;
                }
            }
        }
    }

    return 0;
}

/* ================================================================== */
/*  Orchestrator: Decompose                                            */
/* ================================================================== */

int ct_context_chain_decompose(
    ct_context_chain_ctx *ctx,
    const char          *json_context,
    int                  json_len,
    const char          *task_prompt,
    int                  task_len
) {
    if (!ctx || !json_context) return -1;

    /* Step 1: Segment */
    int seg_count = 0;
    ct_chain_segment_context(
        json_context, json_len,
        ctx->segments, CT_CHAIN_MAX_SEGMENTS,
        &seg_count,
        ctx->max_chain_tokens / 2
    );
    ctx->segment_count = seg_count;

    if (seg_count == 0) return -1;

    /* Step 2: Score each segment */
    for (int i = 0; i < seg_count; i++) {
        ctx->segments[i].weight = ct_chain_score_segment(
            &ctx->segments[i], task_prompt, task_len,
            seg_count, &ctx->weights
        );
    }

    ctx->total_input_tokens = 0;
    for (int i = 0; i < seg_count; i++) {
        ctx->total_input_tokens += ctx->segments[i].token_estimate;
    }

    /* Step 3: Pack into chains */
    int chain_count = 0;
    ct_chain_pack(
        ctx->segments, seg_count,
        ctx->chains, CT_CHAIN_MAX_CHAINS,
        &chain_count,
        ctx->max_chain_tokens,
        ctx->state_overhead
    );
    ctx->chain_count = chain_count;
    ctx->total_chains = chain_count;

    /* Peak memory ratio */
    int max_chain = 0;
    for (int i = 0; i < chain_count; i++) {
        if (ctx->chains[i].token_estimate > max_chain)
            max_chain = ctx->chains[i].token_estimate;
    }
    ctx->peak_memory_ratio = (ctx->total_input_tokens > 0)
        ? (float)max_chain / (float)ctx->total_input_tokens
        : 1.0f;

    return 0;
}

/* ================================================================== */
/*  Orchestrator: Progressive Inference                                */
/* ================================================================== */

/* DEPRECATED: Use ct_cce_run() from runner.h instead.
 * This function is a legacy stub that prepares prompts but never calls the engine.
 * The new ct_cce_run() in runner.c fully replaces this with real engine execution. */
int ct_context_chain_infer(
    ct_context_chain_ctx *ctx,
    ct_engine           *engine
) {
    (void)ctx;
    (void)engine;
    return -2; /* CT_CCE_DEPRECATED — use ct_cce_run() */
}

/* ================================================================== */
/*  Orchestrator: Synthesize                                           */
/* ================================================================== */

int ct_context_chain_synthesize(
    ct_context_chain_ctx *ctx,
    char                *output,
    int                  output_max
) {
    if (!ctx || !output) return -1;

    char *w = output;
    int rem = output_max;
    int n;

    n = snprintf(w, (size_t)rem, "=== FINAL SYNTHESIS ===\n\n");
    w += n; rem -= n;

    /* State */
    n = ct_chain_state_serialize(&ctx->state, w, rem);
    w += n; rem -= n;

    /* Chain outputs */
    n = snprintf(w, (size_t)rem, "\n=== ALL CHAIN OUTPUTS ===\n");
    w += n; rem -= n;

    for (int i = 0; i < ctx->state.chain_output_count && rem > 0; i++) {
        n = snprintf(w, (size_t)rem, "\n--- Chain %d ---\n%s\n",
                     i, ctx->state.chain_outputs[i]);
        w += n; rem -= n;
    }

    /* Instruction */
    n = snprintf(w, (size_t)rem,
        "\n=== INSTRUCTION ===\n"
        "Based on all the above, provide a comprehensive answer.\n"
        "Reference specific chains and accumulated facts.\n"
        "If contradictions exist between chains, resolve them.\n");
    w += n; rem -= n;

    return (int)(w - output);
}
