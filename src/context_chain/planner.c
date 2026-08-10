#include "context_chain/planner.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

static bool valid_role(const char *role) {
    return role && (!strcmp(role, "system") || !strcmp(role, "user") ||
                    !strcmp(role, "assistant") || !strcmp(role, "tool"));
}

static void copy_bounded(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    size_t n = src ? strlen(src) : 0;
    if (n >= cap) n = cap - 1;
    if (n) memcpy(dst, src, n);
    dst[n] = '\0';
}

static ct_cce_status_t render_message(const ct_cce_message_t *m,
                                      char **out_text, size_t *out_len) {
    size_t len = m->content_len == SIZE_MAX ? strlen(m->content) : m->content_len;
    char prefix[32];
    int pn = snprintf(prefix, sizeof(prefix), "[%s]\n", m->role);
    if (pn < 0) return CT_CCE_INVALID_ARGUMENT;
    if (len > SIZE_MAX - (size_t)pn - 3) return CT_CCE_OUT_OF_MEMORY;
    size_t total = (size_t)pn + len + 2;
    char *rendered = (char *)malloc(total + 1);
    if (!rendered) return CT_CCE_OUT_OF_MEMORY;
    memcpy(rendered, prefix, (size_t)pn);
    memcpy(rendered + pn, m->content, len);
    memcpy(rendered + pn + len, "\n\n", 2);
    rendered[total] = '\0';
    *out_text = rendered; *out_len = total;
    return CT_CCE_OK;
}

static ct_cce_status_t count_message(const ct_cce_message_t *m,
                                     ct_cce_count_tokens_fn fn, void *ud,
                                     size_t *out) {
    char *rendered = NULL; size_t total = 0;
    ct_cce_status_t status = render_message(m, &rendered, &total);
    if (status != CT_CCE_OK) return status;
    int rc = fn(rendered, total, ud, out);
    free(rendered);
    return rc == 0 ? CT_CCE_OK : CT_CCE_TOKENIZER_ERROR;
}

static void tally(ct_cce_plan_t *p, ct_cce_segment_status_t status) {
    if (status == CT_CCE_INCLUDED) p->included_count++;
    else if (status == CT_CCE_SUMMARIZED) p->summarized_count++;
    else if (status == CT_CCE_DEFERRED) p->deferred_count++;
    else p->dropped_count++;
}

ct_cce_status_t ct_cce_plan_messages(const ct_cce_message_t *messages,
                                     size_t count,
                                     const ct_cce_plan_options_t *opts,
                                     ct_cce_count_tokens_fn counter, void *ud,
                                     ct_cce_plan_t *out) {
    if (!out) return CT_CCE_INVALID_ARGUMENT;
    memset(out, 0, sizeof(*out));
    if (!opts || !counter || (count && !messages) ||
        opts->max_context_tokens == 0 ||
        opts->reserve_output_tokens >= opts->max_context_tokens ||
        opts->max_chains > (uint32_t)INT_MAX)
        return CT_CCE_INVALID_ARGUMENT;
    out->effective_chain_budget = opts->max_context_tokens - opts->reserve_output_tokens;
    out->messages = messages; out->count_tokens = counter; out->token_userdata = ud;
    if (!count) return CT_CCE_OK;
    if (count > SIZE_MAX / sizeof(*out->segments)) return CT_CCE_OUT_OF_MEMORY;
    out->segments = (ct_cce_segment_record_t *)calloc(count, sizeof(*out->segments));
    if (!out->segments) return CT_CCE_OUT_OF_MEMORY;
    out->chain_token_counts = (size_t *)calloc(count, sizeof(*out->chain_token_counts));
    if (!out->chain_token_counts) { ct_cce_plan_free(out); return CT_CCE_OUT_OF_MEMORY; }
    out->segment_count = count;

    size_t chain = 0;
    bool chain_open = false;
    char *chain_text = NULL;
    size_t chain_text_len = 0;
    for (size_t i = 0; i < count; i++) {
        const ct_cce_message_t *m = &messages[i];
        ct_cce_segment_record_t *r = &out->segments[i];
        r->source_message_index = i; r->source_offset = 0; r->chain_id = -1;
        if (m->id && strlen(m->id) >= sizeof(r->id)) {
            free(chain_text); ct_cce_plan_free(out); return CT_CCE_INVALID_ARGUMENT;
        }
        if (m->id) copy_bounded(r->id, sizeof(r->id), m->id);
        else { char id[32]; snprintf(id, sizeof(id), "message_%zu", i); copy_bounded(r->id, sizeof(r->id), id); }
        copy_bounded(r->role, sizeof(r->role), m->role ? m->role : "");
        if (!m->content || !valid_role(m->role)) {
            r->status = CT_CCE_DROPPED; tally(out, r->status); continue;
        }
        r->source_length = m->content_len == SIZE_MAX ? strlen(m->content) : m->content_len;
        if (r->source_length == 0) {
            r->status = CT_CCE_DROPPED; tally(out, r->status); continue;
        }
        ct_cce_status_t rc = count_message(m, counter, ud, &r->token_count);
        if (rc != CT_CCE_OK) { free(chain_text); ct_cce_plan_free(out); return rc; }
        if (r->token_count > SIZE_MAX - out->input_tokens) {
            free(chain_text); ct_cce_plan_free(out); return CT_CCE_BUDGET_EXCEEDED;
        }
        out->input_tokens += r->token_count;
        if (r->token_count > out->effective_chain_budget) {
            r->status = CT_CCE_DEFERRED; tally(out, r->status); continue;
        }
        char *message_text = NULL; size_t message_len = 0;
        rc = render_message(m, &message_text, &message_len);
        if (rc != CT_CCE_OK) { free(chain_text); ct_cce_plan_free(out); return rc; }
        if (message_len > SIZE_MAX - chain_text_len - 1) {
            free(message_text); free(chain_text); ct_cce_plan_free(out);
            return CT_CCE_OUT_OF_MEMORY;
        }
        size_t candidate_len = chain_text_len + message_len;
        char *candidate = (char *)malloc(candidate_len + 1);
        if (!candidate) {
            free(message_text); free(chain_text); ct_cce_plan_free(out);
            return CT_CCE_OUT_OF_MEMORY;
        }
        if (chain_text_len) memcpy(candidate, chain_text, chain_text_len);
        memcpy(candidate + chain_text_len, message_text, message_len);
        candidate[candidate_len] = '\0';
        size_t candidate_tokens = 0;
        if (counter(candidate, candidate_len, ud, &candidate_tokens) != 0) {
            free(candidate); free(message_text); free(chain_text); ct_cce_plan_free(out);
            return CT_CCE_TOKENIZER_ERROR;
        }
        if (chain_open && candidate_tokens > out->effective_chain_budget) {
            chain++; chain_open = false;
            free(candidate);
            free(chain_text); chain_text = NULL; chain_text_len = 0;
            candidate = message_text; message_text = NULL;
            candidate_len = message_len;
        }
        if (opts->max_chains && chain >= opts->max_chains) {
            free(candidate); free(message_text);
            r->status = CT_CCE_DEFERRED; tally(out, r->status); continue;
        }
        r->status = CT_CCE_INCLUDED; r->chain_id = (int)chain;
        if (r->token_count > SIZE_MAX - out->planned_tokens) {
            free(candidate); free(message_text); free(chain_text);
            ct_cce_plan_free(out); return CT_CCE_BUDGET_EXCEEDED;
        }
        free(chain_text); chain_text = candidate; chain_text_len = candidate_len;
        free(message_text);
        chain_open = true;
        if (out->chain_count < chain + 1) out->chain_count = chain + 1;
        out->chain_token_counts[chain] = candidate_tokens;
        tally(out, r->status);
    }
    free(chain_text);
    for (size_t i = 0; i < out->chain_count; i++)
        out->planned_tokens += out->chain_token_counts[i];
    return CT_CCE_OK;
}

void ct_cce_plan_free(ct_cce_plan_t *p) {
    if (!p) return;
    free(p->segments); free(p->chain_token_counts); memset(p, 0, sizeof(*p));
}

static bool append_bytes(char *out, size_t cap, size_t *off,
                         const char *src, size_t n) {
    if (n > cap || *off > cap - n || *off + n >= cap) return false;
    memcpy(out + *off, src, n); *off += n; out[*off] = '\0'; return true;
}

ct_cce_status_t ct_cce_plan_render_chain(const ct_cce_plan_t *p, size_t chain,
                                         char *out, size_t cap,
                                         size_t *out_bytes, size_t *out_tokens) {
    if (!p || !out || !cap || chain >= p->chain_count || !p->count_tokens)
        return CT_CCE_INVALID_ARGUMENT;
    out[0] = '\0'; size_t off = 0;
    for (size_t i = 0; i < p->segment_count; i++) {
        const ct_cce_segment_record_t *r = &p->segments[i];
        if (r->chain_id != (int)chain ||
            (r->status != CT_CCE_INCLUDED && r->status != CT_CCE_SUMMARIZED)) continue;
        const ct_cce_message_t *m = &p->messages[r->source_message_index];
        char prefix[32]; int pn = snprintf(prefix, sizeof(prefix), "[%s]\n", r->role);
        if (pn < 0 || !append_bytes(out, cap, &off, prefix, (size_t)pn) ||
            !append_bytes(out, cap, &off, m->content + r->source_offset, r->source_length) ||
            !append_bytes(out, cap, &off, "\n\n", 2)) return CT_CCE_BUFFER_TOO_SMALL;
    }
    size_t tokens = 0;
    if (p->count_tokens(out, off, p->token_userdata, &tokens) != 0)
        return CT_CCE_TOKENIZER_ERROR;
    if (tokens > p->effective_chain_budget) return CT_CCE_BUDGET_EXCEEDED;
    if (out_bytes) *out_bytes = off;
    if (out_tokens) *out_tokens = tokens;
    return CT_CCE_OK;
}

const char *ct_cce_segment_status_name(ct_cce_segment_status_t status) {
    if (status == CT_CCE_INCLUDED) return "included";
    if (status == CT_CCE_SUMMARIZED) return "summarized";
    if (status == CT_CCE_DEFERRED) return "deferred";
    if (status == CT_CCE_DROPPED) return "dropped";
    return "unknown";
}
