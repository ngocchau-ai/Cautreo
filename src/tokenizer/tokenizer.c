/*
 * tokenizer.c — BPE tokenizer/detokenizer for GGUF models.
 *
 * Implements GPT-2 style BPE: vocabulary from GGUF metadata,
 * merge rules applied iteratively for encoding,
 * direct lookup for decoding.
 */

#include "tokenizer/tokenizer.h"
#include "gguf/gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * Internal structures
 * ------------------------------------------------------------------------- */

/* Simple hash map: token string -> token ID (for encoding) */
#define TOK_HASH_SIZE 65536
#define TOK_HASH_MASK (TOK_HASH_SIZE - 1)

typedef struct tok_entry {
    char *str;
    int32_t id;
    struct tok_entry *next;
} tok_entry_t;

struct ct_tokenizer {
    char  **tokens;      /* id -> string */
    float  *scores;      /* id -> score (optional) */
    uint32_t n_vocab;

    /* BPE merge rules */
    char  **merges;
    uint32_t n_merges;

    /* Reverse lookup: string -> id (hash map) */
    tok_entry_t *hash[TOK_HASH_SIZE];

    /* Special tokens */
    int32_t bos_id;      /* beginning of sequence */
    int32_t eos_id;      /* end of sequence */
    int32_t unk_id;      /* unknown token */
};

/* ---------------------------------------------------------------------------
 * Hash helpers
 * ------------------------------------------------------------------------- */
static uint32_t hash_str(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; }
    return h & TOK_HASH_MASK;
}

static void hash_insert(ct_tokenizer_t *tok, const char *str, int32_t id) {
    uint32_t h = hash_str(str);
    tok_entry_t *e = (tok_entry_t *)malloc(sizeof(tok_entry_t));
    if (!e) return;
    e->str = tok->tokens[id]; /* point to existing string */
    e->id = id;
    e->next = tok->hash[h];
    tok->hash[h] = e;
}

static int32_t hash_lookup(const ct_tokenizer_t *tok, const char *str) {
    uint32_t h = hash_str(str);
    for (tok_entry_t *e = tok->hash[h]; e; e = e->next) {
        if (strcmp(e->str, str) == 0) return e->id;
    }
    return -1;
}

/* ---------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */
ct_tokenizer_t *ct_tokenizer_from_gguf(const void *gguf_handle) {
    if (!gguf_handle) return NULL;

    /* gguf_handle is a gguf_file_t* (primary part of split GGUF) */
    const gguf_file_t *gfile = (const gguf_file_t *)gguf_handle;

    char **tokens = NULL;
    float *scores = NULL;
    char **merges = NULL;
    uint32_t n_merges = 0;
    uint32_t n_vocab = gguf_read_tokenizer_vocab(gfile, &tokens, &scores, &merges, &n_merges);

    if (n_vocab == 0) return NULL;

    ct_tokenizer_t *tok = (ct_tokenizer_t *)calloc(1, sizeof(ct_tokenizer_t));
    if (!tok) {
        for (uint32_t i = 0; i < n_vocab; i++) free(tokens[i]);
        free(tokens);
        free(scores);
        for (uint32_t i = 0; i < n_merges; i++) free(merges[i]);
        free(merges);
        return NULL;
    }

    tok->tokens = tokens;
    tok->scores = scores;
    tok->n_vocab = n_vocab;
    tok->merges = merges;
    tok->n_merges = n_merges;
    tok->bos_id = 0;
    tok->eos_id = 1;
    tok->unk_id = 0;

    /* Build hash map for reverse lookup */
    for (uint32_t i = 0; i < n_vocab; i++) {
        if (tokens[i]) hash_insert(tok, tokens[i], (int32_t)i);
    }

    /* Detect special tokens */
    for (uint32_t i = 0; i < n_vocab && i < 10; i++) {
        if (!tokens[i]) continue;
        if (strcmp(tokens[i], "<|begin_of_text|>") == 0 || strcmp(tokens[i], "<s>") == 0)
            tok->bos_id = (int32_t)i;
        if (strcmp(tokens[i], "<|end_of_text|>") == 0 || strcmp(tokens[i], "</s>") == 0)
            tok->eos_id = (int32_t)i;
    }

    return tok;
}

void ct_tokenizer_free(ct_tokenizer_t *tok) {
    if (!tok) return;
    for (uint32_t i = 0; i < TOK_HASH_SIZE; i++) {
        tok_entry_t *e = tok->hash[i];
        while (e) { tok_entry_t *next = e->next; free(e); e = next; }
    }
    if (tok->tokens) {
        for (uint32_t i = 0; i < tok->n_vocab; i++) free(tok->tokens[i]);
        free(tok->tokens);
    }
    free(tok->scores);
    if (tok->merges) {
        for (uint32_t i = 0; i < tok->n_merges; i++) free(tok->merges[i]);
        free(tok->merges);
    }
    free(tok);
}

uint32_t ct_tokenizer_vocab_size(const ct_tokenizer_t *tok) {
    return tok ? tok->n_vocab : 0;
}

const char *ct_tokenizer_token_str(const ct_tokenizer_t *tok, int32_t id) {
    if (!tok || id < 0 || (uint32_t)id >= tok->n_vocab) return NULL;
    return tok->tokens[id];
}

/* ---------------------------------------------------------------------------
 * Decode (token IDs -> text)
 *
 * GPT-2 BPE tokens use Ġ (U+0120) for leading space, Ċ for newline.
 * We decode each token string and handle these special characters.
 * ------------------------------------------------------------------------- */
static void append_utf8(char **out, size_t *len, size_t *cap, uint32_t cp) {
    char buf[5];
    int n = 0;
    if (cp < 0x80) { buf[0] = (char)cp; n = 1; }
    else if (cp < 0x800) { buf[0] = (char)(0xC0 | (cp>>6)); buf[1] = (char)(0x80|(cp&0x3F)); n = 2; }
    else if (cp < 0x10000) { buf[0]=(char)(0xE0|(cp>>12)); buf[1]=(char)(0x80|((cp>>6)&0x3F)); buf[2]=(char)(0x80|(cp&0x3F)); n=3; }
    else { buf[0]=(char)(0xF0|(cp>>18)); buf[1]=(char)(0x80|((cp>>12)&0x3F)); buf[2]=(char)(0x80|((cp>>6)&0x3F)); buf[3]=(char)(0x80|(cp&0x3F)); n=4; }
    buf[n] = '\0';

    size_t blen = (size_t)n;
    if (*len + blen + 1 > *cap) {
        size_t newcap = (*cap == 0) ? 256 : (*cap) * 2;
        char *tmp = (char *)realloc(*out, newcap);
        if (!tmp) return;
        *out = tmp;
        *cap = newcap;
    }
    memcpy(*out + *len, buf, blen);
    *len += blen;
    (*out)[*len] = '\0';
}

/* Decode a single token string, handling GPT-2 special chars */
static void decode_token_string(char **out, size_t *len, size_t *cap, const char *str) {
    if (!str) return;

    /* Process UTF-8 codepoints */
    const unsigned char *p = (const unsigned char *)str;
    while (*p) {
        uint32_t cp = 0;
        int bytes = 0;
        if (*p < 0x80) { cp = *p; bytes = 1; }
        else if ((*p & 0xE0) == 0xC0) { cp = *p & 0x1F; bytes = 2; }
        else if ((*p & 0xF0) == 0xE0) { cp = *p & 0x0F; bytes = 3; }
        else if ((*p & 0xF8) == 0xF0) { cp = *p & 0x07; bytes = 4; }
        else { p++; continue; }

        for (int i = 1; i < bytes; i++) {
            if ((p[i] & 0xC0) != 0x80) { cp = 0; break; }
            cp = (cp << 6) | (p[i] & 0x3F);
        }
        if (cp == 0) { p += bytes; continue; }

        /* GPT-2 special characters */
        if (cp == 0x0120) {
            /* Ġ -> space */
            append_utf8(out, len, cap, ' ');
        } else if (cp == 0x010A) {
            /* Ċ -> newline */
            append_utf8(out, len, cap, '\n');
        } else if (cp == 0x010D) {
            /* č -> carriage return */
            append_utf8(out, len, cap, '\r');
        } else if (cp == 0x0109) {
            /* ĉ -> tab */
            append_utf8(out, len, cap, '\t');
        } else {
            append_utf8(out, len, cap, cp);
        }
        p += bytes;
    }
}

char *ct_tokenizer_decode(const ct_tokenizer_t *tok,
                          const int32_t *tokens,
                          size_t n_tokens) {
    if (!tok || !tokens || n_tokens == 0) {
        char *s = (char *)malloc(1);
        if (s) s[0] = '\0';
        return s;
    }

    char *out = NULL;
    size_t len = 0, cap = 0;

    for (size_t i = 0; i < n_tokens; i++) {
        int32_t id = tokens[i];
        if (id < 0 || (uint32_t)id >= tok->n_vocab) continue;
        const char *str = tok->tokens[id];
        if (!str) continue;

        /* Check if this is a byte token (e.g. "<0x41>") */
        if (str[0] == '<' && str[1] == '0' && str[2] == 'x' && str[5] == '>') {
            /* Byte token: <0xNN> */
            char hex[3] = { str[3], str[4], '\0' };
            unsigned char byte = (unsigned char)strtol(hex, NULL, 16);
            append_utf8(&out, &len, &cap, byte);
        } else {
            decode_token_string(&out, &len, &cap, str);
        }
    }

    if (!out) {
        out = (char *)malloc(1);
        if (out) out[0] = '\0';
    }
    return out;
}

/* ---------------------------------------------------------------------------
 * Encode (text -> token IDs)
 *
 * GPT-2 BPE encoding: split text into bytes, then iteratively merge
 * pairs according to merge rules.  For simplicity, we use a greedy
 * longest-match approach against the vocabulary.
 * ------------------------------------------------------------------------- */

/* Check if a merge rule exists for (a, b) -> merged */
static bool has_merge(const ct_tokenizer_t *tok, const char *a, const char *b) {
    /* Build merged string "a b" (GPT-2 merge format) */
    size_t la = strlen(a), lb = strlen(b);
    char *merged = (char *)malloc(la + lb + 2);
    if (!merged) return false;
    memcpy(merged, a, la);
    merged[la] = ' ';
    memcpy(merged + la + 1, b, lb + 1);

    for (uint32_t i = 0; i < tok->n_merges; i++) {
        if (tok->merges[i] && strcmp(tok->merges[i], merged) == 0) {
            free(merged);
            return true;
        }
    }
    free(merged);
    return false;
}

int32_t *ct_tokenizer_encode(const ct_tokenizer_t *tok,
                             const char *text,
                             size_t *n_tokens) {
    if (!tok || !text || !n_tokens) {
        if (n_tokens) *n_tokens = 0;
        return NULL;
    }

    size_t text_len = strlen(text);
    if (text_len == 0) {
        *n_tokens = 0;
        return NULL;
    }

    /* Strategy: for each byte, find the longest matching vocabulary token
     * starting at that position. This is a greedy approach that works
     * reasonably well for BPE tokenizers. */

    /* First pass: encode each byte as a byte token or single-char token */
    size_t cap = text_len + 16;
    int32_t *tokens = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!tokens) { *n_tokens = 0; return NULL; }
    size_t n = 0;

    size_t i = 0;
    while (i < text_len) {
        /* Try longest match first */
        int32_t best_id = -1;
        size_t best_len = 0;

        for (size_t try_len = text_len - i; try_len > 0; try_len--) {
            /* Build candidate string with GPT-2 encoding */
            char candidate[512];
            size_t ci = 0;
            for (size_t j = 0; j < try_len && ci < sizeof(candidate) - 4; j++) {
                unsigned char c = (unsigned char)text[i + j];
                if (c == ' ') {
                    /* Space -> Ġ (U+0120) in GPT-2 BPE */
                    candidate[ci++] = (char)0xC4;
                    candidate[ci++] = (char)0xA0;
                } else if (c == '\n') {
                    candidate[ci++] = (char)0xC4;
                    candidate[ci++] = (char)0x8A;
                } else {
                    candidate[ci++] = (char)c;
                }
            }
            candidate[ci] = '\0';

            int32_t id = hash_lookup(tok, candidate);
            if (id >= 0) {
                best_id = id;
                best_len = try_len;
                break;
            }

            /* Also try raw byte token <0xNN> */
            if (try_len == 1) {
                char byte_tok[8];
                snprintf(byte_tok, sizeof(byte_tok), "<0x%02X>", (unsigned char)text[i]);
                id = hash_lookup(tok, byte_tok);
                if (id >= 0) {
                    best_id = id;
                    best_len = 1;
                    break;
                }
            }
        }

        if (best_id < 0) {
            /* Fallback: encode as raw byte token */
            char byte_tok[8];
            snprintf(byte_tok, sizeof(byte_tok), "<0x%02X>", (unsigned char)text[i]);
            best_id = hash_lookup(tok, byte_tok);
            if (best_id < 0) best_id = 0; /* ultimate fallback */
            best_len = 1;
        }

        if (n >= cap) {
            cap *= 2;
            int32_t *tmp = (int32_t *)realloc(tokens, cap * sizeof(int32_t));
            if (!tmp) { free(tokens); *n_tokens = 0; return NULL; }
            tokens = tmp;
        }
        tokens[n++] = best_id;
        i += best_len;
    }

    *n_tokens = n;
    return tokens;
}
