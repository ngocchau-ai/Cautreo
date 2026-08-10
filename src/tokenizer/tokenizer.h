#ifndef CT_TOKENIZER_H
#define CT_TOKENIZER_H

/*
 * tokenizer.h — BPE tokenizer/detokenizer for GGUF models.
 *
 * Reads vocabulary from GGUF tokenizer metadata (tokenizer.ggml.tokens,
 * tokenizer.ggml.scores, tokenizer.ggml.merges) and provides encode/decode
 * functions compatible with the engine's tokenize/detokenize interface.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque tokenizer context */
typedef struct ct_tokenizer ct_tokenizer_t;

/* Create tokenizer from GGUF file handle. Returns NULL on failure. */
ct_tokenizer_t *ct_tokenizer_from_gguf(const void *gguf_handle);

/* Free tokenizer context. */
void ct_tokenizer_free(ct_tokenizer_t *tok);

/* Get vocabulary size. */
uint32_t ct_tokenizer_vocab_size(const ct_tokenizer_t *tok);

/* Get token string by ID. Returns NULL if out of range. */
const char *ct_tokenizer_token_str(const ct_tokenizer_t *tok, int32_t id);

/* Encode text to token IDs. Returns newly allocated array.
 * Caller must free the returned array. */
int32_t *ct_tokenizer_encode(const ct_tokenizer_t *tok,
                             const char *text,
                             size_t *n_tokens);

/* Decode token IDs to text. Returns newly allocated string.
 * Caller must free the returned string. */
char *ct_tokenizer_decode(const ct_tokenizer_t *tok,
                          const int32_t *tokens,
                          size_t n_tokens);

#ifdef __cplusplus
}
#endif

#endif /* CT_TOKENIZER_H */
