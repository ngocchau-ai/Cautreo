#include "model_source/model_source.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    static const char path[] =
        "D:\\91s- Tái cấu trúc lân thứ 4\\core-room\\"
        "Vivy-gemma1beta-bydeepseek-with-hermes\\vivy-gemma-1beta.Q4_K_M.gguf";
    ct_model_source_t *source = NULL;
    ct_source_status_t status = ct_model_source_open_gguf(path, NULL, &source);
    if (status != CT_SOURCE_OK) {
        fprintf(stderr, "unicode path probe failed: %d\n", status);
        return 1;
    }
    const ct_model_source_info_t *i = ct_model_source_info(source);
    printf("arch=%s model=%s pre=%s vocab=%zu merges=%zu bos=%d eos=%d "
           "add_bos=%d/%d add_eos=%d/%d add_space=%d/%d byte=%d/%d "
           "types=%zu specials=%zu charsmap=%zu\n",
           i->architecture, i->tokenizer_model, i->tokenizer_pre,
           i->vocab_size, i->merge_count, i->bos_id, i->eos_id,
           i->has_add_bos_token, i->add_bos_token,
           i->has_add_eos_token, i->add_eos_token,
           i->has_add_space_prefix, i->add_space_prefix,
           i->has_byte_fallback, i->byte_fallback,
           i->token_type_count, i->special_token_count,
           i->precompiled_charsmap_bytes);
    int ok = !strcmp(i->architecture, "gemma4") &&
             !strcmp(i->tokenizer_model, "llama") &&
             !strcmp(i->tokenizer_pre, "gemma4") &&
             i->vocab_size == 262144 && i->merge_count == 514906 &&
             i->bos_id == 2 && i->eos_id == 1 &&
             i->has_add_bos_token && !i->add_bos_token &&
             i->has_add_eos_token && !i->add_eos_token &&
             !i->has_add_space_prefix && !i->has_byte_fallback &&
             i->token_type_count == i->vocab_size &&
             i->special_token_count == 24 &&
             i->precompiled_charsmap_bytes == 0;
    ct_model_source_close(source);
    return ok ? 0 : 2;
}
