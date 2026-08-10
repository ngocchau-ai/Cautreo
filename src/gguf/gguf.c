/*
 * gguf.c — GGUF loader (header, metadata, tensor index, lazy tensor read).
 */

#include "gguf/gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Thread-safety lock for concurrent reads (prefetch thread + main thread) */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define LOCK_INIT(l)   do { CRITICAL_SECTION *cs = (CRITICAL_SECTION*)malloc(sizeof(CRITICAL_SECTION)); if(cs){InitializeCriticalSection(cs);(l)=cs;} } while(0)
#define LOCK_DESTROY(l) do { if(l){CRITICAL_SECTION *cs=(CRITICAL_SECTION*)(l);DeleteCriticalSection(cs);free(cs);(l)=NULL;} } while(0)
#define LOCK_ENTER(l)   EnterCriticalSection((CRITICAL_SECTION*)(l))
#define LOCK_LEAVE(l)   LeaveCriticalSection((CRITICAL_SECTION*)(l))
#else
#include <pthread.h>
#define LOCK_INIT(l)   do { pthread_mutex_t *m = (pthread_mutex_t*)malloc(sizeof(pthread_mutex_t)); if(m){pthread_mutex_init(m,NULL);(l)=m;} } while(0)
#define LOCK_DESTROY(l) do { if(l){pthread_mutex_destroy((pthread_mutex_t*)(l));free(l);(l)=NULL;} } while(0)
#define LOCK_ENTER(l)   pthread_mutex_lock((pthread_mutex_t*)(l))
#define LOCK_LEAVE(l)   pthread_mutex_unlock((pthread_mutex_t*)(l))
#endif

/* 64-bit file seek — Windows uses _fseeki64, POSIX uses fseeko */
#ifdef _WIN32
#  define FSEEK64(fp, off, whence)  _fseeki64((fp), (off), (whence))
#  define FTELL64(fp)               _ftelli64((fp))
#else
#  define FSEEK64(fp, off, whence)  fseeko((fp), (off), (whence))
#  define FTELL64(fp)               ftello((fp))
#endif


/* ---- little-endian readers ---- */
static uint32_t  rd_u32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static uint64_t  rd_u64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }

static bool read_exact(FILE *f, void *p, size_t n, uint64_t *remaining) {
    if (!remaining || (uint64_t)n > *remaining || (n && fread(p,1,n,f)!=n)) return false;
    *remaining -= n; return true;
}
static bool skip_exact(FILE *f, uint64_t n, uint64_t *remaining) {
    if (!remaining || n>*remaining || n>INT64_MAX || FSEEK64(f,(int64_t)n,SEEK_CUR)!=0) return false;
    *remaining-=n; return true;
}

gguf_file_t *gguf_open(const char *path) {
    if (!path) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    gguf_file_t *g = (gguf_file_t *)calloc(1, sizeof(gguf_file_t));
    if (!g) { fclose(fp); return NULL; }
    g->fp = fp;
    LOCK_INIT(g->io_lock);
    if(!g->io_lock){gguf_close(g);return NULL;}

    if(FSEEK64(fp,0,SEEK_END)!=0){gguf_close(g);return NULL;}
    int64_t end=FTELL64(fp);if(end<24||FSEEK64(fp,0,SEEK_SET)!=0){gguf_close(g);return NULL;}
    uint64_t remaining=(uint64_t)end;

    uint8_t hdr[24];
    if (!read_exact(fp,hdr,24,&remaining)) { gguf_close(g); return NULL; }
    const uint8_t *p = hdr;
    uint32_t magic = rd_u32(&p);
    if (magic != GGUF_MAGIC) { gguf_close(g); return NULL; }
    g->version = rd_u32(&p);
    if (g->version < GGUF_VERSION_MIN || g->version > GGUF_VERSION_MAX) {
        gguf_close(g); return NULL;
    }
    g->n_tensors = rd_u64(&p);
    g->n_kv = rd_u64(&p);
    if(g->n_kv>remaining/13||g->n_kv>SIZE_MAX/sizeof(gguf_kv_t)||
       g->n_tensors>remaining/24||g->n_tensors>SIZE_MAX/sizeof(gguf_tensor_info_t)){gguf_close(g);return NULL;}

    /* Read metadata KV */
    g->kv = (gguf_kv_t *)calloc(g->n_kv ? g->n_kv : 1, sizeof(gguf_kv_t));
    if (!g->kv) { gguf_close(g); return NULL; }

    for (uint64_t i = 0; i < g->n_kv; i++) {
        /* Read key string */
        uint64_t klen;
        if (!read_exact(fp,&klen,8,&remaining)||klen>=SIZE_MAX||klen>remaining) goto fail;
        g->kv[i].key = (char *)malloc(klen + 1);
        if (!g->kv[i].key) goto fail;
        if (!read_exact(fp,g->kv[i].key,(size_t)klen,&remaining)) goto fail;
        g->kv[i].key[klen] = '\0';
        /* Read value type (uint32 per GGUF v3 spec) */
        uint32_t vtype;
        if (!read_exact(fp,&vtype,4,&remaining)) goto fail;
        g->kv[i].type = (gguf_value_type_t)vtype;
        /* handle non-array values by reading into a temp */
        switch (vtype) {
            case GGUF_VALUE_UINT8:  if(!read_exact(fp,&g->kv[i].v.u8,1,&remaining))goto fail;break;
            case GGUF_VALUE_INT8:   if(!read_exact(fp,&g->kv[i].v.i8,1,&remaining))goto fail;break;
            case GGUF_VALUE_UINT16: if(!read_exact(fp,&g->kv[i].v.u16,2,&remaining))goto fail;break;
            case GGUF_VALUE_INT16:  if(!read_exact(fp,&g->kv[i].v.i16,2,&remaining))goto fail;break;
            case GGUF_VALUE_UINT32: if(!read_exact(fp,&g->kv[i].v.u32,4,&remaining))goto fail;break;
            case GGUF_VALUE_INT32:  if(!read_exact(fp,&g->kv[i].v.i32,4,&remaining))goto fail;break;
            case GGUF_VALUE_FLOAT32:if(!read_exact(fp,&g->kv[i].v.f32,4,&remaining))goto fail;break;
            case GGUF_VALUE_BOOL:   {uint8_t v;if(!read_exact(fp,&v,1,&remaining))goto fail;g->kv[i].v.b=v!=0;break;}
            case GGUF_VALUE_UINT64: if(!read_exact(fp,&g->kv[i].v.u64,8,&remaining))goto fail;break;
            case GGUF_VALUE_INT64:  if(!read_exact(fp,&g->kv[i].v.i64,8,&remaining))goto fail;break;
            case GGUF_VALUE_FLOAT64:if(!read_exact(fp,&g->kv[i].v.f64,8,&remaining))goto fail;break;
            case GGUF_VALUE_STRING: {
                uint64_t slen; if(!read_exact(fp,&slen,8,&remaining)||slen>=SIZE_MAX||slen>remaining) goto fail;
                g->kv[i].v.str = (char *)malloc(slen+1);
                if(!g->kv[i].v.str) goto fail;
                if(!read_exact(fp,g->kv[i].v.str,(size_t)slen,&remaining))goto fail;
                g->kv[i].v.str[slen]='\0';
                break;
            }
            case GGUF_VALUE_ARRAY: {
                uint32_t et; if(!read_exact(fp,&et,4,&remaining)) goto fail;
                uint64_t n;  if(!read_exact(fp,&n,8,&remaining)) goto fail;
                /* skip array elements */
                for (uint64_t j=0;j<n;j++){
                    if(et==GGUF_VALUE_STRING){ uint64_t sl; if(!read_exact(fp,&sl,8,&remaining)||!skip_exact(fp,sl,&remaining))goto fail; }
                    else {
                        size_t esz = et==GGUF_VALUE_UINT8||et==GGUF_VALUE_INT8||et==GGUF_VALUE_BOOL?1:
                                     et==GGUF_VALUE_UINT16||et==GGUF_VALUE_INT16?2:
                                     et==GGUF_VALUE_UINT32||et==GGUF_VALUE_INT32||et==GGUF_VALUE_FLOAT32?4:
                                     et==GGUF_VALUE_UINT64||et==GGUF_VALUE_INT64||et==GGUF_VALUE_FLOAT64?8:0;
                        if(!esz||!skip_exact(fp,esz,&remaining))goto fail;
                    }
                }
                break;
            }
            default: goto fail;
        }
    }

    /* Read tensor info */
    g->tensors = (gguf_tensor_info_t *)calloc(g->n_tensors ? g->n_tensors : 1, sizeof(gguf_tensor_info_t));
    if (!g->tensors) { gguf_close(g); return NULL; }
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor_info_t *t = &g->tensors[i];
        uint64_t nlen; if (!read_exact(fp,&nlen,8,&remaining)||nlen>=SIZE_MAX||nlen>remaining) goto fail;
        t->name = (char *)malloc(nlen+1);
        if (!t->name) goto fail;
        if (!read_exact(fp,t->name,(size_t)nlen,&remaining)) goto fail;
        t->name[nlen] = '\0';
        if (!read_exact(fp,&t->n_dims,4,&remaining)||t->n_dims>4) goto fail;
        for (uint32_t d = 0; d < t->n_dims; d++) if (!read_exact(fp,&t->dims[d],8,&remaining)) goto fail;
        if (!read_exact(fp,&t->type,4,&remaining)||!read_exact(fp,&t->offset,8,&remaining)) goto fail;
    }
    g->data_offset = (uint64_t)FTELL64(fp);
    /* GGUF spec: tensor data is aligned to 'general.alignment' bytes (default 32).
     * Round up data_offset to next 32-byte boundary. */
    {
        uint64_t align = 32;
        /* Check metadata for override */
        const gguf_kv_t *akv = NULL;
        for (uint64_t i = 0; i < g->n_kv; i++) {
            if (g->kv[i].key && strcmp(g->kv[i].key, "general.alignment") == 0) {
                akv = &g->kv[i]; break;
            }
        }
        if (akv && akv->type == GGUF_VALUE_UINT32) align = akv->v.u32;
        if (align < 1) align = 32;
        uint64_t rem = g->data_offset % align;
        if (rem != 0) g->data_offset += (align - rem);
    }
    if(g->data_offset>(uint64_t)end)goto fail;
    return g;
fail:
    gguf_close(g);return NULL;
}

void gguf_close(gguf_file_t *g) {
    if (!g) return;
    if (g->kv) {
        for (uint64_t i = 0; i < g->n_kv; i++) {
            free(g->kv[i].key);
            if (g->kv[i].type == GGUF_VALUE_STRING) free(g->kv[i].v.str);
        }
        free(g->kv);
    }
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
        free(g->tensors);
    }
    if (g->fp) fclose(g->fp);
    free(g);
}

const gguf_kv_t *gguf_find_kv(const gguf_file_t *g, const char *key) {
    if (!g || !key) return NULL;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (g->kv[i].key && strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    }
    return NULL;
}

const char *gguf_get_string(const gguf_file_t *g, const char *key, const char *def) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (kv && kv->type == GGUF_VALUE_STRING && kv->v.str) return kv->v.str;
    return def;
}
int64_t gguf_get_int(const gguf_file_t *g, const char *key, int64_t def) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return def;
    switch (kv->type) {
        case GGUF_VALUE_UINT8: return kv->v.u8;
        case GGUF_VALUE_INT8:  return kv->v.i8;
        case GGUF_VALUE_UINT16:return kv->v.u16;
        case GGUF_VALUE_INT16: return kv->v.i16;
        case GGUF_VALUE_UINT32:return kv->v.u32;
        case GGUF_VALUE_INT32: return kv->v.i32;
        case GGUF_VALUE_UINT64:return (int64_t)kv->v.u64;
        case GGUF_VALUE_INT64: return kv->v.i64;
        case GGUF_VALUE_BOOL:  return kv->v.b ? 1 : 0;
        default: return def;
    }
}
float gguf_get_float(const gguf_file_t *g, const char *key, float def) {
    const gguf_kv_t *kv = gguf_find_kv(g, key);
    if (!kv) return def;
    if (kv->type == GGUF_VALUE_FLOAT32) return kv->v.f32;
    if (kv->type == GGUF_VALUE_FLOAT64) return (float)kv->v.f64;
    return def;
}
uint32_t gguf_get_array_len(const gguf_file_t *g, const char *key) {
    (void)g; (void)key;
    return 0; /* array length not stored in our simplified KV */
}

/* ---------------------------------------------------------------------------
 * Tokenizer vocabulary extraction
 *
 * Re-reads the GGUF file to extract tokenizer.ggml.tokens (string array)
 * and optionally tokenizer.ggml.scores (float array) and
 * tokenizer.ggml.merges (string array for BPE merge rules).
 * ------------------------------------------------------------------------- */
uint32_t gguf_read_tokenizer_vocab(const gguf_file_t *g,
                                   char ***out_tokens,
                                   float **out_scores,
                                   char ***out_merges,
                                   uint32_t *out_n_merges) {
    if (!g || !g->fp || !out_tokens) return 0;
    *out_tokens = NULL;
    if (out_scores) *out_scores = NULL;
    if (out_merges) *out_merges = NULL;
    if (out_n_merges) *out_n_merges = 0;

    /* Re-open the file and scan for tokenizer arrays */
    /* We need to re-read because the initial load skips array data */
    FILE *fp = g->fp;

    /* We need to re-parse the GGUF header to find the tokenizer arrays.
     * Strategy: seek to start, re-read header, and this time parse the arrays. */
    long saved_pos = ftell(fp);
    rewind(fp);

    /* Read GGUF magic + version + n_tensors + n_kv */
    uint8_t hdr[24];
    if (fread(hdr, 1, 24, fp) != 24) { fseek(fp, saved_pos, SEEK_SET); return 0; }
    uint32_t magic = *(uint32_t *)hdr;
    (void)magic;
    uint64_t n_kv = *(uint64_t *)(hdr + 12);

    char **tokens = NULL;
    float *scores = NULL;
    char **merges = NULL;
    uint32_t n_tokens = 0, n_merges_found = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        /* Read key */
        uint64_t klen;
        if (fread(&klen, 8, 1, fp) != 1 || klen > 256) break;
        char key[257];
        if (fread(key, 1, (size_t)klen, fp) != klen) break;
        key[klen] = '\0';

        /* Read value type */
        uint32_t vtype;
        if (fread(&vtype, 4, 1, fp) != 1) break;

        if (vtype == GGUF_VALUE_ARRAY) {
            uint32_t elem_type;
            uint64_t n_elem;
            if (fread(&elem_type, 4, 1, fp) != 1) break;
            if (fread(&n_elem, 8, 1, fp) != 1) break;

            int is_tokens = (strcmp(key, "tokenizer.ggml.tokens") == 0);
            int is_scores = (strcmp(key, "tokenizer.ggml.scores") == 0);
            int is_merges = (strcmp(key, "tokenizer.ggml.merges") == 0);

            if (is_tokens && elem_type == GGUF_VALUE_STRING && n_elem > 0) {
                tokens = (char **)calloc(n_elem, sizeof(char *));
                if (tokens) {
                    n_tokens = (uint32_t)n_elem;
                    for (uint32_t j = 0; j < n_tokens; j++) {
                        uint64_t sl;
                        if (fread(&sl, 8, 1, fp) != 1) { n_tokens = j; break; }
                        tokens[j] = (char *)malloc(sl + 1);
                        if (!tokens[j]) { n_tokens = j; break; }
                        if (fread(tokens[j], 1, (size_t)sl, fp) != sl) { free(tokens[j]); tokens[j] = NULL; n_tokens = j; break; }
                        tokens[j][sl] = '\0';
                    }
                } else {
                    /* skip string array */
                    for (uint64_t j = 0; j < n_elem; j++) { uint64_t sl; if (fread(&sl,8,1,fp)!=1) break; fseek(fp, (long)sl, SEEK_CUR); }
                }
            } else if (is_scores && elem_type == GGUF_VALUE_FLOAT32 && n_elem > 0) {
                scores = (float *)calloc(n_elem, sizeof(float));
                if (scores) {
                    for (uint64_t j = 0; j < n_elem; j++) {
                        if (fread(&scores[j], 4, 1, fp) != 1) break;
                    }
                } else {
                    fseek(fp, (long)(n_elem * 4), SEEK_CUR);
                }
            } else if (is_merges && elem_type == GGUF_VALUE_STRING && n_elem > 0) {
                merges = (char **)calloc(n_elem, sizeof(char *));
                if (merges) {
                    n_merges_found = (uint32_t)n_elem;
                    for (uint32_t j = 0; j < n_merges_found; j++) {
                        uint64_t sl;
                        if (fread(&sl, 8, 1, fp) != 1) { n_merges_found = j; break; }
                        merges[j] = (char *)malloc(sl + 1);
                        if (!merges[j]) { n_merges_found = j; break; }
                        if (fread(merges[j], 1, (size_t)sl, fp) != sl) { free(merges[j]); merges[j] = NULL; n_merges_found = j; break; }
                        merges[j][sl] = '\0';
                    }
                } else {
                    for (uint64_t j = 0; j < n_elem; j++) { uint64_t sl; if (fread(&sl,8,1,fp)!=1) break; fseek(fp, (long)sl, SEEK_CUR); }
                }
            } else {
                /* skip unknown array */
                for (uint64_t j = 0; j < n_elem; j++) {
                    if (elem_type == GGUF_VALUE_STRING) {
                        uint64_t sl; if (fread(&sl,8,1,fp)!=1) break; fseek(fp, (long)sl, SEEK_CUR);
                    } else {
                        size_t esz = (elem_type<=1||elem_type==7)?1:(elem_type<=3)?2:(elem_type<=6||elem_type==9)?4:8;
                        fseek(fp, (long)(n_elem * esz), SEEK_CUR); break;
                    }
                }
            }
        } else {
            /* skip non-array value */
            size_t esz = (vtype==0||vtype==1||vtype==7)?1:(vtype==2||vtype==3)?2:
                         (vtype==4||vtype==5||vtype==6)?4:(vtype==10||vtype==11||vtype==12)?8:0;
            if (vtype == 8) { uint64_t sl; if(fread(&sl,8,1,fp)!=1)break; fseek(fp,(long)sl,SEEK_CUR); }
            else if (esz) fseek(fp, (long)esz, SEEK_CUR);
            else break;
        }
    }

    fseek(fp, saved_pos, SEEK_SET);

    *out_tokens = tokens;
    if (out_scores) *out_scores = scores;
    if (out_merges) *out_merges = merges;
    if (out_n_merges) *out_n_merges = n_merges_found;
    return n_tokens;
}

const gguf_tensor_info_t *gguf_find_tensor(const gguf_file_t *g, const char *name) {
    if (!g || !name) return NULL;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (g->tensors[i].name && strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

bool gguf_read_tensor(const gguf_file_t *g, const char *name, void *dst, size_t dst_size) {
    return gguf_read_tensor_at(g, name, dst, dst_size, 0);
}

bool gguf_read_tensor_at(const gguf_file_t *g, const char *name, void *dst,
                      size_t dst_size, uint64_t byte_offset) {
    const gguf_tensor_info_t *t = gguf_find_tensor(g, name);
    if (!t || !dst) return false;
    if(t->offset>UINT64_MAX-g->data_offset||byte_offset>UINT64_MAX-g->data_offset-t->offset||
       g->data_offset+t->offset+byte_offset>INT64_MAX)return false;
    int64_t seek_pos = (int64_t)(g->data_offset + t->offset + byte_offset);
    LOCK_ENTER(((gguf_file_t *)g)->io_lock);
    if (FSEEK64(g->fp, seek_pos, SEEK_SET) != 0) {
        LOCK_LEAVE(((gguf_file_t *)g)->io_lock);
        return false;
    }
    bool ok = (fread(dst, 1, dst_size, g->fp) == dst_size);
    LOCK_LEAVE(((gguf_file_t *)g)->io_lock);
    return ok;
}

/* Architecture-agnostic accessors: try deepseek4.*, fall back to llama.* */
uint32_t gguf_n_layers(const gguf_file_t *g) {
    uint32_t v = (uint32_t)gguf_get_int(g, "deepseek4.block_count", 0);
    if (v) return v;
    v = (uint32_t)gguf_get_int(g, "deepseek2.block_count", 0);
    if (v) return v;
    return (uint32_t)gguf_get_int(g, "llama.block_count", 0);
}
uint32_t gguf_n_embd(const gguf_file_t *g) {
    uint32_t v = (uint32_t)gguf_get_int(g, "deepseek4.embedding_length", 0);
    if (v) return v;
    v = (uint32_t)gguf_get_int(g, "deepseek2.embedding_length", 0);
    if (v) return v;
    return (uint32_t)gguf_get_int(g, "llama.embedding_length", 0);
}
uint32_t gguf_n_head(const gguf_file_t *g) {
    uint32_t v = (uint32_t)gguf_get_int(g, "deepseek4.attention.head_count", 0);
    if (v) return v;
    v = (uint32_t)gguf_get_int(g, "deepseek2.attention.head_count", 0);
    if (v) return v;
    return (uint32_t)gguf_get_int(g, "llama.attention.head_count", 0);
}
uint32_t gguf_n_head_kv(const gguf_file_t *g) {
    uint32_t v = (uint32_t)gguf_get_int(g, "deepseek4.attention.head_count_kv", 0);
    if (v) return v;
    v = (uint32_t)gguf_get_int(g, "deepseek2.attention.head_count_kv", 0);
    if (v) return v;
    return (uint32_t)gguf_get_int(g, "llama.attention.head_count_kv", 0);
}
uint32_t gguf_n_ctx(const gguf_file_t *g) {
    uint32_t v = (uint32_t)gguf_get_int(g, "deepseek4.context_length", 0);
    if (v) return v;
    v = (uint32_t)gguf_get_int(g, "deepseek2.context_length", 0);
    if (v) return v;
    return (uint32_t)gguf_get_int(g, "llama.context_length", 0);
}
uint32_t gguf_n_experts(const gguf_file_t *g) {
    uint32_t v = (uint32_t)gguf_get_int(g, "deepseek4.expert_count", 0);
    if (v) return v;
    v = (uint32_t)gguf_get_int(g, "deepseek2.expert_count", 0);
    if (v) return v;
    return (uint32_t)gguf_get_int(g, "llama.expert_count", 0);
}

/* ===========================================================================
 * Split GGUF — multi-part support
 * =========================================================================*/

/* Per-tensor routing: which part file contains this tensor */
typedef struct {
    int      part_idx;          /* index into split->parts[] */
    uint64_t tensor_idx;        /* index into that part's tensors[] */
} gguf_split_entry_t;

struct gguf_split_s {
    int              n_parts;
    gguf_file_t    **parts;     /* array of opened gguf_file_t* */
    /* Flat merged tensor table */
    uint64_t         n_tensors;
    gguf_split_entry_t *entries; /* parallel to merged tensor list */
    gguf_tensor_info_t *tensors; /* merged tensor info (pointers share names w/ parts) */
};

gguf_split_t *gguf_split_open(const char **paths, int n_parts) {
    if (!paths || n_parts <= 0) return NULL;

    gguf_split_t *s = (gguf_split_t *)calloc(1, sizeof(gguf_split_t));
    if (!s) return NULL;

    s->n_parts = n_parts;
    s->parts   = (gguf_file_t **)calloc((size_t)n_parts, sizeof(gguf_file_t *));
    if (!s->parts) { free(s); return NULL; }

    /* Count total tensors across all parts first */
    uint64_t total = 0;
    for (int i = 0; i < n_parts; i++) {
        s->parts[i] = gguf_open(paths[i]);
        if (!s->parts[i]) {
            fprintf(stderr, "[gguf_split] failed to open part %d: %s\n", i, paths[i]);
            /* Continue — let caller decide; parts[i] will be NULL */
        } else {
            if(s->parts[i]->n_tensors>UINT64_MAX-total||
               total+s->parts[i]->n_tensors>SIZE_MAX/sizeof(gguf_split_entry_t)){
                gguf_split_close(s);return NULL;
            }
            total += s->parts[i]->n_tensors;
        }
    }

    s->n_tensors = total;
    s->entries   = (gguf_split_entry_t *)calloc(total ? total : 1, sizeof(gguf_split_entry_t));
    s->tensors   = (gguf_tensor_info_t *)calloc(total ? total : 1, sizeof(gguf_tensor_info_t));
    if (!s->entries || !s->tensors) { gguf_split_close(s); return NULL; }

    /* Fill merged table */
    uint64_t idx = 0;
    for (int i = 0; i < n_parts; i++) {
        if (!s->parts[i]) continue;
        for (uint64_t j = 0; j < s->parts[i]->n_tensors; j++) {
            s->entries[idx].part_idx  = i;
            s->entries[idx].tensor_idx = j;
            /* Shallow copy tensor info — name pointer shared with part */
            s->tensors[idx] = s->parts[i]->tensors[j];
            idx++;
        }
    }
    s->n_tensors = idx; /* actual filled count */
    return s;
}

void gguf_split_close(gguf_split_t *s) {
    if (!s) return;
    if (s->parts) {
        for (int i = 0; i < s->n_parts; i++) gguf_close(s->parts[i]);
        free(s->parts);
    }
    free(s->entries);
    free(s->tensors); /* names belong to parts, already freed above */
    free(s);
}

const gguf_file_t *gguf_split_primary(const gguf_split_t *s) {
    return (s && s->n_parts > 0) ? s->parts[0] : NULL;
}

uint64_t gguf_split_n_tensors(const gguf_split_t *s) {
    return s ? s->n_tensors : 0;
}

const gguf_tensor_info_t *gguf_split_find_tensor(const gguf_split_t *s,
                                                   const char *name) {
    if (!s || !name) return NULL;
    for (uint64_t i = 0; i < s->n_tensors; i++) {
        if (s->tensors[i].name && strcmp(s->tensors[i].name, name) == 0)
            return &s->tensors[i];
    }
    return NULL;
}

bool gguf_split_read_tensor(const gguf_split_t *s, const char *name,
                             void *dst, size_t dst_size) {
    return gguf_split_read_tensor_at(s, name, dst, dst_size, 0);
}

bool gguf_split_read_tensor_at(const gguf_split_t *s, const char *name,
                                void *dst, size_t dst_size,
                                uint64_t byte_offset) {
    if (!s || !name || !dst) return false;
    for (uint64_t i = 0; i < s->n_tensors; i++) {
        if (!s->tensors[i].name || strcmp(s->tensors[i].name, name) != 0) continue;
        int pi = s->entries[i].part_idx;
        gguf_file_t *part = s->parts[pi];
        if (!part) return false;
        const gguf_tensor_info_t *t = &s->tensors[i];
        if(t->offset>UINT64_MAX-part->data_offset||byte_offset>UINT64_MAX-part->data_offset-t->offset||
           part->data_offset+t->offset+byte_offset>INT64_MAX)return false;
        int64_t seek_pos = (int64_t)(part->data_offset + t->offset + byte_offset);
        LOCK_ENTER(part->io_lock);
        if (FSEEK64(part->fp, seek_pos, SEEK_SET) != 0) {
            LOCK_LEAVE(part->io_lock);
            fprintf(stderr, "[gguf_split] fseek64 failed: tensor=%s off=%lld\n",
                    name, (long long)seek_pos);
            return false;
        }
        bool ok = (fread(dst, 1, dst_size, part->fp) == dst_size);
        LOCK_LEAVE(part->io_lock);
        return ok;
    }
    return false; /* tensor not found */
}

uint32_t gguf_split_n_layers(const gguf_split_t *s)   { return gguf_n_layers(gguf_split_primary(s)); }
uint32_t gguf_split_n_embd(const gguf_split_t *s)     { return gguf_n_embd(gguf_split_primary(s)); }
uint32_t gguf_split_n_experts(const gguf_split_t *s)  { return gguf_n_experts(gguf_split_primary(s)); }
uint32_t gguf_split_n_ctx(const gguf_split_t *s)      { return gguf_n_ctx(gguf_split_primary(s)); }
