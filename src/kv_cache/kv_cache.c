/*
 * kv_cache.c — KV cache implementation.
 */

#include "kv_cache/kv_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#endif

struct ct_kv_cache {
    ct_kv_config_t cfg;
    float *k;              /* [layer][token][head_dim * n_kv_heads] */
    float *v;              /* [layer][token][head_dim * n_kv_heads] */
    uint32_t n_tokens;
    uint32_t n_compressed;   /* số token cũ đã nén */
    ct_kv_stats_t stats;
};

static size_t kv_stride(const ct_kv_cache_t *c) {
    return (size_t)c->cfg.n_kv_heads * c->cfg.head_dim;
}

#define CT_KV_CKPT_VERSION 1u
#define CT_KV_CKPT_HEADER_SIZE 64u
#define CT_KV_FLOAT_IEEE754_LE 1u
static const unsigned char ct_kv_magic[8] = {'C','T','K','V','C','K','P','T'};

static bool checked_layout(const ct_kv_config_t *cfg, size_t *total) {
    size_t x;
    if (!cfg || !total || cfg->n_layers == 0 || cfg->n_kv_heads == 0 ||
        cfg->head_dim == 0 || cfg->max_ctx == 0) return false;
    if ((size_t)cfg->n_kv_heads > SIZE_MAX / cfg->head_dim) return false;
    x = (size_t)cfg->n_kv_heads * cfg->head_dim;
    if ((size_t)cfg->max_ctx > SIZE_MAX / x) return false;
    x *= cfg->max_ctx;
    if ((size_t)cfg->n_layers > SIZE_MAX / x) return false;
    x *= cfg->n_layers;
    if (x > SIZE_MAX / sizeof(float)) return false;
    *total = x;
    return true;
}

static void put_u32(unsigned char *p, uint32_t v) {
    p[0]=(unsigned char)v; p[1]=(unsigned char)(v>>8); p[2]=(unsigned char)(v>>16); p[3]=(unsigned char)(v>>24);
}
static uint32_t get_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static void put_u64(unsigned char *p, uint64_t v) { for (unsigned i=0;i<8;i++) p[i]=(unsigned char)(v>>(8*i)); }
static uint64_t get_u64(const unsigned char *p) { uint64_t v=0; for (unsigned i=0;i<8;i++) v|=(uint64_t)p[i]<<(8*i); return v; }
static uint64_t hash_bytes(uint64_t h, const void *data, size_t n) {
    const unsigned char *p=(const unsigned char *)data;
    while (n--) { h ^= *p++; h *= UINT64_C(1099511628211); }
    return h;
}

static bool host_float_is_ieee754_le(void) {
    const float one = 1.0f;
    const unsigned char expected[4] = {0x00, 0x00, 0x80, 0x3f};
    return sizeof(float) == 4 && memcmp(&one, expected, sizeof(expected)) == 0;
}

static bool durable_flush(FILE *f) {
    if (fflush(f) != 0) return false;
#ifdef _WIN32
    return _commit(_fileno(f)) == 0;
#else
    return fsync(fileno(f)) == 0;
#endif
}

static bool replace_file(const char *from, const char *to) {
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    if (rename(from, to) != 0) return false;
    const char *slash = strrchr(to, '/');
    size_t n = slash ? (size_t)(slash - to) : 1;
    char *dir = (char *)malloc(n + 1);
    if (!dir) return false;
    if (slash) { memcpy(dir, to, n); dir[n] = 0; }
    else { dir[0] = '.'; dir[1] = 0; }
    int dfd = open(dir, O_RDONLY
#ifdef O_DIRECTORY
                   | O_DIRECTORY
#endif
                   );
    free(dir);
    if (dfd < 0) return false;
    bool ok = fsync(dfd) == 0;
    close(dfd);
    return ok;
#endif
}

ct_kv_cache_t *ct_kv_create(const ct_kv_config_t *cfg) {
    ct_kv_cache_t *c = (ct_kv_cache_t *)calloc(1, sizeof(ct_kv_cache_t));
    if (!c) return NULL;
    if (cfg) c->cfg = *cfg;
    if (c->cfg.max_ctx == 0) c->cfg.max_ctx = 2048;
    if (c->cfg.compress_ratio == 0.0f) c->cfg.compress_ratio = 1.0f;

    size_t total;
    if (!checked_layout(&c->cfg, &total)) { free(c); return NULL; }
    c->k = (float *)calloc(total ? total : 1, sizeof(float));
    c->v = (float *)calloc(total ? total : 1, sizeof(float));
    if (!c->k || !c->v) {
        free(c->k); free(c->v); free(c);
        return NULL;
    }
    return c;
}

void ct_kv_destroy(ct_kv_cache_t *c) {
    if (!c) return;
    free(c->k);
    free(c->v);
    free(c);
}

bool ct_kv_append(ct_kv_cache_t *c, uint32_t layer, uint32_t token_pos,
                 const float *k, const float *v) {
    if (!c || !k || !v) return false;
    if (layer >= c->cfg.n_layers) return false;
    if (token_pos >= c->cfg.max_ctx) return false;

    size_t stride = kv_stride(c);
    memcpy(&c->k[(size_t)layer * c->cfg.max_ctx * stride + token_pos * stride], k, stride * sizeof(float));
    memcpy(&c->v[(size_t)layer * c->cfg.max_ctx * stride + token_pos * stride], v, stride * sizeof(float));
    if (token_pos >= c->n_tokens) c->n_tokens = token_pos + 1;
    c->stats.n_appends++;
    return true;
}

bool ct_kv_get(const ct_kv_cache_t *c, uint32_t layer, uint32_t token_pos,
             float *k_out, float *v_out) {
    if (!c || !k_out || !v_out) return false;
    if (layer >= c->cfg.n_layers || token_pos >= c->n_tokens || token_pos >= c->cfg.max_ctx) return false;
    size_t stride = kv_stride(c);
    memcpy(k_out, &c->k[(size_t)layer * c->cfg.max_ctx * stride + token_pos * stride], stride * sizeof(float));
    memcpy(v_out, &c->v[(size_t)layer * c->cfg.max_ctx * stride + token_pos * stride], stride * sizeof(float));
    return true;
}

uint32_t ct_kv_len(const ct_kv_cache_t *c) { return c ? c->n_tokens : 0; }
uint32_t ct_kv_capacity(const ct_kv_cache_t *c) { return c ? c->cfg.max_ctx : 0; }

void ct_kv_reset(ct_kv_cache_t *c) {
    if (!c) return;
    c->n_tokens = 0;
    c->n_compressed = 0;
}

bool ct_kv_save(const ct_kv_cache_t *c, const char *path) {
    if (!c || !path || !*path) return false;
    size_t total;
    if (!checked_layout(&c->cfg, &total) || c->n_tokens > c->cfg.max_ctx ||
        !host_float_is_ieee754_le()) return false;
    unsigned char h[CT_KV_CKPT_HEADER_SIZE] = {0};
    uint32_t ratio_bits; memcpy(&ratio_bits, &c->cfg.compress_ratio, 4);
    uint64_t sum=UINT64_C(1469598103934665603);
    sum=hash_bytes(sum,c->k,total*sizeof(float)); sum=hash_bytes(sum,c->v,total*sizeof(float));
    memcpy(h,ct_kv_magic,8); put_u32(h+8,CT_KV_CKPT_VERSION); put_u32(h+12,CT_KV_CKPT_HEADER_SIZE);
    put_u32(h+16,c->cfg.n_layers); put_u32(h+20,c->cfg.n_kv_heads); put_u32(h+24,c->cfg.head_dim);
    put_u32(h+28,c->cfg.max_ctx); put_u32(h+32,ratio_bits); put_u32(h+36,c->n_tokens);
    put_u32(h+40,c->n_compressed); put_u32(h+44,CT_KV_FLOAT_IEEE754_LE);
    put_u64(h+48,(uint64_t)total); put_u64(h+56,sum);
    size_t path_len = strlen(path);
    if (path_len > SIZE_MAX - 64) return false;
    char *tmp = (char *)malloc(path_len + 64);
    if (!tmp) return false;
#ifdef _WIN32
    unsigned long pid = (unsigned long)GetCurrentProcessId();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    snprintf(tmp, path_len + 64, "%s.tmp.%lu.%p", path, pid, (const void *)c);
    int fd;
#ifdef _WIN32
    fd = _open(tmp, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
    FILE *f = fd >= 0 ? _fdopen(fd, "wb") : NULL;
#else
    fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL
#ifdef O_NOFOLLOW
              | O_NOFOLLOW
#endif
              , 0600);
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
#endif
    if (!f) {
        if (fd >= 0) {
#ifdef _WIN32
            _close(fd);
#else
            close(fd);
#endif
        }
        free(tmp);
        return false;
    }
    bool ok=fwrite(h,1,sizeof(h),f)==sizeof(h) && fwrite(c->k,sizeof(float),total,f)==total &&
            fwrite(c->v,sizeof(float),total,f)==total && durable_flush(f);
    if (fclose(f)!=0) ok=false;
    if (ok) ok=replace_file(tmp,path);
    if (!ok) remove(tmp);
    free(tmp);
    return ok;
}

bool ct_kv_load(ct_kv_cache_t *c, const char *path) {
    if (!c || !path) return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    unsigned char h[CT_KV_CKPT_HEADER_SIZE]; size_t total; uint32_t ratio_bits, current_ratio_bits;
    if (!checked_layout(&c->cfg,&total) || !host_float_is_ieee754_le() ||
        fread(h,1,sizeof(h),f)!=sizeof(h)) { fclose(f); return false; }
    memcpy(&current_ratio_bits,&c->cfg.compress_ratio,4); ratio_bits=get_u32(h+32);
    if (memcmp(h,ct_kv_magic,8)!=0 || get_u32(h+8)!=CT_KV_CKPT_VERSION || get_u32(h+12)!=sizeof(h) ||
        get_u32(h+16)!=c->cfg.n_layers || get_u32(h+20)!=c->cfg.n_kv_heads ||
        get_u32(h+24)!=c->cfg.head_dim || get_u32(h+28)!=c->cfg.max_ctx || ratio_bits!=current_ratio_bits ||
        get_u32(h+36)>c->cfg.max_ctx || get_u32(h+44)!=CT_KV_FLOAT_IEEE754_LE ||
        get_u64(h+48)!=(uint64_t)total) { fclose(f); return false; }
    float *nk=(float *)malloc(total*sizeof(float)), *nv=(float *)malloc(total*sizeof(float));
    if (!nk || !nv) { free(nk); free(nv); fclose(f); return false; }
    bool ok=fread(nk,sizeof(float),total,f)==total && fread(nv,sizeof(float),total,f)==total && fgetc(f)==EOF && !ferror(f);
    uint64_t sum=UINT64_C(1469598103934665603);
    if (ok) { sum=hash_bytes(sum,nk,total*sizeof(float)); sum=hash_bytes(sum,nv,total*sizeof(float)); ok=sum==get_u64(h+56); }
    if (ok) { memcpy(c->k,nk,total*sizeof(float)); memcpy(c->v,nv,total*sizeof(float)); c->n_tokens=get_u32(h+36); c->n_compressed=get_u32(h+40); }
    free(nk); free(nv); fclose(f); return ok;
}

bool ct_kv_compress(ct_kv_cache_t *c, float ratio) {
    if (!c || ratio <= 1.0f) return false;
    /* Time-axis compression: keep every `ratio`-th token, average-interpolate.
     * Simplified: drop every other token to halve. */
    uint32_t step = (uint32_t)ratio;
    if (step < 2) step = 2;
    if (c->n_tokens < 2) return false;

    size_t stride = kv_stride(c);
    uint32_t new_len = 0;
    for (uint32_t t = 0; t < c->n_tokens; t += step) {
        if (t != new_len) {
            for (uint32_t l = 0; l < c->cfg.n_layers; l++) {
                size_t src = (size_t)l * c->cfg.max_ctx * stride + t * stride;
                size_t dst = (size_t)l * c->cfg.max_ctx * stride + new_len * stride;
                memmove(&c->k[dst], &c->k[src], stride * sizeof(float));
                memmove(&c->v[dst], &c->v[src], stride * sizeof(float));
            }
        }
        new_len++;
    }
    c->n_compressed += (c->n_tokens - new_len);
    c->n_tokens = new_len;
    return true;
}

ct_kv_stats_t ct_kv_stats(const ct_kv_cache_t *c) {
    ct_kv_stats_t s = {0};
    if (!c) return s;
    s.n_appends = c->stats.n_appends;
    s.n_reads = c->stats.n_reads;
    s.n_tokens = c->n_tokens;
    s.bytes_used = (uint64_t)c->n_tokens * c->cfg.n_layers * kv_stride(c) * sizeof(float) * 2;
    return s;
}
