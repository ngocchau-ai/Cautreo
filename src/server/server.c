/*
 * server.c — CAUTREO HTTP Server (Phase 5)
 *
 * Minimal HTTP/1.1 server, OpenAI-compatible endpoints.
 * No external dependencies. Cross-platform socket abstraction.
 *
 * Build note: link with -lws2_32 on Windows.
 */

#include "server/server.h"
#include "engine/engine.h"  /* for ct_engine_detokenize */
#include "server_protocol/openai_request.h"
#include "context_manager/context_manager.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>
#include <limits.h>

/* ---------------------------------------------------------------------------
 * Platform socket abstraction
 * ------------------------------------------------------------------------- */
#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
   typedef SOCKET ct_sock_t;
#  define CT_INVALID_SOCK INVALID_SOCKET
#  define CT_SOCK_ERR     SOCKET_ERROR
#  define ct_sock_close(s) closesocket(s)
#  define ct_sock_errno()  WSAGetLastError()
#else
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <netinet/in.h>
#  include <arpa/inet.h>
#  include <unistd.h>
#  include <fcntl.h>
#  include <errno.h>
   typedef int ct_sock_t;
#  define CT_INVALID_SOCK (-1)
#  define CT_SOCK_ERR     (-1)
#  define ct_sock_close(s) close(s)
#  define ct_sock_errno()  errno
#endif

/* ---------------------------------------------------------------------------
 * Internal server struct
 * ------------------------------------------------------------------------- */
#define CT_MAX_CONNECTIONS 64
#define CT_RECV_BUF        65536   /* large enough for system prompts */
#define CT_SEND_BUF        65536
#define CT_MAX_BODY        32768

struct ct_server {
    ct_engine_t          *engine;
    ct_server_options_t   opts;
    ct_sock_t             listen_sock;
    volatile int          running;    /* 1 = running, 0 = stop requested */
    ct_server_stats_t     stats;
};

/* ---------------------------------------------------------------------------
 * Socket helpers
 * ------------------------------------------------------------------------- */
static int platform_init(void) {
#ifdef _WIN32
    WSADATA wd;
    return (WSAStartup(MAKEWORD(2,2), &wd) == 0) ? 1 : 0;
#else
    return 1;
#endif
}

static void platform_cleanup(void) {
#ifdef _WIN32
    WSACleanup();
#endif
}

static ct_sock_t create_listen_socket(const char *host, uint16_t port) {
    ct_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == CT_INVALID_SOCK) return CT_INVALID_SOCK;

    int reuse = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&reuse, sizeof(reuse));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    if (!host || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        addr.sin_addr.s_addr = inet_addr(host);
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == CT_SOCK_ERR) {
        ct_sock_close(fd);
        return CT_INVALID_SOCK;
    }
    if (listen(fd, CT_MAX_CONNECTIONS) == CT_SOCK_ERR) {
        ct_sock_close(fd);
        return CT_INVALID_SOCK;
    }
    return fd;
}
static void set_client_timeout(ct_sock_t fd,uint32_t ms){
#ifdef _WIN32
 DWORD timeout=ms;setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,(const char*)&timeout,sizeof(timeout));setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,(const char*)&timeout,sizeof(timeout));
#else
 struct timeval tv={(time_t)(ms/1000),(suseconds_t)((ms%1000)*1000)};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv));
#endif
}

/* ---------------------------------------------------------------------------
 * Minimal JSON builder (stack buffer, no alloc)
 * ------------------------------------------------------------------------- */
static bool json_escape(char *dst, size_t cap, const char *src) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 2 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (j + 3 < cap) { dst[j++] = '\\'; dst[j++] = c; }
        } else if (c == '\n') {
            if (j + 3 < cap) { dst[j++] = '\\'; dst[j++] = 'n'; }
        } else if (c == '\r' || c == '\t') {
            if (j + 3 >= cap) return false;
            dst[j++]='\\';dst[j++]=c=='\r'?'r':'t';
        } else if (c < 0x20) {
            if (j + 7 >= cap) return false;
            int n=snprintf(dst+j,cap-j,"\\u%04x",c);if(n!=6)return false;j+=6;
        } else {
            if (j + 2 >= cap) return false;
            dst[j++] = c;
        }
    }
    dst[j] = '\0';
    return true;
}

/* ---------------------------------------------------------------------------
 * HTTP response builders
 * ------------------------------------------------------------------------- */
static bool send_all(ct_sock_t fd,const void *data,size_t len){
    const char*p=(const char*)data;
    while(len){
        int chunk=(int)(len>(size_t)INT_MAX?INT_MAX:len);
        int n=send(fd,p,chunk,0);
        if(n<=0){
            /* Client disconnected or socket error — not a crash */
            return false;
        }
        p+=n;len-=(size_t)n;
    }
    return true;
}
static void send_response(ct_sock_t fd, int code, const char *ctype,
                           const char *body, size_t body_len) {
    const char *status = (code == 200) ? "OK"
                       : (code == 400) ? "Bad Request"
                       : (code == 404) ? "Not Found"
                       : (code == 411) ? "Length Required"
                       : (code == 413) ? "Payload Too Large"
                       : "Internal Server Error";
    char hdr[256];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "\r\n", code, status, ctype, body_len);
    if(hlen>0&&!send_all(fd,hdr,(size_t)hlen))return;
    if (body && body_len > 0) send_all(fd, body, body_len);
}

static void send_json(ct_sock_t fd, int code, const char *json) {
    send_response(fd, code, "application/json", json, strlen(json));
}

static void send_error(ct_sock_t fd, int code, const char *msg) {
    char buf[256];
    char escaped[200];
    if(!json_escape(escaped, sizeof(escaped), msg)) strcpy(escaped,"invalid error");
    snprintf(buf, sizeof(buf), "{\"error\":{\"message\":\"%s\",\"code\":%d}}", escaped, code);
    send_json(fd, code, buf);
}

/* ---------------------------------------------------------------------------
 * Streaming callback context (for /v1/completions with stream=true)
 * ------------------------------------------------------------------------- */
typedef struct {
    ct_sock_t   fd;
    char        buf[CT_SEND_BUF];
    size_t      n;
    uint32_t    idx;
    const char *model_id;
    ct_engine_t *engine;
    int32_t *tokens;size_t count,cap;char *decoded;
    size_t prompt_tokens;bool chat;
} stream_ctx_t;
static bool utf8_prefix(const char*s,size_t n,size_t*out){size_t i=0;while(i<n){unsigned char c=(unsigned char)s[i];size_t k;if(c<0x80){i++;continue;}if(c>=0xc2&&c<=0xdf)k=2;else if(c>=0xe0&&c<=0xef)k=3;else if(c>=0xf0&&c<=0xf4)k=4;else return false;if(n-i<k)break;for(size_t j=1;j<k;j++)if(((unsigned char)s[i+j]&0xc0)!=0x80)return false;if(k==3&&((c==0xe0&&(unsigned char)s[i+1]<0xa0)||(c==0xed&&(unsigned char)s[i+1]>=0xa0)))return false;if(k==4&&((c==0xf0&&(unsigned char)s[i+1]<0x90)||(c==0xf4&&(unsigned char)s[i+1]>=0x90)))return false;i+=k;}*out=i;return true;}

static bool stream_callback(int32_t token, bool done, void *userdata) {
    stream_ctx_t *ctx = (stream_ctx_t *)userdata;
    (void)done;
    if (token == -1) return true; /* prefill done, start generating */

    /* Build SSE chunk: data: {"id":"...","object":"text_completion",...}\n\n */
    char chunk[512];
    int clen;
    {
        if(ctx->count==ctx->cap){size_t next=ctx->cap?ctx->cap*2:32;if(next<ctx->cap||next>SIZE_MAX/sizeof(*ctx->tokens))return false;void*g=realloc(ctx->tokens,next*sizeof(*ctx->tokens));if(!g)return false;ctx->tokens=g;ctx->cap=next;}ctx->tokens[ctx->count++]=token;char*full=ct_engine_detokenize(ctx->engine,ctx->tokens,ctx->count);if(!full)return false;size_t old=ctx->decoded?strlen(ctx->decoded):0,now=strlen(full),stable=0;if(!utf8_prefix(full,now,&stable)||stable<old||(old&&memcmp(full,ctx->decoded,old))){free(full);return false;}if(stable==old){free(full);return true;}if(stable-old>40){free(full);return false;}char escaped[256];char saved=full[stable];full[stable]=0;if(!json_escape(escaped,sizeof(escaped),full+old)){full[stable]=saved;free(full);return false;}full[stable]=saved;char*prefix=malloc(stable+1);if(!prefix){free(full);return false;}memcpy(prefix,full,stable);prefix[stable]=0;free(full);free(ctx->decoded);ctx->decoded=prefix;
        if(ctx->chat)clen=snprintf(chunk,sizeof(chunk),"data: {\"id\":\"cautreo-%u\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",ctx->idx,escaped);
        else clen=snprintf(chunk,sizeof(chunk),"data: {\"id\":\"cautreo-%u\",\"object\":\"text_completion\",\"choices\":[{\"text\":\"%s\",\"finish_reason\":null,\"index\":0}]}\n\n",ctx->idx,escaped);
        ctx->idx++;
    }
    return clen>0&&(size_t)clen<sizeof(chunk)&&send_all(ctx->fd, chunk, (size_t)clen);
}
static bool stream_finish(stream_ctx_t*ctx){if(ctx->count){char*full=ct_engine_detokenize(ctx->engine,ctx->tokens,ctx->count);size_t n=full?strlen(full):0,stable=0,emitted=ctx->decoded?strlen(ctx->decoded):0;bool valid=full&&utf8_prefix(full,n,&stable)&&stable==n&&emitted==n;free(full);if(!valid)return false;}char chunk[768];int n;if(ctx->chat)n=snprintf(chunk,sizeof(chunk),"data: {\"id\":\"cautreo-%u\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu}}\n\ndata: [DONE]\n\n",ctx->idx,ctx->prompt_tokens,ctx->count,ctx->prompt_tokens+ctx->count);else n=snprintf(chunk,sizeof(chunk),"data: {\"id\":\"cautreo-%u\",\"object\":\"text_completion\",\"choices\":[{\"text\":\"\",\"finish_reason\":\"stop\",\"index\":0}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu}}\n\ndata: [DONE]\n\n",ctx->idx,ctx->prompt_tokens,ctx->count,ctx->prompt_tokens+ctx->count);return n>0&&send_all(ctx->fd,chunk,(size_t)n);}

/* ---------------------------------------------------------------------------
 * Request parsing
 * ------------------------------------------------------------------------- */
static void parse_request(const char *buf, char *method, char *path) {
    /* Method */
    const char *p = buf;
    size_t i = 0;
    while (*p && *p != ' ' && i < 15) method[i++] = *p++;
    method[i] = '\0';
    while (*p == ' ') p++;
    /* Path */
    i = 0;
    while (*p && *p != ' ' && i < 255) path[i++] = *p++;
    path[i] = '\0';
}
static int header_content_length(const char*h,size_t n,size_t*out){*out=0;bool found=false;const char*p=h,*end=h+n;while(p<end){const char*line=p,*e=strstr(p,"\r\n");if(!e||e>end)break;p=e+2;const char*colon=memchr(line,':',(size_t)(e-line));if(!colon)continue;size_t k=(size_t)(colon-line);if(k==17){const char*name="transfer-encoding";bool same=true;for(size_t i=0;i<k;i++)if(tolower((unsigned char)line[i])!=name[i])same=false;if(same)return -1;}if(k==14){const char*name="content-length";bool same=true;for(size_t i=0;i<k;i++)if(tolower((unsigned char)line[i])!=name[i])same=false;if(same){if(found)return -1;found=true;const char*v=colon+1;while(v<e&&(*v==' '||*v=='\t'))v++;if(v==e)return -1;size_t x=0;for(;v<e;v++){if(*v<'0'||*v>'9'||x>(SIZE_MAX-(size_t)(*v-'0'))/10)return -1;x=x*10+(size_t)(*v-'0');}*out=x;}}}return found?1:0;}

/* Simple JSON field extractor (key: "value" or key: number) */
static int json_get_str(const char *json, const char *key,
                         char *out, size_t cap) {
    char search[128];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char *p = strstr(json, search);
    if (!p) return 0;
    p += strlen(search);
    while (*p == ' ' || *p == ':') p++;
    if (*p == '"') {
        p++;
        size_t i = 0;
        while (*p && *p != '"' && i + 1 < cap) out[i++] = *p++;
        out[i] = '\0';
        return 1;
    }
    return 0;
}

static int json_get_int(const char *json, const char *key, int def) {
    char buf[32];
    char search[128];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char *p = strstr(json, search);
    if (!p) return def;
    p += strlen(search);
    while (*p == ' ' || *p == ':') p++;
    size_t i = 0;
    while ((*p == '-' || (*p >= '0' && *p <= '9')) && i + 1 < sizeof(buf))
        buf[i++] = *p++;
    buf[i] = '\0';
    return i > 0 ? atoi(buf) : def;
}

static int json_get_bool(const char *json, const char *key, int def) {
    char search[128];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char *p = strstr(json, search);
    if (!p) return def;
    p += strlen(search);
    while (*p == ' ' || *p == ':') p++;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def;
}

/* ---------------------------------------------------------------------------
 * Route handlers
 * ------------------------------------------------------------------------- */
static void handle_health(ct_sock_t fd, ct_server_t *srv) {
    char buf[128];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model_loaded\":%s,\"requests\":%llu}",
        ct_engine_is_loaded(srv->engine) ? "true" : "false",
        (unsigned long long)srv->stats.n_requests);
    send_json(fd, 200, buf);
}

static void handle_models(ct_sock_t fd, ct_server_t *srv) {
    (void)srv;
    const char *body =
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"cautreo-local\",\"object\":\"model\","
        "\"owned_by\":\"cautreo\",\"permission\":[]}"
        "]}";
    send_json(fd, 200, body);
}

static void handle_completions(ct_sock_t fd, ct_server_t *srv, const char *body,bool chat) {
    if (!ct_engine_is_loaded(srv->engine)) {
        send_error(fd, 500, "Model not loaded");
        srv->stats.n_errors++;
        return;
    }

    /* Extract fields */
    char prompt_str[4096] = {0};
    json_get_str(body, "prompt", prompt_str, sizeof(prompt_str));
    int max_tokens  = json_get_int(body, "max_tokens", 64);
    int do_stream   = json_get_bool(body, "stream", 0);
    int use_context_manager = json_get_bool(body, "cautreo_context_manager", 0);
    const bool has_context_manager_field =
        strstr(body, "\"cautreo_context_manager\"") != NULL;

    /* Standard OpenAI requests always cross the typed UTF-8/duplicate-key
     * boundary. input_ids is a legacy extension with separate validation. */
    if (!strstr(body,"\"input_ids\"")) {
        ct_oai_request_t *typed=calloc(1,sizeof(*typed));char pe[128]={0};
        if(!typed){send_error(fd,500,"Request allocation failed");srv->stats.n_errors++;return;}
        ct_oai_status_t ps=ct_oai_request_parse(body,strlen(body),typed,pe,sizeof(pe));
        if(ps!=CT_OAI_OK){free(typed);send_error(fd,ps==CT_OAI_LIMIT?413:400,pe[0]?pe:"Invalid request");srv->stats.n_errors++;return;}
        max_tokens=(int)typed->max_tokens;do_stream=typed->stream;use_context_manager=typed->use_context_manager;
        const char *canonical=typed->prompt;
        if(typed->message_count)canonical=typed->messages[typed->message_count-1].content;
        size_t cn=strlen(canonical);if(cn>=sizeof(prompt_str)){free(typed);send_error(fd,413,"Prompt too large");srv->stats.n_errors++;return;}
        memcpy(prompt_str,canonical,cn+1);free(typed);
    }

    /* Even an explicit false value is parsed canonically. This prevents a
     * duplicate-key request from using the legacy first-match helper to
     * bypass the typed boundary. */
    if (has_context_manager_field && !use_context_manager) {
        ct_oai_request_t *validation =
            (ct_oai_request_t *)calloc(1, sizeof(*validation));
        char parse_error[128] = {0};
        if (!validation) {
            send_error(fd, 500, "Request allocation failed");
            srv->stats.n_errors++;
            return;
        }
        ct_oai_status_t ps = ct_oai_request_parse(body, strlen(body), validation,
                                                   parse_error, sizeof(parse_error));
        free(validation);
        if (ps != CT_OAI_OK) {
            send_error(fd, ps == CT_OAI_LIMIT ? 413 : 400,
                       parse_error[0] ? parse_error : "Invalid typed request");
            srv->stats.n_errors++;
            return;
        }
    }

    if (prompt_str[0] == '\0') {
        /* Try "messages" array — chat format: extract last "content" field */
        const char *msg = strstr(body, "\"content\"");
        if (msg) {
            msg += 9;
            while (*msg == ' ' || *msg == ':') msg++;
            if (*msg == '"') {
                msg++;
                size_t i = 0;
                while (*msg && *msg != '"' && i + 1 < sizeof(prompt_str))
                    prompt_str[i++] = *msg++;
                prompt_str[i] = '\0';
            }
        }
    }

    if (prompt_str[0] == '\0') {
        send_error(fd, 400, "Missing 'prompt' or 'messages'");
        srv->stats.n_errors++;
        return;
    }

    /* Try "input_ids": [id1, id2, ...] first (pre-tokenized BPE IDs from Python). */
    int32_t *tokens = NULL;
    size_t n_toks = 0;

    if (use_context_manager) {
        ct_oai_request_t *req = (ct_oai_request_t *)calloc(1, sizeof(*req));
        char parse_error[128] = {0};
        if (!req) {
            send_error(fd, 500, "Request allocation failed");
            srv->stats.n_errors++;
            return;
        }
        ct_oai_status_t ps = ct_oai_request_parse(body, strlen(body), req,
                                                   parse_error, sizeof(parse_error));
        if (ps != CT_OAI_OK || req->message_count == 0) {
            send_error(fd, ps == CT_OAI_LIMIT ? 413 : 400,
                       parse_error[0] ? parse_error : "Invalid typed messages");
            srv->stats.n_errors++;
            free(req);
            return;
        }
        ct_context_message_t canonical[CT_OAI_MAX_MESSAGES];
        for (size_t i = 0; i < req->message_count; i++) {
            canonical[i].role = req->messages[i].role;
            canonical[i].content = req->messages[i].content;
            canonical[i].name = req->messages[i].name;
            canonical[i].protected_content = req->messages[i].role == CT_MSG_TOOL;
        }
        ct_agent_profile_t profile;
        ct_agent_profile_default(&profile);
        profile.max_context = 4096;
        profile.reserve_output = req->max_tokens;
        if (!ct_agent_profile_validate(&profile, parse_error, sizeof(parse_error))) {
            send_error(fd, 400, parse_error);
            srv->stats.n_errors++;
            free(req);
            return;
        }
        ct_context_tokens_t built = {0};
        ct_context_budget_report_t budget = {0};
        ct_context_status_t cs = ct_context_build(srv->engine, &profile, canonical,
                                                   req->message_count, &built, &budget);
        if (cs != CT_CONTEXT_OK) {
            send_error(fd, cs == CT_CONTEXT_BUDGET_EXCEEDED ? 413 : 400,
                       "Context budget or tokenization failed");
            srv->stats.n_errors++;
            free(req);
            return;
        }
        tokens = built.tokens;
        n_toks = built.count;
        max_tokens = (int)req->max_tokens;
        do_stream = req->stream;
        free(req);
    }

    const char *iids_p = strstr(body, "\"input_ids\"");
    if (!tokens && iids_p) {
        iids_p = strchr(iids_p, '[');
        if (iids_p) {
            iids_p++;  /* skip '[' */
            /* Count IDs */
            size_t cap = 4096;
            tokens = (int32_t *)malloc(cap * sizeof(int32_t));
            if (tokens) {
                const char *p = iids_p;
                while (*p && *p != ']') {
                    while (*p == ' ' || *p == ',') p++;
                    if (*p == ']' || *p == '\0') break;
                    char *end;
                    long v = strtol(p, &end, 10);
                    if (end == p) break;
                    if (n_toks < cap) tokens[n_toks++] = (int32_t)v;
                    p = end;
                }
            }
        }
    }

    /* Fallback: byte tokenize the prompt text */
    if (!tokens || n_toks == 0) {
        if (tokens) { free(tokens); tokens = NULL; }
        n_toks = 0;
        tokens = ct_engine_tokenize(srv->engine, prompt_str, &n_toks);
    }

    if (!tokens || n_toks == 0) {
        send_error(fd, 500, "Tokenization failed");
        srv->stats.n_errors++;
        return;
    }

    srv->stats.n_completions++;

    if (do_stream) {
        /* SSE streaming response */
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "\r\n";
        if(!send_all(fd,sse_hdr,strlen(sse_hdr))){ct_engine_free_tokens(tokens);return;}
        stream_ctx_t ctx = {0};
        ctx.fd = fd;
        ctx.model_id = "cautreo-local";
        ctx.engine = srv->engine;
        ctx.prompt_tokens=n_toks;ctx.chat=chat;
        ctx.idx = 0;
        bool streamed=ct_engine_generate_stream(srv->engine, tokens, n_toks,
                                   (uint32_t)max_tokens, 0.0f,
                                   stream_callback, &ctx);
        if(streamed)streamed=stream_finish(&ctx);
        free(ctx.tokens);free(ctx.decoded);
        if(!streamed)srv->stats.n_errors++;
    } else {
        /* Non-streaming: use streaming generation internally to detect
         * client disconnect early. Collect tokens, send response at end. */
        stream_ctx_t ctx = {0};
        ctx.fd = fd;
        ctx.model_id = "cautreo-local";
        ctx.engine = srv->engine;
        ctx.prompt_tokens = n_toks;
        ctx.chat = chat;
        ctx.idx = 0;

        /* Use streaming generation so callback can detect disconnect */
        bool gen_ok = ct_engine_generate_stream(srv->engine, tokens, n_toks,
                                    (uint32_t)max_tokens, 0.0f,
                                    stream_callback, &ctx);

        if (!gen_ok || !client_alive) {
            srv->stats.n_errors++;
            free(ctx.tokens); free(ctx.decoded);
            ct_engine_free_tokens(tokens);
            return;
        }

        /* Detokenize collected tokens */
        char *text = NULL;
        bool invalid_output = false;
        if (ctx.count > 0 && ctx.tokens) {
            text = ct_engine_detokenize(srv->engine, ctx.tokens, ctx.count);
            size_t bytes = text ? strlen(text) : 0, stable = 0;
            if (text && (!utf8_prefix(text, bytes, &stable) || stable != bytes)) {
                ct_engine_free_string(text); text = NULL; invalid_output = true;
            }
        }
        if (invalid_output) {
            send_error(fd, 500, "Model produced invalid UTF-8");
            srv->stats.n_errors++;
            free(ctx.tokens); free(ctx.decoded);
            ct_engine_free_tokens(tokens);
            return;
        }
        if (!text) {
            text = (char *)malloc(64);
            if (text) snprintf(text, 64, "[generated %zu tokens]", ctx.count);
        }

        /* Build OpenAI-compatible JSON response */
        size_t text_len = text ? strlen(text) : 0;
        char *out_buf = (char *)malloc(text_len + 512);
        if (out_buf && text) {
            char *esc = text_len <= (SIZE_MAX-8)/6 ? (char *)malloc(text_len * 6 + 8) : NULL;
            if (esc) {
                size_t ei = 0;
                for (size_t ti = 0; ti < text_len && ei + 8 < text_len * 6 + 8; ti++) {
                    unsigned char c = (unsigned char)text[ti];
                    if      (c == '"')  { esc[ei++]='\\'; esc[ei++]='"'; }
                    else if (c == '\\') { esc[ei++]='\\'; esc[ei++]='\\'; }
                    else if (c == '\n') { esc[ei++]='\\'; esc[ei++]='n'; }
                    else if (c == '\r') { esc[ei++]='\\'; esc[ei++]='r'; }
                    else if (c == '\t') { esc[ei++]='\\'; esc[ei++]='t'; }
                    else if (c < 0x20)  { ei += (size_t)snprintf(esc+ei, 8, "\\u%04x", c); }
                    else                { esc[ei++] = (char)c; }
                }
                esc[ei] = '\0';
                snprintf(out_buf, text_len + 512,
                    "{\"id\":\"cautreo-resp\",\"object\":\"chat.completion\","
                    "\"model\":\"cautreo-local\","
                    "\"choices\":[{\"index\":0,"
                    "\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                    "\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,"
                    "\"total_tokens\":%zu}}",
                    esc, n_toks, ctx.count, n_toks + ctx.count);
                free(esc);
            } else {
                snprintf(out_buf, 256, "{\"error\":{\"message\":\"OOM escaping\",\"code\":500}}");
            }
        } else {
            if (!out_buf) out_buf = (char *)malloc(256);
            if (out_buf) snprintf(out_buf, 256, "{\"error\":{\"message\":\"OOM\",\"code\":500}}");
        }

        if (out_buf) {
            send_json(fd, 200, out_buf);
            free(out_buf);
        }
        if (text) ct_engine_free_string(text);
        free(ctx.tokens); free(ctx.decoded);
    }
    ct_engine_free_tokens(tokens);
}

/* ---------------------------------------------------------------------------
 * Connection handler
 * ------------------------------------------------------------------------- */
static void handle_connection(ct_server_t *srv, ct_sock_t client) {
    char *rbuf = (char *)malloc(CT_RECV_BUF);
    if (!rbuf) { ct_sock_close(client); return; }

    size_t used=0,header_len=0,content_len=0;int framing=0;while(used<CT_RECV_BUF-1){int n=recv(client,rbuf+used,(int)(CT_RECV_BUF-1-used),0);if(n<=0){free(rbuf);ct_sock_close(client);return;}used+=(size_t)n;rbuf[used]=0;char*mark=strstr(rbuf,"\r\n\r\n");if(mark){header_len=(size_t)(mark-rbuf)+4;framing=header_content_length(rbuf,header_len,&content_len);break;}}
    if(!header_len){send_error(client,400,"Incomplete HTTP headers");free(rbuf);ct_sock_close(client);return;}

    srv->stats.n_requests++;

    char method[16] = {0}, path[256] = {0};parse_request(rbuf,method,path);bool post=!strcmp(method,"POST");if(framing<0||(post&&framing==0)){send_error(client,411,"A single valid Content-Length is required");free(rbuf);ct_sock_close(client);return;}if(content_len>CT_MAX_BODY||header_len+content_len>=CT_RECV_BUF){send_error(client,413,"Request body too large");free(rbuf);ct_sock_close(client);return;}while(used<header_len+content_len){int n=recv(client,rbuf+used,(int)(header_len+content_len-used),0);if(n<=0){free(rbuf);ct_sock_close(client);return;}used+=(size_t)n;}if(memchr(rbuf+header_len,0,content_len)){send_error(client,400,"NUL byte in request body");free(rbuf);ct_sock_close(client);return;}char body[CT_MAX_BODY+1];memcpy(body,rbuf+header_len,content_len);body[content_len]=0;

    if (srv->opts.verbose) {
        printf("[cautreo-server] %s %s\n", method, path);
    }

    if (strcmp(path, "/health") == 0) {
        handle_health(client, srv);
    } else if (strcmp(path, "/info") == 0) {
        char buf[512];
        snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"CAUTREO-C\","
            "\"model_loaded\":%s,\"requests\":%llu,\"errors\":%llu,"
            "\"completions\":%llu,\"ram_budget_gb\":8,"
            "\"ssd_streaming\":true,\"adapter_capabilities\":%llu,\"inference_mode\":\"%s\"}",
            ct_engine_is_loaded(srv->engine) ? "true" : "false",
            (unsigned long long)srv->stats.n_requests,
            (unsigned long long)srv->stats.n_errors,
            (unsigned long long)srv->stats.n_completions,
            (unsigned long long)ct_engine_adapter_capabilities(srv->engine),
            (ct_engine_adapter_capabilities(srv->engine)&CT_MODEL_ADAPTER_CAP_REMOTE_TEXT)?"remote_text":"native_or_legacy");
        send_json(client, 200, buf);
    } else if (strcmp(path, "/v1/models") == 0) {
        handle_models(client, srv);
    } else if (strcmp(path, "/v1/completions") == 0 ||
               strcmp(path, "/v1/chat/completions") == 0) {
        if (strcmp(method, "POST") != 0) {
            send_error(client, 400, "Method must be POST");
            srv->stats.n_errors++;
        } else {
            handle_completions(client, srv, body,!strcmp(path,"/v1/chat/completions"));
        }
    } else {
        send_error(client, 404, "Not found");
        srv->stats.n_errors++;
    }

    free(rbuf);
    ct_sock_close(client);
}

/* ---------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */
ct_server_t *ct_server_create(ct_engine_t *engine,
                               const ct_server_options_t *opts) {
    if (!engine) return NULL;
    ct_server_t *srv = (ct_server_t *)calloc(1, sizeof(ct_server_t));
    if (!srv) return NULL;
    srv->engine = engine;
    if (opts) {
        srv->opts = *opts;
    } else {
        srv->opts.port = 8080;
        srv->opts.host = "0.0.0.0";
        srv->opts.max_connections = 16;
        srv->opts.timeout_ms = 30000;
        srv->opts.verbose = true;
    }
    srv->listen_sock = CT_INVALID_SOCK;
    srv->running = 0;
    return srv;
}

void ct_server_destroy(ct_server_t *srv) {
    if (!srv) return;
    if (srv->listen_sock != CT_INVALID_SOCK) {
        ct_sock_close(srv->listen_sock);
    }
    platform_cleanup();
    free(srv);
}

bool ct_server_start(ct_server_t *srv) {
    if (!srv) return false;
    if (!platform_init()) {
        fprintf(stderr, "[cautreo-server] socket init failed\n");
        return false;
    }
    srv->listen_sock = create_listen_socket(srv->opts.host, srv->opts.port);
    if (srv->listen_sock == CT_INVALID_SOCK) {
        fprintf(stderr, "[cautreo-server] bind failed on port %u\n", srv->opts.port);
        return false;
    }
    srv->running = 1;
    printf("[cautreo-server] listening on %s:%u\n",
           srv->opts.host ? srv->opts.host : "0.0.0.0",
           srv->opts.port);
    printf("[cautreo-server] endpoints: /health  /v1/models  /v1/completions  /v1/chat/completions\n");

    while (srv->running) {
        struct sockaddr_in client_addr;
#ifdef _WIN32
        int addr_len = sizeof(client_addr);
#else
        socklen_t addr_len = sizeof(client_addr);
#endif
        ct_sock_t client = accept(srv->listen_sock,
                                   (struct sockaddr *)&client_addr,
                                   &addr_len);
        if (client == CT_INVALID_SOCK) {
            if (srv->running) {
                fprintf(stderr, "[cautreo-server] accept error\n");
            }
            break;
        }
        set_client_timeout(client,srv->opts.timeout_ms?srv->opts.timeout_ms:30000);
        handle_connection(srv, client);
    }
    return true;
}

void ct_server_stop(ct_server_t *srv) {
    if (!srv) return;
    srv->running = 0;
    if (srv->listen_sock != CT_INVALID_SOCK) {
        ct_sock_close(srv->listen_sock);
        srv->listen_sock = CT_INVALID_SOCK;
    }
}

bool ct_server_is_running(const ct_server_t *srv) {
    return srv && srv->running;
}

ct_server_stats_t ct_server_get_stats(const ct_server_t *srv) {
    ct_server_stats_t zero = {0};
    return srv ? srv->stats : zero;
}
