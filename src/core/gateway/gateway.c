/*
 * gateway.c — Executor Gateway implementation
 * gemma4:e4b via llama.cpp HTTP API + code runner + Z3 + retrieval.
 */

#include "gateway/gateway.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#define close_sock closesocket
typedef SOCKET sock_t;
#else
#include <sys/socket.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>
#define close_sock close
typedef int sock_t;
#endif

struct executor_gateway {
    char  *llama_endpoint;  /* e.g. "http://127.0.0.1:18080" */
    double default_timeout_ms;
};

/* Parse "http://host:port" into host and port */
static bool parse_url(const char *url, char *host, size_t host_len, uint16_t *port) {
    if (!url) return false;
    const char *p = url;
    if (strncmp(p, "http://", 7) == 0) p += 7;
    else if (strncmp(p, "https://", 8) == 0) return false; /* no TLS */
    const char *colon = strchr(p, ':');
    const char *slash = strchr(p, '/');
    if (colon) {
        size_t hlen = (size_t)(colon - p);
        if (hlen >= host_len) hlen = host_len - 1;
        memcpy(host, p, hlen);
        host[hlen] = '\0';
        *port = (uint16_t)atoi(colon + 1);
    } else {
        size_t hlen = slash ? (size_t)(slash - p) : strlen(p);
        if (hlen >= host_len) hlen = host_len - 1;
        memcpy(host, p, hlen);
        host[hlen] = '\0';
        *port = 80;
    }
    return true;
}

/* Send HTTP POST and receive response body. Returns malloc'd string or NULL. */
static char *http_post_json(const char *host, uint16_t port,
                            const char *path, const char *json_body,
                            double timeout_sec) {
    (void)timeout_sec;
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char port_str[8];
    snprintf(port_str, sizeof(port_str), "%u", port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) return NULL;

    sock_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s < 0) { freeaddrinfo(res); return NULL; }

    if (connect(s, res->ai_addr, (int)res->ai_addrlen) < 0) {
        close_sock(s); freeaddrinfo(res); return NULL;
    }
    freeaddrinfo(res);

    /* Build HTTP request */
    char header[1024];
    int hlen = snprintf(header, sizeof(header),
        "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
        path, host, strlen(json_body));

    send(s, header, hlen, 0);
    send(s, json_body, (int)strlen(json_body), 0);

    /* Read response */
    size_t cap = 4096, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close_sock(s); return NULL; }
    int n;
    while ((n = recv(s, buf + len, (int)(cap - len - 1), 0)) > 0) {
        len += (size_t)n;
        if (len + 1 >= cap) { cap *= 2; buf = realloc(buf, cap); }
    }
    buf[len] = '\0';
    close_sock(s);

    /* Extract body after \r\n\r\n */
    char *body = strstr(buf, "\r\n\r\n");
    if (!body) { free(buf); return NULL; }
    body += 4;

    /* If chunked, skip chunk sizes */
    if (strstr(buf, "Transfer-Encoding: chunked")) {
        char *decoded = malloc(len);
        size_t dlen = 0;
        char *p = body;
        while (*p) {
            unsigned long chunk_size = strtoul(p, &p, 16);
            if (chunk_size == 0) break;
            if (*p == '\r') p++;
            if (*p == '\n') p++;
            memcpy(decoded + dlen, p, chunk_size);
            dlen += chunk_size;
            p += chunk_size;
            if (*p == '\r') p++;
            if (*p == '\n') p++;
        }
        decoded[dlen] = '\0';
        free(buf);
        return decoded;
    }

    /* Duplicate body (overlaps with header in buf) */
    char *result = strdup(body);
    free(buf);
    return result;
}

/* Simple JSON value extractor (no external dependency) */
static bool json_extract_string(const char *json, const char *key,
                                char *out, size_t out_len) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *p = strstr(json, pattern);
    if (!p) return false;
    p = strchr(p + strlen(pattern), ':');
    if (!p) return false;
    p++;
    while (*p == ' ') p++;
    if (*p == '"') {
        p++;
        const char *end = strchr(p, '"');
        if (!end) return false;
        size_t len = (size_t)(end - p);
        if (len >= out_len) len = out_len - 1;
        memcpy(out, p, len);
        out[len] = '\0';
        return true;
    }
    return false;
}

executor_gateway_t *gateway_create(const char *llama_endpoint) {
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    executor_gateway_t *gw = calloc(1, sizeof(executor_gateway_t));
    if (!gw) return NULL;
    gw->llama_endpoint = strdup(llama_endpoint ? llama_endpoint : "http://127.0.0.1:18080/v1");
    gw->default_timeout_ms = 30000.0;
    return gw;
}

void gateway_destroy(executor_gateway_t *gw) {
    if (!gw) return;
    free(gw->llama_endpoint);
    free(gw);
}

bool gateway_set_endpoint(executor_gateway_t *gw, const char *endpoint) {
    if (!gw || !endpoint) return false;
    free(gw->llama_endpoint);
    gw->llama_endpoint = strdup(endpoint);
    return true;
}

bool gateway_health_check(const executor_gateway_t *gw) {
    if (!gw || !gw->llama_endpoint) return false;
    char host[256]; uint16_t port;
    if (!parse_url(gw->llama_endpoint, host, sizeof(host), &port)) return false;
    /* Try real health check; if server unreachable, report unhealthy */
    char *resp = http_post_json(host, port, "/health", "", 2.0);
    if (!resp) return false;
    bool ok = strstr(resp, "200") != NULL || strstr(resp, "ok") != NULL;
    free(resp);
    return ok;
}

/* ---- gemma4:e4b call ---- */
evidence_packet_t *gateway_call_gemma4(executor_gateway_t *gw,
                                     const char *prompt,
                                     const char *schema,
                                     waste_id_t hypothesis_id) {
    if (!gw || !prompt) return NULL;
    (void)schema;

    evidence_packet_t *ev = calloc(1, sizeof(evidence_packet_t));
    if (!ev) return NULL;

    ev->id = (waste_id_t)(uintptr_t)ev;
    ev->hypothesis_id = hypothesis_id;
    ev->method = strdup("gemma4:e4b");

    /* Build JSON request for llama.cpp /v1/completions */
    size_t body_len = strlen(prompt) + 256;
    char *body = malloc(body_len);
    if (body) {
        snprintf(body, body_len,
            "{\"prompt\":\"%s\",\"n_predict\":512,\"temperature\":0.7}", prompt);

        char host[256]; uint16_t port;
        if (parse_url(gw->llama_endpoint, host, sizeof(host), &port)) {
            char *resp = http_post_json(host, port, "/v1/completions", body, 30.0);
            if (resp) {
                char content[2048] = {0};
                if (json_extract_string(resp, "content", content, sizeof(content))) {
                    ev->observations = strdup(content);
                } else {
                    ev->observations = strdup(resp);
                }
                ev->decision = EV_ACCEPT;
                ev->strength = 0.7;
                ev->reliability = 0.7;
                free(resp);
            } else {
                ev->observations = strdup(prompt);
                ev->decision = EV_REJECT;
                ev->strength = 0.1;
                ev->reliability = 0.1;
            }
        } else {
            ev->observations = strdup(prompt);
            ev->decision = EV_REJECT;
            ev->strength = 0.1;
            ev->reliability = 0.1;
        }
        free(body);
    } else {
        ev->observations = strdup(prompt);
        ev->decision = EV_REJECT;
        ev->strength = 0.0;
        ev->reliability = 0.0;
    }

    ev->independence_group = 1;
    ev->reproducible = true;
    return ev;
}

/* ---- Code runner ---- */
evidence_packet_t *gateway_run_code(executor_gateway_t *gw,
                                  const char *code,
                                  const char *test_input,
                                  waste_id_t hypothesis_id) {
    if (!gw || !code) return NULL;

    evidence_packet_t *ev = calloc(1, sizeof(evidence_packet_t));
    if (!ev) return NULL;

    ev->id = (waste_id_t)(uintptr_t)ev;
    ev->hypothesis_id = hypothesis_id;
    ev->method = strdup("code_runner");
    ev->observations = strdup(code);

    /* Write code to temp file, compile, run, capture output */
    char tmp_path[256];
#ifdef _WIN32
    snprintf(tmp_path, sizeof(tmp_path), "%s\\cautreo_code_tmp.c", getenv("TEMP") ? getenv("TEMP") : ".");
#else
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/cautreo_code_tmp.c");
#endif
    FILE *f = fopen(tmp_path, "w");
    if (f) {
        fprintf(f, "%s", code);
        fclose(f);

        char cmd[512];
#ifdef _WIN32
        snprintf(cmd, sizeof(cmd), "gcc -O2 -std=c11 -o cautreo_code_tmp.exe %s 2>&1 && cautreo_code_tmp.exe %s 2>&1",
                 tmp_path, test_input ? test_input : "");
#else
        snprintf(cmd, sizeof(cmd), "gcc -O2 -std=c11 -o /tmp/cautreo_code_tmp %s 2>&1 && /tmp/cautreo_code_tmp %s 2>&1",
                 tmp_path, test_input ? test_input : "");
#endif
        FILE *pipe = popen(cmd, "r");
        if (pipe) {
            char output[4096] = {0};
            size_t olen = fread(output, 1, sizeof(output) - 1, pipe);
            output[olen] = '\0';
            int ret = pclose(pipe);

            free(ev->observations);
            ev->observations = strdup(output);
            ev->decision = (ret == 0) ? EV_ACCEPT : EV_REJECT;
            ev->strength = (ret == 0) ? 0.8 : 0.2;
            ev->reliability = (ret == 0) ? 0.9 : 0.3;
        } else {
            ev->decision = EV_REJECT;
            ev->strength = 0.1;
            ev->reliability = 0.1;
        }
        remove(tmp_path);
    } else {
        ev->decision = EV_REJECT;
        ev->strength = 0.0;
        ev->reliability = 0.0;
    }

    ev->independence_group = 2;
    ev->reproducible = true;
    return ev;
}

/* ---- Z3 ---- */
evidence_packet_t *gateway_call_z3(executor_gateway_t *gw,
                                 const char *smt2_formula,
                                 waste_id_t hypothesis_id) {
    if (!gw || !smt2_formula) return NULL;

    evidence_packet_t *ev = calloc(1, sizeof(evidence_packet_t));
    if (!ev) return NULL;

    ev->id = (waste_id_t)(uintptr_t)ev;
    ev->hypothesis_id = hypothesis_id;
    ev->method = strdup("z3_solver");
    ev->observations = strdup(smt2_formula);

    /* Write SMT2 formula to temp file, call z3, parse result */
    char tmp_path[256];
#ifdef _WIN32
    snprintf(tmp_path, sizeof(tmp_path), "%s\\cautreo_z3_tmp.smt2", getenv("TEMP") ? getenv("TEMP") : ".");
#else
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/cautreo_z3_tmp.smt2");
#endif
    FILE *f = fopen(tmp_path, "w");
    if (f) {
        fprintf(f, "%s\n(check-sat)\n", smt2_formula);
        fclose(f);

        char cmd[512];
        snprintf(cmd, sizeof(cmd), "z3 %s 2>&1", tmp_path);
        FILE *pipe = popen(cmd, "r");
        if (pipe) {
            char output[4096] = {0};
            size_t olen = fread(output, 1, sizeof(output) - 1, pipe);
            output[olen] = '\0';
            pclose(pipe);

            free(ev->observations);
            ev->observations = strdup(output);

            if (strstr(output, "sat")) {
                ev->decision = EV_ACCEPT;
                ev->strength = 0.95;
                ev->reliability = 0.95;
            } else if (strstr(output, "unsat")) {
                ev->decision = EV_REJECT;
                ev->strength = 0.95;
                ev->reliability = 0.95;
            } else {
                ev->decision = EV_REJECT;
                ev->strength = 0.3;
                ev->reliability = 0.3;
            }
        } else {
            ev->decision = EV_REJECT;
            ev->strength = 0.1;
            ev->reliability = 0.1;
        }
        remove(tmp_path);
    } else {
        ev->decision = EV_REJECT;
        ev->strength = 0.0;
        ev->reliability = 0.0;
    }

    ev->independence_group = 3;
    ev->reproducible = true;
    return ev;
}

/* ---- Retrieval (keyword-based fallback) ---- */
evidence_packet_t *gateway_retrieve(executor_gateway_t *gw,
                                  const char *query,
                                  size_t top_k,
                                  waste_id_t hypothesis_id) {
    if (!gw || !query) return NULL;

    evidence_packet_t *ev = calloc(1, sizeof(evidence_packet_t));
    if (!ev) return NULL;

    ev->id = (waste_id_t)(uintptr_t)ev;
    ev->hypothesis_id = hypothesis_id;
    ev->method = strdup("retrieval");
    (void)top_k;

    /* Use grep-like keyword search on local files as a basic retrieval */
    char cmd[512];
#ifdef _WIN32
    snprintf(cmd, sizeof(cmd), "findstr /S /I /N \"%s\" *.c *.h *.md 2>nul", query);
#else
    snprintf(cmd, sizeof(cmd), "grep -rn -i \"%s\" --include='*.c' --include='*.h' --include='*.md' . 2>/dev/null | head -20", query);
#endif
    FILE *pipe = popen(cmd, "r");
    if (pipe) {
        char output[4096] = {0};
        size_t olen = fread(output, 1, sizeof(output) - 1, pipe);
        output[olen] = '\0';
        pclose(pipe);

        if (olen > 0) {
            ev->observations = strdup(output);
            ev->decision = EV_ACCEPT;
            ev->strength = 0.6;
            ev->reliability = 0.5;
        } else {
            ev->observations = strdup(query);
            ev->decision = EV_REJECT;
            ev->strength = 0.2;
            ev->reliability = 0.2;
        }
    } else {
        ev->observations = strdup(query);
        ev->decision = EV_REJECT;
        ev->strength = 0.1;
        ev->reliability = 0.1;
    }

    ev->independence_group = 4;
    ev->reproducible = false;
    return ev;
}

/* ---- Generic execute ---- */
evidence_packet_t *gateway_execute(executor_gateway_t *gw,
                                 const executor_contract_t *contract,
                                 executor_type_t type) {
    if (!gw || !contract) return NULL;

    switch (type) {
        case EXEC_GEMMA4:
            return gateway_call_gemma4(gw, contract->objective, contract->return_schema,
                                     contract->hypothesis_id);
        case EXEC_CODE_RUNNER:
            return gateway_run_code(gw, contract->objective, NULL, contract->hypothesis_id);
        case EXEC_Z3:
            return gateway_call_z3(gw, contract->objective, contract->hypothesis_id);
        case EXEC_RETRIEVAL:
            return gateway_retrieve(gw, contract->objective, 5, contract->hypothesis_id);
        default:
            return NULL;
    }
}