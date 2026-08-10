#include "agent_profile/agent_profile.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_error(char *out, size_t cap, const char *msg) {
    if (out && cap) snprintf(out, cap, "%s", msg);
}

static const char *find_value(const char *json, const char *key) {
    char needle[96];
    if (snprintf(needle, sizeof(needle), "\"%s\"", key) < 0) return NULL;
    const char *p = strstr(json, needle);
    if (!p) return NULL;
    p += strlen(needle);
    while (isspace((unsigned char)*p)) p++;
    if (*p++ != ':') return NULL;
    while (isspace((unsigned char)*p)) p++;
    return p;
}

static bool parse_string_at(const char *p, char *out, size_t cap) {
    if (!p || *p != '"' || cap == 0) return false;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        /* JSON forbids literal control bytes, but their escaped forms are valid. */
        if (c < 0x20) return false;
        if (c == '\\') {
            c = (unsigned char)*p++;
            if (!c) return false;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c != '\\' && c != '"' && c != '/') return false;
        }
        if (n + 1 >= cap) return false;
        out[n++] = (char)c;
    }
    if (*p != '"') return false;
    out[n] = '\0';
    return true;
}

static bool optional_string(const char *json, const char *key,
                            char *out, size_t cap, char *error, size_t error_cap) {
    const char *p = find_value(json, key);
    if (!p) return true;
    if (!parse_string_at(p, out, cap)) {
        char msg[128]; snprintf(msg, sizeof(msg), "invalid string field: %s", key);
        set_error(error, error_cap, msg); return false;
    }
    return true;
}

static bool optional_u32(const char *json, const char *key, uint32_t *out,
                         char *error, size_t error_cap) {
    const char *p = find_value(json, key);
    if (!p) return true;
    if (*p == '-' || !isdigit((unsigned char)*p)) {
        set_error(error, error_cap, "invalid non-negative integer"); return false;
    }
    char *end = NULL;
    unsigned long v = strtoul(p, &end, 10);
    if (end == p || v > UINT32_MAX) {
        set_error(error, error_cap, "integer out of range"); return false;
    }
    *out = (uint32_t)v;
    return true;
}

void ct_agent_profile_default(ct_agent_profile_t *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    snprintf(p->id, sizeof(p->id), "legacy");
    snprintf(p->system_prefix, sizeof(p->system_prefix), "[system] ");
    snprintf(p->user_prefix, sizeof(p->user_prefix), "[user] ");
    snprintf(p->assistant_prefix, sizeof(p->assistant_prefix), "[assistant] ");
    snprintf(p->tool_prefix, sizeof(p->tool_prefix), "[tool] ");
    snprintf(p->message_suffix, sizeof(p->message_suffix), "\n");
    p->max_context = 4096;
    p->reserve_output = 256;
    p->memory_mode = CT_PROFILE_MEMORY_CORRELATIVE;
}

bool ct_agent_profile_validate(const ct_agent_profile_t *p, char *error, size_t cap) {
    if (!p) { set_error(error, cap, "profile is null"); return false; }
    if (!p->id[0]) { set_error(error, cap, "id is required"); return false; }
    if (!p->user_prefix[0] || !p->assistant_prefix[0]) {
        set_error(error, cap, "user and assistant prefixes are required"); return false;
    }
    if (p->max_context < 32 || p->reserve_output == 0 ||
        p->reserve_output >= p->max_context) {
        set_error(error, cap, "invalid context budget"); return false;
    }
    if (p->stop_count > CT_PROFILE_MAX_STOPS) {
        set_error(error, cap, "too many stop strings"); return false;
    }
    if (p->memory_mode < CT_PROFILE_MEMORY_NONE ||
        p->memory_mode > CT_PROFILE_MEMORY_CORRELATIVE) {
        set_error(error, cap, "invalid memory mode"); return false;
    }
    return true;
}

bool ct_agent_profile_parse_json(ct_agent_profile_t *p, const char *json,
                                 char *error, size_t cap) {
    if (!p || !json) { set_error(error, cap, "profile/json is null"); return false; }
    const char *begin = json;
    while (isspace((unsigned char)*begin)) begin++;
    const char *end_json = json + strlen(json);
    while (end_json > begin && isspace((unsigned char)end_json[-1])) end_json--;
    if (*begin != '{' || end_json == begin || end_json[-1] != '}') {
        set_error(error, cap, "profile must be a JSON object"); return false;
    }
    ct_agent_profile_t next;
    ct_agent_profile_default(&next);
    if (!optional_string(json, "id", next.id, sizeof(next.id), error, cap) ||
        !optional_string(json, "system_prefix", next.system_prefix, sizeof(next.system_prefix), error, cap) ||
        !optional_string(json, "user_prefix", next.user_prefix, sizeof(next.user_prefix), error, cap) ||
        !optional_string(json, "assistant_prefix", next.assistant_prefix, sizeof(next.assistant_prefix), error, cap) ||
        !optional_string(json, "tool_prefix", next.tool_prefix, sizeof(next.tool_prefix), error, cap) ||
        !optional_string(json, "message_suffix", next.message_suffix, sizeof(next.message_suffix), error, cap) ||
        !optional_u32(json, "max_context", &next.max_context, error, cap) ||
        !optional_u32(json, "reserve_output", &next.reserve_output, error, cap)) return false;

    const char *m = find_value(json, "memory_mode");
    if (m) {
        char mode[32];
        if (!parse_string_at(m, mode, sizeof(mode))) { set_error(error, cap, "invalid memory_mode"); return false; }
        if (!strcmp(mode, "none")) next.memory_mode = CT_PROFILE_MEMORY_NONE;
        else if (!strcmp(mode, "session")) next.memory_mode = CT_PROFILE_MEMORY_SESSION;
        else if (!strcmp(mode, "correlative")) next.memory_mode = CT_PROFILE_MEMORY_CORRELATIVE;
        else { set_error(error, cap, "unknown memory_mode"); return false; }
    }

    const char *s = find_value(json, "stop_strings");
    if (s) {
        if (*s++ != '[') { set_error(error, cap, "stop_strings must be an array"); return false; }
        next.stop_count = 0;
        for (;;) {
            while (isspace((unsigned char)*s) || *s == ',') s++;
            if (*s == ']') break;
            if (*s != '"' || next.stop_count >= CT_PROFILE_MAX_STOPS ||
                !parse_string_at(s, next.stop_strings[next.stop_count], CT_PROFILE_STOP_MAX)) {
                set_error(error, cap, "invalid stop_strings"); return false;
            }
            next.stop_count++;
            s++;
            while (*s && *s != '"') { if (*s == '\\' && s[1]) s++; s++; }
            if (*s != '"') { set_error(error, cap, "unterminated stop string"); return false; }
            s++;
        }
    }
    if (!ct_agent_profile_validate(&next, error, cap)) return false;
    *p = next;
    if (error && cap) error[0] = '\0';
    return true;
}

bool ct_agent_profile_load_file(ct_agent_profile_t *p, const char *path,
                                char *error, size_t cap) {
    if (!p || !path) { set_error(error, cap, "profile/path is null"); return false; }
    FILE *f = fopen(path, "rb");
    if (!f) { set_error(error, cap, "cannot open profile"); return false; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); set_error(error, cap, "cannot seek profile"); return false; }
    long size = ftell(f);
    if (size < 2 || size > 65536 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f); set_error(error, cap, "profile size invalid"); return false;
    }
    char *json = (char *)malloc((size_t)size + 1);
    if (!json) { fclose(f); set_error(error, cap, "out of memory"); return false; }
    size_t got = fread(json, 1, (size_t)size, f); fclose(f); json[got] = '\0';
    bool ok = got == (size_t)size && ct_agent_profile_parse_json(p, json, error, cap);
    if (got != (size_t)size) set_error(error, cap, "cannot read profile");
    free(json); return ok;
}

static const char *prefix_for(const ct_agent_profile_t *p, ct_profile_role_t role) {
    if (role == CT_PROFILE_ROLE_SYSTEM) return p->system_prefix;
    if (role == CT_PROFILE_ROLE_USER) return p->user_prefix;
    if (role == CT_PROFILE_ROLE_TOOL) return p->tool_prefix;
    return p->assistant_prefix;
}

static bool append(char *out, size_t cap, size_t *off, const char *s) {
    size_t n = strlen(s);
    if (*off >= cap || n > cap - *off - 1) return false;
    memcpy(out + *off, s, n); *off += n; out[*off] = '\0'; return true;
}

int ct_agent_profile_render(const ct_agent_profile_t *p,
                            const ct_profile_message_t *messages, size_t count,
                            bool append_assistant, char *out, size_t cap) {
    if (!p || !out || cap == 0 || (count && !messages) ||
        !ct_agent_profile_validate(p, NULL, 0)) return -1;
    out[0] = '\0'; size_t off = 0;
    for (size_t i = 0; i < count; i++) {
        if (!messages[i].content || messages[i].role > CT_PROFILE_ROLE_TOOL ||
            !append(out, cap, &off, prefix_for(p, messages[i].role)) ||
            !append(out, cap, &off, messages[i].content) ||
            !append(out, cap, &off, p->message_suffix)) return -1;
    }
    if (append_assistant) {
        char generation_prefix[CT_PROFILE_TEXT_MAX];
        snprintf(generation_prefix, sizeof(generation_prefix), "%s", p->assistant_prefix);
        size_t n = strlen(generation_prefix);
        while (n && generation_prefix[n - 1] == ' ') generation_prefix[--n] = '\0';
        if (!append(out, cap, &off, generation_prefix)) return -1;
    }
    return (int)off;
}
