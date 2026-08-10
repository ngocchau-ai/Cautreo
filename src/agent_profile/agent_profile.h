#ifndef CAUTREO_AGENT_PROFILE_H
#define CAUTREO_AGENT_PROFILE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CT_PROFILE_TEXT_MAX 128
#define CT_PROFILE_ID_MAX 64
#define CT_PROFILE_MAX_STOPS 8
#define CT_PROFILE_STOP_MAX 64

typedef enum {
    CT_PROFILE_MEMORY_NONE = 0,
    CT_PROFILE_MEMORY_SESSION,
    CT_PROFILE_MEMORY_CORRELATIVE
} ct_profile_memory_mode_t;

typedef enum {
    CT_PROFILE_ROLE_SYSTEM = 0,
    CT_PROFILE_ROLE_USER,
    CT_PROFILE_ROLE_ASSISTANT,
    CT_PROFILE_ROLE_TOOL
} ct_profile_role_t;

typedef struct {
    ct_profile_role_t role;
    const char       *content;
} ct_profile_message_t;

typedef struct {
    char id[CT_PROFILE_ID_MAX];
    char system_prefix[CT_PROFILE_TEXT_MAX];
    char user_prefix[CT_PROFILE_TEXT_MAX];
    char assistant_prefix[CT_PROFILE_TEXT_MAX];
    char tool_prefix[CT_PROFILE_TEXT_MAX];
    char message_suffix[CT_PROFILE_TEXT_MAX];
    char stop_strings[CT_PROFILE_MAX_STOPS][CT_PROFILE_STOP_MAX];
    size_t stop_count;
    uint32_t max_context;
    uint32_t reserve_output;
    ct_profile_memory_mode_t memory_mode;
} ct_agent_profile_t;

void ct_agent_profile_default(ct_agent_profile_t *profile);
bool ct_agent_profile_parse_json(ct_agent_profile_t *profile, const char *json,
                                 char *error, size_t error_cap);
bool ct_agent_profile_load_file(ct_agent_profile_t *profile, const char *path,
                                char *error, size_t error_cap);
bool ct_agent_profile_validate(const ct_agent_profile_t *profile,
                               char *error, size_t error_cap);

/* Returns bytes written (excluding NUL), or -1 on invalid input/truncation. */
int ct_agent_profile_render(const ct_agent_profile_t *profile,
                            const ct_profile_message_t *messages,
                            size_t message_count,
                            bool append_assistant_prefix,
                            char *output, size_t output_cap);

#ifdef __cplusplus
}
#endif
#endif
