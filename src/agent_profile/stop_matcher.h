#ifndef CAUTREO_STOP_MATCHER_H
#define CAUTREO_STOP_MATCHER_H
#include "agent_profile/agent_profile.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { char pending[CT_PROFILE_STOP_MAX]; size_t pending_len; char stops[CT_PROFILE_MAX_STOPS][CT_PROFILE_STOP_MAX]; size_t stop_count,max_stop; bool stopped; } ct_stop_matcher_t;
bool ct_stop_matcher_init(ct_stop_matcher_t *m,const ct_agent_profile_t *profile);
bool ct_stop_matcher_push(ct_stop_matcher_t *m,const char *chunk,size_t chunk_len,char *emit,size_t emit_cap,size_t *emit_len,bool *stopped);
bool ct_stop_matcher_flush(ct_stop_matcher_t *m,char *emit,size_t emit_cap,size_t *emit_len);
#ifdef __cplusplus
}
#endif
#endif
