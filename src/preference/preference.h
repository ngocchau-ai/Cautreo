#ifndef CT_PREFERENCE_H
#define CT_PREFERENCE_H

/*
 * preference.h — WP7 User Preference Modes (CAUTREO v2)
 *
 * Maps user-facing "preference mode" to internal engine parameters:
 *   precision level, context multiplier, prefetch aggressiveness,
 *   verification depth, and RAM budget ratio.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Preference modes ────────────────────────────────────────────────── */

typedef enum {
    CT_PREF_QUALITY      = 0,  /* Max precision, high RAM usage            */
    CT_PREF_BALANCED     = 1,  /* Default trade-off                        */
    CT_PREF_SPEED        = 2,  /* Aggressive quant, small context window   */
    CT_PREF_LOW_RAM      = 3,  /* Minimal resident memory                  */
    CT_PREF_LOW_POWER    = 4,  /* Reduce compute for battery / thermals    */
    CT_PREF_LONG_RUNNING = 5,  /* Sustained throughput over burst latency  */
    CT_PREF_PRIVACY_FIRST= 6,  /* No remote calls, all local, extra checks */
} ct_pref_mode_t;

#define CT_PREF_MODE_COUNT 7

/* ── Config struct ───────────────────────────────────────────────────── */

typedef struct {
    uint32_t max_precision_level;    /* 0=Q1 … 4=FP32 (ct_quant_type_t + 1) */
    float    context_multiplier;     /* 0.25 – 4.0  (relative to base ctx)  */
    uint32_t prefetch_aggressiveness;/* 0=none, 1=conservative, 2=moderate,
                                          3=aggressive                       */
    uint32_t verification_depth;     /* 0=skip, 1=shallow, 2=standard,
                                          3=deep                             */
    float    max_ram_ratio;          /* 0.0 – 1.0  (fraction of system RAM)  */
} ct_pref_config_t;

/* ── API ─────────────────────────────────────────────────────────────── */

/* Return a read-only pointer to the canonical config for a mode.
 * Returns NULL for out-of-range mode values. */
const ct_pref_config_t *ct_pref_get_config(ct_pref_mode_t mode);

/* Fill *out with the canonical config for a mode.
 * Returns true on success, false on bad mode or NULL out. */
bool ct_pref_apply(ct_pref_mode_t mode, ct_pref_config_t *out);

/* Return a human-readable name for a mode (e.g. "QUALITY"). */
const char *ct_pref_mode_name(ct_pref_mode_t mode);

/* Validate that a config has sane field values.
 * Returns true if all fields are within expected bounds. */
bool ct_pref_config_validate(const ct_pref_config_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* CT_PREFERENCE_H */
