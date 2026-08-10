/*
 * preference.c — WP7 User Preference Modes (CAUTREO v2)
 */

#include "preference/preference.h"

/* ── Preset table ────────────────────────────────────────────────────── */
/* QUALITY:      max precision (FP32→FP16 tier 4), large ctx, deep verify */
/* BALANCED:     Q8 level 2, 1.0× ctx, moderate prefetch, standard verif */
/* SPEED:        Q4 level 2, 0.5× ctx, aggressive prefetch, shallow verif*/
/* LOW_RAM:      Q2 level 1, 0.25× ctx, no prefetch, skip verification   */
/* LOW_POWER:    Q4 level 2, 0.75× ctx, conservative prefetch, shallow   */
/* LONG_RUNNING: Q4 level 2, 1.5× ctx, conservative prefetch, standard  */
/* PRIVACY_FIRST:Q8 level 2, 1.0× ctx, no prefetch, deep verification   */

static const ct_pref_config_t s_presets[CT_PREF_MODE_COUNT] = {
    /* CT_PREF_QUALITY */
    { .max_precision_level    = 4,   /* FP32 tier */
      .context_multiplier     = 2.0f,
      .prefetch_aggressiveness= 2,
      .verification_depth     = 3,
      .max_ram_ratio          = 0.85f },
    /* CT_PREF_BALANCED */
    { .max_precision_level    = 2,   /* Q8 tier */
      .context_multiplier     = 1.0f,
      .prefetch_aggressiveness= 2,
      .verification_depth     = 2,
      .max_ram_ratio          = 0.60f },
    /* CT_PREF_SPEED */
    { .max_precision_level    = 2,   /* Q4 tier */
      .context_multiplier     = 0.5f,
      .prefetch_aggressiveness= 3,
      .verification_depth     = 1,
      .max_ram_ratio          = 0.40f },
    /* CT_PREF_LOW_RAM */
    { .max_precision_level    = 1,   /* Q2 tier — minimal */
      .context_multiplier     = 0.25f,
      .prefetch_aggressiveness= 0,
      .verification_depth     = 0,
      .max_ram_ratio          = 0.25f },
    /* CT_PREF_LOW_POWER */
    { .max_precision_level    = 2,   /* Q4 tier */
      .context_multiplier     = 0.75f,
      .prefetch_aggressiveness= 1,
      .verification_depth     = 1,
      .max_ram_ratio          = 0.45f },
    /* CT_PREF_LONG_RUNNING */
    { .max_precision_level    = 2,   /* Q4 tier */
      .context_multiplier     = 1.5f,
      .prefetch_aggressiveness= 1,
      .verification_depth     = 2,
      .max_ram_ratio          = 0.55f },
    /* CT_PREF_PRIVACY_FIRST */
    { .max_precision_level    = 2,   /* Q8 tier — no remote calls */
      .context_multiplier     = 1.0f,
      .prefetch_aggressiveness= 0,
      .verification_depth     = 3,
      .max_ram_ratio          = 0.60f },
};

static const char *s_mode_names[CT_PREF_MODE_COUNT] = {
    "QUALITY", "BALANCED", "SPEED", "LOW_RAM",
    "LOW_POWER", "LONG_RUNNING", "PRIVACY_FIRST",
};

/* ── Implementation ──────────────────────────────────────────────────── */

const ct_pref_config_t *ct_pref_get_config(ct_pref_mode_t mode) {
    if ((unsigned)mode >= CT_PREF_MODE_COUNT) return NULL;
    return &s_presets[mode];
}

bool ct_pref_apply(ct_pref_mode_t mode, ct_pref_config_t *out) {
    if (!out) return false;
    const ct_pref_config_t *src = ct_pref_get_config(mode);
    if (!src) return false;
    *out = *src;
    return true;
}

const char *ct_pref_mode_name(ct_pref_mode_t mode) {
    if ((unsigned)mode >= CT_PREF_MODE_COUNT) return "UNKNOWN";
    return s_mode_names[mode];
}

bool ct_pref_config_validate(const ct_pref_config_t *cfg) {
    if (!cfg) return false;
    if (cfg->max_precision_level == 0 || cfg->max_precision_level > 4)
        return false;
    if (cfg->context_multiplier < 0.1f || cfg->context_multiplier > 8.0f)
        return false;
    if (cfg->prefetch_aggressiveness > 3)
        return false;
    if (cfg->verification_depth > 3)
        return false;
    if (cfg->max_ram_ratio < 0.05f || cfg->max_ram_ratio > 1.0f)
        return false;
    return true;
}
