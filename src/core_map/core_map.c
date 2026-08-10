/*
 * core_map.c — Bootstrap Core Map implementation
 *
 * Tạo bản đồ thô nhưng hữu ích về model + hardware + workload + task
 * ngay từ lần chạy đầu tiên.
 */

#include "core_map.h"
#include "../hal/hal.h"
#include "../telemetry/telemetry.h"
#include "../engine/engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#define PATH_SEP '\\'
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#define PATH_SEP '/'
#endif

/* ── Magic & Version ─────────────────────────────────────────────────── */

#define CT_CORE_MAP_MAGIC   "CTCMAP01"
#define CT_CORE_MAP_VERSION 1

/* ── Binary file header ──────────────────────────────────────────────── */

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t payload_size;
    uint32_t checksum;        /* FNV-1a của payload */
    uint32_t reserved;
} ct_core_map_file_header_t;

/* ── FNV-1a hash ─────────────────────────────────────────────────────── */

static uint32_t fnv1a(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 0x811c9dc5u;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 0x01000193u;
    }
    return h;
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

/* ── Model Core Map (từ model metadata) ──────────────────────────────── */

static void extract_model_map(ct_core_map_model_t *model, const char *model_path) {
    if (!model) return;

    /* Defaults */
    memset(model, 0, sizeof(*model));
    strncpy(model->architecture, "unknown", sizeof(model->architecture) - 1);
    strncpy(model->quantization, "unknown", sizeof(model->quantization) - 1);
    strncpy(model->tokenizer_type, "unknown", sizeof(model->tokenizer_type) - 1);

    if (!model_path) return;

    /* Parse GGUF metadata nếu có */
    /* TODO: Tích hợp với model_source để extract real metadata */
    /* Hiện tại: detect từ filename và file size */

    /* Lấy file size */
    FILE *f = fopen(model_path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fclose(f);
        if (size > 0) {
            model->model_size_bytes = (uint64_t)size;
            /* Ư�ớc tính params từ size (Q4_K_M ≈ 0.56 byte/param) */
            model->n_params = (uint64_t)(size / 0.56);
        }
    }

    /* Detect architecture từ filename */
    const char *fname = strrchr(model_path, PATH_SEP);
    if (!fname) fname = strrchr(model_path, '/');
    if (fname) fname++; else fname = model_path;

    if (strstr(fname, "deepseek") || strstr(fname, "DeepSeek")) {
        strncpy(model->architecture, "deepseek4", sizeof(model->architecture) - 1);
        model->is_moe = true;
    } else if (strstr(fname, "gemma") || strstr(fname, "Gemma")) {
        strncpy(model->architecture, "gemma4", sizeof(model->architecture) - 1);
    } else if (strstr(fname, "llama") || strstr(fname, "Llama")) {
        strncpy(model->architecture, "llama", sizeof(model->architecture) - 1);
    } else if (strstr(fname, "qwen") || strstr(fname, "Qwen")) {
        strncpy(model->architecture, "qwen", sizeof(model->architecture) - 1);
    }

    /* Detect quantization từ filename */
    if (strstr(fname, "Q4_K_M") || strstr(fname, "q4_k_m")) {
        strncpy(model->quantization, "Q4_K_M", sizeof(model->quantization) - 1);
    } else if (strstr(fname, "Q8_0") || strstr(fname, "q8_0")) {
        strncpy(model->quantization, "Q8_0", sizeof(model->quantization) - 1);
    } else if (strstr(fname, "FP16") || strstr(fname, "fp16")) {
        strncpy(model->quantization, "FP16", sizeof(model->quantization) - 1);
    } else if (strstr(fname, "MXFP4") || strstr(fname, "mxfp4")) {
        strncpy(model->quantization, "MXFP4", sizeof(model->quantization) - 1);
    }
}

/* ── Hardware Core Map (từ HAL) ──────────────────────────────────────── */

#ifndef CT_CORE_MAP_TESTING
static void extract_hardware_map(ct_core_map_hardware_t *hw) {
    if (!hw) return;

    memset(hw, 0, sizeof(*hw));

    const ct_hardware_scorecard_t *sc = ct_hal_detect();
    if (!sc) return;

    hw->cpu_cores_physical = sc->cpu_cores_physical;
    hw->cpu_cores_logical  = sc->cpu_cores_logical;
    hw->cpu_ghz           = sc->cpu_ghz;
    strncpy(hw->cpu_simd, ct_simd_name(sc->cpu_simd), sizeof(hw->cpu_simd) - 1);

    hw->ram_total_bytes  = sc->ram_total_bytes;
    hw->ram_avail_bytes  = sc->ram_avail_bytes;
    hw->ram_model_budget = sc->ram_model_budget;

    hw->gpu_present  = sc->gpu_present;
    strncpy(hw->gpu_type, ct_gpu_type_name(sc->gpu_type), sizeof(hw->gpu_type) - 1);
    hw->gpu_vram_bytes = sc->gpu_vram_bytes;

    strncpy(hw->ssd_type, ct_ssd_type_name(sc->ssd_type), sizeof(hw->ssd_type) - 1);
    hw->ssd_read_mbps = sc->ssd_read_mbps;
    hw->ssd_read_iops = sc->ssd_read_iops;

    strncpy(hw->suggested_strategy, ct_strategy_name(sc->suggested_strategy),
            sizeof(hw->suggested_strategy) - 1);
}
#endif /* CT_CORE_MAP_TESTING */

/* ── Workspace Fingerprint ───────────────────────────────────────────── */

/* Đếm file extensions để phát hiện ngôn ngữ chính */
typedef struct {
    const char *ext;
    ct_workload_type_t workload;
    const char *language;
} ext_mapping_t;

static const ext_mapping_t ext_mappings[] = {
    { ".c",   CT_WORKLOAD_SYSTEMS_CODING, "C" },
    { ".h",   CT_WORKLOAD_SYSTEMS_CODING, "C" },
    { ".rs",  CT_WORKLOAD_SYSTEMS_CODING, "Rust" },
    { ".go",  CT_WORKLOAD_SYSTEMS_CODING, "Go" },
    { ".cpp", CT_WORKLOAD_SYSTEMS_CODING, "C++" },
    { ".hpp", CT_WORKLOAD_SYSTEMS_CODING, "C++" },
    { ".zig", CT_WORKLOAD_SYSTEMS_CODING, "Zig" },
    { ".py",  CT_WORKLOAD_WEB_CODING, "Python" },
    { ".js",  CT_WORKLOAD_WEB_CODING, "JavaScript" },
    { ".ts",  CT_WORKLOAD_WEB_CODING, "TypeScript" },
    { ".jsx", CT_WORKLOAD_WEB_CODING, "JavaScript" },
    { ".tsx", CT_WORKLOAD_WEB_CODING, "TypeScript" },
    { ".html",CT_WORKLOAD_WEB_CODING, "HTML" },
    { ".css", CT_WORKLOAD_WEB_CODING, "CSS" },
    { ".java",CT_WORKLOAD_WEB_CODING, "Java" },
    { ".rb",  CT_WORKLOAD_WEB_CODING, "Ruby" },
    { ".md",  CT_WORKLOAD_RESEARCH, "Markdown" },
    { ".txt", CT_WORKLOAD_RESEARCH, "Text" },
    { ".pdf", CT_WORKLOAD_RESEARCH, "PDF" },
    { NULL,   CT_WORKLOAD_UNKNOWN, NULL }
};

/* Recursive directory scan (bounded) */
#define MAX_SCAN_FILES 10000
#define MAX_SCAN_DEPTH 5

typedef struct {
    uint32_t file_count;
    uint64_t total_size;
    uint32_t workload_counts[CT_WORKLOAD_COUNT];
    char     primary_language[32];
    uint32_t primary_language_count;
    bool     has_git;
} scan_result_t;

static const char *get_extension(const char *path) {
    const char *dot = strrchr(path, '.');
    return dot ? dot : "";
}

#ifdef _WIN32
static void scan_directory(const char *path, int depth, scan_result_t *result) {
    if (depth > MAX_SCAN_DEPTH || result->file_count >= MAX_SCAN_FILES) return;

    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*", path);

    WIN32_FIND_DATAA find_data;
    HANDLE hFind = FindFirstFileA(pattern, &find_data);
    if (hFind == INVALID_HANDLE_VALUE) return;

    do {
        if (strcmp(find_data.cFileName, ".") == 0 || strcmp(find_data.cFileName, "..") == 0)
            continue;

        char full_path[MAX_PATH];
        snprintf(full_path, sizeof(full_path), "%s\\%s", path, find_data.cFileName);

        if (find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            /* Check for .git */
            if (strcmp(find_data.cFileName, ".git") == 0) {
                result->has_git = true;
            }
            /* Skip hidden directories and common non-source dirs */
            if (find_data.cFileName[0] != '.' &&
                strcmp(find_data.cFileName, "node_modules") != 0 &&
                strcmp(find_data.cFileName, "build") != 0 &&
                strcmp(find_data.cFileName, "__pycache__") != 0 &&
                strcmp(find_data.cFileName, ".tmp") != 0) {
                scan_directory(full_path, depth + 1, result);
            }
        } else {
            result->file_count++;
            result->total_size += ((uint64_t)find_data.nFileSizeHigh << 32) | find_data.nFileSizeLow;

            /* Match extension */
            const char *ext = get_extension(find_data.cFileName);
            for (const ext_mapping_t *m = ext_mappings; m->ext; m++) {
                if (_stricmp(ext, m->ext) == 0) {
                    result->workload_counts[m->workload]++;
                    break;
                }
            }
        }
    } while (FindNextFileA(hFind, &find_data));

    FindClose(hFind);
}
#else
static void scan_directory(const char *path, int depth, scan_result_t *result) {
    if (depth > MAX_SCAN_DEPTH || result->file_count >= MAX_SCAN_FILES) return;

    DIR *dir = opendir(path);
    if (!dir) return;

    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
            continue;

        char full_path[4096];
        snprintf(full_path, sizeof(full_path), "%s/%s", path, entry->d_name);

        struct stat st;
        if (stat(full_path, &st) != 0) continue;

        if (S_ISDIR(st.st_mode)) {
            if (strcmp(entry->d_name, ".git") == 0) result->has_git = true;
            if (entry->d_name[0] != '.' &&
                strcmp(entry->d_name, "node_modules") != 0 &&
                strcmp(entry->d_name, "build") != 0 &&
                strcmp(entry->d_name, "__pycache__") != 0 &&
                strcmp(entry->d_name, ".tmp") != 0) {
                scan_directory(full_path, depth + 1, result);
            }
        } else if (S_ISREG(st.st_mode)) {
            result->file_count++;
            result->total_size += (uint64_t)st.st_size;

            const char *ext = get_extension(entry->d_name);
            for (const ext_mapping_t *m = ext_mappings; m->ext; m++) {
                if (strcasecmp(ext, m->ext) == 0) {
                    result->workload_counts[m->workload]++;
                    break;
                }
            }
        }
    }
    closedir(dir);
}
#endif

static void extract_workspace_map(ct_core_map_workspace_t *ws, const char *workspace_path) {
    if (!ws) return;

    memset(ws, 0, sizeof(*ws));
    strncpy(ws->primary_language, "unknown", sizeof(ws->primary_language) - 1);

    const char *path = workspace_path ? workspace_path : ".";

    scan_result_t scan = {0};
    scan_directory(path, 0, &scan);

    ws->file_count = scan.file_count;
    ws->total_size_bytes = scan.total_size;
    ws->is_repo_based = scan.has_git;

    /* Determine primary workload */
    ct_workload_type_t best = CT_WORKLOAD_UNKNOWN;
    uint32_t best_count = 0;
    for (int i = 0; i < CT_WORKLOAD_COUNT; i++) {
        if (scan.workload_counts[i] > best_count) {
            best_count = scan.workload_counts[i];
            best = (ct_workload_type_t)i;
        }
    }

    ws->primary_workload = best;

    /* Confidence dựa trên số file */
    if (scan.file_count > 100) {
        ws->workload_confidence = 0.8f;
    } else if (scan.file_count > 20) {
        ws->workload_confidence = 0.5f;
    } else if (scan.file_count > 5) {
        ws->workload_confidence = 0.3f;
    } else {
        ws->workload_confidence = 0.1f;
    }

    /* Detect primary language từ file extensions */
    /* TODO: Track per-extension counts in scan_result_t */
    /* For now: infer from workload */
    if (best == CT_WORKLOAD_SYSTEMS_CODING) {
        strncpy(ws->primary_language, "C", sizeof(ws->primary_language) - 1);
    } else if (best == CT_WORKLOAD_WEB_CODING) {
        strncpy(ws->primary_language, "Python", sizeof(ws->primary_language) - 1);
    }
}

/* ── Fingerprint ─────────────────────────────────────────────────────── */

uint64_t ct_core_map_fingerprint(
    const ct_core_map_model_t    *model,
    const ct_core_map_hardware_t *hardware,
    const ct_core_map_workspace_t *workspace
) {
    /* Combine hashes of all components */
    uint64_t h = 0xcbf29ce484222325ULL;

    if (model) {
        h ^= fnv1a_64(model->architecture, strlen(model->architecture));
        h *= 0x100000001b3ULL;
        h ^= fnv1a_64(&model->model_size_bytes, sizeof(model->model_size_bytes));
        h *= 0x100000001b3ULL;
    }

    if (hardware) {
        h ^= fnv1a_64(&hardware->ram_total_bytes, sizeof(hardware->ram_total_bytes));
        h *= 0x100000001b3ULL;
        h ^= fnv1a_64(&hardware->cpu_cores_logical, sizeof(hardware->cpu_cores_logical));
        h *= 0x100000001b3ULL;
    }

    if (workspace) {
        h ^= fnv1a_64(&workspace->primary_workload, sizeof(workspace->primary_workload));
        h *= 0x100000001b3ULL;
        h ^= fnv1a_64(&workspace->file_count, sizeof(workspace->file_count));
        h *= 0x100000001b3ULL;
    }

    return h;
}

/* ── Create / Destroy ────────────────────────────────────────────────── */

ct_bootstrap_core_map_t *ct_core_map_create(
    const char *model_path,
    const char *workspace_path,
    void       *engine
) {
    ct_bootstrap_core_map_t *map = calloc(1, sizeof(ct_bootstrap_core_map_t));
    if (!map) return NULL;

    /* 1. Extract model map */
    extract_model_map(&map->model, model_path);

    /* 2. Extract hardware map */
#ifdef CT_CORE_MAP_TESTING
    /* In testing mode, hardware is provided via create_from */
    memset(&map->hardware, 0, sizeof(map->hardware));
#else
    extract_hardware_map(&map->hardware);
#endif

    /* 3. Calibration (nếu có engine) */
    map->calibration.valid = false;
    map->calibration.n_samples = 0;
    if (engine) {
        /* Chạy 5 prompt ngắn để đo TTFT + tok/s */
        static const char *cal_prompts[] = {"Hello", "1+1=", "What is C?", "Test", "Go"};
        double total_tps = 0.0;
        double total_ttft = 0.0;
        uint32_t valid_samples = 0;
        for (int ci = 0; ci < 5; ci++) {
            size_t prompt_tok = 0;
            int32_t *tokens = ct_engine_tokenize(engine, cal_prompts[ci], &prompt_tok);
            if (!tokens || prompt_tok == 0) { free(tokens); continue; }
            ct_generation_t gen = {0};
            double t0 = ct_wall_time_seconds();
            if (ct_engine_generate(engine, tokens, prompt_tok, 8, 0.0f, &gen) && gen.n_tokens > 0) {
                double t1 = ct_wall_time_seconds();
                double elapsed = t1 - t0;
                if (elapsed > 0.001) {
                    total_ttft += elapsed * 1000.0; /* ms */
                    total_tps += (double)gen.n_tokens / elapsed;
                    valid_samples++;
                }
            }
            ct_engine_free_generation(&gen);
            ct_engine_free_tokens(tokens);
        }
        if (valid_samples > 0) {
            map->calibration.ttft_ms = total_ttft / valid_samples;
            map->calibration.tok_per_sec = total_tps / valid_samples;
            map->calibration.n_samples = valid_samples;
            map->calibration.valid = true;
        }
    }

    /* 4. Workspace fingerprint */
    extract_workspace_map(&map->workspace, workspace_path);

    /* 5. Compute fingerprint */
    map->fingerprint = ct_core_map_fingerprint(&map->model, &map->hardware, &map->workspace);

    /* 6. Timestamp */
    map->created_at_ms = (uint64_t)time(NULL) * 1000;

    /* 7. Validate */
    map->valid = (map->model.model_size_bytes > 0 &&
                  map->hardware.ram_total_bytes > 0);

    return map;
}

ct_bootstrap_core_map_t *ct_core_map_create_from(
    const ct_core_map_model_t      *model,
    const ct_core_map_hardware_t   *hardware,
    const ct_core_map_calibration_t *calibration,
    const ct_core_map_workspace_t  *workspace
) {
    if (!model || !hardware) return NULL;

    ct_bootstrap_core_map_t *map = calloc(1, sizeof(ct_bootstrap_core_map_t));
    if (!map) return NULL;

    if (model)      map->model      = *model;
    if (hardware)   map->hardware   = *hardware;
    if (calibration) map->calibration = *calibration;
    if (workspace)  map->workspace  = *workspace;

    map->fingerprint = ct_core_map_fingerprint(&map->model, &map->hardware, &map->workspace);
    map->created_at_ms = (uint64_t)time(NULL) * 1000;
    map->valid = true;

    return map;
}

void ct_core_map_destroy(ct_bootstrap_core_map_t *map) {
    free(map);
}

/* ── Persist / Load ──────────────────────────────────────────────────── */

int ct_core_map_save(const ct_bootstrap_core_map_t *map, const char *path) {
    if (!map || !path) return -1;

    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    /* Write header */
    ct_core_map_file_header_t header;
    memcpy(header.magic, CT_CORE_MAP_MAGIC, 8);
    header.version = CT_CORE_MAP_VERSION;
    header.payload_size = (uint32_t)sizeof(ct_bootstrap_core_map_t);
    header.checksum = fnv1a(map, sizeof(ct_bootstrap_core_map_t));
    header.reserved = 0;

    size_t written = 0;
    written += fwrite(&header, sizeof(header), 1, f);
    written += fwrite(map, sizeof(ct_bootstrap_core_map_t), 1, f);

    fclose(f);

    return (written == 2) ? 0 : -1;
}

ct_bootstrap_core_map_t *ct_core_map_load(const char *path) {
    if (!path) return NULL;

    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    /* Read header */
    ct_core_map_file_header_t header;
    if (fread(&header, sizeof(header), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    /* Validate magic */
    if (memcmp(header.magic, CT_CORE_MAP_MAGIC, 8) != 0) {
        fclose(f);
        return NULL;
    }

    /* Check version */
    if (header.version != CT_CORE_MAP_VERSION) {
        fclose(f);
        return NULL;
    }

    /* Read payload */
    ct_bootstrap_core_map_t *map = calloc(1, sizeof(ct_bootstrap_core_map_t));
    if (!map) {
        fclose(f);
        return NULL;
    }

    if (fread(map, sizeof(ct_bootstrap_core_map_t), 1, f) != 1) {
        free(map);
        fclose(f);
        return NULL;
    }

    fclose(f);

    /* Verify checksum */
    uint32_t checksum = fnv1a(map, sizeof(ct_bootstrap_core_map_t));
    if (checksum != header.checksum) {
        free(map);
        return NULL;
    }

    return map;
}

/* ── Utilities ───────────────────────────────────────────────────────── */

const char *ct_workload_type_name(ct_workload_type_t type) {
    switch (type) {
        case CT_WORKLOAD_SYSTEMS_CODING: return "systems_coding";
        case CT_WORKLOAD_WEB_CODING:     return "web_coding";
        case CT_WORKLOAD_RESEARCH:       return "research";
        case CT_WORKLOAD_GENERAL:        return "general";
        default:                         return "unknown";
    }
}

void ct_core_map_print(const ct_bootstrap_core_map_t *map) {
    if (!map) {
        printf("(null core map)\n");
        return;
    }

    printf("╔══════════════════════════════════════════════╗\n");
    printf("║          CAUTREO — Bootstrap Core Map       ║\n");
    printf("╠══════════════════════════════════════════════╣\n");

    printf("║ Model\n");
    printf("║   Architecture : %s\n", map->model.architecture);
    printf("║   MoE          : %s\n", map->model.is_moe ? "Yes" : "No");
    printf("║   Layers       : %u\n", map->model.n_layers);
    printf("║   Params       : %llu\n", (unsigned long long)map->model.n_params);
    printf("║   Size         : %.2f GB\n", (double)map->model.model_size_bytes / (1024.0*1024.0*1024.0));
    printf("║   Quantization : %s\n", map->model.quantization);
    printf("║   Context      : %u tokens\n", map->model.context_length);

    printf("║ Hardware\n");
    printf("║   CPU          : %u cores (%s)\n",
           map->hardware.cpu_cores_logical, map->hardware.cpu_simd);
    printf("║   RAM          : %.2f GB total / %.2f GB avail\n",
           (double)map->hardware.ram_total_bytes / (1024.0*1024.0*1024.0),
           (double)map->hardware.ram_avail_bytes / (1024.0*1024.0*1024.0));
    printf("║   GPU          : %s%s\n",
           map->hardware.gpu_present ? map->hardware.gpu_type : "None",
           map->hardware.gpu_present ? "" : "");
    printf("║   SSD          : %s (%.0f MB/s)\n",
           map->hardware.ssd_type, map->hardware.ssd_read_mbps);
    printf("║   Strategy     : %s\n", map->hardware.suggested_strategy);

    printf("║ Calibration\n");
    if (map->calibration.valid) {
        printf("║   TTFT         : %.1f ms\n", map->calibration.ttft_ms);
        printf("║   Decode       : %.1f tok/s\n", map->calibration.tok_per_sec);
        printf("║   RAM used     : %.2f MB\n", (double)map->calibration.ram_used_bytes / (1024.0*1024.0));
    } else {
        printf("║   (not calibrated)\n");
    }

    printf("║ Workspace\n");
    printf("║   Workload     : %s (confidence: %.0f%%)\n",
           ct_workload_type_name(map->workspace.primary_workload),
           map->workspace.workload_confidence * 100);
    printf("║   Language     : %s\n", map->workspace.primary_language);
    printf("║   Repo-based   : %s\n", map->workspace.is_repo_based ? "Yes" : "No");
    printf("║   Files        : %u\n", map->workspace.file_count);

    printf("║\n");
    printf("║ Fingerprint    : %016llx\n", (unsigned long long)map->fingerprint);
    printf("║ Valid          : %s\n", map->valid ? "Yes" : "No");
    printf("╚══════════════════════════════════════════════╝\n");
}
