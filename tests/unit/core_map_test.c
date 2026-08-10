/*
 * core_map_test.c — Unit tests for Bootstrap Core Map
 */

#include "../../src/core_map/core_map.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>

#define PASS(name) do { printf("  PASS %s\n", name); npass++; } while(0)
#define FAIL(name, msg) do { printf("  FAIL %s: %s\n", name, msg); nfail++; } while(0)

int main(void) {
    printf("=== Bootstrap Core Map Unit Tests ===\n\n");

    int npass = 0, nfail = 0;

    /* Test 1: Create from components */
    printf("[Test 1] Create from components\n");
    {
        ct_core_map_model_t model = {0};
        strncpy(model.architecture, "gemma4", sizeof(model.architecture) - 1);
        model.model_size_bytes = 8ULL * 1024 * 1024 * 1024; /* 8 GB */
        model.n_params = 8000000000ULL;
        model.n_layers = 42;
        model.is_moe = false;
        strncpy(model.quantization, "Q4_K_M", sizeof(model.quantization) - 1);

        ct_core_map_hardware_t hw = {0};
        hw.cpu_cores_physical = 6;
        hw.cpu_cores_logical = 12;
        strncpy(hw.cpu_simd, "AVX2", sizeof(hw.cpu_simd) - 1);
        hw.ram_total_bytes = 24ULL * 1024 * 1024 * 1024;
        hw.ram_avail_bytes = 16ULL * 1024 * 1024 * 1024;
        hw.ram_model_budget = 8ULL * 1024 * 1024 * 1024;

        ct_core_map_workspace_t ws = {0};
        ws.primary_workload = CT_WORKLOAD_SYSTEMS_CODING;
        ws.workload_confidence = 0.7f;
        strncpy(ws.primary_language, "C", sizeof(ws.primary_language) - 1);
        ws.is_repo_based = true;
        ws.file_count = 150;

        ct_bootstrap_core_map_t *map = ct_core_map_create_from(&model, &hw, NULL, &ws);
        assert(map != NULL);
        PASS("create returns non-NULL");

        assert(strcmp(map->model.architecture, "gemma4") == 0);
        PASS("architecture matches");

        assert(map->model.model_size_bytes == 8ULL * 1024 * 1024 * 1024);
        PASS("model size matches");

        assert(map->hardware.cpu_cores_logical == 12);
        PASS("cpu cores match");

        assert(map->workspace.primary_workload == CT_WORKLOAD_SYSTEMS_CODING);
        PASS("workload matches");

        assert(map->valid == true);
        PASS("valid is true");

        assert(map->fingerprint != 0);
        PASS("fingerprint is non-zero");

        ct_core_map_destroy(map);
    }

    /* Test 2: Fingerprint determinism */
    printf("\n[Test 2] Fingerprint determinism\n");
    {
        ct_core_map_model_t m1 = {0};
        strncpy(m1.architecture, "llama", sizeof(m1.architecture) - 1);
        m1.model_size_bytes = 4000000000ULL;

        ct_core_map_hardware_t h1 = {0};
        h1.ram_total_bytes = 16000000000ULL;
        h1.cpu_cores_logical = 8;

        ct_core_map_workspace_t w1 = {0};
        w1.primary_workload = CT_WORKLOAD_WEB_CODING;
        w1.file_count = 50;

        uint64_t fp1 = ct_core_map_fingerprint(&m1, &h1, &w1);
        uint64_t fp2 = ct_core_map_fingerprint(&m1, &h1, &w1);

        assert(fp1 == fp2);
        PASS("same inputs produce same fingerprint");

        /* Different model size → different fingerprint */
        m1.model_size_bytes = 8000000000ULL;
        uint64_t fp3 = ct_core_map_fingerprint(&m1, &h1, &w1);
        assert(fp3 != fp1);
        PASS("different inputs produce different fingerprint");
    }

    /* Test 3: Workload type names */
    printf("\n[Test 3] Workload type names\n");
    {
        assert(strcmp(ct_workload_type_name(CT_WORKLOAD_SYSTEMS_CODING), "systems_coding") == 0);
        PASS("systems_coding name");

        assert(strcmp(ct_workload_type_name(CT_WORKLOAD_WEB_CODING), "web_coding") == 0);
        PASS("web_coding name");

        assert(strcmp(ct_workload_type_name(CT_WORKLOAD_RESEARCH), "research") == 0);
        PASS("research name");

        assert(strcmp(ct_workload_type_name(CT_WORKLOAD_GENERAL), "general") == 0);
        PASS("general name");

        assert(strcmp(ct_workload_type_name(CT_WORKLOAD_UNKNOWN), "unknown") == 0);
        PASS("unknown name");
    }

    /* Test 4: Persist / Load */
    printf("\n[Test 4] Persist / Load\n");
    {
        ct_core_map_model_t model = {0};
        strncpy(model.architecture, "deepseek4", sizeof(model.architecture) - 1);
        model.is_moe = true;
        model.model_size_bytes = 145ULL * 1024 * 1024 * 1024;

        ct_core_map_hardware_t hw = {0};
        hw.ram_total_bytes = 24ULL * 1024 * 1024 * 1024;
        hw.cpu_cores_logical = 12;

        ct_bootstrap_core_map_t *map = ct_core_map_create_from(&model, &hw, NULL, NULL);
        assert(map != NULL);

        /* Save */
        int rc = ct_core_map_save(map, "test_core_map.bin");
        assert(rc == 0);
        PASS("save returns 0");

        ct_core_map_destroy(map);

        /* Load */
        ct_bootstrap_core_map_t *loaded = ct_core_map_load("test_core_map.bin");
        assert(loaded != NULL);
        PASS("load returns non-NULL");

        assert(strcmp(loaded->model.architecture, "deepseek4") == 0);
        PASS("loaded architecture matches");

        assert(loaded->model.is_moe == true);
        PASS("loaded is_moe matches");

        assert(loaded->model.model_size_bytes == 145ULL * 1024 * 1024 * 1024);
        PASS("loaded model size matches");

        assert(loaded->fingerprint == map->fingerprint);
        PASS("loaded fingerprint matches");

        ct_core_map_destroy(loaded);

        /* Cleanup */
        remove("test_core_map.bin");
    }

    /* Test 5: Print (visual check) */
    printf("\n[Test 5] Print\n");
    {
        ct_core_map_model_t model = {0};
        strncpy(model.architecture, "gemma4", sizeof(model.architecture) - 1);
        model.model_size_bytes = 8ULL * 1024 * 1024 * 1024;
        model.n_params = 8000000000ULL;
        model.n_layers = 42;
        model.context_length = 131072;
        strncpy(model.quantization, "Q4_K_M", sizeof(model.quantization) - 1);

        ct_core_map_hardware_t hw = {0};
        hw.cpu_cores_logical = 12;
        strncpy(hw.cpu_simd, "AVX2", sizeof(hw.cpu_simd) - 1);
        hw.ram_total_bytes = 24ULL * 1024 * 1024 * 1024;
        hw.ram_avail_bytes = 16ULL * 1024 * 1024 * 1024;
        strncpy(hw.ssd_type, "NVMe", sizeof(hw.ssd_type) - 1);
        hw.ssd_read_mbps = 3500;
        strncpy(hw.suggested_strategy, "stream", sizeof(hw.suggested_strategy) - 1);

        ct_core_map_workspace_t ws = {0};
        ws.primary_workload = CT_WORKLOAD_SYSTEMS_CODING;
        ws.workload_confidence = 0.8f;
        strncpy(ws.primary_language, "C", sizeof(ws.primary_language) - 1);
        ws.is_repo_based = true;
        ws.file_count = 200;

        ct_bootstrap_core_map_t *map = ct_core_map_create_from(&model, &hw, NULL, &ws);
        ct_core_map_print(map);
        ct_core_map_destroy(map);
        PASS("print does not crash");
    }

    /* Summary */
    printf("\n=== RESULTS: %d passed, %d failed ===\n", npass, nfail);
    return nfail > 0 ? 1 : 0;
}
