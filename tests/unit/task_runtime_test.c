#include "task_runtime/task_runtime.h"
#include "utils/threads.h"
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(c,n) do { if (c) printf("  PASS %s\n", n); else { printf("  FAIL %s\n", n); failures++; } } while (0)

static void corrupt(const char *path, long offset) {
    FILE *file = fopen(path, "r+b");
    unsigned char byte;
    if (!file) return;
    if (!fseek(file, offset, SEEK_SET) && fread(&byte, 1, 1, file) == 1) {
        byte ^= 0x55;
        fseek(file, offset, SEEK_SET);
        fwrite(&byte, 1, 1, file);
    }
    fclose(file);
}

typedef struct {
    const ct_task_t *task;
    const char *path;
    atomic_int *ready;
    atomic_int *go;
    ct_task_status_t result;
} save_args;

static int save_thread(void *opaque) {
    save_args *args = (save_args *)opaque;
    atomic_fetch_add(args->ready, 1);
    while (!atomic_load(args->go)) thrd_yield();
    args->result = ct_task_checkpoint_save(args->task, args->path);
    return 0;
}

int main(void) {
    const char *path = "build/task_runtime_test.chk";
    const char *race_path = "build/task_runtime_race.chk";
    ct_task_t task, loaded;

    CHECK(ct_task_init(&task, "task-001", "request-001", 2, 1000) == CT_TASK_OK, "init");
    CHECK(ct_task_transition(&task, CT_TASK_RUNNING, 10) == CT_TASK_OK, "start");
    CHECK(ct_task_transition(&task, CT_TASK_RUNNING, 10) == CT_TASK_DUPLICATE, "duplicate transition");
    CHECK(ct_task_transition(&task, CT_TASK_WAITING_TOOL, 20) == CT_TASK_OK, "wait tool");
    CHECK(ct_task_apply_tool_result(&task, "call-1", "ok", 2, 30) == CT_TASK_OK, "tool result");
    uint64_t generation = task.generation;
    CHECK(ct_task_apply_tool_result(&task, "call-1", "ok", 2, 30) == CT_TASK_DUPLICATE && task.generation == generation, "duplicate result stable");
    CHECK(ct_task_apply_tool_result(&task, "call-1", "no", 2, 30) == CT_TASK_IDEMPOTENCY_CONFLICT && task.generation == generation, "conflict stable");
    CHECK(ct_task_schedule_retry(&task, 40) == CT_TASK_OK, "retry");
    CHECK(ct_task_checkpoint_save(&task, path) == CT_TASK_OK, "atomic save");
    CHECK(ct_task_checkpoint_save(&task, path) == CT_TASK_DUPLICATE, "identical checkpoint duplicate");
    CHECK(ct_task_checkpoint_load(&loaded, path) == CT_TASK_OK, "load");
    CHECK(loaded.state == CT_TASK_RETRY_WAIT && loaded.retry_count == 1 && !strcmp(loaded.task_id, "task-001"), "resume state");
    CHECK(ct_task_transition(&loaded, CT_TASK_RUNNING, 50) == CT_TASK_OK, "resume");
    CHECK(ct_task_request_cancel(&loaded, 60) == CT_TASK_OK && ct_task_is_terminal(&loaded), "cancel");
    CHECK(ct_task_request_cancel(&loaded, 60) == CT_TASK_DUPLICATE, "duplicate cancel");

    corrupt(path, 30);
    CHECK(ct_task_checkpoint_load(&loaded, path) == CT_TASK_CORRUPT_CHECKPOINT, "checksum corruption reject");
    CHECK(ct_task_checkpoint_save(&task, path) == CT_TASK_OK && ct_task_checkpoint_load(&loaded, path) == CT_TASK_OK,
          "valid save replaces corrupt checkpoint");
    FILE *file = fopen(path, "wb");
    if (file) { fwrite("CTTASK01\001\000\000\000\000\000\000\000", 1, 16, file); fclose(file); }
    CHECK(ct_task_checkpoint_load(&loaded, path) == CT_TASK_CORRUPT_CHECKPOINT, "truncated checksum reject");
    CHECK(ct_task_checkpoint_save(&task, path) == CT_TASK_OK && ct_task_checkpoint_load(&loaded, path) == CT_TASK_OK,
          "valid save replaces truncated checkpoint");

    ct_task_t older, newer = task;
    CHECK(ct_task_init(&older, "ordered", "ordered-key", 1, 0) == CT_TASK_OK, "ordered init");
    newer = older;
    CHECK(ct_task_transition(&newer, CT_TASK_RUNNING, 0) == CT_TASK_OK, "newer generation");
    remove(path);
    CHECK(ct_task_checkpoint_save(&newer, path) == CT_TASK_OK, "save newer checkpoint");
    CHECK(ct_task_checkpoint_save(&older, path) == CT_TASK_STALE_GENERATION, "reject stale generation");
    CHECK(ct_task_checkpoint_load(&loaded, path) == CT_TASK_OK && loaded.generation == newer.generation,
          "stale save preserves newer checkpoint");
    ct_task_t same_generation = newer;
    same_generation.deadline_ms = 123;
    CHECK(ct_task_checkpoint_save(&same_generation, path) == CT_TASK_IDEMPOTENCY_CONFLICT,
          "same generation divergent payload conflicts");

    ct_task_t race_old, race_new;
    CHECK(ct_task_init(&race_old, "race", "race-key", 1, 0) == CT_TASK_OK, "race init");
    CHECK(ct_task_transition(&race_old, CT_TASK_RUNNING, 0) == CT_TASK_OK, "race old generation");
    race_new = race_old;
    CHECK(ct_task_transition(&race_new, CT_TASK_SUCCEEDED, 0) == CT_TASK_OK, "race new generation");
    remove(race_path);
    atomic_int ready = 0, go = 0;
    save_args old_args = { &race_old, race_path, &ready, &go, CT_TASK_INVALID };
    save_args new_args = { &race_new, race_path, &ready, &go, CT_TASK_INVALID };
    thrd_t old_thread, new_thread;
    int old_created = thrd_create(&old_thread, save_thread, &old_args) == thrd_success;
    int new_created = thrd_create(&new_thread, save_thread, &new_args) == thrd_success;
    CHECK(old_created && new_created, "concurrent writers created");
    if (old_created && new_created) {
        while (atomic_load(&ready) != 2) thrd_yield();
        atomic_store(&go, 1);
        thrd_join(old_thread, NULL);
        thrd_join(new_thread, NULL);
        CHECK(new_args.result == CT_TASK_OK, "newest concurrent writer succeeds");
        CHECK(old_args.result == CT_TASK_OK || old_args.result == CT_TASK_STALE_GENERATION,
              "older concurrent writer serialized");
        CHECK(ct_task_checkpoint_load(&loaded, race_path) == CT_TASK_OK && loaded.generation == race_new.generation,
              "concurrent final checkpoint is newest");
    } else {
        atomic_store(&go, 1);
        if (old_created) thrd_join(old_thread, NULL);
        if (new_created) thrd_join(new_thread, NULL);
    }

    remove(path); remove(race_path);
    remove("build/task_runtime_test.chk.lock");
    remove("build/task_runtime_race.chk.lock");
    CHECK(ct_task_checkpoint_save(&task, "build/../escape.chk") == CT_TASK_INVALID, "reject parent traversal");
    CHECK(ct_task_checkpoint_load(&loaded, "../escape.chk") == CT_TASK_INVALID, "reject unsafe load path");
    CHECK(ct_task_init(&task, "deadline", "request-2", 1, 100) == CT_TASK_OK, "deadline init");
    CHECK(ct_task_transition(&task, CT_TASK_RUNNING, 100) == CT_TASK_DEADLINE_EXCEEDED, "deadline");
    CHECK(ct_task_transition(&task, CT_TASK_RUNNING, 10) == CT_TASK_OK, "retry start");
    CHECK(ct_task_schedule_retry(&task, 20) == CT_TASK_OK, "first retry");
    CHECK(ct_task_transition(&task, CT_TASK_RUNNING, 30) == CT_TASK_OK, "retry resume");
    CHECK(ct_task_schedule_retry(&task, 40) == CT_TASK_RETRY_EXHAUSTED, "retry exhausted");
    task.generation = UINT64_MAX;
    ct_task_t before = task;
    CHECK(ct_task_transition(&task, CT_TASK_SUCCEEDED, 50) == CT_TASK_INVALID && !memcmp(&task, &before, sizeof(task)), "generation overflow fails closed");
    CHECK(ct_task_checkpoint_save(&task, path) == CT_TASK_OK, "max generation checkpoint valid");
    remove(path);
    CHECK(ct_task_init(&task, "bad", "request-bad", 1, 0) == CT_TASK_OK, "invalid invariant setup");
    task.retry_count = 2;
    CHECK(ct_task_checkpoint_save(&task, path) == CT_TASK_INVALID, "save rejects retry invariant");
    CHECK(ct_task_init(&task, "cancel-direct", "request-c", 0, 0) == CT_TASK_OK &&
          ct_task_transition(&task, CT_TASK_CANCELLED, 0) == CT_TASK_OK && task.cancel_requested,
          "direct cancel invariant");
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
