/*
 * threads.h — C11 threads compatibility shim for Windows (gcc/clang)
 *
 * Maps C11 threads to Windows threads / POSIX pthreads.
 * Only implements what CAUTREO actually uses.
 */

#ifndef CT_THREADS_H
#define CT_THREADS_H

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdlib.h>
#include <time.h>

/* Mutex */
typedef CRITICAL_SECTION mtx_t;
#define mtx_plain 0
enum { thrd_success = 0, thrd_error = 1, thrd_nomem = 2 };

static inline int mtx_init(mtx_t *mtx, int type) {
    (void)type;
    InitializeCriticalSection(mtx);
    return thrd_success;
}
static inline void mtx_destroy(mtx_t *mtx) { DeleteCriticalSection(mtx); }
static inline void mtx_lock(mtx_t *mtx) { EnterCriticalSection(mtx); }
static inline void mtx_unlock(mtx_t *mtx) { LeaveCriticalSection(mtx); }

/* Thread */
typedef HANDLE thrd_t;
typedef int (*thrd_start_t)(void *);

typedef struct {
    thrd_start_t fn;
    void *arg;
} _thrd_wrapper_t;

static DWORD WINAPI _thrd_wrapper(LPVOID arg) {
    _thrd_wrapper_t *w = (_thrd_wrapper_t *)arg;
    int result = w->fn(w->arg);
    free(w);
    return (DWORD)result;
}

static inline int thrd_create(thrd_t *thr, thrd_start_t fn, void *arg) {
    _thrd_wrapper_t *w = malloc(sizeof(_thrd_wrapper_t));
    if (!w) return thrd_error;
    w->fn = fn;
    w->arg = arg;
    *thr = CreateThread(NULL, 0, _thrd_wrapper, w, 0, NULL);
    if (!*thr) { free(w); return thrd_error; }
    return thrd_success;
}
static inline int thrd_join(thrd_t thr, int *res) {
    WaitForSingleObject(thr, INFINITE);
    if (res) {
        DWORD exit_code = 0;
        GetExitCodeThread(thr, &exit_code);
        *res = (int)exit_code;
    }
    CloseHandle(thr);
    return thrd_success;
}

/* Sleep */
static inline int thrd_sleep(const struct timespec *ts, struct timespec *rem) {
    (void)rem;
    Sleep((DWORD)(ts->tv_sec * 1000 + ts->tv_nsec / 1000000));
    return 0;
}

/* Yield */
static inline void thrd_yield(void) { SwitchToThread(); }

#else
/* POSIX */
#include <pthread.h>

typedef pthread_mutex_t mtx_t;
#define mtx_plain 0
enum { thrd_success = 0, thrd_error = 1, thrd_nomem = 2 };

static inline int mtx_init(mtx_t *mtx, int type) {
    (void)type;
    return pthread_mutex_init(mtx, NULL) == 0 ? thrd_success : thrd_error;
}
static inline void mtx_destroy(mtx_t *mtx) { pthread_mutex_destroy(mtx); }
static inline void mtx_lock(mtx_t *mtx) { pthread_mutex_lock(mtx); }
static inline void mtx_unlock(mtx_t *mtx) { pthread_mutex_unlock(mtx); }

typedef pthread_t thrd_t;
typedef int (*thrd_start_t)(void *);

static inline int thrd_create(thrd_t *thr, thrd_start_t fn, void *arg) {
    return pthread_create(thr, NULL, (void *(*)(void *))fn, arg) == 0 ? thrd_success : thrd_error;
}
static inline int thrd_join(thrd_t thr, int *res) {
    (void)res;
    pthread_join(thr, NULL);
    return thrd_success;
}

/* Sleep */
static inline int thrd_sleep(const struct timespec *ts, struct timespec *rem) {
    return nanosleep(ts, rem);
}

/* Yield */
static inline void thrd_yield(void) { sched_yield(); }

#endif /* _WIN32 */

#endif /* CT_THREADS_H */
