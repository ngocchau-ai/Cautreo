#ifndef CAUTREO_MEMORY_LEDGER_H
#define CAUTREO_MEMORY_LEDGER_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define CT_MEMORY_LEDGER_MAX_LIVE 4096
typedef enum { CT_MEM_PROTECTED_WEIGHTS=0,CT_MEM_MATRIX_CACHE,CT_MEM_KV,CT_MEM_SCRATCH,CT_MEM_PREFETCH,CT_MEM_TOKENIZER,CT_MEM_CONTEXT,CT_MEM_DURABLE_TASK,CT_MEM_SERVER,CT_MEM_REGION_COUNT } ct_memory_region_t;
typedef enum { CT_MEM_OK=0,CT_MEM_INVALID,CT_MEM_BUDGET,CT_MEM_OVERFLOW,CT_MEM_STALE,CT_MEM_BUSY,CT_MEM_CAPACITY } ct_memory_ledger_status_t;
typedef struct ct_memory_ledger ct_memory_ledger_t;
typedef struct { uint64_t current,peak,committed,reserved,budget,available,rss_bytes,untracked_rss_bytes;uint64_t region_current[CT_MEM_REGION_COUNT];size_t live_transactions;bool budget_limited,rss_available; } ct_memory_ledger_report_t;
ct_memory_ledger_t*ct_memory_ledger_create(uint64_t budget);
void ct_memory_ledger_destroy(ct_memory_ledger_t*l);
ct_memory_ledger_status_t ct_memory_ledger_reserve(ct_memory_ledger_t*l,ct_memory_region_t region,uint64_t bytes,uint64_t*transaction_id);
ct_memory_ledger_status_t ct_memory_ledger_commit(ct_memory_ledger_t*l,uint64_t transaction_id);
ct_memory_ledger_status_t ct_memory_ledger_release(ct_memory_ledger_t*l,uint64_t transaction_id);
ct_memory_ledger_status_t ct_memory_ledger_reset(ct_memory_ledger_t*l,uint64_t budget);
bool ct_memory_ledger_report(ct_memory_ledger_t*l,uint64_t rss_bytes,ct_memory_ledger_report_t*out);
const char*ct_memory_region_name(ct_memory_region_t region);
#endif
