# CAUTREO (Cầu Treo) — Makefile
#
# Build:        make            → libcautreo_core.a + libcautreo_engine.a
# Test:         make test       → 37 unit tests
# Integration:  make integration→ 3 integration tests
# All tests:    make all-tests  → unit + integration
# Benchmark:    make bench      → performance benchmarks
# Vivy demo:    make vivy       → tools/vivy.c demo
# Server:       make server     → HTTP server binary
# Agent CLI:    make agent      → agent CLI binary
# Clean:        make clean
#
# Toolchain: C11. CC ?= gcc (LLVM-MinGW UCRT trên Windows, clang/gcc trên macOS/Linux).

CC      ?= gcc
AR      ?= ar
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra -I src -I src/core -mavx2 -mfma -msse3 -fopenmp
LIBS    ?= -lm -fopenmp

# Windows: link Winsock2 cho server
ifeq ($(OS),Windows_NT)
  SERVER_LIBS := -lws2_32
  HAL_LIBS    := -ladvapi32
  LIBS        := $(LIBS) -lpsapi -lws2_32
else
  SERVER_LIBS :=
  HAL_LIBS    :=
endif

BUILD_DIR := build
TEST_DIR  := $(BUILD_DIR)/tests
INT_DIR   := $(BUILD_DIR)/integration
BENCH_DIR := $(BUILD_DIR)/bench

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
CORE_SRCS    := $(wildcard src/core/*/*.c)
ENGINE_SRCS  := $(wildcard src/engine/*.c src/streaming/*.c src/distributed/*.c \
                           src/steering/*.c src/speculative/*.c src/quant/*.c \
                           src/gguf/*.c src/wvs/*.c src/awm/*.c src/hal/*.c \
                           src/profiler/*.c src/model/*.c src/transformer/*.c \
                           src/arch/*.c src/attention/*.c src/backend/*.c \
                           src/kv_cache/*.c src/model_adapter/*.c src/model_source/*.c src/precision_policy/*.c src/telemetry/*.c \
                           src/tokenizer/*.c \
                           src/agent_profile/*.c src/context_manager/*.c src/context_chain/*.c src/context_memory/*.c src/durable_agent/*.c src/server_protocol/*.c \
                           src/task_runtime/*.c src/memory_ledger/*.c src/core_map/*.c src/score/*.c src/expert_map/*.c src/outcome/*.c src/preference/*.c src/self_improve/*.c src/adaptation/*.c \
                           src/governor/*.c) \
                           src/cautreo.c
SERVER_SRCS  := $(filter-out src/server/server_main.c,$(wildcard src/server/*.c))
AGENT_SRCS   := $(filter-out src/agent/agent_main.c,$(wildcard src/agent/*.c))

CORE_OBJS    := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CORE_SRCS))
ENGINE_OBJS  := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(ENGINE_SRCS))
SERVER_OBJS  := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(SERVER_SRCS))
AGENT_OBJS   := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(AGENT_SRCS))

CORE_LIB    := $(BUILD_DIR)/libcautreo_core.a
ENGINE_LIB  := $(BUILD_DIR)/libcautreo_engine.a

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
.PHONY: all test integration all-tests bench real-bench vivy server agent core engine clean

all: $(CORE_LIB) $(ENGINE_LIB)

core: $(CORE_LIB)
engine: $(ENGINE_LIB)

$(CORE_LIB): $(CORE_OBJS)
	$(AR) rcs $@ $^

$(ENGINE_LIB): $(ENGINE_OBJS)
	$(AR) rcs $@ $^

$(BUILD_DIR)/%.o: src/%.c
	@if not exist "$(dir $@)" mkdir "$(dir $@)"
	$(CC) $(CFLAGS) -c $< -o $@

# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------
TEST_SRCS := $(wildcard tests/unit/*_test.c) $(wildcard tests/unit/hal/*_test.c)
TEST_BINS := $(addprefix $(TEST_DIR)/,$(notdir $(TEST_SRCS:.c=.exe)))

test: $(CORE_LIB) $(ENGINE_LIB) $(TEST_BINS)
	@echo "=== Running CAUTREO unit tests ==="
	@cmd /c "scripts\run_tests.bat"

$(TEST_DIR)/%.exe: tests/unit/%.c $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(TEST_DIR)" mkdir "$(TEST_DIR)"
	$(CC) $(CFLAGS) $< $(ENGINE_LIB) $(CORE_LIB) $(LIBS) $(HAL_LIBS) $(SERVER_LIBS) -o $@

# Integration test (at tests/ root)
$(TEST_DIR)/integration_test.exe: tests/integration_test.c $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(TEST_DIR)" mkdir "$(TEST_DIR)"
	$(CC) $(CFLAGS) $< $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) -o $@

$(TEST_DIR)/hal_%.exe: tests/unit/hal/%.c $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(TEST_DIR)" mkdir "$(TEST_DIR)"
	$(CC) $(CFLAGS) $< $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) -o $@

# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------
INT_SRCS := $(wildcard tests/integration/*_test.c)
INT_BINS := $(addprefix $(INT_DIR)/,$(notdir $(INT_SRCS:.c=.exe)))

integration: $(CORE_LIB) $(ENGINE_LIB) $(INT_BINS)
	@echo "=== Running CAUTREO integration tests ==="
	@cmd /c "scripts\run_integration.bat"

$(INT_DIR)/agent_e2e_test.exe $(INT_DIR)/agent_context_runtime_test.exe: \
    $(INT_DIR)/%.exe: tests/integration/%.c $(CORE_LIB) $(ENGINE_LIB) $(AGENT_OBJS)
	@if not exist "$(INT_DIR)" mkdir "$(INT_DIR)"
	$(CC) $(CFLAGS) $< $(AGENT_OBJS) $(ENGINE_LIB) $(CORE_LIB) $(LIBS) $(HAL_LIBS) $(SERVER_LIBS) -o $@

$(INT_DIR)/server_socket_test.exe: tests/integration/server_socket_test.c $(SERVER_OBJS) $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(INT_DIR)" mkdir "$(INT_DIR)"
	$(CC) $(CFLAGS) $< $(SERVER_OBJS) $(ENGINE_LIB) $(CORE_LIB) $(LIBS) $(HAL_LIBS) $(SERVER_LIBS) -o $@

$(INT_DIR)/%.exe: tests/integration/%.c $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(INT_DIR)" mkdir "$(INT_DIR)"
	$(CC) $(CFLAGS) $< $(ENGINE_LIB) $(CORE_LIB) $(LIBS) $(HAL_LIBS) $(SERVER_LIBS) -o $@

all-tests: test integration
	@echo "=== ALL TESTS COMPLETE ==="

# ---------------------------------------------------------------------------
# CAUTREO v2 Module Tests (HAL, WVS, AWM, Profiler, Quant, Streamer)
# ---------------------------------------------------------------------------
V2_TEST_BINS := $(addprefix $(TEST_DIR)/,hal_test.exe wvs_test.exe awm_test.exe \
                         profiler_test.exe quant_test.exe streaming_test.exe \
                         integration_test.exe arch_test.exe)

test-v2: $(CORE_LIB) $(ENGINE_LIB) $(V2_TEST_BINS)
	@echo "=== CAUTREO v2 Module Tests ==="
	@set FAIL=0
	@for %%F in ($(V2_TEST_BINS)) do @(echo --- %%F --- & %%F || set FAIL=1)
	@if !FAIL! equ 0 (echo ALL V2 TESTS PASS) else (echo SOME V2 TESTS FAILED & exit /b 1)

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
BENCH_SRCS := $(filter-out benchmarks/bench_real_gate.c,$(wildcard benchmarks/*.c))
BENCH_BINS := $(addprefix $(BENCH_DIR)/,$(notdir $(BENCH_SRCS:.c=.exe)))

bench: $(CORE_LIB) $(ENGINE_LIB) $(BENCH_BINS)
	@echo "=== Running CAUTREO benchmarks ==="
	@for %%F in ($(BENCH_BINS)) do @(echo --- %%F --- & %%F)
	@echo "=== Benchmarks complete ==="

$(BENCH_DIR)/%.exe: benchmarks/%.c $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(BENCH_DIR)" mkdir "$(BENCH_DIR)"
	$(CC) $(CFLAGS) $< $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) -o $@

real-bench: $(BENCH_DIR)/bench_real_gate.exe
	@test -n "$(MODEL)" || (echo "MODEL=/path/to/model.gguf is required" && exit 2)
	./$(BENCH_DIR)/bench_real_gate.exe --provider local --model "$(MODEL)" \
	  --gen-tokens "$(or $(GEN_TOKENS),32)" --required-tps "$(or $(REQUIRED_TPS),15)" \
	  --warmup "$(or $(WARMUP_RUNS),1)" --runs "$(or $(MEASURED_RUNS),5)" \
	  --threads "$(or $(THREADS),1)" --p10-tps "$(or $(P10_TPS),0)" --worst-tps "$(or $(WORST_TPS),0)"

# ---------------------------------------------------------------------------
# Vivy demo tool
# ---------------------------------------------------------------------------
vivy: $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(BUILD_DIR)" mkdir "$(BUILD_DIR)"
	$(CC) $(CFLAGS) tools/vivy.c $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) -o $(BUILD_DIR)/vivy.exe
	@echo "=== Running vivy demo ==="
	./$(BUILD_DIR)/vivy.exe

remote-chat: $(CORE_LIB) $(ENGINE_LIB)
	@if not exist "$(BUILD_DIR)" mkdir "$(BUILD_DIR)"
	$(CC) $(CFLAGS) tools/remote_chat.c $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) -o $(BUILD_DIR)/remote_chat.exe

# ---------------------------------------------------------------------------
# Server binary
# ---------------------------------------------------------------------------
server: $(CORE_LIB) $(ENGINE_LIB) $(SERVER_OBJS)
	@if not exist "$(BUILD_DIR)" mkdir "$(BUILD_DIR)"
	$(CC) $(CFLAGS) src/server/server_main.c $(SERVER_OBJS) \
	      $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) $(SERVER_LIBS) \
	      -o $(BUILD_DIR)/cautreo-server.exe
	@echo "Server built: $(BUILD_DIR)/cautreo-server.exe"
	@echo "Run: ./$(BUILD_DIR)/cautreo-server.exe --port 8080 --model <path.gguf>"

# ---------------------------------------------------------------------------
# Agent CLI binary
# ---------------------------------------------------------------------------
agent: $(CORE_LIB) $(ENGINE_LIB) $(AGENT_OBJS)
	@if not exist "$(BUILD_DIR)" mkdir "$(BUILD_DIR)"
	$(CC) $(CFLAGS) src/agent/agent_main.c $(AGENT_OBJS) \
	      $(CORE_LIB) $(ENGINE_LIB) $(LIBS) $(HAL_LIBS) \
	      -o $(BUILD_DIR)/cautreo-agent.exe
	@echo "Agent built: $(BUILD_DIR)/cautreo-agent.exe"
	@echo "Run: ./$(BUILD_DIR)/cautreo-agent.exe --model <path.gguf>"

# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------
clean:
	@if exist "$(BUILD_DIR)" rd /s /q "$(BUILD_DIR)"
