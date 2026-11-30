SHELL      := /bin/bash
.SHELLFLAGS := -euo pipefail -c
CXX        ?= g++
NVCC       ?= $(shell command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)
ARCH       ?= sm_86
CACHE_ROOT ?= $(if $(XDG_CACHE_HOME),$(XDG_CACHE_HOME),$(HOME)/.cache)
BUILD_DIR  := $(CACHE_ROOT)/siligemma_build

CXXFLAGS    := -O3 -std=c++20 -Wall -Wextra -Werror
NVCCFLAGS   := -arch=$(ARCH) -O3 -std=c++20 --ptxas-options=-v --Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror -ldl -lpthread
SO_NVCCFLAGS := -arch=$(ARCH) -O3 -std=c++20 -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror --ptxas-options=-v --Werror all-warnings -DSILIGEMMA_BUILD_SHARED_SO

.PHONY: all compile-cuda audit-sass test-cpu compile-cuda-v3 audit-sass-v3 test-cpu-v3 clean

all: test-cpu

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

compile-cuda: $(BUILD_DIR)/siligemma_kernels_sm86.o $(BUILD_DIR)/siligemma_bench_sm86 $(BUILD_DIR)/libsiligemma_kernels.so

$(BUILD_DIR)/siligemma_kernels_sm86.o: kernels/siligemma_kernels_sm86.cu kernels/siligemma_arena.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I. -Ikernels -c kernels/siligemma_kernels_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_kernels.log"

$(BUILD_DIR)/libsiligemma_kernels.so: kernels/siligemma_kernels_sm86.cu kernels/siligemma_arena.hpp | $(BUILD_DIR)
	$(NVCC) $(SO_NVCCFLAGS) -I. -Ikernels kernels/siligemma_kernels_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_so.log"

$(BUILD_DIR)/siligemma_bench_sm86: kernels/siligemma_bench_sm86.cu kernels/siligemma_kernels_sm86.cu kernels/siligemma_arena.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I. -Ikernels kernels/siligemma_bench_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_bench.log"

audit-sass: compile-cuda
	cuobjdump --dump-sass "$(BUILD_DIR)/siligemma_kernels_sm86.o" > "$(BUILD_DIR)/kernels.sass"
	cuobjdump --dump-sass "$(BUILD_DIR)/siligemma_bench_sm86" > "$(BUILD_DIR)/bench.sass"
	cuobjdump --dump-sass "$(BUILD_DIR)/libsiligemma_kernels.so" > "$(BUILD_DIR)/so.sass"
	@if grep -E '([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads)' "$(BUILD_DIR)/ptxas_bench.log" "$(BUILD_DIR)/ptxas_kernels.log" "$(BUILD_DIR)/ptxas_so.log"; then \
		echo "ERROR: non-zero stack or register spill detected" >&2; \
		exit 1; \
	fi
	@if grep -E '\b(LDL|STL)(\.[A-Z0-9]+)?\b' "$(BUILD_DIR)/kernels.sass" "$(BUILD_DIR)/bench.sass" "$(BUILD_DIR)/so.sass"; then \
		echo "ERROR: local memory instruction LDL/STL detected in SASS" >&2; \
		exit 1; \
	fi
	@python3 -I -B -c 'import re, sys; files = sys.argv[1:]; txts = [open(p, encoding="utf-8").read() for p in files]; regs = [int(m.group(1)) for t in txts for m in re.finditer(r"Used\s+(\d+)\s+registers", t)]; stacks = [m for t in txts for m in re.finditer(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", t)]; bad = [r for r in regs if r > 48]; bad_st = [s.group(0) for s in stacks if any(int(s.group(i)) != 0 for i in (1, 2, 3))]; (print(f"PTXAS_REGS_CHECK_PASS count={len(regs)} max={max(regs)}") if regs and len(stacks) == len(regs) and not bad and not bad_st else sys.exit(f"ERROR: regs/stack audit failed: regs={len(regs)} stacks={len(stacks)} bad_regs={bad} bad_st={bad_st}"))' "$(BUILD_DIR)/ptxas_kernels.log" "$(BUILD_DIR)/ptxas_bench.log" "$(BUILD_DIR)/ptxas_so.log"
	@echo "ZERO_SPILL_SASS_AUDIT_PASS=1"

compile-cuda-v3: $(BUILD_DIR)/siligemma_v3_kernels_sm86.o $(BUILD_DIR)/siligemma_v3_bench_sm86 $(BUILD_DIR)/libsiligemma_v3_kernels.so

$(BUILD_DIR)/siligemma_v3_kernels_sm86.o: kernels/siligemma_v3_kernels_sm86.cu kernels/siligemma_v3_arena.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I. -Ikernels -c kernels/siligemma_v3_kernels_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_v3_kernels.log"

$(BUILD_DIR)/libsiligemma_v3_kernels.so: kernels/siligemma_v3_kernels_sm86.cu kernels/siligemma_v3_arena.hpp | $(BUILD_DIR)
	$(NVCC) $(SO_NVCCFLAGS) -I. -Ikernels kernels/siligemma_v3_kernels_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_v3_so.log"

$(BUILD_DIR)/siligemma_v3_bench_sm86: kernels/siligemma_v3_bench_sm86.cu kernels/siligemma_v3_kernels_sm86.cu kernels/siligemma_v3_arena.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -I. -Ikernels kernels/siligemma_v3_bench_sm86.cu -o $@ 2>&1 | tee "$(BUILD_DIR)/ptxas_v3_bench.log"

audit-sass-v3: compile-cuda-v3
	cuobjdump --dump-sass "$(BUILD_DIR)/siligemma_v3_kernels_sm86.o" > "$(BUILD_DIR)/v3_kernels.sass"
	cuobjdump --dump-sass "$(BUILD_DIR)/siligemma_v3_bench_sm86" > "$(BUILD_DIR)/v3_bench.sass"
	cuobjdump --dump-sass "$(BUILD_DIR)/libsiligemma_v3_kernels.so" > "$(BUILD_DIR)/v3_so.sass"
	@if grep -E '([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads)' "$(BUILD_DIR)/ptxas_v3_bench.log" "$(BUILD_DIR)/ptxas_v3_kernels.log" "$(BUILD_DIR)/ptxas_v3_so.log"; then \
		echo "ERROR: non-zero stack or register spill detected in V3" >&2; \
		exit 1; \
	fi
	@if grep -E '\b(LDL|STL)(\.[A-Z0-9]+)?\b' "$(BUILD_DIR)/v3_kernels.sass" "$(BUILD_DIR)/v3_bench.sass" "$(BUILD_DIR)/v3_so.sass"; then \
		echo "ERROR: local memory instruction LDL/STL detected in V3 SASS" >&2; \
		exit 1; \
	fi
	@python3 -I -B -c 'import re, sys; files = sys.argv[1:]; txts = [open(p, encoding="utf-8").read() for p in files]; regs = [int(m.group(1)) for t in txts for m in re.finditer(r"Used\s+(\d+)\s+registers", t)]; stacks = [m for t in txts for m in re.finditer(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", t)]; bad = [r for r in regs if r > 48]; bad_st = [s.group(0) for s in stacks if any(int(s.group(i)) != 0 for i in (1, 2, 3))]; (print(f"V3_PTXAS_REGS_CHECK_PASS count={len(regs)} max={max(regs)}") if regs and len(stacks) == len(regs) and not bad and not bad_st else sys.exit(f"ERROR: v3 regs/stack audit failed: regs={len(regs)} stacks={len(stacks)} bad_regs={bad} bad_st={bad_st}"))' "$(BUILD_DIR)/ptxas_v3_kernels.log" "$(BUILD_DIR)/ptxas_v3_bench.log" "$(BUILD_DIR)/ptxas_v3_so.log"
	@echo "V3_ZERO_SPILL_SASS_AUDIT_PASS=1"

test-cpu-v3: $(BUILD_DIR)
	@if [ ! -f tests/test_siligemma_v3_cpu.py ]; then \
		echo "ERROR: tests/test_siligemma_v3_cpu.py not found" >&2; \
		exit 2; \
	fi
	printf '#include "siligemma_v3_arena.hpp"\nint main() { return sg3::run_arena_cpu_selftest(); }\n' | CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -I. -Ikernels -x c++ - -lm -ldl -lpthread -o "$(BUILD_DIR)/cpu_v3_arena_ref"
	CUDA_VISIBLE_DEVICES="" "$(BUILD_DIR)/cpu_v3_arena_ref"
	CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_siligemma_v3_cpu.py

test-cpu: $(BUILD_DIR) test-cpu-v3
	@if [ ! -f tests/test_siligemma_cpu.py ]; then \
		echo "ERROR: tests/test_siligemma_cpu.py lives in the weight-free source repo (Moissanite-Labs/siligemma); run '\''make compile-cuda && make audit-sass'\'' in the weight bundle." >&2; \
		exit 2; \
	fi
	printf '#include "siligemma_arena.hpp"\nint main() { return 0; }\n' | CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -I. -Ikernels -x c++ - -lm -ldl -lpthread -o "$(BUILD_DIR)/cpu_arena_ref"
	CUDA_VISIBLE_DEVICES="" "$(BUILD_DIR)/cpu_arena_ref"
	CUDA_VISIBLE_DEVICES="" $(CXX) $(CXXFLAGS) -I. -Ikernels tools/slgb_cpu_worker.cpp -lm -ldl -lpthread -o "$(BUILD_DIR)/slgb_cpu_worker"
	CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_siligemma_cpu.py

clean:
	rm -f "$(BUILD_DIR)/cpu_arena_ref" "$(BUILD_DIR)/cpu_v3_arena_ref" "$(BUILD_DIR)/slgb_cpu_worker" "$(BUILD_DIR)/siligemma_kernels_sm86.o" "$(BUILD_DIR)/libsiligemma_kernels.so" "$(BUILD_DIR)/siligemma_bench_sm86" "$(BUILD_DIR)/ptxas_kernels.log" "$(BUILD_DIR)/ptxas_so.log" "$(BUILD_DIR)/ptxas_bench.log" "$(BUILD_DIR)/kernels.sass" "$(BUILD_DIR)/so.sass" "$(BUILD_DIR)/bench.sass" "$(BUILD_DIR)/siligemma_v3_kernels_sm86.o" "$(BUILD_DIR)/libsiligemma_v3_kernels.so" "$(BUILD_DIR)/siligemma_v3_bench_sm86" "$(BUILD_DIR)/ptxas_v3_kernels.log" "$(BUILD_DIR)/ptxas_v3_so.log" "$(BUILD_DIR)/ptxas_v3_bench.log" "$(BUILD_DIR)/v3_kernels.sass" "$(BUILD_DIR)/v3_so.sass" "$(BUILD_DIR)/v3_bench.sass"
	@if [ -d "$(BUILD_DIR)" ]; then rmdir --ignore-fail-on-non-empty "$(BUILD_DIR)"; fi
