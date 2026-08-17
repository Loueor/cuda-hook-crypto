# =============================================================================
#  Makefile — Unified Hook Library  (+ CUKEX 接入)   [子目录结构版]
#
#  build:   make GPU_ARCH=sm_86    (本地 RTX 30xx 调试)
#           make GPU_ARCH=sm_89    (生产 RTX 4090 / L40)
#           make                   (默认自动探测, 落 sm_89)
#
#  output:  libhook_$(GPU_ARCH).so
#
#  目录结构 (子目录版):
#    hook_main/   : hook_common/main/dispatch/dbg/kernels.cu + hook.ld
#                   + hook_cukex_primitive.cpp
#    hook_copy/   : hook_copy.c
#    hook_cubin/  : hook_cubin_*.c + hook_fatbin_decompress.c
#    aes/aes_gcm_128/ : device_aes_gcm.cu/.cuh
#    cukex/host|device|include|third_party
#    Integrity_verification/ : cubin 生成链脚本
#  根目录产物 cubin: cuda_src_ptx_patched.cubin / cukex_kernel.cubin
# =============================================================================

CUDA_HOME ?= /usr/local/cuda
NVCC     := $(CUDA_HOME)/bin/nvcc
CC       := gcc
CXX      := g++

DETECTED_CC := $(shell __nvcc_device_query 2>/dev/null | head -1)
ifeq ($(DETECTED_CC),)
DETECTED_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
endif
ifeq ($(DETECTED_CC),)
DETECTED_CC := 89
endif
GPU_ARCH ?= sm_$(DETECTED_CC)
PRIME    ?= 2048
PRIME_DEFS := -DPRIME_$(PRIME)

SAGE2_ROOT := ..

# ── 源目录 ──
HOOK_MAIN_DIR  := hook_main
HOOK_COPY_DIR  := hook_copy
HOOK_CUBIN_DIR := hook_cubin
HOOK_UVA_DIR   := hook_uva
AES_DIR        := aes/aes_gcm_128
CUKEX_DIR      := cukex
IV_DIR         := Integrity_verification

HOOK_LIB := libhook_$(GPU_ARCH).so
NOREG_HOOK_LIB := libhook_$(GPU_ARCH)_cuda13_noreg.so
NOREG_BUILD_DIR ?= build/$(GPU_ARCH)/cuda13-noreg
NOREG_RELEASE_LIB := $(NOREG_BUILD_DIR)/$(NOREG_HOOK_LIB)
DRIVER_HOST_SRC := $(HOOK_MAIN_DIR)/hook_kernels_driver_host.cpp
DRIVER_HOST_OBJ := $(HOOK_MAIN_DIR)/hook_kernels_driver_host.o

# ─────────────────────────────────────────────────────────────────
# C 源 (带子目录前缀). obj 与源同目录 (foo.c -> foo.o).
# ─────────────────────────────────────────────────────────────────
HOOK_C_SRCS := \
    $(HOOK_MAIN_DIR)/hook_common.c \
    $(HOOK_MAIN_DIR)/hook_dispatch.c \
    $(HOOK_MAIN_DIR)/hook_dbg.c \
    $(HOOK_MAIN_DIR)/hook_main.c \
    $(HOOK_COPY_DIR)/hook_copy.c \
    $(HOOK_COPY_DIR)/hook_graph_copy.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_parser.c \
    $(HOOK_CUBIN_DIR)/hook_fatbin_decompress.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_jit.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_meta.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_load.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_patch.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_launch.c \
    $(HOOK_UVA_DIR)/hook_uva.c \
    $(HOOK_UVA_DIR)/hook_uva_observe.c \
    $(HOOK_UVA_DIR)/hook_uva_page.c

HOOK_C_OBJS := $(HOOK_C_SRCS:.c=.o)

# ─────────────────────────────────────────────────────────────────
# CUDA 源
# ─────────────────────────────────────────────────────────────────
HOOK_KERNELS_SRC := $(HOOK_MAIN_DIR)/hook_kernels.cu
AES_GCM_SRC      := $(AES_DIR)/device_aes_gcm.cu
AES_GCM_HDR      := $(AES_DIR)/device_aes_gcm.cuh

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX host 源 (cukex/host/) + primitive (hook_main/) — 编进 .so
# ─────────────────────────────────────────────────────────────────
CUKEX_CXX_SRCS := \
    $(CUKEX_DIR)/host/channel.cpp \
    $(CUKEX_DIR)/host/handshake.cpp \
    $(CUKEX_DIR)/host/codec_host.cpp \
    $(CUKEX_DIR)/host/crypto_host.cpp \
    $(CUKEX_DIR)/host/auth_host.cpp \
    $(IV_DIR)/integrity.cpp \
    $(IV_DIR)/cuda_src_cpp.cpp \
    $(HOOK_MAIN_DIR)/hook_cukex_primitive.cpp
CUKEX_CXX_OBJS := $(CUKEX_CXX_SRCS:.cpp=.o)

# xxd 生成的 cubin 字节数组 (根目录, gcc 编)
EMBED_C_SRCS := embed_main_cubin.c embed_cukex_cubin.c embed_decrypt_cubin.c
EMBED_C_OBJS := $(EMBED_C_SRCS:.c=.o)

# 根目录的两个 cubin (真机产物)
MAIN_CUBIN  := cuda_src_ptx_patched.cubin
CUKEX_CUBIN := cukex_kernel.cubin
DECRYPT_CUBIN := decrypt_kernels.cubin

# ─────────────────────────────────────────────────────────────────
# ★ Integrity_verification cubin 生成链变量
# ─────────────────────────────────────────────────────────────────
FUNCNAME := .text._Z12checksum_ptx5State
IV_ARCH  := $(GPU_ARCH)
IV_SM    := $(patsubst sm_%,%,$(IV_ARCH))

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX cubin 生成 (device 源 cukex/device/, nvcc -cubin 单文件编)
# ─────────────────────────────────────────────────────────────────
CUKEX_DEV_MAIN    := $(CUKEX_DIR)/device/cukex_kernel.cu
CUKEX_DEV_HEADERS := $(wildcard $(CUKEX_DIR)/device/modules/*.cuh) \
                     $(wildcard $(CUKEX_DIR)/include/*.h) \
                     $(wildcard $(CUKEX_DIR)/third_party/sha256/*)
CUKEX_CUBIN_INCLUDES := -I$(CUKEX_DIR)/include \
                        -I$(CUKEX_DIR)/device \
                        -I$(CUKEX_DIR)/third_party
CUKEX_NVCCFLAGS := -arch=$(GPU_ARCH) --expt-relaxed-constexpr \
                   $(CUKEX_CUBIN_INCLUDES) $(PRIME_DEFS)

# ─────────────────────────────────────────────────────────────────
# 编译选项 (include 要覆盖所有子目录的头)
# ─────────────────────────────────────────────────────────────────
INCLUDES := -I. -I$(SAGE2_ROOT) -I$(CUDA_HOME)/include \
            -I$(HOOK_MAIN_DIR) -I$(HOOK_COPY_DIR) -I$(HOOK_CUBIN_DIR) \
            -I$(HOOK_UVA_DIR) \
            -I$(AES_DIR)

CUKEX_INCLUDES := -I$(CUKEX_DIR) -I$(CUKEX_DIR)/host -I$(CUKEX_DIR)/include \
                  -I$(IV_DIR) -I$(HOOK_MAIN_DIR) -I$(CUDA_HOME)/include

CFLAGS := -O3 -flto -Wall -Wextra -fPIC -std=gnu11 \
          $(INCLUDES) $(PRIME_DEFS) -DUSE_GMP

CUKEX_CXXFLAGS := -O2 -fPIC -std=c++14 -fvisibility=hidden -fopenmp \
                  $(CUKEX_INCLUDES) $(PRIME_DEFS) -DUSE_GMP \
                  -DCUKEX_USE_MANAGED_MEM

EMBED_CFLAGS := -O0 -fPIC -std=gnu11

NVCC_FLAGS := -arch=$(GPU_ARCH) -Xcompiler '-fPIC' \
              $(INCLUDES) $(PRIME_DEFS) -DUSE_GMP

HOOK_LDFLAGS := -Wl,--version-script=$(HOOK_MAIN_DIR)/hook.ld -Wl,--gc-sections \
                -rdynamic
# -rdynamic: 让 backtrace_symbols_fd() 能拿到符号名 (hook_uva 的 backtrace 支持要).
# 与 hook.ld version script 不冲突: version script 依然把非白名单符号 hide 掉,
# -rdynamic 只是让 dynamic symbol table 更全 (对外部 .so 而言).

# ─────────────────────────────────────────────────────────────────
# Test 程序
# ─────────────────────────────────────────────────────────────────
TEST_SRC := test_aes_gcm.cpp
TEST_BIN := test_aes_gcm

# =============================================================================
.PHONY: all noreg noreg-verify noreg-release clean clean-release test \
        run-test run-test-big info embed cubin clean-cubin cukex-cubin deps \
        check-deps

# 构建前先自检系统依赖 (缺就明确报错; 装依赖用 `make deps`).
all: check-deps $(HOOK_LIB)

# CUDA13 control build: device helpers exist only in the embedded cubin.  The
# .so links a normal C++ Driver host implementation and therefore contains no
# nvcc fatbin constructor / __cudaRegisterFunction / __cudaGetKernel stubs.
noreg: check-deps $(NOREG_HOOK_LIB)

# Recommended CUDA 13 development output.  Keep the historical root output for
# compatibility, but publish the verified artifact and reproducibility metadata
# under build/<sm>/cuda13-noreg/ so it is not confused with the stable library.
noreg-verify: noreg
	@bad="$$(nm -D $(NOREG_HOOK_LIB) | \
	        grep -E '__cudaRegister(Function|FatBinary)|__cudaGetKernel' || true)"; \
	if [ -n "$$bad" ]; then \
	    echo "✗ CUDA Runtime registration symbols found:"; \
	    echo "$$bad"; \
	    exit 1; \
	fi
	@echo "✓ no nvcc Runtime registration symbols: $(NOREG_HOOK_LIB)"

noreg-release: noreg-verify
	@mkdir -p $(NOREG_BUILD_DIR)
	cp -p $(NOREG_HOOK_LIB) $(NOREG_RELEASE_LIB)
	@sha256sum $(NOREG_RELEASE_LIB) > $(NOREG_BUILD_DIR)/SHA256SUMS
	@{ \
	    echo "mode=cuda13-noreg"; \
	    echo "cuda_home=$(CUDA_HOME)"; \
	    echo "gpu_arch=$(GPU_ARCH)"; \
	    echo "prime_bits=$(PRIME)"; \
	    echo "source_output=$(NOREG_HOOK_LIB)"; \
	    echo "release_output=$(NOREG_RELEASE_LIB)"; \
	    echo "nvcc=$$($(NVCC) --version | tail -1)"; \
	} > $(NOREG_BUILD_DIR)/BUILD-INFO.txt
	@echo "✓ Published verified CUDA 13 noreg artifact: $(NOREG_RELEASE_LIB)"
	@cat $(NOREG_BUILD_DIR)/SHA256SUMS

$(DRIVER_HOST_OBJ): $(DRIVER_HOST_SRC)
	$(CXX) -O2 -fPIC -std=c++17 $(INCLUDES) -c $< -o $@

$(NOREG_HOOK_LIB): $(HOOK_C_OBJS) $(DRIVER_HOST_OBJ) \
                    $(CUKEX_CXX_OBJS) $(EMBED_C_OBJS) $(HOOK_MAIN_DIR)/hook.ld
	$(CXX) -shared -fPIC -O3 \
	       $(HOOK_C_OBJS) $(DRIVER_HOST_OBJ) \
	       $(CUKEX_CXX_OBJS) $(EMBED_C_OBJS) \
	       $(HOOK_LDFLAGS) \
	       -L$(CUDA_HOME)/lib64 -lcudart \
	       -L$(CUDA_HOME)/lib64/stubs -lcuda \
	       -ldl -lrt -lssl -lcrypto -lgmp -lgomp -lpthread -lzstd \
	       -o $@
	@echo "✓ Built no-registration control: $@"

# ─────────────────────────────────────────────────────────────────
# ★ 系统依赖 (干净主机首次构建前跑一次: `make deps`)
#
#   本项目依赖的系统库/工具 (非本仓库自带, 需系统安装):
#     - 构建工具 : build-essential(gcc/g++/make), xxd(vim-common), python3
#     - 加解密   : libssl-dev      (-lssl -lcrypto, OpenSSL EVP/AES-GCM/RAND)
#     - 大数运算 : libgmp-dev      (-lgmp)
#     - OpenMP   : libgomp1        (-lgomp; 一般随 gcc 自带, 保险起见列出)
#     - fatbin解压: libzstd-dev    (-lzstd, <zstd.h>)
#     - 实时库   : librt (glibc 自带, -lrt; 通常无需单独装)
#   CUDA Toolkit (nvcc / -lcudart / -lcuda) 不走 apt 通用源, 需按 NVIDIA 官方
#   指引单独安装, 故这里只检查、不代装 (见 check-deps 的提示)。
#
#   仅支持 Debian/Ubuntu (apt)。其它发行版请按上面清单用对应包管理器自装。
# ─────────────────────────────────────────────────────────────────
APT_PKGS := build-essential vim-common python3 \
            libssl-dev libgmp-dev libzstd-dev libgomp1

deps:
	@if ! command -v apt-get >/dev/null 2>&1; then \
	    echo "✗ 未检测到 apt-get — 本目标仅支持 Debian/Ubuntu。"; \
	    echo "  请用你的包管理器手动安装: $(APT_PKGS)"; \
	    exit 1; \
	fi
	@echo "── 安装系统依赖 (需要 sudo) ──"
	sudo apt-get update
	sudo apt-get install -y $(APT_PKGS)
	@echo "✓ 系统依赖安装完成 (CUDA Toolkit 请另按 NVIDIA 官方指引安装)"

# 构建前自检: 逐项探测工具/头/库, 缺失就汇总报错并指向 `make deps`。
# 不自动安装 (装依赖是有副作用的操作, 交给显式的 `make deps`)。
check-deps:
	@miss=""; \
	for t in $(CC) $(CXX) xxd python3; do \
	    command -v $$t >/dev/null 2>&1 || miss="$$miss $$t"; \
	done; \
	command -v $(NVCC) >/dev/null 2>&1 || miss="$$miss nvcc(CUDA-Toolkit)"; \
	echo 'int main(){return 0;}' | $(CC) -lssl -lcrypto -x c - -o /dev/null 2>/dev/null || miss="$$miss libssl-dev"; \
	echo 'int main(){return 0;}' | $(CC) -lgmp     -x c - -o /dev/null 2>/dev/null || miss="$$miss libgmp-dev"; \
	printf '#include <zstd.h>\nint main(){return 0;}\n' | $(CC) -lzstd -x c - -o /dev/null 2>/dev/null || miss="$$miss libzstd-dev"; \
	if [ -n "$$miss" ]; then \
	    echo "✗ 缺少构建依赖:$$miss"; \
	    echo "  Debian/Ubuntu 可运行:  make deps"; \
	    echo "  (CUDA Toolkit 需按 NVIDIA 官方指引单独安装, 不由 make deps 代装)"; \
	    exit 1; \
	fi; \
	echo "✓ 依赖检查通过"

info:
	@echo "=============================================="
	@echo " Build configuration"
	@echo "=============================================="
	@echo "  GPU_ARCH = $(GPU_ARCH)"
	@echo "  Output   = $(HOOK_LIB)"
	@echo "  C srcs   = $(HOOK_C_SRCS)"
	@echo "  CUKEX    = $(CUKEX_CXX_SRCS)"
	@echo "  cubins   = $(MAIN_CUBIN) $(CUKEX_CUBIN)"
	@echo "  IV_DIR   = $(IV_DIR)  (FUNCNAME=$(FUNCNAME))"
	@echo "  CUKEX_DEV= $(CUKEX_DEV_MAIN)"
	@echo "=============================================="

# ─────────────────────────────────────────────────────────────────
# 主 .so 链接
# ─────────────────────────────────────────────────────────────────
$(HOOK_LIB): $(HOOK_C_OBJS) hook_kernels.o aes_gcm.o hook_dlink.o \
             $(CUKEX_CXX_OBJS) $(EMBED_C_OBJS) $(HOOK_MAIN_DIR)/hook.ld
	$(CXX) -shared -fPIC -O3 \
	       $(HOOK_C_OBJS) \
	       hook_kernels.o aes_gcm.o hook_dlink.o \
	       $(CUKEX_CXX_OBJS) $(EMBED_C_OBJS) \
	       $(HOOK_LDFLAGS) \
	       -L$(CUDA_HOME)/lib64 -lcudart \
	       -L$(CUDA_HOME)/lib64/stubs -lcuda \
	       -ldl -lrt -lssl -lcrypto -lgmp -lgomp -lpthread -lzstd \
	       -o $(HOOK_LIB)
	@echo ""
	@echo "✓ Built: $(HOOK_LIB) for $(GPU_ARCH)"
	@size_b=$$(stat -c%s $(HOOK_LIB) 2>/dev/null || stat -f%z $(HOOK_LIB)); \
	 n_exports=$$(nm -D $(HOOK_LIB) 2>/dev/null | grep -cE ' T '); \
	 echo "  size = $$size_b bytes, $$n_exports exported symbols"

# ─────────────────────────────────────────────────────────────────
# C 源编译 (pattern rule: 任意目录下的 .c -> 同目录 .o)
#   头文件依赖用 wildcard 收集各子目录的 .h, 改头就重编.
# ─────────────────────────────────────────────────────────────────
HOOK_HDRS := $(wildcard $(HOOK_MAIN_DIR)/*.h) \
             $(wildcard $(HOOK_COPY_DIR)/*.h) \
             $(wildcard $(HOOK_CUBIN_DIR)/*.h) \
             $(wildcard $(HOOK_UVA_DIR)/*.h)

$(HOOK_MAIN_DIR)/%.o: $(HOOK_MAIN_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@
$(HOOK_COPY_DIR)/%.o: $(HOOK_COPY_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@
$(HOOK_CUBIN_DIR)/%.o: $(HOOK_CUBIN_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@
$(HOOK_UVA_DIR)/%.o: $(HOOK_UVA_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX C++ 编译 (host 在 cukex/host/, integrity 在 IV_DIR, primitive 在 hook_main/)
# ─────────────────────────────────────────────────────────────────
$(CUKEX_DIR)/host/%.o: $(CUKEX_DIR)/host/%.cpp
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

# integrity.cpp / cuda_src_cpp.cpp include "cuda_src.h", 该头由 cubin 链的
# instr_gen_addshift.py 生成 (grouped target, 见下). order-only 依赖 cuda_src.h
# 保证编这俩 .o 之前该头已存在, 且头更新不会强制重编两个 .o.
# cuda_src_cpp.cpp 本身也是 instr_gen_addshift.py 的副产物, grouped target 规则
# 会在并行 make 首次需要它时把 python 那步一次性跑出 4 个文件.
$(IV_DIR)/integrity.o: $(IV_DIR)/integrity.cpp | $(IV_DIR)/cuda_src.h
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

$(IV_DIR)/cuda_src_cpp.o: $(IV_DIR)/cuda_src_cpp.cpp | $(IV_DIR)/cuda_src.h
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

# hook_cukex_primitive.cpp -> #include "integrity.h" -> #include "cuda_src.h"
# 同样需要 order-only 依赖生成头, 否则并行 make 下 g++ 早于 grouped rule 触发.
$(HOOK_MAIN_DIR)/hook_cukex_primitive.o: $(HOOK_MAIN_DIR)/hook_cukex_primitive.cpp | $(IV_DIR)/cuda_src.h
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

# ─────────────────────────────────────────────────────────────────
# ★ xxd 生成 cubin 字节数组 (根目录), 数组名统一 g_main_cubin / g_cukex_cubin
# ─────────────────────────────────────────────────────────────────
embed_main_cubin.c: $(MAIN_CUBIN)
	xxd -i $< | sed 's/cuda_src_ptx_patched_cubin/g_main_cubin/g' > $@
	@echo "✓ generated $@ from $< (renamed to g_main_cubin)"

embed_cukex_cubin.c: $(CUKEX_CUBIN)
	xxd -i $< | sed 's/cukex_kernel_cubin/g_cukex_cubin/g' > $@
	@echo "✓ generated $@ from $< (renamed to g_cukex_cubin)"

embed_decrypt_cubin.c: $(DECRYPT_CUBIN)
	xxd -i $< | sed 's/decrypt_kernels_cubin/g_decrypt_cubin/g' > $@
	@echo "✓ generated $@ from $< (renamed to g_decrypt_cubin)"

embed_main_cubin.o: embed_main_cubin.c
	$(CC) $(EMBED_CFLAGS) -c $< -o $@

embed_cukex_cubin.o: embed_cukex_cubin.c
	$(CC) $(EMBED_CFLAGS) -c $< -o $@

embed_decrypt_cubin.o: embed_decrypt_cubin.c
	$(CC) $(EMBED_CFLAGS) -c $< -o $@

embed: $(EMBED_C_SRCS)

# ─────────────────────────────────────────────────────────────────
# ★★ Integrity cubin 生成链 (IV_DIR 源 -> 根目录 MAIN_CUBIN)
# ─────────────────────────────────────────────────────────────────

# instr_gen_addshift.py 一次执行同时产出 4 个文件. 用 grouped target (&:, GNU
# make 4.3+) 把这四份声明为「同一次 recipe 的产物」, 并行 make 里任一被需要都会
# 触发 python 一次跑完, 不会重复执行, 也不会因缺显式规则而报 "No rule to make
# target". 之前的 bug: cuda_src_cpp.cpp 只出现在 MAIN_CUBIN 的 recipe 里 (作为
# python 的副产物), 但 cuda_src_cpp.o 把它当真依赖 + order-only MAIN_CUBIN;
# 并行下 g++ 早于 cubin 链需要 .cpp -> make 找不到规则退出.
$(IV_DIR)/cuda_src_ptx.cu \
$(IV_DIR)/cuda_src.h \
$(IV_DIR)/cuda_src_cpp.cpp \
$(IV_DIR)/cuda_src_sass.sass &: $(IV_DIR)/instr_gen_addshift.py
	@echo "── [instr_gen] 运行 $< (grouped: 一次产 4 个文件) ──"
	cd $(IV_DIR) && python3 instr_gen_addshift.py

$(MAIN_CUBIN): $(IV_DIR)/cuda_src_ptx.cu $(IV_DIR)/dumper.cu \
               $(IV_DIR)/sass_compiler.py $(IV_DIR)/patch_cubin.sh
	@echo "── [cubin] 生成 $(MAIN_CUBIN) (arch=$(IV_ARCH)) ──"
	cd $(IV_DIR) && $(NVCC) cuda_src_ptx.cu dumper.cu -cubin -dlink \
	        -arch=$(IV_ARCH) -maxrregcount 32 -o cuda_src_ptx.cubin
	cd $(IV_DIR) && SM=$(IV_SM) python3 sass_compiler.py cuda_src_sass.sass \
	        checksum_function_generated.bin
	cd $(IV_DIR) && bash patch_cubin.sh cuda_src_ptx.cubin \
	        checksum_function_generated.bin $(FUNCNAME) cuda_src_ptx_patched.cubin
	cp $(IV_DIR)/cuda_src_ptx_patched.cubin $(MAIN_CUBIN)
	@echo "✓ [cubin] $(MAIN_CUBIN) ready (copied from $(IV_DIR)/)"

cubin: $(MAIN_CUBIN)

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX cubin 编译 (单文件 nvcc -cubin, 产物落根目录)
# ─────────────────────────────────────────────────────────────────
$(CUKEX_CUBIN): $(CUKEX_DEV_MAIN) $(CUKEX_DEV_HEADERS)
	@echo "── [cukex-cubin] 生成 $(CUKEX_CUBIN) (arch=$(GPU_ARCH)) ──"
	$(NVCC) -cubin $(CUKEX_NVCCFLAGS) -o $@ $(CUKEX_DEV_MAIN)
	@echo "✓ [cukex-cubin] $(CUKEX_CUBIN) ready"

cukex-cubin: $(CUKEX_CUBIN)

# 只清 cubin 链产物 (子目录中间产物 + 根目录两个 cubin)
clean-cubin:
	rm -f $(MAIN_CUBIN) $(CUKEX_CUBIN)
	rm -f $(IV_DIR)/cuda_src_ptx.cu $(IV_DIR)/cuda_src.h \
	      $(IV_DIR)/cuda_src_sass.sass $(IV_DIR)/cuda_src_cpp.cpp \
	      $(IV_DIR)/cuda_src_ptx.cubin \
	      $(IV_DIR)/checksum_function_generated.bin \
	      $(IV_DIR)/cuda_src_ptx_patched.cubin
	@echo "✓ cleaned cubin chain (+ cukex cubin)"

# ─────────────────────────────────────────────────────────────────
# CUDA 编译 (separate compilation)
# ─────────────────────────────────────────────────────────────────
hook_kernels.o: $(HOOK_KERNELS_SRC) $(AES_GCM_HDR)
	$(NVCC) $(NVCC_FLAGS) -dc $< -o $@

aes_gcm.o: $(AES_GCM_SRC) $(AES_GCM_HDR)
	$(NVCC) $(NVCC_FLAGS) -dc $< -o $@

hook_dlink.o: hook_kernels.o aes_gcm.o
	$(NVCC) -arch=$(GPU_ARCH) -Xcompiler '-fPIC' \
	        -dlink hook_kernels.o aes_gcm.o -o $@

# Standalone device image used by the Driver-only cubin decrypt hot path.
# The same device objects remain linked into the .so for the existing copy
# path; this cubin gives the launch hook stable CUfunction handles without
# re-entering libcudart while an application Runtime launch is in progress.
$(DECRYPT_CUBIN): hook_kernels.o aes_gcm.o
	$(NVCC) -arch=$(GPU_ARCH) -cubin -dlink --keep-device-functions \
	        hook_kernels.o aes_gcm.o -o $@
	@echo "✓ [driver-decrypt] $(DECRYPT_CUBIN) ready"

# =============================================================================
# AES-GCM 测试程序
# =============================================================================
test: $(TEST_BIN)

$(TEST_BIN): $(TEST_SRC) $(HOOK_LIB)
	$(CXX) -O2 -std=c++17 $(INCLUDES) \
	       $(TEST_SRC) \
	       -L. -lhook_$(GPU_ARCH) \
	       -L$(CUDA_HOME)/lib64 -lcudart \
	       -lcrypto \
	       -Wl,-rpath,'$$ORIGIN' \
	       -o $(TEST_BIN)

run-test: $(TEST_BIN)
	HOOK_PASSTHROUGH=1 LD_LIBRARY_PATH=. ./$(TEST_BIN)

run-test-big: $(TEST_BIN)
	HOOK_PASSTHROUGH=1 LD_LIBRARY_PATH=. ./$(TEST_BIN) -big

# =============================================================================
clean:
	rm -f $(HOOK_C_OBJS) $(CUKEX_CXX_OBJS) $(IV_DIR)/cuda_src_cpp.o
	rm -f hook_kernels.o aes_gcm.o hook_dlink.o
	rm -f $(DRIVER_HOST_OBJ) $(NOREG_HOOK_LIB)
	rm -f embed_main_cubin.o embed_cukex_cubin.o embed_decrypt_cubin.o
	rm -f $(HOOK_LIB) $(TEST_BIN)
	rm -f embed_main_cubin.c embed_cukex_cubin.c embed_decrypt_cubin.c
	rm -f $(MAIN_CUBIN) $(CUKEX_CUBIN) $(DECRYPT_CUBIN)
	rm -f $(IV_DIR)/cuda_src_ptx.cu $(IV_DIR)/cuda_src.h \
	      $(IV_DIR)/cuda_src_sass.sass $(IV_DIR)/cuda_src_cpp.cpp \
	      $(IV_DIR)/cuda_src_ptx.cubin \
	      $(IV_DIR)/checksum_function_generated.bin \
	      $(IV_DIR)/cuda_src_ptx_patched.cubin
	@echo "✓ cleaned (including cubin chain + cukex cubin)"

# Release outputs are deliberately preserved by `make clean`.  Removing them
# requires this explicit target, which is scoped to the configured build dir.
clean-release:
	rm -f $(NOREG_RELEASE_LIB) \
	      $(NOREG_BUILD_DIR)/SHA256SUMS \
	      $(NOREG_BUILD_DIR)/BUILD-INFO.txt
	@echo "✓ cleaned release metadata in $(NOREG_BUILD_DIR)"
