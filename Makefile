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

NVCC     := nvcc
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
AES_DIR        := aes/aes_gcm_128
CUKEX_DIR      := cukex
IV_DIR         := Integrity_verification

HOOK_LIB := libhook_$(GPU_ARCH).so

# ─────────────────────────────────────────────────────────────────
# C 源 (带子目录前缀). obj 与源同目录 (foo.c -> foo.o).
# ─────────────────────────────────────────────────────────────────
HOOK_C_SRCS := \
    $(HOOK_MAIN_DIR)/hook_common.c \
    $(HOOK_MAIN_DIR)/hook_dispatch.c \
    $(HOOK_MAIN_DIR)/hook_dbg.c \
    $(HOOK_MAIN_DIR)/hook_main.c \
    $(HOOK_COPY_DIR)/hook_copy.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_parser.c \
    $(HOOK_CUBIN_DIR)/hook_fatbin_decompress.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_jit.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_meta.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_load.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_patch.c \
    $(HOOK_CUBIN_DIR)/hook_cubin_launch.c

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
EMBED_C_SRCS := embed_main_cubin.c embed_cukex_cubin.c
EMBED_C_OBJS := $(EMBED_C_SRCS:.c=.o)

# 根目录的两个 cubin (真机产物)
MAIN_CUBIN  := cuda_src_ptx_patched.cubin
CUKEX_CUBIN := cukex_kernel.cubin

# ─────────────────────────────────────────────────────────────────
# ★ Integrity_verification cubin 生成链变量
# ─────────────────────────────────────────────────────────────────
FUNCNAME := .text._Z12checksum_ptx5State
IV_ARCH  := $(GPU_ARCH)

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
INCLUDES := -I. -I$(SAGE2_ROOT) -I/usr/local/cuda/include \
            -I$(HOOK_MAIN_DIR) -I$(HOOK_COPY_DIR) -I$(HOOK_CUBIN_DIR) \
            -I$(AES_DIR)

CUKEX_INCLUDES := -I$(CUKEX_DIR) -I$(CUKEX_DIR)/host -I$(CUKEX_DIR)/include \
                  -I$(IV_DIR) -I$(HOOK_MAIN_DIR) -I/usr/local/cuda/include

CFLAGS := -O3 -flto -Wall -Wextra -fPIC -std=gnu11 \
          $(INCLUDES) $(PRIME_DEFS) -DUSE_GMP

CUKEX_CXXFLAGS := -O2 -fPIC -std=c++14 -fvisibility=hidden -fopenmp \
                  $(CUKEX_INCLUDES) $(PRIME_DEFS) -DUSE_GMP \
                  -DCUKEX_USE_MANAGED_MEM

EMBED_CFLAGS := -O0 -fPIC -std=gnu11

NVCC_FLAGS := -arch=$(GPU_ARCH) -Xcompiler '-fPIC' \
              $(INCLUDES) $(PRIME_DEFS) -DUSE_GMP

HOOK_LDFLAGS := -Wl,--version-script=$(HOOK_MAIN_DIR)/hook.ld -Wl,--gc-sections

# ─────────────────────────────────────────────────────────────────
# Test 程序
# ─────────────────────────────────────────────────────────────────
TEST_SRC := test_aes_gcm.cpp
TEST_BIN := test_aes_gcm

# =============================================================================
.PHONY: all clean test run-test run-test-big info embed cubin clean-cubin \
        cukex-cubin deps check-deps

# 构建前先自检系统依赖 (缺就明确报错; 装依赖用 `make deps`).
all: check-deps $(HOOK_LIB)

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
	       -L/usr/local/cuda/lib64 -lcudart \
	       -L/usr/local/cuda/lib64/stubs -lcuda \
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
             $(wildcard $(HOOK_CUBIN_DIR)/*.h)

$(HOOK_MAIN_DIR)/%.o: $(HOOK_MAIN_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@
$(HOOK_COPY_DIR)/%.o: $(HOOK_COPY_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@
$(HOOK_CUBIN_DIR)/%.o: $(HOOK_CUBIN_DIR)/%.c $(HOOK_HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX C++ 编译 (host 在 cukex/host/, integrity 在 IV_DIR, primitive 在 hook_main/)
# ─────────────────────────────────────────────────────────────────
$(CUKEX_DIR)/host/%.o: $(CUKEX_DIR)/host/%.cpp
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

# integrity.cpp / cuda_src_cpp.cpp include "cuda_src.h", 该头由 cubin 链的
# instr_gen_addshift.py 生成 (随 $(MAIN_CUBIN) 一起产出). 用 order-only 依赖 (|
# 之后) 保证编这俩 .o 之前 cuda_src.h 已存在, 又不会因 cubin 更新就强制重编.
$(IV_DIR)/integrity.o: $(IV_DIR)/integrity.cpp | $(MAIN_CUBIN)
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

$(IV_DIR)/cuda_src_cpp.o: $(IV_DIR)/cuda_src_cpp.cpp | $(MAIN_CUBIN)
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

$(HOOK_MAIN_DIR)/hook_cukex_primitive.o: $(HOOK_MAIN_DIR)/hook_cukex_primitive.cpp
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

embed_main_cubin.o: embed_main_cubin.c
	$(CC) $(EMBED_CFLAGS) -c $< -o $@

embed_cukex_cubin.o: embed_cukex_cubin.c
	$(CC) $(EMBED_CFLAGS) -c $< -o $@

embed: $(EMBED_C_SRCS)

# ─────────────────────────────────────────────────────────────────
# ★★ Integrity cubin 生成链 (IV_DIR 源 -> 根目录 MAIN_CUBIN)
# ─────────────────────────────────────────────────────────────────
$(MAIN_CUBIN): $(IV_DIR)/instr_gen_addshift.py $(IV_DIR)/dumper.cu \
               $(IV_DIR)/sass_compiler.py $(IV_DIR)/patch_cubin.sh
	@echo "── [cubin] 生成 $(MAIN_CUBIN) (arch=$(IV_ARCH)) ──"
	cd $(IV_DIR) && python3 instr_gen_addshift.py
	cd $(IV_DIR) && $(NVCC) cuda_src_ptx.cu dumper.cu -cubin -dlink \
	        -arch=$(IV_ARCH) -maxrregcount 32 -o cuda_src_ptx.cubin
	cd $(IV_DIR) && python3 sass_compiler.py cuda_src_sass.sass \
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

# =============================================================================
# AES-GCM 测试程序
# =============================================================================
test: $(TEST_BIN)

$(TEST_BIN): $(TEST_SRC) $(HOOK_LIB)
	$(CXX) -O2 -std=c++17 $(INCLUDES) \
	       $(TEST_SRC) \
	       -L. -lhook_$(GPU_ARCH) \
	       -L/usr/local/cuda/lib64 -lcudart \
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
	rm -f embed_main_cubin.o embed_cukex_cubin.o
	rm -f $(HOOK_LIB) $(TEST_BIN)
	rm -f embed_main_cubin.c embed_cukex_cubin.c
	rm -f $(MAIN_CUBIN) $(CUKEX_CUBIN)
	rm -f $(IV_DIR)/cuda_src_ptx.cu $(IV_DIR)/cuda_src.h \
	      $(IV_DIR)/cuda_src_sass.sass $(IV_DIR)/cuda_src_cpp.cpp \
	      $(IV_DIR)/cuda_src_ptx.cubin \
	      $(IV_DIR)/checksum_function_generated.bin \
	      $(IV_DIR)/cuda_src_ptx_patched.cubin
	@echo "✓ cleaned (including cubin chain + cukex cubin)"