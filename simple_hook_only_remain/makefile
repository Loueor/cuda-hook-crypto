# =============================================================================
#  Makefile — Unified Hook Library  (+ CUKEX 接入)
#
#  build:   make GPU_ARCH=sm_86    (本地 RTX 30xx 调试)
#           make GPU_ARCH=sm_89    (生产 RTX 4090 / L40)
#           make                   (默认 sm_89)
#
#  output:  libhook_$(GPU_ARCH).so      e.g. libhook_sm_89.so
#
#  ── CUKEX 接入新增 ──
#    cukex/            : cukex host 源码 (平铺) + third_party/cgbn
#    hook_cukex_primitive.cpp : 原语封装 (校验+派生, 接 hook_cuda_init)
#    cuda_src_ptx_patched.cubin / cukex_kernel.cubin : 根目录, xxd 嵌进 .so
#    embed_main_cubin.c / embed_cukex_cubin.c : xxd 自动生成 (勿手写/勿入库)
# =============================================================================

NVCC     := nvcc
CC       := gcc
CXX      := g++
GPU_ARCH ?= sm_89
PRIME    ?= 2048
PRIME_DEFS := -DPRIME_$(PRIME)

SAGE2_ROOT := ..
AES_DIR    := $(SAGE2_ROOT)/libspdm/aes

HOOK_LIB := libhook_$(GPU_ARCH).so

# ─────────────────────────────────────────────────────────────────
# 源文件分组
# ─────────────────────────────────────────────────────────────────
HOOK_C_SRCS := \
    hook_common.c \
    hook_dispatch.c \
    hook_copy.c \
    hook_cubin_parser.c \
    hook_fatbin_decompress.c \
    hook_cubin_jit.c \
    hook_cubin_meta.c \
    hook_cubin_load.c \
    hook_cubin_patch.c \
    hook_cubin_launch.c \
    hook_dbg.c \
    hook_main.c

HOOK_C_OBJS := $(HOOK_C_SRCS:.c=.o)

# ─────────────────────────────────────────────────────────────────
# CUDA 源
# ─────────────────────────────────────────────────────────────────
HOOK_KERNELS_SRC := hook_kernels.cu
AES_GCM_SRC      := $(AES_DIR)/device_aes_gcm.cu
AES_GCM_HDR      := $(AES_DIR)/device_aes_gcm.cuh

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX 源 (C++; 平铺在 cukex/) — 编进 .so
#   integrity.cpp / channel.cpp 用我改过的版本; 其余 host 端原样.
# ─────────────────────────────────────────────────────────────────
CUKEX_DIR  := cukex
CUKEX_CXX_SRCS := \
    $(CUKEX_DIR)/channel.cpp \
    $(CUKEX_DIR)/handshake.cpp \
    $(CUKEX_DIR)/codec_host.cpp \
    $(CUKEX_DIR)/crypto_host.cpp \
    $(CUKEX_DIR)/auth_host.cpp \
    $(CUKEX_DIR)/integrity.cpp \
    $(CUKEX_DIR)/cuda_src_cpp.cpp \
    hook_cukex_primitive.cpp
CUKEX_CXX_OBJS := $(CUKEX_CXX_SRCS:.cpp=.o)

# xxd 生成的 cubin 字节数组 (gcc 编)
EMBED_C_SRCS := embed_main_cubin.c embed_cukex_cubin.c
EMBED_C_OBJS := $(EMBED_C_SRCS:.c=.o)

# 根目录的两个 cubin (真机产物)
MAIN_CUBIN  := cuda_src_ptx_patched.cubin
CUKEX_CUBIN := cukex_kernel.cubin

# ─────────────────────────────────────────────────────────────────
# 编译选项
# ─────────────────────────────────────────────────────────────────
INCLUDES := -I. -I$(SAGE2_ROOT) -I/usr/local/cuda/include -I$(AES_DIR)

# CUKEX 专用 include (cukex 头; host 端用 OpenSSL 做 DH, 不依赖 CGBN)
CUKEX_INCLUDES := -I$(CUKEX_DIR) -I/usr/local/cuda/include

CFLAGS := -O3 -flto -Wall -Wextra -fPIC -std=gnu11 \
          $(INCLUDES) $(PRIME_DEFS) -DUSE_GMP

# CUKEX C++ 编译选项:
#   - 不用 -flto (避免跨语言 LTO 麻烦)
#   - -fvisibility=hidden: cukex 符号默认隐藏, 不污染 .so 导出表 (配合 hook.ld)
#   - -fopenmp: integrity.cpp / cuda_src_cpp.cpp 的 CPU 参考用
#   - PRIME_DEFS + USE_GMP: 与 cukex 工程一致
#   - CUKEX_USE_MANAGED_MEM: cukex 通信模式 (= cukex 工程 COMM_MODE=MANAGED 默认).
#     channel.h 强制要求定义此宏或 CUKEX_USE_MAPPED_PINNED 之一, 否则 #error.
CUKEX_CXXFLAGS := -O2 -fPIC -std=c++14 -fvisibility=hidden -fopenmp \
                  $(CUKEX_INCLUDES) $(PRIME_DEFS) -DUSE_GMP \
                  -DCUKEX_USE_MANAGED_MEM

# embed cubin 的 .c: 普通 gcc, 不要 -flto (纯数据数组)
EMBED_CFLAGS := -O0 -fPIC -std=gnu11

NVCC_FLAGS := -arch=$(GPU_ARCH) -Xcompiler '-fPIC' \
              $(INCLUDES) $(PRIME_DEFS) -DUSE_GMP

HOOK_LDFLAGS := -Wl,--version-script=hook.ld -Wl,--gc-sections

# ─────────────────────────────────────────────────────────────────
# Test 程序
# ─────────────────────────────────────────────────────────────────
TEST_SRC := test_aes_gcm.cpp
TEST_BIN := test_aes_gcm

# =============================================================================
.PHONY: all clean test run-test run-test-big info embed

all: $(HOOK_LIB)

info:
	@echo "=============================================="
	@echo " Build configuration"
	@echo "=============================================="
	@echo "  GPU_ARCH = $(GPU_ARCH)"
	@echo "  Output   = $(HOOK_LIB)"
	@echo "  C srcs   = $(HOOK_C_SRCS)"
	@echo "  CUKEX    = $(CUKEX_CXX_SRCS)"
	@echo "  cubins   = $(MAIN_CUBIN) $(CUKEX_CUBIN)"
	@echo "=============================================="

# ─────────────────────────────────────────────────────────────────
# 主 .so 链接
#   新增: CUKEX_CXX_OBJS + EMBED_C_OBJS
#   新增库: -lssl -lcrypto (cukex crypto_host) -lgmp (DH) -lgomp (openmp)
# ─────────────────────────────────────────────────────────────────
$(HOOK_LIB): $(HOOK_C_OBJS) hook_kernels.o aes_gcm.o hook_dlink.o \
             $(CUKEX_CXX_OBJS) $(EMBED_C_OBJS) hook.ld
	$(CXX) -shared -fPIC -O3 \
	       $(HOOK_C_OBJS) \
	       hook_kernels.o aes_gcm.o hook_dlink.o \
	       $(CUKEX_CXX_OBJS) $(EMBED_C_OBJS) \
	       $(HOOK_LDFLAGS) \
	       -L/usr/local/cuda/lib64 -lcudart \
	       -L/usr/local/cuda/lib64/stubs -lcuda \
	       -ldl -lrt -lssl -lcrypto -lgmp -lgomp -lpthread \
	       -o $(HOOK_LIB)
	@echo ""
	@echo "✓ Built: $(HOOK_LIB) for $(GPU_ARCH)"
	@size_b=$$(stat -c%s $(HOOK_LIB) 2>/dev/null || stat -f%z $(HOOK_LIB)); \
	 n_exports=$$(nm -D $(HOOK_LIB) 2>/dev/null | grep -cE ' T '); \
	 echo "  size = $$size_b bytes, $$n_exports exported symbols"

# ─────────────────────────────────────────────────────────────────
# C 源编译 (hook 库本体)
#   显式列 HOOK_C_OBJS, 不用通配 %.o — 避免误套到 embed_*.o
# ─────────────────────────────────────────────────────────────────
$(HOOK_C_OBJS): %.o: %.c hook_common.h hook_dispatch.h hook_copy.h \
         hook_cubin_parser.h hook_cubin_meta.h hook_cubin_load.h \
         hook_cubin_launch.h hook_dbg.h \
         hook_fatbin_decompress.h hook_cubin_jit.h hook_cubin_patch.h
	$(CC) $(CFLAGS) -c $< -o $@

# ─────────────────────────────────────────────────────────────────
# ★ CUKEX C++ 编译
# ─────────────────────────────────────────────────────────────────
$(CUKEX_DIR)/%.o: $(CUKEX_DIR)/%.cpp
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

# primitive 在根目录, 单独一条 (include cukex/ 的头)
hook_cukex_primitive.o: hook_cukex_primitive.cpp
	$(CXX) $(CUKEX_CXXFLAGS) -c $< -o $@

# ─────────────────────────────────────────────────────────────────
# ★ xxd 生成 cubin 字节数组, 数组名统一 g_main_cubin / g_cukex_cubin
#   注意: 旧版 xxd (如 2021 版) 不支持 -n 指定变量名, 所以用 xxd -i 默认
#   按文件名生成 (cuda_src_ptx_patched.cubin → cuda_src_ptx_patched_cubin),
#   再用 sed 把数组名 + _len 名统一改成 g_main_cubin / g_cukex_cubin.
#   (兼容所有 xxd 版本.)
#   生成的 len 是 'unsigned int g_xxx_len'; 代码 extern 'const unsigned int' —
#   链接按符号名, const 限定不影响.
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
# CUDA 编译 (separate compilation: -dc, 然后 -dlink)
# ─────────────────────────────────────────────────────────────────
hook_kernels.o: $(HOOK_KERNELS_SRC) $(AES_GCM_HDR)
	$(NVCC) $(NVCC_FLAGS) -dc $< -o $@

aes_gcm.o: $(AES_GCM_SRC) $(AES_GCM_HDR)
	$(NVCC) $(NVCC_FLAGS) -dc $< -o $@

hook_dlink.o: hook_kernels.o aes_gcm.o
	$(NVCC) -arch=$(GPU_ARCH) -Xcompiler '-fPIC' \
	        -dlink hook_kernels.o aes_gcm.o -o $@

# =============================================================================
# AES-GCM 算法测试程序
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
	rm -f *.o $(CUKEX_DIR)/*.o $(HOOK_LIB) $(TEST_BIN)
	rm -f embed_main_cubin.c embed_cukex_cubin.c
	@echo "✓ cleaned"