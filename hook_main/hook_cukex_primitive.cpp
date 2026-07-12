// =============================================================================
// hook_cukex_primitive.cpp — CUKEX 原语封装 (完整性校验 + 密钥派生)
//
// 对外只暴露一个 C 接口:
//     int cukex_derive_key(uint8_t out_key[16], void** out_aes_key_d);
//
// 被 hook_kernels.cu 的 hook_cuda_init() 在锁内调用一次 (进程内单次由 caller
// 的 g_init_mutex + g_initialized 保证, 本文件不再加进程内单例锁)。
//
// ── 原语 = 不可分割的两步, 顺序固定 ──
//   1) 完整性校验 (checksum): 占满 GPU, 对 cukex cubin 显存做防篡改校验。
//   2) 密钥派生 (CUKEX / DH 握手): 派生 AES-128 主密钥。
//   校验结果不与硬编码比对, 而是内生绑进握手的 HMAC —— 篡改 → 派生不出一致密钥。
//
// ── 产出 (两份同值的 AES-128 密钥) ──
//   out_key[16]    : host 侧那份。caller 缓存进 g_cukex_host_key, 供 CPU 链路
//                    (copy hook 的 OpenSSL AES-GCM) 用。
//   *out_aes_key_d : GPU 显存里 device 独立派生那份的指针。所有权移交 caller,
//                    caller 用它在 GPU 上展开轮密钥 + H 幂后自行 cudaFree。
//                    ★ 本文件不 free 它 (free 了下游 GPU 加解密就没密钥了)。
//   返回 0 成功; 非 0 失败。
//
// ── 三层锁里本文件负责的两层 ──
//   flock (/tmp/cukex_primitive.lock) : 进程间互斥, 全机同一时刻只一个进程跑
//                                       原语 (原语占满 GPU)。失败 → abort。
//   g_in_hook = 1                     : 防递归, 原语内部的 cuModuleLoadData /
//                                       cuMemcpy / launch 被 hook 识别为自己人
//                                       而 passthrough, 不被本库 hook 拦截。
//   (进程内单次的 g_init_mutex 在 caller hook_cuda_init, 不在这里。)
//
// ── context ──
//   caller (hook_cuda_init) 进来前已 cuDevicePrimaryCtxRetain + cuCtxSetCurrent,
//   即调用本函数时 current context 已经是 primary context。本文件只读不写:
//   cuCtxGetCurrent 拿 ctx、cuCtxGetDevice 拿 dev, 传给 channel, 绝不自己
//   retain/create/set/release context (那是 caller 的生命周期职责)。
//
// ── cubin 加载顺序 (严格复现 demo / 原版 checksum 工程) ──
//   先 load 主 cubin (g_main_cubin), 再 load check cubin (g_cukex_cubin)。
//   每个全程只加载一次。谁 load 谁 unload (本文件 load 的两个 module 本文件
//   unload)。顺序错 → 两 module 相对显存布局变 → checksum 不稳定 → 与
//   GPU/CPU 参考对不上。
//
// 编译: g++ -fvisibility=hidden ... (符号默认隐藏, 配合 hook.ld 不导出 cukex_*)
// =============================================================================

#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fcntl.h>          // open / O_*
#include <unistd.h>         // close
#include <sys/file.h>       // flock

// hook 侧: 需要 g_in_hook 和 hook_log 两个符号。
//   ★ 不能 #include "hook_common.h": 它内部自己 typedef 了一套 CUDA 类型
//     (CUresult=int / CUcontext=void* / CUdeviceptr=void* ...) 用于不依赖
//     cuda.h; 而本文件 + cukex (host_common.h) 用真 <cuda.h> 的类型
//     (CUresult=enum / CUdeviceptr=unsigned long long ...)。两套同名 typedef
//     在同一编译单元冲突, 必然编译报错。故只手动 extern 需要的符号。
//   g_in_hook : hook_common.h 的 'extern __thread int g_in_hook;' (C linkage)。
//   hook_log  : hook 统一日志后端 (签名照抄 hook_common.h)。接入它后, primitive
//               的日志和其它 hook 模块走同一套 (受 HOOK_LOG_LEVEL/MODULES 控制)。
extern "C" {
    extern __thread int g_in_hook;
    void hook_log(int level, unsigned int module_bit, const char* module_name,
                  const char* file, int line, const char* fmt, ...)
        __attribute__((format(printf, 6, 7)));
}

// 接入 hook log 系统的本地宏 (值照抄 hook_common.h, 稳定枚举):
//   level: ERROR=0 WARN=1 INFO=2 DEBUG=3 ; module: COMMON=0x01 (primitive 归通用)。
//   注: hook_log 受 HOOK_LOG_LEVEL 控制 (默认 WARN, 故 PRIM_LOG_I 默认不显示,
//   需 HOOK_LOG_LEVEL=info)。致命路径 (abort 前) 仍额外 fprintf(stderr) 确保可见。
#define PRIM_LOG_E(...) hook_log(0, 0x01, "CUKEX-PRIM", __FILE__, __LINE__, __VA_ARGS__)
#define PRIM_LOG_W(...) hook_log(1, 0x01, "CUKEX-PRIM", __FILE__, __LINE__, __VA_ARGS__)
#define PRIM_LOG_I(...) hook_log(2, 0x01, "CUKEX-PRIM", __FILE__, __LINE__, __VA_ARGS__)

// cukex host 侧接口
#include "host_common.h"    // PRIME_BYTES / GEN_BYTES / AES_128_KEY_LENGTH_BYTES / PRIME_BITS / CU_CHECK
#include "channel.h"        // CukexChannel
#include "handshake.h"      // cukex_establish_session
#include "crypto_host.h"    // host_be_to_le_padded
#include "integrity.h"      // run_integrity_checksum_with_modules / IntegrityResult

// xxd 生成的两个 cubin 字节数组 (Makefile 用 xxd + sed 统一改名)。
//   embed_main_cubin.c  → g_main_cubin  / g_main_cubin_len
//   embed_cukex_cubin.c → g_cukex_cubin / g_cukex_cubin_len
// 生成的 _len 是 'unsigned int'; 这里 extern 同型, 链接按符号名匹配。
extern "C" {
    extern const unsigned char g_main_cubin[];
    extern const unsigned int  g_main_cubin_len;
    extern const unsigned char g_cukex_cubin[];
    extern const unsigned int  g_cukex_cubin_len;
}

// =============================================================================
//  RFC 3526 - Group 14 (2048-bit MODP) prime, big-endian (取自 cukex / demo)
//  先写死 2048-bit。host_be_to_le_padded 会转成 cukex 用的 LE wire format。
// =============================================================================
static const uint8_t RFC3526_GROUP14_PRIME_BE[256] = {
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xC9,0x0F,0xDA,0xA2,0x21,0x68,0xC2,0x34,
    0xC4,0xC6,0x62,0x8B,0x80,0xDC,0x1C,0xD1, 0x29,0x02,0x4E,0x08,0x8A,0x67,0xCC,0x74,
    0x02,0x0B,0xBE,0xA6,0x3B,0x13,0x9B,0x22, 0x51,0x4A,0x08,0x79,0x8E,0x34,0x04,0xDD,
    0xEF,0x95,0x19,0xB3,0xCD,0x3A,0x43,0x1B, 0x30,0x2B,0x0A,0x6D,0xF2,0x5F,0x14,0x37,
    0x4F,0xE1,0x35,0x6D,0x6D,0x51,0xC2,0x45, 0xE4,0x85,0xB5,0x76,0x62,0x5E,0x7E,0xC6,
    0xF4,0x4C,0x42,0xE9,0xA6,0x37,0xED,0x6B, 0x0B,0xFF,0x5C,0xB6,0xF4,0x06,0xB7,0xED,
    0xEE,0x38,0x6B,0xFB,0x5A,0x89,0x9F,0xA5, 0xAE,0x9F,0x24,0x11,0x7C,0x4B,0x1F,0xE6,
    0x49,0x28,0x66,0x51,0xEC,0xE4,0x5B,0x3D, 0xC2,0x00,0x7C,0xB8,0xA1,0x63,0xBF,0x05,
    0x98,0xDA,0x48,0x36,0x1C,0x55,0xD3,0x9A, 0x69,0x16,0x3F,0xA8,0xFD,0x24,0xCF,0x5F,
    0x83,0x65,0x5D,0x23,0xDC,0xA3,0xAD,0x96, 0x1C,0x62,0xF3,0x56,0x20,0x85,0x52,0xBB,
    0x9E,0xD5,0x29,0x07,0x70,0x96,0x96,0x6D, 0x67,0x0C,0x35,0x4E,0x4A,0xBC,0x98,0x04,
    0xF1,0x74,0x6C,0x08,0xCA,0x18,0x21,0x7C, 0x32,0x90,0x5E,0x46,0x2E,0x36,0xCE,0x3B,
    0xE3,0x9E,0x77,0x2C,0x18,0x0E,0x86,0x03, 0x9B,0x27,0x83,0xA2,0xEC,0x07,0xA2,0x8F,
    0xB5,0xC5,0x5D,0xF0,0x6F,0x4C,0x52,0xC9, 0xDE,0x2B,0xCB,0xF6,0x95,0x58,0x17,0x18,
    0x39,0x95,0x49,0x7C,0xEA,0x95,0x6A,0xE5, 0x15,0xD2,0x26,0x18,0x98,0xFA,0x05,0x10,
    0x15,0x72,0x8E,0x5A,0x8A,0xAC,0xAA,0x68, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
};
static const uint8_t GENERATOR_BYTE = 0x02;

static const char* CUKEX_LOCK_PATH      = "/tmp/cukex_primitive.lock";
static const char* CHECKSUM_KERNEL_NAME = "checksum_kernel";

// 失败即终止: 校验失败 / 锁失败都属于"不能继续运行"的状态。
//   校验失败是安全事件; flock 失败按你的决定也 abort。
#define PRIM_FATAL(msg) do {                                                   \
    PRIM_LOG_E("FATAL: %s — aborting", (msg));                                 \
    fprintf(stderr, "[CUKEX-PRIM] FATAL: %s — aborting\n", (msg));             \
    fflush(stderr);                                                            \
    abort();                                                                   \
} while (0)

// =============================================================================
// cukex_derive_key
// =============================================================================
extern "C" __attribute__((visibility("hidden")))
int cukex_derive_key(uint8_t out_key[16], void** out_aes_key_d)
{
    if (!out_key || !out_aes_key_d) {
        PRIM_LOG_E("null arg");
        return -1;
    }
    *out_aes_key_d = nullptr;

    if (PRIME_BITS != 2048) {
        // prime 常量是 2048-bit 写死的; 配置不符直接拒绝 (不是运行期可恢复错误)。
        PRIM_FATAL("PRIME_BITS != 2048 (RFC3526 Group14 hard-coded for 2048-bit)");
    }

    // ── 防递归: 进入原语前置位 thread-local g_in_hook ──
    //   原语内部所有 CUDA 调用 (cuModuleLoadData / cudaMalloc / cuMemcpy /
    //   cuLaunchKernel ...) 都在本线程同步执行, 被本库的 load/copy/launch hook
    //   识别为自己人而 passthrough, 不会被加密 / 不会递归重入。
    //   保存旧值并在所有出口恢复 (此处理论恒为 0, 防御性)。
    int prev_in_hook = g_in_hook;
    g_in_hook = 1;

    // ── 进程间互斥锁 (flock): 全机同一时刻只一个进程跑原语 (原语占满 GPU) ──
    //   B 进程在此阻塞等 A 跑完, 然后各自派生各自独立的密钥。
    int lock_fd = open(CUKEX_LOCK_PATH, O_CREAT | O_RDWR, 0666);
    if (lock_fd < 0) {
        g_in_hook = prev_in_hook;
        PRIM_FATAL("open(/tmp/cukex_primitive.lock) failed");
    }
    if (flock(lock_fd, LOCK_EX) != 0) {        // 阻塞式独占锁
        close(lock_fd);
        g_in_hook = prev_in_hook;
        PRIM_FATAL("flock(LOCK_EX) failed");
    }

    // ── context: 只读复用 caller 已切好的 primary context ──
    //   caller (hook_cuda_init) 已 cuDevicePrimaryCtxRetain + cuCtxSetCurrent,
    //   此刻 current == primary。本文件不 retain / 不 create / 不 set。
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        PRIM_FATAL("cuCtxGetCurrent: no current context");
    }
    CUdevice dev = 0;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        PRIM_FATAL("cuCtxGetDevice failed");
    }
    int device_id = (int)dev;

    // ── cubin 加载: 内存版, 顺序固定 "先主后 check", 各只加载一次 ──
    //   integrity 也从同一块内存读 ELF 布局 (校验和执行用同一份字节, 天然一致)。
    CUmodule main_mod  = nullptr;
    CUmodule cukex_mod = nullptr;

    CUresult mrc = cuModuleLoadData(&main_mod, (const void*)g_main_cubin);
    if (mrc != CUDA_SUCCESS || !main_mod) {
        const char* msg = nullptr; cuGetErrorString(mrc, &msg);
        PRIM_LOG_E("cuModuleLoadData(main) failed: %s", msg ? msg : "?");
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        return -1;
    }

    CUresult lrc = cuModuleLoadData(&cukex_mod, (const void*)g_cukex_cubin);
    if (lrc != CUDA_SUCCESS || !cukex_mod) {
        const char* msg = nullptr; cuGetErrorString(lrc, &msg);
        PRIM_LOG_E("cuModuleLoadData(cukex) failed: %s", msg ? msg : "?");
        cuModuleUnload(main_mod);
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        return -1;
    }

    // ── 步骤 1: 完整性校验 (main + cukex module 都外部传入, 内存 buffer 版) ──
    //   本函数不 load / 不 unload 任何 module。失败 → abort (安全事件)。
    //
    //   grid/block 维度: 可用环境变量 CUKEX_GRID_SIZE / CUKEX_BLOCK_SIZE 覆盖,
    //   未设 (或空) → -1, 让 integrity 内部自动选 (与原硬编码 -1 行为一致)。
    //   注: hook_common 的 SUMMARY 也会 getenv 这两个变量显示 (仅显示, 各取各的)。
    int grid_size  = -1;
    int block_size = -1;
    {
        const char* gs = getenv("CUKEX_GRID_SIZE");
        const char* bs = getenv("CUKEX_BLOCK_SIZE");
        if (gs && gs[0]) grid_size  = atoi(gs);
        if (bs && bs[0]) block_size = atoi(bs);
    }

    IntegrityResult ir;
    int rc = run_integrity_checksum_with_modules(
        g_main_cubin,  (size_t)g_main_cubin_len,
        CHECKSUM_KERNEL_NAME,
        g_cukex_cubin, (size_t)g_cukex_cubin_len,
        main_mod, cukex_mod,
        grid_size, block_size, /*warmup_iters=*/0, &ir);
    if (rc != 0 || !ir.valid) {
        // 校验失败 = 严重安全事件: 不返回可用密钥, 直接终止进程。
        cuModuleUnload(cukex_mod);
        cuModuleUnload(main_mod);
        flock(lock_fd, LOCK_UN); close(lock_fd);
        // g_in_hook 不必恢复, 进程即将 abort。
        PRIM_FATAL("integrity check FAILED");
    }
    PRIM_LOG_I("integrity OK (cpu_checksum=0x%08x, grid=%d block=%d) → handshake",
               ir.cpu_checksum, grid_size, block_size);

    // ── 步骤 2: 密钥派生 (CUKEX / DH 握手), 复用同一份 cukex module 建通道 ──
    CukexChannel ch;
    if (!ch.init_with_module(ctx, cukex_mod, device_id)) {
        PRIM_LOG_E("channel init_with_module failed");
        cuMemFree(ir.gpu_checksum_d);
        cuModuleUnload(cukex_mod);
        cuModuleUnload(main_mod);
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        return -1;
    }

    // prime / generator → LE wire format
    uint8_t prime_le[PRIME_BYTES];
    if (!host_be_to_le_padded(RFC3526_GROUP14_PRIME_BE,
                              sizeof(RFC3526_GROUP14_PRIME_BE),
                              prime_le, PRIME_BYTES)) {
        PRIM_LOG_E("BE->LE conversion failed");
        ch.shutdown();
        cuMemFree(ir.gpu_checksum_d);
        cuModuleUnload(cukex_mod);
        cuModuleUnload(main_mod);
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        return -1;
    }
    uint8_t gen_le[GEN_BYTES] = { GENERATOR_BYTE };

    // cukex 握手的 GPU 输出 buffer (调用方分配/释放, channel 不接管):
    //   device_priv_d / device_pub_d : 中间量, 用完即 free。
    //   aes_key_d                    : GPU 那份主密钥, 成功后所有权移交 caller,
    //                                  本文件 *不* free。
    uint8_t* device_priv_d = nullptr;
    uint8_t* device_pub_d  = nullptr;
    uint8_t* aes_key_d     = nullptr;
    if (cudaMalloc((void**)&device_priv_d, PRIME_BYTES)              != cudaSuccess ||
        cudaMalloc((void**)&device_pub_d,  PRIME_BYTES)              != cudaSuccess ||
        cudaMalloc((void**)&aes_key_d,     AES_128_KEY_LENGTH_BYTES) != cudaSuccess) {
        PRIM_LOG_E("cudaMalloc output buffers failed");
        if (device_priv_d) cudaFree(device_priv_d);
        if (device_pub_d)  cudaFree(device_pub_d);
        if (aes_key_d)     cudaFree(aes_key_d);
        ch.shutdown();
        cuMemFree(ir.gpu_checksum_d);
        cuModuleUnload(cukex_mod);
        cuModuleUnload(main_mod);
        flock(lock_fd, LOCK_UN); close(lock_fd);
        g_in_hook = prev_in_hook;
        return -1;
    }

    // 握手: ir.cpu_checksum 当 host 侧 checksum; ir.gpu_checksum_d 当 GPU 侧
    //   checksum 显存。out_host_aes_key 收 host 那份 16B 主密钥 (协议保证与
    //   GPU 那份 aes_key_d 同值)。device_pub 对照本文件不需要, 传 nullptr。
    uint8_t host_aes_key[AES_128_KEY_LENGTH_BYTES];
    bool ok = cukex_establish_session(
        ch,
        ir.cpu_checksum,                          // host 侧 checksum
        (const uint32_t*)ir.gpu_checksum_d,       // GPU 侧 checksum 显存
        device_priv_d, device_pub_d, aes_key_d,
        prime_le, PRIME_BYTES,
        gen_le,   GEN_BYTES,
        host_aes_key, /*out_host_device_pub=*/nullptr);

    if (!ok) {
        // 握手失败 = 篡改的主检测点 (校验结果内生绑进握手 HMAC, cubin 被改 →
        // HMAC 对不上 → 这里 false)。按设计一: 与 integrity 失败同等对待, abort。
        // 清零敏感 buffer 后终止 (abort 前尽量不留明文密钥残迹)。
        cudaMemset(aes_key_d, 0, AES_128_KEY_LENGTH_BYTES); cudaFree(aes_key_d);
        cudaMemset(device_priv_d, 0, PRIME_BYTES);          cudaFree(device_priv_d);
        cudaFree(device_pub_d);
        volatile uint8_t* vh = (volatile uint8_t*)host_aes_key;
        for (uint32_t i = 0; i < AES_128_KEY_LENGTH_BYTES; ++i) vh[i] = 0;
        ch.shutdown();
        cuMemFree(ir.gpu_checksum_d);
        cuModuleUnload(cukex_mod);
        cuModuleUnload(main_mod);
        flock(lock_fd, LOCK_UN); close(lock_fd);
        // g_in_hook 不必恢复, 进程即将 abort。
        PRIM_FATAL("KEX (handshake) FAILED");
    }

    // ── 可选自验证 (CUKEX_VERIFY_KEY=1): DtoH 拷 GPU 那份 aes_key, 与 host 那份对比 ──
    //   ★ 安全提示: 这会把 GPU 密钥拷回 CPU, 违反 "GPU 密钥不回 CPU" 的设计,
    //     仅供调试/链路验证。生产环境务必不设此变量 (默认关闭)。
    //   不一致 = 派生链路有 bug (host/device 算出不同 key) → 按 fail-closed abort。
    {
        const char* vk = getenv("CUKEX_VERIFY_KEY");
        if (vk && vk[0] && vk[0] != '0') {
            uint8_t gpu_aes_key[AES_128_KEY_LENGTH_BYTES];
            cudaError_t ce = cudaMemcpy(gpu_aes_key, aes_key_d,
                                        AES_128_KEY_LENGTH_BYTES,
                                        cudaMemcpyDeviceToHost);
            if (ce != cudaSuccess) {
                // 拷不回来无法验证 — 当作严重错误 (要么 GPU 出问题, 要么 key 不可读)。
                cudaMemset(aes_key_d, 0, AES_128_KEY_LENGTH_BYTES); cudaFree(aes_key_d);
                cudaMemset(device_priv_d, 0, PRIME_BYTES);          cudaFree(device_priv_d);
                cudaFree(device_pub_d);
                volatile uint8_t* vh = (volatile uint8_t*)host_aes_key;
                for (uint32_t i = 0; i < AES_128_KEY_LENGTH_BYTES; ++i) vh[i] = 0;
                ch.shutdown();
                cuMemFree(ir.gpu_checksum_d);
                cuModuleUnload(cukex_mod);
                cuModuleUnload(main_mod);
                flock(lock_fd, LOCK_UN); close(lock_fd);
                PRIM_FATAL("CUKEX_VERIFY_KEY: cudaMemcpy(aes_key DtoH) failed");
            }
            int mism = memcmp(gpu_aes_key, host_aes_key, AES_128_KEY_LENGTH_BYTES);
            // 清零拷回的 GPU 密钥副本 (验证完即焚, 不留 CPU 残迹)。
            {
                volatile uint8_t* vg = (volatile uint8_t*)gpu_aes_key;
                for (uint32_t i = 0; i < AES_128_KEY_LENGTH_BYTES; ++i) vg[i] = 0;
            }
            if (mism != 0) {
                // host / GPU 两份 key 不一致 = 派生链路 bug → fail-closed abort。
                cudaMemset(aes_key_d, 0, AES_128_KEY_LENGTH_BYTES); cudaFree(aes_key_d);
                cudaMemset(device_priv_d, 0, PRIME_BYTES);          cudaFree(device_priv_d);
                cudaFree(device_pub_d);
                volatile uint8_t* vh = (volatile uint8_t*)host_aes_key;
                for (uint32_t i = 0; i < AES_128_KEY_LENGTH_BYTES; ++i) vh[i] = 0;
                ch.shutdown();
                cuMemFree(ir.gpu_checksum_d);
                cuModuleUnload(cukex_mod);
                cuModuleUnload(main_mod);
                flock(lock_fd, LOCK_UN); close(lock_fd);
                PRIM_FATAL("CUKEX_VERIFY_KEY: host/GPU AES key MISMATCH (派生链路 bug)");
            }
            PRIM_LOG_I("CUKEX_VERIFY_KEY: host/GPU AES key MATCH (16B identical)");
        }
    }

    // ── 成功: 交付两份密钥 ──
    //   host 那份 → out_key (caller 缓存进 g_cukex_host_key)。
    memcpy(out_key, host_aes_key, AES_128_KEY_LENGTH_BYTES);
    //   GPU 那份 → *out_aes_key_d (所有权移交 caller; 本文件不 free)。
    *out_aes_key_d = aes_key_d;

    // 清零握手中间量 + host 临时副本 (out_key 已留, host_aes_key 可清)。
    cudaMemset(device_priv_d, 0, PRIME_BYTES); cudaFree(device_priv_d);
    cudaFree(device_pub_d);
    {
        volatile uint8_t* vh = (volatile uint8_t*)host_aes_key;
        for (uint32_t i = 0; i < AES_128_KEY_LENGTH_BYTES; ++i) vh[i] = 0;
    }

    // ── 清理: 谁 load 谁 unload。channel own_module_==false, shutdown 不 unload ──
    ch.shutdown();
    cuMemFree(ir.gpu_checksum_d);   // checksum 显存归调用方释放
    cuModuleUnload(cukex_mod);      // 本文件 load 的, 本文件 unload
    cuModuleUnload(main_mod);

    flock(lock_fd, LOCK_UN);
    close(lock_fd);
    g_in_hook = prev_in_hook;

    PRIM_LOG_I("CUKEX primitive done: keys derived (host + GPU), integrity+handshake OK");
    return 0;
}