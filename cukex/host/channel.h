// =============================================================
//  channel.h
//  CUKEX host 端 CUDA 编排层
//
//  CukexChannel 类管理:
//      - Cubin module 加载 (Driver API)
//      - Kernel function handle
//      - host↔device 通信队列 (编译期选择 pinned / managed)
//      - CUDA stream
//
//  Channel 不拥有任何"计算输出"buffer。所有 GPU 上的输入/输出 buffer
//  (checksum / device_priv / device_pub / aes_key) 都由调用方预分配,
//  通过 launch_kernel 传指针进来。这样握手返回后,密钥就在调用方手里的
//  GPU 显存上,下游 GPU 代码可以直接使用,无需 H2D 拷贝。
//
//  通信内存模式 (Makefile 的 COMM_MODE 决定):
//      CUKEX_USE_MAPPED_PINNED  → cudaHostAlloc + Mapped pinned
//      CUKEX_USE_MANAGED_MEM    → cudaMallocManaged (unified memory)
// =============================================================
#pragma once
#include "host_common.h"

#if !defined(CUKEX_USE_MAPPED_PINNED) && !defined(CUKEX_USE_MANAGED_MEM)
#  error "Must define CUKEX_USE_MAPPED_PINNED or CUKEX_USE_MANAGED_MEM " \
         "(set via Makefile COMM_MODE=MAPPED or COMM_MODE=MANAGED)"
#endif

class CukexChannel {
public:
    CukexChannel() = default;
    ~CukexChannel() { shutdown(); }

    CukexChannel(const CukexChannel&)            = delete;
    CukexChannel& operator=(const CukexChannel&) = delete;

    // ── 1. 初始化 ──
    bool init(const char* cubin_path, int device_id = 0);

    // ── 1b. 用外部已建好的 ctx + 外部已加载好的 module 初始化 ──
    //
    //   整合链路用: cukex_kernel.cubin 只加载一次 (由上层 integrate_main load),
    //   校验和执行共用同一份显存 module. 本接口跳过 cuModuleLoad, 直接用传入的
    //   module 取 cukex_kernel 函数. shutdown 时不 unload 这个 module (归上层).
    bool init_with_module(CUcontext ctx, CUmodule mod, int device_id = 0);

    // ── 2. 异步启动 kernel ──
    //
    //   checksum_d         : GPU 上 32-bit 完整性校验和 (input)
    //   out_device_priv_d  : GPU 上 PRIME_BYTES buffer (output, device 私钥)
    //   out_device_pub_d   : GPU 上 PRIME_BYTES buffer (output, device 公钥)
    //   out_aes_key_d      : GPU 上 16 字节 buffer (output, AES-128 主密钥)
    //   entropy_pool_d     : GPU 上 ENTROPY_POOL_BYTES 真随机熵池 (input,
    //                        由 generate_entropy_pool 预产)
    //
    //   所有 GPU buffer 由调用方分配/释放,Channel 不接管。
    bool launch_kernel(const uint32_t* checksum_d,
                       uint8_t*        out_device_priv_d,
                       uint8_t*        out_device_pub_d,
                       uint8_t*        out_aes_key_d,
                       const uint8_t*  entropy_pool_d);

    // ── 2b. 用 grid 级 race-condition TRNG 产真随机熵池 ──
    //
    //   在 GPU 显存 entropy_pool_d 里填满 pool_bytes 字节物理真随机。
    //   内部用 cuLaunchCooperativeKernel 分多轮跑 cukex_trng_kernel,
    //   每轮 (block线程数/8) 字节, DtoD 拼进熵池, 每轮 memset reset 竞态源。
    //   block 数按 cudaOccupancyMaxActiveBlocksPerMultiprocessor 动态取,
    //   兼容 sm_86 / sm_89, 不会因共驻留超限 launch 失败。
    //
    //   entropy_pool_d : 调用方预分配的 GPU buffer (>= pool_bytes)
    //   pool_bytes     : 要产的字节数 (KEX 用 ENTROPY_POOL_BYTES = 512)
    //   返回 true 成功, 熵池已可被 launch_kernel 使用。
    bool generate_entropy_pool(uint8_t* entropy_pool_d, uint32_t pool_bytes);

    // ── 3. 通信原语 ──
    volatile CukexCommQueue* queue() { return queue_h_; }

    void submit_request();
    bool wait_for_response(int timeout_ms = 10000);
    bool wait_for_kernel_done();

    // ── 4. 清理 ──
    void shutdown();

    // ── 暴露 stream 给外部 (hook 场景下完整性 kernel 可共用) ──
    cudaStream_t stream() const { return stream_; }

private:
    // 公共后半段: (cuModuleLoad 或用外部 module) → getfunction → 分配队列 → stream.
    //   ext_mod != nullptr: 用外部 module, 不 load, 不拥有 (shutdown 不 unload).
    //   ext_mod == nullptr: 走 cubin_path 自己 load, 拥有 (shutdown 负责 unload).
    bool init_after_context(const char* cubin_path, CUmodule ext_mod = nullptr);

    // TRNG 惰性初始化: 取 cukex_trng_kernel handle, 按共驻留上限定 block 数,
    // 分配竞态缓冲 dX_/dR_。首次 generate_entropy_pool 时调用一次。
    bool ensure_trng_ready();

    bool                    initialized_ = false;
    bool                    own_module_  = true;   // 是否由本对象 load (决定是否 unload)
    int                     device_id_   = 0;

    CUmodule                module_      = nullptr;
    CUfunction              kernel_fn_   = nullptr;
    CUfunction              trng_fn_     = nullptr;   // cukex_trng_kernel (同一 cubin)

    // TRNG 竞态缓冲 (跨轮复用, 首次用时惰性分配, shutdown 释放):
    //   dX_ : 竞态工作区 (trng_work_bytes_ 字节, 每轮 memset 0 reset)
    //   dR_ : 单轮输出 (trng_chunk_bytes_ 字节)
    uint8_t*                dX_          = nullptr;
    uint8_t*                dR_          = nullptr;
    int                     trng_blocks_        = 0;   // 共驻留上限内的实际 block 数
    int                     trng_threads_       = 1024;// 每 block 线程数 (= 竞态字节数)
    uint32_t                trng_work_bytes_    = 0;   // = trng_threads_
    uint32_t                trng_chunk_bytes_   = 0;   // = trng_threads_ / 8 (每轮产量)

    // 通信队列的两个指针:
    //   MAPPED 模式:queue_h_ 是 pinned host 视图,queue_d_ 是 device 视图
    //   MANAGED 模式:queue_h_ == queue_d_,都指向同一块 unified memory
    CukexCommQueue*         queue_h_     = nullptr;
    CukexCommQueue*         queue_d_     = nullptr;
    cudaStream_t            stream_      = nullptr;
};