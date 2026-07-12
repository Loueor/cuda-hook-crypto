// =============================================================
//  channel.cpp
//  CUKEX host 端 CUDA 编排实现
// =============================================================
#include "channel.h"
#include <chrono>

// =============================================================
//  init  — 自建 context (原行为, 不变)
// =============================================================
bool CukexChannel::init(const char* cubin_path, int device_id)
{
    device_id_ = device_id;

    CU_CHECK(cuInit(0));

    CUdevice cu_dev;
    CU_CHECK(cuDeviceGet(&cu_dev, device_id_));

    CUDA_CHECK(cudaSetDevice(device_id_));

    return init_after_context(cubin_path);
}

// =============================================================
//  init_with_module  — 外部 ctx + 外部已加载 module (整合链路)
//
//  跳过 cuModuleLoad, 直接用传入的 module. shutdown 不 unload 它.
// =============================================================
bool CukexChannel::init_with_module(CUcontext ctx, CUmodule mod, int device_id)
{
    device_id_ = device_id;

    CUresult rc = cuCtxSetCurrent(ctx);
    if (rc != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(rc, &msg);
        fprintf(stderr, "[CUKEX] init_with_module: cuCtxSetCurrent failed: %s\n",
                msg ? msg : "?");
        return false;
    }

    CUDA_CHECK(cudaSetDevice(device_id_));

    // cubin_path 传 nullptr (ext_mod 非空时不会用到).
    return init_after_context(nullptr, mod);
}

// =============================================================
//  init_after_context  — 两条 init 路径的公共后半段
//
//  前置: 当前 context 已就绪, device 已选好 (cudaSetDevice 已调).
//  做: (MAPPED 下设 MapHost flag) → cuModuleLoad → 取 kernel →
//      分配通信队列 → 建 stream.
// =============================================================
bool CukexChannel::init_after_context(const char* cubin_path, CUmodule ext_mod)
{
#ifdef CUKEX_USE_MAPPED_PINNED
    // Mapped pinned 模式必须设 cudaDeviceMapHost flag。
    // 若已激活 (hook / 外部 context 场景),cudaErrorSetOnActiveProcess 容错处理。
    {
        cudaError_t flag_rc = cudaSetDeviceFlags(cudaDeviceMapHost);
        if (flag_rc != cudaSuccess && flag_rc != cudaErrorSetOnActiveProcess) {
            fprintf(stderr, "[CUKEX] cudaSetDeviceFlags failed: %s\n",
                    cudaGetErrorString(flag_rc));
            return false;
        }
        cudaGetLastError();
    }
#endif

    if (ext_mod) {
        // 外部传入的 module: 不 load, 不拥有.
        module_     = ext_mod;
        own_module_ = false;
    } else {
        // 自己 load, 拥有.
        CUresult rc = cuModuleLoad(&module_, cubin_path);
        if (rc != CUDA_SUCCESS) {
            const char* msg = nullptr;
            cuGetErrorString(rc, &msg);
            fprintf(stderr, "[CUKEX] cuModuleLoad('%s') failed: %s\n",
                    cubin_path, msg ? msg : "?");
            return false;
        }
        own_module_ = true;
    }

    CU_CHECK(cuModuleGetFunction(&kernel_fn_, module_, "cukex_kernel"));

    // 同一 cubin 里的 grid 级 TRNG kernel。取不到不算致命 (可能是旧 cubin),
    // 留到 generate_entropy_pool 再报错。
    {
        CUresult trc = cuModuleGetFunction(&trng_fn_, module_, "cukex_trng_kernel");
        if (trc != CUDA_SUCCESS) {
            trng_fn_ = nullptr;
            fprintf(stderr, "[CUKEX] warn: cukex_trng_kernel not found in module "
                            "(entropy pool generation will fail)\n");
        }
    }

#ifdef CUKEX_USE_MAPPED_PINNED
    CUDA_CHECK(cudaHostAlloc((void**)&queue_h_, sizeof(CukexCommQueue),
                             cudaHostAllocMapped));
    memset((void*)queue_h_, 0, sizeof(CukexCommQueue));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&queue_d_, queue_h_, 0));

#elif defined(CUKEX_USE_MANAGED_MEM)
    CUDA_CHECK(cudaMallocManaged((void**)&queue_h_, sizeof(CukexCommQueue)));
    memset((void*)queue_h_, 0, sizeof(CukexCommQueue));
    queue_d_ = queue_h_;
#endif

    CUDA_CHECK(cudaStreamCreate(&stream_));

    initialized_ = true;
    return true;
}

// =============================================================
//  launch_kernel
//
//  Kernel 参数列表 (必须严格对应 cukex_kernel.cu 里的签名):
//      [0] queue_d_              CukexCommQueue*
//      [1] checksum_d            const uint32_t*
//      [2] out_device_priv_d     uint8_t*
//      [3] out_device_pub_d      uint8_t*
//      [4] out_aes_key_d         uint8_t*
//      [5] entropy_pool_d        const uint8_t*
// =============================================================
bool CukexChannel::launch_kernel(const uint32_t* checksum_d,
                                 uint8_t*        out_device_priv_d,
                                 uint8_t*        out_device_pub_d,
                                 uint8_t*        out_aes_key_d,
                                 const uint8_t*  entropy_pool_d)
{
    if (!initialized_) {
        fprintf(stderr, "[CUKEX] launch_kernel: channel not initialized\n");
        return false;
    }
    if (!checksum_d || !out_device_priv_d || !out_device_pub_d ||
        !out_aes_key_d || !entropy_pool_d) {
        fprintf(stderr, "[CUKEX] launch_kernel: null GPU pointer\n");
        return false;
    }

    // cuLaunchKernel 要的是"指向参数值的指针"的数组。
    // 对指针类型参数,数组里装的是指针变量本身的地址。
    void*           arg_queue        = (void*)queue_d_;
    const uint32_t* arg_cs_ptr       = checksum_d;
    uint8_t*        arg_priv_ptr     = out_device_priv_d;
    uint8_t*        arg_pub_ptr      = out_device_pub_d;
    uint8_t*        arg_aes_ptr      = out_aes_key_d;
    const uint8_t*  arg_entropy_ptr  = entropy_pool_d;
    void* args[] = {
        &arg_queue,
        &arg_cs_ptr,
        &arg_priv_ptr,
        &arg_pub_ptr,
        &arg_aes_ptr,
        &arg_entropy_ptr
    };

    constexpr unsigned int block_size = (PRIME_WORDS > 32) ? PRIME_WORDS : 32;

    CU_CHECK(cuLaunchKernel(kernel_fn_,
                            1, 1, 1,                // grid
                            block_size, 1, 1,       // block
                            0,                      // shared mem
                            (CUstream)stream_,
                            args,
                            nullptr));
    return true;
}

// =============================================================
//  ensure_trng_ready — TRNG 惰性初始化 (只做一次)
//
//  1. 确认 cukex_trng_kernel handle 已取到
//  2. 用 cudaOccupancyMaxActiveBlocksPerMultiprocessor 查每 SM 能驻留几个
//     block, 乘 SM 数得 grid 共驻留上限。cooperative launch 的 block 数
//     不能超它, 否则死锁/失败。取 min(期望, 上限), 兼容 sm_86/sm_89。
//  3. 分配跨轮复用的竞态缓冲 dX_ (work) / dR_ (chunk)。
// =============================================================
bool CukexChannel::ensure_trng_ready()
{
    if (dX_ && dR_ && trng_blocks_ > 0) return true;   // 已就绪

    if (!trng_fn_) {
        fprintf(stderr, "[CUKEX] TRNG: cukex_trng_kernel handle missing\n");
        return false;
    }

    // 竞态工作区大小 = 每 block 线程数 (原 TRNG: workChunkSize=1024)。
    trng_threads_     = 1024;
    trng_work_bytes_  = (uint32_t)trng_threads_;
    trng_chunk_bytes_ = (uint32_t)trng_threads_ / 8;   // 每轮产量 = 1024/8 = 128

    // ── 查共驻留上限 ──
    int dev = device_id_;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int blocks_per_sm = 0;
    // 注意: 这里要用 Runtime API 的 kernel 指针来查 occupancy。但我们持有的是
    // Driver API 的 CUfunction。改用 cuOccupancyMaxActiveBlocksPerMultiprocessor
    // (Driver API 版), 无需 Runtime 函数指针。
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                 &blocks_per_sm, trng_fn_, trng_threads_, /*dynamicSMem=*/0));
    if (blocks_per_sm < 1) blocks_per_sm = 1;

    int max_coop_blocks = blocks_per_sm * prop.multiProcessorCount;

    // 期望 block 数: 原版 32。取 min(32, 共驻留上限)。
    const int desired = 32;
    trng_blocks_ = (desired < max_coop_blocks) ? desired : max_coop_blocks;
    if (trng_blocks_ < 1) trng_blocks_ = 1;

    // ── 分配竞态缓冲 (跨轮复用) ──
    CUDA_CHECK(cudaMalloc((void**)&dX_, trng_work_bytes_));
    CUDA_CHECK(cudaMalloc((void**)&dR_, trng_chunk_bytes_));

    fprintf(stderr, "[CUKEX] TRNG ready: blocks=%d (per_sm=%d x sm=%d, cap=%d), "
                    "threads=%d, chunk=%u B\n",
            trng_blocks_, blocks_per_sm, prop.multiProcessorCount,
            max_coop_blocks, trng_threads_, trng_chunk_bytes_);
    return true;
}

// =============================================================
//  generate_entropy_pool — 多轮 cooperative launch 产真随机熵池
//
//  每轮: memset(dX_,0) reset 竞态源 → cuLaunchCooperativeKernel(trng) →
//        sync → DtoD 把 dR_ 的 chunk 拼进 entropy_pool_d 的对应段。
//  轮数 = ceil(pool_bytes / chunk)。最后一轮可能只需部分字节。
// =============================================================
bool CukexChannel::generate_entropy_pool(uint8_t* entropy_pool_d, uint32_t pool_bytes)
{
    if (!initialized_) {
        fprintf(stderr, "[CUKEX] generate_entropy_pool: channel not initialized\n");
        return false;
    }
    if (!entropy_pool_d || pool_bytes == 0) {
        fprintf(stderr, "[CUKEX] generate_entropy_pool: bad args\n");
        return false;
    }
    if (!ensure_trng_ready()) return false;

    uint32_t filled = 0;
    while (filled < pool_bytes) {
        // 每轮 reset 竞态源
        CUDA_CHECK(cudaMemsetAsync(dX_, 0, trng_work_bytes_, stream_));

        // cooperative launch: 参数 (dX_, dR_)
        void* arg_x = (void*)dX_;
        void* arg_r = (void*)dR_;
        void* args[] = { &arg_x, &arg_r };

        CU_CHECK(cuLaunchCooperativeKernel(
                     trng_fn_,
                     trng_blocks_, 1, 1,             // grid
                     trng_threads_, 1, 1,            // block
                     0,                              // shared mem
                     (CUstream)stream_,
                     args));

        // 等这一轮产完 (下一轮要复用 dX_/dR_, 且要读 dR_)
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        // 拷这一轮的有效字节到熵池 (最后一轮可能不足一个 chunk)
        uint32_t remain = pool_bytes - filled;
        uint32_t take   = (remain < trng_chunk_bytes_) ? remain : trng_chunk_bytes_;
        CUDA_CHECK(cudaMemcpyAsync(entropy_pool_d + filled, dR_, take,
                                   cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        filled += take;
    }

    return true;
}

// =============================================================
//  submit_request
// =============================================================
void CukexChannel::submit_request()
{
    __sync_synchronize();
    queue_h_->slot.status = SLOT_HOST_REQ;
    __sync_synchronize();
}

// =============================================================
//  wait_for_response
// =============================================================
bool CukexChannel::wait_for_response(int timeout_ms)
{
    volatile CukexCommSlot* slot = &queue_h_->slot;
    auto start = std::chrono::steady_clock::now();

    while (true) {
        uint8_t st = slot->status;

        if (st == SLOT_DEVICE_RSP) {
            __sync_synchronize();
            return true;
        }

        if (st == SLOT_ERROR) {
            fprintf(stderr, "[CUKEX] device set SLOT_ERROR\n");
            return false;
        }

        cudaError_t qst = cudaStreamQuery(stream_);
        if (qst == cudaSuccess) {
            st = slot->status;
            if (st == SLOT_DEVICE_RSP) return true;
            fprintf(stderr,
                    "[CUKEX] kernel exited without responding (slot.status=%u)\n",
                    (unsigned)st);
            return false;
        } else if (qst != cudaErrorNotReady) {
            fprintf(stderr, "[CUKEX] stream error: %s\n",
                    cudaGetErrorString(qst));
            return false;
        }

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start).count();
        if (elapsed > timeout_ms) {
            fprintf(stderr, "[CUKEX] wait_for_response timed out (%d ms)\n",
                    timeout_ms);
            return false;
        }

        usleep(100);
    }
}

// =============================================================
//  wait_for_kernel_done
// =============================================================
bool CukexChannel::wait_for_kernel_done()
{
    cudaError_t e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) {
        fprintf(stderr, "[CUKEX] wait_for_kernel_done failed: %s\n",
                cudaGetErrorString(e));
        return false;
    }
    return true;
}

// =============================================================
//  shutdown
// =============================================================
void CukexChannel::shutdown()
{
    if (!initialized_) return;

    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }

    // 释放 TRNG 竞态缓冲
    if (dX_) { cudaFree(dX_); dX_ = nullptr; }
    if (dR_) { cudaFree(dR_); dR_ = nullptr; }
    trng_blocks_ = 0;

    if (queue_h_) {
#ifdef CUKEX_USE_MAPPED_PINNED
        cudaFreeHost((void*)queue_h_);
#elif defined(CUKEX_USE_MANAGED_MEM)
        cudaFree((void*)queue_h_);
#endif
        queue_h_ = nullptr;
        queue_d_ = nullptr;
    }

    if (module_) {
        // 外部传入的 module (own_module_==false) 不在这里 unload, 归上层管.
        if (own_module_) cuModuleUnload(module_);
        module_ = nullptr; kernel_fn_ = nullptr; trng_fn_ = nullptr;
    }

    initialized_ = false;
}