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
//      [5] rng_seed              uint64_t
// =============================================================
bool CukexChannel::launch_kernel(const uint32_t* checksum_d,
                                 uint8_t*        out_device_priv_d,
                                 uint8_t*        out_device_pub_d,
                                 uint8_t*        out_aes_key_d,
                                 uint64_t        rng_seed)
{
    if (!initialized_) {
        fprintf(stderr, "[CUKEX] launch_kernel: channel not initialized\n");
        return false;
    }
    if (!checksum_d || !out_device_priv_d || !out_device_pub_d || !out_aes_key_d) {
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
    uint64_t        arg_seed         = rng_seed;
    void* args[] = {
        &arg_queue,
        &arg_cs_ptr,
        &arg_priv_ptr,
        &arg_pub_ptr,
        &arg_aes_ptr,
        &arg_seed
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
        module_ = nullptr; kernel_fn_ = nullptr;
    }

    initialized_ = false;
}