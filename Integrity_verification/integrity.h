// =============================================================================
// integrity.h — GPU 完整性校验 (checksum) 模块对外接口
//
// ┌─────────────────────────────────────────────────────────────────────────┐
// │ ★ 公开 API — 整合/cukex 串接只需要这两个:                                │
// │     struct IntegrityResult                                                │
// │     int    run_integrity_checksum_with_modules(...)                       │
// └─────────────────────────────────────────────────────────────────────────┘
//
// 注意 (方案A 拷贝进 cukex 工程的代价):
//   cuda_src.h / cuda_src_cpp.cpp 是 checksum 工程用 instr_gen_addshift.py
//   生成的产物. 若在 checksum 工程重新生成, 需手动把新版同步到 cukex 工程,
//   否则两边 State 布局 / 算法可能不一致.
// =============================================================================

#ifndef INTEGRITY_H
#define INTEGRITY_H

#include <cuda.h>
#include <cstdint>
#include <cstddef>        // size_t
#include <cstdio>         // CUDA_DRV_CHECK 宏里的 printf
#include <cstdlib>        // CUDA_DRV_CHECK 宏里的 std::exit
#include "cuda_src.h"     // State / CpuMirror / NUM_SEGMENTS / STATE_SIZE ...

// CPU 参考实现, 由 cuda_src_cpp.cpp 提供 (extern "C").
extern "C" void checksum_kernel_reference(State* state, const CpuMirror* mirror,
                                          uint32_t grid_size, uint32_t block_size,
                                          bool copied_memory);

// 驱动调用错误检查宏.
#ifndef CUDA_DRV_CHECK
#define CUDA_DRV_CHECK(expr) do {                                              \
    CUresult err = (expr);                                                     \
    if (err != 0) {                                                            \
        const char* ptr = nullptr;                                            \
        cuGetErrorString(err, &ptr);                                          \
        printf("CUDA_DRV_CHECK %s:%d %s\n", __FILE__, __LINE__, ptr);          \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)
#endif

// =============================================================================
// ★ 公开 API
// =============================================================================

// run_integrity_checksum 的三样产出.
struct IntegrityResult {
    // 1) GPU 上的 checksum (独立 4 字节显存). 调用方负责 cuMemFree.
    //    作为 CUKEX 的 checksum_d 交出去; host 全程不读其内容.
    CUdeviceptr gpu_checksum_d = 0;
    // 2) CPU 参考 checksum (留在 CPU 侧, 供 CUKEX host 握手当 checksum).
    uint32_t    cpu_checksum   = 0;
    // 3) GPU 段计时 (秒). 预留度量点, 本步不做判定.
    double      gpu_seconds    = 0.0;
    bool        valid          = false;
};

// 完整性校验: main 和 check 两个 cubin 的 module 都由调用方传入 (已 cuModuleLoad).
// cubin 内容也由调用方以内存 buffer 传入 (ELF 布局直接从内存读, 不依赖文件路径).
// 本函数不 load / 不 unload 任何一个 module, 所有权全部归调用方.
// 用于整合链路控制加载顺序 (先主后 check), 且各 cubin 全程只加载一次.
//   main_buf/main_len   : 主 cubin 内存字节 (含 checksum_kernel / copy_gpu_mem)
//   kernel_name         : checksum kernel 名 (一般 "checksum_kernel")
//   check_buf/check_len : 被校验的 cubin 内存字节 (cukex_kernel)
//   main_mod            : 主 cubin 已加载好的 module
//   check_mod           : check cubin 已加载好的 module
//   gridSize/blockSize  : <=0 时自动选
//   warmup_iters        : GPU warm-up 空跑次数 (整合链路一般 0)
//   out                 : 三样产出
//   返回 0 成功; 非 0 失败.
int run_integrity_checksum_with_modules(const uint8_t* main_buf, size_t main_len,
                                        const char* kernel_name,
                                        const uint8_t* check_buf, size_t check_len,
                                        CUmodule main_mod,
                                        CUmodule check_mod,
                                        int gridSize, int blockSize,
                                        int warmup_iters,
                                        IntegrityResult* out);

#endif // INTEGRITY_H
