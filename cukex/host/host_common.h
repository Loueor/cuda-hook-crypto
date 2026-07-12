// =============================================================
//  host_common.h
//  CUKEX host 端公共依赖入口
//
//  汇总 CUDA Runtime / Driver API、协议层 POD、错误检查宏。
//  所有 host 端 .cpp 都从这里 #include 起步。
// =============================================================
#pragma once

#include <cuda.h>            // Driver API: cuModuleLoad / cuLaunchKernel / ...
#include <cuda_runtime.h>    // Runtime API: cudaMalloc / cudaMemcpy / ...
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// 协议层 POD (host / device 共享)
#include "cukex_config.h"
#include "cukex_protocol.h"
#include "cukex_wire.h"

// ── Runtime API 错误检查 ──
#define CUDA_CHECK(expr) do {                                                \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "[CUKEX] CUDA error %s:%d: %s (code %d)\n",          \
                __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e);        \
        exit(1);                                                             \
    }                                                                        \
} while(0)

// ── Driver API 错误检查 ──
#define CU_CHECK(expr) do {                                                  \
    CUresult _r = (expr);                                                    \
    if (_r != CUDA_SUCCESS) {                                                \
        const char* _msg = nullptr;                                          \
        cuGetErrorString(_r, &_msg);                                         \
        fprintf(stderr, "[CUKEX] CU error %s:%d: %s (code %d)\n",            \
                __FILE__, __LINE__, _msg ? _msg : "?", (int)_r);             \
        exit(1);                                                             \
    }                                                                        \
} while(0)
