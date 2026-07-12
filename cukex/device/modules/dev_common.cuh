// =============================================================
//  dev_common.cuh
//  CUKEX device 端公共依赖入口
//
//  所有 device 模块都从这里 #include 起步。
//  本头文件汇总了三方依赖 + cukex 协议层 POD,
//  方便其它模块只 include 这一个文件就有完整的编译环境。
// =============================================================
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <cuda_runtime.h>

// ── CGBN 必须先于 cgbn.h 拿到 GMP 才能选对 CPU 端模板 ──
#ifndef USE_GMP
#define USE_GMP
#endif
#include <gmp.h>

// ── 三方依赖 ──
#include <cgbn/cgbn.h>           // -I third_party
#include <curand_kernel.h>

// ── cukex 协议层 (POD,所有侧通用) ──
#include "cukex_config.h"        // -I include
#include "cukex_protocol.h"
#include "cukex_wire.h"
