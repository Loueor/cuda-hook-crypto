// --- DO NOT EDIT! THIS IS GENERATED FILE --- //
#pragma once

#include <cstdlib>
#include <cstdint>
#include <cassert>
#include <cstdio>

constexpr size_t STATE_SIZE = 11;
constexpr size_t NUM_SEGMENTS = 4;
constexpr size_t MEM_SIZE = 4194304;
constexpr size_t EXPECTED_CLOCKS = 71300000;

struct State {
    uint32_t c;
    uint32_t d[STATE_SIZE];
    uint32_t mem_lo[NUM_SEGMENTS];
    uint32_t mem_hi[NUM_SEGMENTS];
    uint32_t mem_mask[NUM_SEGMENTS]; // AND-mask, must be (pow2(size)-1) & ~3
};

// CPU-side mirror table for -verify path. NOT used on GPU at all.
// host_buf[s] points to a host buffer with the same bytes as the GPU
// segment described by (mem_lo[s], mem_hi[s], mem_mask[s]). Get those
// bytes via dumper.cubin (copy_gpu_mem) or any DtoH copy.
struct CpuMirror {
    uint32_t mem_lo  [NUM_SEGMENTS];
    uint32_t mem_hi  [NUM_SEGMENTS];
    uint32_t mem_mask[NUM_SEGMENTS];
    void*    host_buf[NUM_SEGMENTS];
};
