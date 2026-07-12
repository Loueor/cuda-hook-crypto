// dumper.cu
// 独立的工具模块，不依赖被检查的 cubin。
// 编译：
//   nvcc -arch=sm_86 -cubin dumper.cu -o dumper.cubin
//
//   - dump_gpu_mem(addr, len)          : thread 0 用 printf 逐字节显示
//   - copy_gpu_mem(src, dst, size)     : 把 [src, src+size) 拷到一段
//                                        普通 global memory (dst),
//                                        host 再 DtoH 拿出来

#include <cstdio>
#include <cstdint>

extern "C"
__global__ void dump_gpu_mem(unsigned long long addr,
                              unsigned long long length)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    printf("  addr   = 0x%016llx\n", addr);
    printf("  length = %llu bytes\n\n", length);

    const unsigned char *p = (const unsigned char *)addr;
    const unsigned long long ROW = 16;
    for (unsigned long long i = 0; i < length; i += ROW) {
        unsigned long long n = length - i;
        if (n > ROW) n = ROW;
        printf("  0x%016llx  |  ", addr + i);
        for (unsigned long long j = 0; j < ROW; j++) {
            if (j < n) printf("%02x ", p[i+j]);
            else       printf("   ");
        }
        printf(" |  ");
        for (unsigned long long j = 0; j < n; j++) {
            unsigned char c = p[i+j];
            printf("%c", (c>=32 && c<127) ? c : '.');
        }
        printf("\n");
    }
    printf("\n");
}

extern "C"
__global__ void copy_gpu_mem(unsigned long long src_addr,
                              unsigned long long dst_addr,
                              unsigned long long size)
{
    unsigned long long tid    = (unsigned long long)threadIdx.x
                              + (unsigned long long)blockIdx.x * blockDim.x;
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    const unsigned char *s = (const unsigned char *)src_addr;
    unsigned char       *d = (unsigned char       *)dst_addr;
    for (unsigned long long i = tid; i < size; i += stride) {
        d[i] = s[i];
    }
}
