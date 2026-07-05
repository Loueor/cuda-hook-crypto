// read_kernel.cu
// 单线程 print kernel: 给一个 device 地址 addr, 从它 +0x20/0x30/0x40 各读 16 字节(4个uint32),
// 用 printf 打出来. 用来读 probe_kernel 被加载后 .text 上的真实字节.
// 编译: nvcc -arch=sm_89 -cubin read_kernel.cu -o read_kernel.cubin
extern "C" __global__ void read_text(unsigned long long addr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned int* p = (const unsigned int*)addr;
    int offs[3] = {0x20, 0x30, 0x40};
    for (int k = 0; k < 3; k++) {
        int w = offs[k] / 4;   // 字节偏移 -> uint32 下标
        // 每条指令 16 字节 = 4 个 uint32, 小端
        printf("0x%02x: %08x %08x %08x %08x\n",
               offs[k], p[w+0], p[w+1], p[w+2], p[w+3]);
    }
}
