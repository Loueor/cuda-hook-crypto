// probe_kernel.cu
// 最简单、好 launch 的 kernel, 专门用来做"不挂 hook, 纯 driver 加载被改坏的 cubin,
// 看 driver 会不会把被改指令换成 BRA 跳桩"的实验.
// extern "C" 让函数名就是 probe_kernel (不 mangle), 好认好 launch.
extern "C" __global__ void probe_kernel(int* out, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        out[i] = i * 2 + 1;   // 制造若干条真实指令, 保证 .text 覆盖到 0x40 以上
    }
}
