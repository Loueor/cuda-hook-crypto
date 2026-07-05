// launch_probe.c
// 加载一个 cubin, 取 probe_kernel, launch 一次 (grid=1 block=1, n=1).
// 给 cuda-gdb 用: 在 kernel 入口断点停住后读 device .text.
// 不挂任何 hook. 纯 driver.
// 编译: gcc launch_probe.c -o launch_probe -I/usr/local/cuda/include -lcuda -L/usr/local/cuda/lib64/stubs
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
static const char* es(CUresult r){const char*s=NULL;cuGetErrorString(r,&s);return s?s:"?";}
#define CK(x) do{CUresult r=(x); if(r!=CUDA_SUCCESS){fprintf(stderr,"%s: %s\n",#x,es(r));return 1;}}while(0)
int main(int argc,char**argv){
    if(argc<2){fprintf(stderr,"用法: %s <cubin>\n",argv[0]);return 2;}
    FILE*f=fopen(argv[1],"rb"); if(!f){perror("open");return 2;}
    fseek(f,0,SEEK_END);long sz=ftell(f);fseek(f,0,SEEK_SET);
    void*buf=malloc(sz); if(fread(buf,1,sz,f)!=(size_t)sz){return 2;} fclose(f);
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev,0));
    CUcontext ctx; CK(cuCtxCreate(&ctx,0,dev));
    CUmodule mod; CK(cuModuleLoadData(&mod,buf));
    printf("[launch_probe] 模块加载成功\n");
    CUfunction fn; CK(cuModuleGetFunction(&fn,mod,"probe_kernel"));
    printf("[launch_probe] 拿到 probe_kernel\n");
    CUdeviceptr d_out; CK(cuMemAlloc(&d_out,16)); CK(cuMemsetD8(d_out,0,16));
    int n=1;
    void* args[]={ &d_out, &n };
    printf("[launch_probe] launch...\n");
    CK(cuLaunchKernel(fn, 1,1,1, 1,1,1, 0, NULL, args, NULL));
    CK(cuCtxSynchronize());
    printf("[launch_probe] launch+sync 完成\n");
    cuMemFree(d_out); cuModuleUnload(mod); cuCtxDestroy(ctx); free(buf);
    return 0;
}