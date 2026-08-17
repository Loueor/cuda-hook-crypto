#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define OK(x) do { CUresult r_=(x); if(r_!=CUDA_SUCCESS){fprintf(stderr,"setup %s rc=%d\n",#x,(int)r_);return 2;}}while(0)

int main(int argc, char** argv)
{
    const int dtoh_fault = argc > 1 && strcmp(argv[1], "dtoh") == 0;
    const size_t n = 1u << 20;
    OK(cuInit(0)); CUdevice dev; OK(cuDeviceGet(&dev, 0));
    CUcontext ctx; OK(cuDevicePrimaryCtxRetain(&ctx, dev)); OK(cuCtxSetCurrent(ctx));
    uint8_t *src = NULL, *dst = NULL;
    OK(cuMemHostAlloc((void**)&src, n, 0)); OK(cuMemHostAlloc((void**)&dst, n, 0));
    for (size_t i=0;i<n;++i) src[i]=(uint8_t)(i*17u+3u);
    memset(dst, 0x5a, n);
    CUdeviceptr d=0; OK(cuMemAlloc(&d,n));
    CUgraph g; CUgraphNode h,dn; OK(cuGraphCreate(&g,0));
    CUDA_MEMCPY3D hp={0}; hp.srcMemoryType=CU_MEMORYTYPE_HOST; hp.srcHost=src;
    hp.dstMemoryType=CU_MEMORYTYPE_DEVICE; hp.dstDevice=d; hp.WidthInBytes=n; hp.Height=hp.Depth=1;
    OK(cuGraphAddMemcpyNode(&h,g,NULL,0,&hp,ctx));
    CUDA_MEMCPY3D dp={0}; dp.srcMemoryType=CU_MEMORYTYPE_DEVICE; dp.srcDevice=d;
    dp.dstMemoryType=CU_MEMORYTYPE_HOST; dp.dstHost=dst; dp.WidthInBytes=n; dp.Height=dp.Depth=1;
    OK(cuGraphAddMemcpyNode(&dn,g,&h,1,&dp,ctx));
    CUgraphExec e; OK(cuGraphInstantiateWithFlags(&e,g,0));
    CUstream s; OK(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING));
    CUresult launch_rc=cuGraphLaunch(e,s);
    CUresult sync_rc=launch_rc==CUDA_SUCCESS?cuStreamSynchronize(s):launch_rc;
    size_t changed=0; for(size_t i=0;i<n;++i) if(dst[i]!=0x5a){++changed;break;}
    printf("fault=%s launch_rc=%d sync_rc=%d app_dst_changed=%zu\n",
           dtoh_fault?"dtoh":"htod",(int)launch_rc,(int)sync_rc,changed);
    return sync_rc!=CUDA_SUCCESS && changed==0 ? 0 : 1;
}
