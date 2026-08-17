#include <cuda.h>
#include <stdio.h>
#include <string.h>

#define OK(x) do{CUresult r_=(x);if(r_){fprintf(stderr,"%s rc=%d\n",#x,(int)r_);return 2;}}while(0)

static CUDA_MEMCPY3D h2d(void* h, CUdeviceptr d, size_t n)
{
    CUDA_MEMCPY3D p={0}; p.srcMemoryType=CU_MEMORYTYPE_HOST; p.srcHost=h;
    p.dstMemoryType=CU_MEMORYTYPE_DEVICE; p.dstDevice=d;
    p.WidthInBytes=n; p.Height=p.Depth=1; return p;
}
static CUDA_MEMCPY3D d2h(CUdeviceptr d, void* h, size_t n)
{
    CUDA_MEMCPY3D p={0}; p.srcMemoryType=CU_MEMORYTYPE_DEVICE; p.srcDevice=d;
    p.dstMemoryType=CU_MEMORYTYPE_HOST; p.dstHost=h;
    p.WidthInBytes=n; p.Height=p.Depth=1; return p;
}

int main(void)
{
    const size_t n=4096; OK(cuInit(0)); CUdevice dev; OK(cuDeviceGet(&dev,0));
    CUcontext c; OK(cuDevicePrimaryCtxRetain(&c,dev)); OK(cuCtxSetCurrent(c));
    void *hs=0,*hd=0; OK(cuMemHostAlloc(&hs,n,0)); OK(cuMemHostAlloc(&hd,n,0));
    CUdeviceptr d=0; OK(cuMemAlloc(&d,n));

    CUgraph bad; CUgraphNode root, hn, dn; OK(cuGraphCreate(&bad,0));
    OK(cuGraphAddEmptyNode(&root,bad,NULL,0)); CUDA_MEMCPY3D hp=h2d(hs,d,n);
    OK(cuGraphAddMemcpyNode(&hn,bad,&root,1,&hp,c)); CUDA_MEMCPY3D dp=d2h(d,hd,n);
    OK(cuGraphAddMemcpyNode(&dn,bad,&hn,1,&dp,c)); CUgraphExec bad_exec=0;
    CUresult bad_rc=cuGraphInstantiateWithFlags(&bad_exec,bad,0);

    CUgraph good; OK(cuGraphCreate(&good,0));
    OK(cuGraphAddMemcpyNode(&hn,good,NULL,0,&hp,c));
    OK(cuGraphAddMemcpyNode(&dn,good,&hn,1,&dp,c)); CUgraphExec exec=0;
    OK(cuGraphInstantiateWithFlags(&exec,good,0));
    CUgraphExecUpdateResultInfo info; memset(&info,0,sizeof(info));
    CUresult update_rc=cuGraphExecUpdate(exec,good,&info);
    printf("middle_htod_instantiate_rc=%d exec_update_rc=%d\n",
           (int)bad_rc,(int)update_rc);
    return bad_rc==CUDA_ERROR_NOT_SUPPORTED &&
           update_rc==CUDA_ERROR_NOT_SUPPORTED ? 0 : 1;
}
