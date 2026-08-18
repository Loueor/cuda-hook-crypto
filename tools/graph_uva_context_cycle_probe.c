#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do{CUresult r=(x);if(r){fprintf(stderr,"%s=%d line=%d\n",#x,(int)r,__LINE__);return r;}}while(0)
static const char ptx[]={
 ".version 8.0\n.target sm_80\n.address_size 64\n"
 ".visible .entry inc(.param .u64 p){.reg .b64 %rd<2>;.reg .u32 %r<2>;"
 "ld.param.u64 %rd1,[p];ld.global.u32 %r1,[%rd1];add.u32 %r1,%r1,1;"
 "st.global.u32 [%rd1],%r1;ret;}\n"};
static int cycle(CUdevice dev,int index){
 CUcontext c;TRY(cuCtxCreate(&c,0,dev));CUmodule m;CUfunction f;TRY(cuModuleLoadData(&m,ptx));TRY(cuModuleGetFunction(&f,m,"inc"));
 void*h=0;CUdeviceptr d=0;TRY(cuMemHostAlloc(&h,4096,CU_MEMHOSTALLOC_DEVICEMAP));TRY(cuMemHostGetDevicePointer(&d,h,0));*(uint32_t*)h=100+index;
 void*a[]={&d};CUDA_KERNEL_NODE_PARAMS k;memset(&k,0,sizeof(k));k.func=f;k.gridDimX=k.gridDimY=k.gridDimZ=1;k.blockDimX=k.blockDimY=k.blockDimZ=1;k.kernelParams=a;
 CUgraph g;CUgraphNode n;CUgraphExec e;CUstream s;TRY(cuGraphCreate(&g,0));TRY(cuGraphAddKernelNode(&n,g,0,0,&k));TRY(cuGraphInstantiateWithFlags(&e,g,0));TRY(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING));TRY(cuGraphLaunch(e,s));TRY(cuStreamSynchronize(s));
 int ok=*(uint32_t*)h==101u+(uint32_t)index;printf("cycle=%d context=%p value=%u verified=%d\n",index,(void*)c,*(uint32_t*)h,ok);
 TRY(cuStreamDestroy(s));TRY(cuGraphExecDestroy(e));TRY(cuGraphDestroy(g));TRY(cuMemFreeHost(h));TRY(cuModuleUnload(m));TRY(cuCtxDestroy(c));return ok?0:900;
}
int main(){TRY(cuInit(0));CUdevice d;TRY(cuDeviceGet(&d,0));int r=cycle(d,0);if(r)return r;r=cycle(d,1);return r;}
