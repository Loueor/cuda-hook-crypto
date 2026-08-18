#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { CUresult r_=(call); if(r_!=CUDA_SUCCESS){ \
 fprintf(stderr,"%s failed=%d line=%d\n",#call,(int)r_,__LINE__); return 1;} }while(0)
static const char ptx[] =
 ".version 8.0\n.target sm_80\n.address_size 64\n"
 ".visible .entry add_one(.param .u64 p){.reg .b64 %rd<2>; .reg .u32 %r<2>;"
 "ld.param.u64 %rd1,[p];ld.global.u32 %r1,[%rd1];add.u32 %r1,%r1,1;"
 "st.global.u32 [%rd1],%r1;ret;}\n";

int main(int argc,char**argv){
 const char* mode=argc>1?argv[1]:"stream_sync";
 CHECK(cuInit(0)); CUdevice dev; CHECK(cuDeviceGet(&dev,0)); CUcontext ctx;
 CHECK(cuDevicePrimaryCtxRetain(&ctx,dev)); CHECK(cuCtxSetCurrent(ctx));
 CUmodule mod; CUfunction fn; CHECK(cuModuleLoadData(&mod,ptx));
 CHECK(cuModuleGetFunction(&fn,mod,"add_one"));
 void*h=NULL; CUdeviceptr d=0; CHECK(cuMemHostAlloc(&h,4096,CU_MEMHOSTALLOC_DEVICEMAP));
 CHECK(cuMemHostGetDevicePointer(&d,h,0)); *(uint32_t*)h=41;
 void*args[]={&d}; CUDA_KERNEL_NODE_PARAMS kp; memset(&kp,0,sizeof(kp));
 kp.func=fn;kp.gridDimX=kp.gridDimY=kp.gridDimZ=1;kp.blockDimX=kp.blockDimY=kp.blockDimZ=1;kp.kernelParams=args;
 CUgraph g;CUgraphNode n;CUgraphExec e;CUstream s;CUevent ev;
 CHECK(cuGraphCreate(&g,0));CHECK(cuGraphAddKernelNode(&n,g,NULL,0,&kp));
 CHECK(cuGraphInstantiateWithFlags(&e,g,0));CHECK(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING));
 CHECK(cuEventCreate(&ev,CU_EVENT_DISABLE_TIMING));CHECK(cuGraphLaunch(e,s));CHECK(cuEventRecord(ev,s));
 CUresult rc=CUDA_SUCCESS;
 if(!strcmp(mode,"stream_sync"))rc=cuStreamSynchronize(s);
 else if(!strcmp(mode,"context_sync"))rc=cuCtxSynchronize();
 else if(!strcmp(mode,"event_sync"))rc=cuEventSynchronize(ev);
 else if(!strcmp(mode,"stream_query")){do{rc=cuStreamQuery(s);}while(rc==CUDA_ERROR_NOT_READY);}
 else if(!strcmp(mode,"event_query")){do{rc=cuEventQuery(ev);}while(rc==CUDA_ERROR_NOT_READY);}
 else return 2;
 int verified=rc==CUDA_ERROR_UNKNOWN && *(uint32_t*)h==41;
 printf("boundary=%s rc=%d value=%u verified=%d\n",mode,(int)rc,*(uint32_t*)h,verified);
 /* Error was intentionally consumed above; raw destruction must remain safe. */
 cuEventDestroy(ev);cuStreamDestroy(s);cuGraphExecDestroy(e);cuGraphDestroy(g);
 cuMemFreeHost(h);cuModuleUnload(mod);cuDevicePrimaryCtxRelease(dev);
 return verified?0:3;
}
