#define _GNU_SOURCE
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static const char ptx[]=
 ".version 8.0\n.target sm_80\n.address_size 64\n"
 ".visible .entry xor_words(.param .u64 p,.param .u64 count){"
 ".reg .pred %q; .reg .b32 %r<6>; .reg .b64 %rd<5>;"
 "ld.param.u64 %rd1,[p];ld.param.u64 %rd2,[count];"
 "mov.u32 %r1,%ctaid.x;mov.u32 %r2,%ntid.x;mov.u32 %r3,%tid.x;"
 "mad.lo.u32 %r4,%r1,%r2,%r3;cvt.u64.u32 %rd3,%r4;setp.ge.u64 %q,%rd3,%rd2;@%q bra done;"
 "mul.wide.u32 %rd4,%r4,4;add.u64 %rd4,%rd1,%rd4;ld.global.u32 %r5,[%rd4];xor.b32 %r5,%r5,0x01010101;st.global.u32 [%rd4],%r5;done:ret;}\n";
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return(uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;}
static void ck(CUresult r,const char*w){if(r){fprintf(stderr,"%s rc=%d\n",w,(int)r);exit(2);}}
static void run(CUfunction f,CUstream s,size_t n){void*h=0;CUdeviceptr p=0;ck(cuMemHostAlloc(&h,n,CU_MEMHOSTALLOC_DEVICEMAP),"host");ck(cuMemHostGetDevicePointer(&p,h,0),"alias");for(size_t i=0;i<n;i++)((uint8_t*)h)[i]=(uint8_t)(i*13+9);uint8_t first=((uint8_t*)h)[0];uint64_t words=n/4;void*a[]={&p,&words};CUDA_KERNEL_NODE_PARAMS k;memset(&k,0,sizeof(k));k.func=f;k.gridDimX=(unsigned)((words+255)/256);k.gridDimY=k.gridDimZ=1;k.blockDimX=256;k.blockDimY=k.blockDimZ=1;k.kernelParams=a;CUgraph g;CUgraphNode node;CUgraphExec e;ck(cuGraphCreate(&g,0),"graph");ck(cuGraphAddKernelNode(&node,g,0,0,&k),"node");ck(cuGraphInstantiateWithFlags(&e,g,0),"inst");ck(cuGraphLaunch(e,s),"warm");ck(cuStreamSynchronize(s),"warm sync");int it=50;uint64_t st=now();for(int i=0;i<it;i++){ck(cuGraphLaunch(e,s),"launch");ck(cuStreamSynchronize(s),"sync");}uint64_t dt=now()-st;uint8_t expect=first^1;int ok=((uint8_t*)h)[0]==expect;printf("api=GraphDirectMappedUVA_RW bytes=%zu iterations=%d avg_ms=%.6f effective_GiB_s=%.3f verified=%d\n",n,it,(double)dt/it/1e6,((double)n*it/(1024.0*1024.0*1024.0))/(dt/1e9),ok);fflush(stdout);if(!ok)exit(3);cuGraphExecDestroy(e);cuGraphDestroy(g);cuMemFreeHost(h);}
int main(){size_t z[]={4096,1ull<<20,16ull<<20,64ull<<20};CUdevice d;CUcontext c;CUmodule m;CUfunction f;CUstream s;ck(cuInit(0),"init");ck(cuDeviceGet(&d,0),"dev");ck(cuDevicePrimaryCtxRetain(&c,d),"ctx");ck(cuCtxSetCurrent(c),"set");ck(cuModuleLoadData(&m,ptx),"module");ck(cuModuleGetFunction(&f,m,"xor_words"),"fn");ck(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING),"stream");for(int r=0;r<3;r++)for(int i=0;i<4;i++)run(f,s,z[(i+r)%4]);cuStreamDestroy(s);cuModuleUnload(m);cuDevicePrimaryCtxRelease(d);return 0;}
