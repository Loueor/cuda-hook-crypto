#define _GNU_SOURCE
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint64_t nsnow(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return(uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;}
static void ck(CUresult r,const char*w){if(r){fprintf(stderr,"%s rc=%d\n",w,(int)r);exit(2);}}
static CUDA_MEMCPY3D cp(void*h,CUdeviceptr d,size_t n,int h2d){CUDA_MEMCPY3D p;memset(&p,0,sizeof(p));p.WidthInBytes=n;p.Height=p.Depth=1;if(h2d){p.srcMemoryType=CU_MEMORYTYPE_HOST;p.srcHost=h;p.dstMemoryType=CU_MEMORYTYPE_DEVICE;p.dstDevice=d;}else{p.srcMemoryType=CU_MEMORYTYPE_DEVICE;p.srcDevice=d;p.dstMemoryType=CU_MEMORYTYPE_HOST;p.dstHost=h;}return p;}
static void run_copy(CUcontext c,CUstream s,size_t n,int mode){
 uint8_t*src=0,*dst=0;CUdeviceptr d;ck(cuMemHostAlloc((void**)&src,n,0),"src");ck(cuMemHostAlloc((void**)&dst,n,0),"dst");ck(cuMemAlloc(&d,n),"d");for(size_t i=0;i<n;i++)src[i]=(uint8_t)(i*17+3);memset(dst,0,n);
 CUgraph g;CUgraphNode a=0,b=0;CUgraphExec e;ck(cuGraphCreate(&g,0),"graph");CUDA_MEMCPY3D h=cp(src,d,n,1),q=cp(dst,d,n,0);
 if(mode!=1)ck(cuGraphAddMemcpyNode(&a,g,0,0,&h,c),"add h2d");
 if(mode!=0)ck(cuGraphAddMemcpyNode(&b,g,mode==2?&a:0,mode==2?1:0,&q,c),"add d2h");
 if(mode==1)ck(cuMemcpyHtoD(d,src,n),"prepare");ck(cuGraphInstantiateWithFlags(&e,g,0),"inst");ck(cuGraphLaunch(e,s),"warm");ck(cuStreamSynchronize(s),"warm sync");
 int it=50;uint64_t st=nsnow();for(int i=0;i<it;i++){ck(cuGraphLaunch(e,s),"launch");ck(cuStreamSynchronize(s),"sync");}uint64_t dt=nsnow()-st;double logical=(double)n*it*(mode==2?2:1);int ok=1;if(mode!=0)ok=!memcmp(src,dst,n);else{ck(cuMemcpyDtoH(dst,d,n),"verify");ok=!memcmp(src,dst,n);}printf("api=%s bytes=%zu iterations=%d avg_ms=%.6f GiB_s=%.3f verified=%d\n",mode==0?"GraphMemcpy_HtoD":mode==1?"GraphMemcpy_DtoH":"GraphMemcpy_roundtrip",n,it,(double)dt/it/1e6,(logical/(1024.0*1024.0*1024.0))/(dt/1e9),ok);fflush(stdout);if(!ok)exit(3);
 cuGraphExecDestroy(e);cuGraphDestroy(g);cuMemFree(d);cuMemFreeHost(src);cuMemFreeHost(dst);
}
int main(){size_t z[]={4096,1ull<<20,16ull<<20,64ull<<20};CUdevice d;CUcontext c;CUstream s;ck(cuInit(0),"init");ck(cuDeviceGet(&d,0),"dev");ck(cuDevicePrimaryCtxRetain(&c,d),"ctx");ck(cuCtxSetCurrent(c),"set");ck(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING),"stream");for(int r=0;r<3;r++)for(int m=0;m<3;m++)for(int i=0;i<4;i++)run_copy(c,s,z[(i+r)%4],m);cuStreamDestroy(s);cuDevicePrimaryCtxRelease(d);return 0;}
