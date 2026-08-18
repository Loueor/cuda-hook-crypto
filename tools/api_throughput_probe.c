#define _GNU_SOURCE
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return(uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;}
static void ck(CUresult r,const char*w){if(r){const char*n=0;cuGetErrorName(r,&n);fprintf(stderr,"%s rc=%d %s\n",w,(int)r,n?n:"?");exit(2);}}
enum kind {H2D_SYNC,D2H_SYNC,H2D_ASYNC,D2H_ASYNC,H2D_BATCH,D2H_BATCH,
 G_H2D_SYNC,G_D2H_SYNC,G_H2D_ASYNC,G_D2H_ASYNC,
 D2_H2D_SYNC,D2_D2H_SYNC,D2_H2D_ASYNC,D2_D2H_ASYNC,
 D3_H2D_SYNC,D3_D2H_SYNC,D3_H2D_ASYNC,D3_D2H_ASYNC};
static const char*names[]={"cuMemcpyHtoD","cuMemcpyDtoH","cuMemcpyHtoDAsync_serial","cuMemcpyDtoHAsync_serial","cuMemcpyHtoDAsync_batch4","cuMemcpyDtoHAsync_batch4","cuMemcpy_HtoD","cuMemcpy_DtoH","cuMemcpyAsync_HtoD_batch4","cuMemcpyAsync_DtoH_batch4","cuMemcpy2D_HtoD","cuMemcpy2D_DtoH","cuMemcpy2DAsync_HtoD","cuMemcpy2DAsync_DtoH","cuMemcpy3D_HtoD","cuMemcpy3D_DtoH","cuMemcpy3DAsync_HtoD","cuMemcpy3DAsync_DtoH"};
static int is_d2h(enum kind k){return k==D2H_SYNC||k==D2H_ASYNC||k==D2H_BATCH||k==G_D2H_SYNC||k==G_D2H_ASYNC||k==D2_D2H_SYNC||k==D2_D2H_ASYNC||k==D3_D2H_SYNC||k==D3_D2H_ASYNC;}
static int is_multi(enum kind k){return k>=D2_H2D_SYNC;}
static void one(enum kind k,CUdeviceptr d,unsigned char*h,CUstream s,size_t n){
 CUresult r=0;CUDA_MEMCPY2D p2;CUDA_MEMCPY3D p3;size_t hgt=n>=16?4:1,dep=n>=16?4:1,w=n/(hgt*dep);
 switch(k){
 case H2D_SYNC:r=cuMemcpyHtoD(d,h,n);break;case D2H_SYNC:r=cuMemcpyDtoH(h,d,n);break;
 case H2D_ASYNC:r=cuMemcpyHtoDAsync(d,h,n,s);if(!r)r=cuStreamSynchronize(s);break;
 case D2H_ASYNC:r=cuMemcpyDtoHAsync(h,d,n,s);if(!r)r=cuStreamSynchronize(s);break;
 case H2D_BATCH:case D2H_BATCH:for(int i=0;i<4&&!r;i++)r=k==H2D_BATCH?cuMemcpyHtoDAsync(d,h,n,s):cuMemcpyDtoHAsync(h,d,n,s);if(!r)r=cuStreamSynchronize(s);break;
 case G_H2D_SYNC:r=cuMemcpy(d,(CUdeviceptr)(uintptr_t)h,n);break;case G_D2H_SYNC:r=cuMemcpy((CUdeviceptr)(uintptr_t)h,d,n);break;
 case G_H2D_ASYNC:case G_D2H_ASYNC:for(int i=0;i<4&&!r;i++)r=k==G_H2D_ASYNC?cuMemcpyAsync(d,(CUdeviceptr)(uintptr_t)h,n,s):cuMemcpyAsync((CUdeviceptr)(uintptr_t)h,d,n,s);if(!r)r=cuStreamSynchronize(s);break;
 case D2_H2D_SYNC:case D2_D2H_SYNC:case D2_H2D_ASYNC:case D2_D2H_ASYNC:
  memset(&p2,0,sizeof(p2));p2.WidthInBytes=w;p2.Height=hgt*dep;p2.srcPitch=p2.dstPitch=w;
  if(k==D2_H2D_SYNC||k==D2_H2D_ASYNC){p2.srcMemoryType=CU_MEMORYTYPE_HOST;p2.srcHost=h;p2.dstMemoryType=CU_MEMORYTYPE_DEVICE;p2.dstDevice=d;}
  else{p2.srcMemoryType=CU_MEMORYTYPE_DEVICE;p2.srcDevice=d;p2.dstMemoryType=CU_MEMORYTYPE_HOST;p2.dstHost=h;}
  r=(k==D2_H2D_ASYNC||k==D2_D2H_ASYNC)?cuMemcpy2DAsync(&p2,s):cuMemcpy2D(&p2);if(!r&&(k==D2_H2D_ASYNC||k==D2_D2H_ASYNC))r=cuStreamSynchronize(s);break;
 default:
  memset(&p3,0,sizeof(p3));p3.WidthInBytes=w;p3.Height=hgt;p3.Depth=dep;p3.srcPitch=p3.dstPitch=w;p3.srcHeight=p3.dstHeight=hgt;
  if(k==D3_H2D_SYNC||k==D3_H2D_ASYNC){p3.srcMemoryType=CU_MEMORYTYPE_HOST;p3.srcHost=h;p3.dstMemoryType=CU_MEMORYTYPE_DEVICE;p3.dstDevice=d;}
  else{p3.srcMemoryType=CU_MEMORYTYPE_DEVICE;p3.srcDevice=d;p3.dstMemoryType=CU_MEMORYTYPE_HOST;p3.dstHost=h;}
  r=(k==D3_H2D_ASYNC||k==D3_D2H_ASYNC)?cuMemcpy3DAsync(&p3,s):cuMemcpy3D(&p3);if(!r&&(k==D3_H2D_ASYNC||k==D3_D2H_ASYNC))r=cuStreamSynchronize(s);break;
 }
 ck(r,names[k]);
}
int main(void){
 const size_t mx=64ull<<20,sz[]={4096,1ull<<20,16ull<<20,64ull<<20};CUdevice dev;CUcontext c;CUdeviceptr d;CUstream s;unsigned char*h=0,*ref=malloc(mx),*verify=malloc(mx);
 ck(cuInit(0),"init");ck(cuDeviceGet(&dev,0),"dev");ck(cuDevicePrimaryCtxRetain(&c,dev),"ctx");ck(cuCtxSetCurrent(c),"set");ck(cuMemAlloc(&d,mx),"dalloc");ck(cuMemHostAlloc((void**)&h,mx,0),"halloc");ck(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING),"stream");
 for(size_t i=0;i<mx;i++)ref[i]=(unsigned char)(i*29u+7u);memcpy(h,ref,mx);ck(cuMemcpyHtoD(d,h,4096),"process warmup");ck(cuMemcpyDtoH(h,d,4096),"process warmup back");
 for(int round=0;round<3;round++)for(int k=0;k<18;k++)for(int si=0;si<4;si++){
  size_t n=sz[(si+round)%4];int it=is_multi((enum kind)k)?20:50;memcpy(h,ref,n);one((enum kind)k,d,h,s,n);if(is_d2h((enum kind)k)){memcpy(h,ref,n);ck(cuMemcpyHtoD(d,h,n),"prepare d2h");memset(h,0,n);}
  uint64_t st=now_ns();for(int i=0;i<it;i++)one((enum kind)k,d,h,s,n);uint64_t ns=now_ns()-st;double logical=(double)n*it*((k==H2D_BATCH||k==D2H_BATCH||k==G_H2D_ASYNC||k==G_D2H_ASYNC)?4.0:1.0);double gib=(logical/(1024.0*1024.0*1024.0))/(ns/1e9);
  int ok=1;if(is_d2h((enum kind)k))ok=!memcmp(h,ref,n);else{ck(cuMemcpyDtoH(verify,d,n),"verify");ok=!memcmp(verify,ref,n);}printf("round=%d api=%s bytes=%zu iterations=%d logical_copies=%d avg_call_ms=%.6f GiB_s=%.3f verified=%d\n",round,names[k],n,it,(k==H2D_BATCH||k==D2H_BATCH||k==G_H2D_ASYNC||k==G_D2H_ASYNC)?4:1,(double)ns/it/1e6,gib,ok);fflush(stdout);if(!ok)return 3;
 }
 cuStreamDestroy(s);cuMemFreeHost(h);cuMemFree(d);free(ref);free(verify);cuDevicePrimaryCtxRelease(dev);return 0;
}
