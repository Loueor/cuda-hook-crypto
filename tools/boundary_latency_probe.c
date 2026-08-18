#define _GNU_SOURCE
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return(uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;}
static void ck(CUresult r,const char*w){if(r){fprintf(stderr,"%s=%d\n",w,(int)r);exit(2);}}
static void out(const char*a,uint64_t ns,int n){printf("api=%s iterations=%d avg_us=%.6f ops_s=%.0f\n",a,n,(double)ns/n/1e3,(double)n/(ns/1e9));}
int main(){CUdevice d;CUcontext c;CUstream s;CUevent e;ck(cuInit(0),"init");ck(cuDeviceGet(&d,0),"dev");ck(cuDevicePrimaryCtxRetain(&c,d),"ctx");ck(cuCtxSetCurrent(c),"set");ck(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING),"stream");ck(cuEventCreate(&e,CU_EVENT_DISABLE_TIMING),"event");
 int n=100000;uint64_t st=now();for(int i=0;i<n;i++)ck(cuStreamSynchronize(s),"ss");out("cuStreamSynchronize_empty",now()-st,n);
 st=now();for(int i=0;i<n;i++)ck(cuStreamQuery(s),"sq");out("cuStreamQuery_ready",now()-st,n);
 n=20000;st=now();for(int i=0;i<n;i++){ck(cuEventRecord(e,s),"er");ck(cuEventSynchronize(e),"es");}out("cuEventRecord_plus_Synchronize",now()-st,n);
 st=now();for(int i=0;i<n;i++){ck(cuEventRecord(e,s),"er");CUresult r;do r=cuEventQuery(e);while(r==CUDA_ERROR_NOT_READY);ck(r,"eq");}out("cuEventRecord_plus_Query",now()-st,n);
 n=20000;st=now();for(int i=0;i<n;i++)ck(cuCtxSynchronize(),"cs");out("cuCtxSynchronize_empty",now()-st,n);
 n=2000;st=now();for(int i=0;i<n;i++){CUstream x;ck(cuStreamCreate(&x,CU_STREAM_NON_BLOCKING),"sc");ck(cuStreamDestroy(x),"sd");}out("cuStreamCreate_plus_Destroy",now()-st,n);
 cuEventDestroy(e);cuStreamDestroy(s);cuDevicePrimaryCtxRelease(d);return 0;}
