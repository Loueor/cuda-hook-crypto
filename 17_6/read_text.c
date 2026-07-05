// read_text.c
// 不挂 hook. 纯 driver.
//  1) 加载 probe_kernel_patched.cubin, 取 probe_kernel
//  2) 用内部 ToolsModule 表的 GetFuncAddr 拿 probe_kernel 的 .text device 地址
//  3) 加载 read_kernel.cubin 的 read_text, 把那个地址传进去 launch
//  4) read_text 在 device 上读 .text+0x20/0x30/0x40 并 printf
// 读到 47 79.. (BRA) -> 不挂hook也被改 = 焊死driver.
// 读到 92 39.. (探针) -> 没被改.
//
// 编译: gcc read_text.c -o read_text -I/usr/local/cuda/include -lcuda -L/usr/local/cuda/lib64/stubs
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static const char* es(CUresult r){const char*s=NULL;cuGetErrorString(r,&s);return s?s:"?";}
#define CK(x) do{CUresult r=(x); if(r!=CUDA_SUCCESS){fprintf(stderr,"✗ %s: %s\n",#x,es(r));return 1;}}while(0)

typedef struct { char bytes[16]; } CUuuid_t;
static const CUuuid_t CU_ETID_ToolsModule = {{
    '\x6e','\x16','\x3f','\xbe','\xb9','\x58','\x44','\x4d',
    '\x83','\x5c','\xe1','\x82','\xaf','\xf1','\x99','\x1e'
}};
static const uint32_t KNOWN_OFFSETS[] = { 0x138, 0x130, 0x140, 0x128, 0x150 };
typedef int (*pfn_get_func_addr_t)(CUfunction, uint64_t*);

static void* load_file(const char* p, size_t* n){
    FILE* f=fopen(p,"rb"); if(!f){fprintf(stderr,"打不开 %s\n",p);return NULL;}
    fseek(f,0,SEEK_END); long s=ftell(f); fseek(f,0,SEEK_SET);
    void* b=malloc(s); if(fread(b,1,s,f)!=(size_t)s){return NULL;} fclose(f);
    if(n)*n=s; return b;
}

int main(int argc, char** argv){
    const char* patched = argc>1?argv[1]:"probe_kernel_patched.cubin";
    const char* readcub = argc>2?argv[2]:"read_kernel.cubin";

    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev,0));
    CUcontext ctx; CK(cuCtxCreate(&ctx,0,dev));

    // 加载被 patch 的 cubin
    size_t n; void* buf=load_file(patched,&n); if(!buf)return 2;
    CUmodule mod; CK(cuModuleLoadData(&mod,buf));
    CUfunction probe; CK(cuModuleGetFunction(&probe,mod,"probe_kernel"));
    printf("[read_text] probe_kernel 加载OK\n");

    // 拿内部 ToolsModule 表
    const void** table=NULL;
    CUresult gr = cuGetExportTable((const void**)&table, (const CUuuid*)&CU_ETID_ToolsModule);
    if(gr!=CUDA_SUCCESS || !table){
        fprintf(stderr,"✗ cuGetExportTable(ToolsModule) 失败: %s\n", es(gr)); return 1;
    }
    printf("[read_text] 拿到 ToolsModule 表 @ %p\n",(void*)table);

    // 逐个偏移试 GetFuncAddr
    uint64_t text_addr=0; int ok=0;
    for(size_t i=0;i<sizeof(KNOWN_OFFSETS)/sizeof(KNOWN_OFFSETS[0]);i++){
        uint32_t off=KNOWN_OFFSETS[i];
        pfn_get_func_addr_t fn=*(pfn_get_func_addr_t*)((const char*)table + off);
        if(!fn) continue;
        uint64_t addr=0;
        int rc=fn(probe,&addr);
        printf("  offset 0x%x -> rc=%d addr=0x%llx\n", off, rc, (unsigned long long)addr);
        if(rc==0 && addr){ text_addr=addr; ok=1; break; }
    }
    if(!ok){ fprintf(stderr,"✗ 没能从任何偏移拿到 .text 地址\n"); return 1; }
    printf("[read_text] probe_kernel .text device 地址 = 0x%llx\n",(unsigned long long)text_addr);

    // 加载 read_text kernel
    size_t n2; void* rb=load_file(readcub,&n2); if(!rb)return 2;
    CUmodule rmod; CK(cuModuleLoadData(&rmod,rb));
    CUfunction rfn; CK(cuModuleGetFunction(&rfn,rmod,"read_text"));

    // launch: 把 text_addr 传进去
    unsigned long long addr_arg=text_addr;
    void* args[]={ &addr_arg };
    printf("[read_text] launch read_text 读 .text+0x20/0x30/0x40 ...\n");
    printf("──────── device 读出的字节 (期望: 47 79.. = BRA 被改 / 92 39.. = 探针未改) ────────\n");
    CK(cuLaunchKernel(rfn, 1,1,1, 1,1,1, 0, NULL, args, NULL));
    CK(cuCtxSynchronize());
    printf("────────────────────────────────────────────────────────────\n");
    printf("[read_text] 完成\n");

    cuModuleUnload(rmod); cuModuleUnload(mod); cuCtxDestroy(ctx);
    return 0;
}