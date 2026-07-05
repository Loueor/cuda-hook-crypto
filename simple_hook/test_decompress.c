#include "hook_fatbin_decompress.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static uint8_t* readfile(const char* p, size_t* n){
    FILE* f=fopen(p,"rb"); if(!f){perror("open");return NULL;}
    fseek(f,0,SEEK_END); long s=ftell(f); fseek(f,0,SEEK_SET);
    uint8_t* b=malloc(s); fread(b,1,s,f); fclose(f); *n=s; return b;
}
int main(int argc,char**argv){
    if(argc<2){fprintf(stderr,"usage: %s <fatbin> [target_sm=89] [out.cubin]\n",argv[0]);return 2;}
    size_t n; uint8_t* buf=readfile(argv[1],&n); if(!buf)return 1;
    int target = (argc>=3)?atoi(argv[2]):89;
    printf("input: %s (%zu bytes), target_sm=%d\n", argv[1], n, target);

    void* cub=NULL; size_t csz=0;
    int rc = hook_fatbin_decompress_select(buf, n, target, &cub, &csz);
    printf("hook_fatbin_decompress_select -> rc=%d size=%zu\n", rc, csz);

    if(rc==1 && cub){
        uint8_t* e=(uint8_t*)cub;
        int e_mach = e[0x12] | (e[0x13]<<8);
        unsigned e_flags = e[0x30]|(e[0x31]<<8)|(e[0x32]<<16)|((unsigned)e[0x33]<<24);
        printf("  cubin: ELF=%d CLASS64=%d e_machine=%d(want 190) e_flags=0x%x sm=%d\n",
               (e[0]==0x7f&&e[1]=='E'&&e[2]=='L'&&e[3]=='F'), e[4]==2,
               e_mach, e_flags, e_flags & 0xff);
        if(argc>=4){ FILE* o=fopen(argv[3],"wb"); fwrite(cub,1,csz,o); fclose(o);
                     printf("  wrote -> %s\n", argv[3]); }
        free(cub);
        printf("RESULT: PASS\n");
    } else if(rc==0){
        printf("RESULT: rc=0 (not compressed / no arch) — 原路径处理\n");
    } else {
        printf("RESULT: rc=%d ERROR\n", rc);
    }
    free(buf); return 0;
}