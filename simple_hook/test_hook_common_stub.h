#ifndef HOOK_COMMON_H
#define HOOK_COMMON_H
#include <stdint.h>
#include <stdio.h>
#define LOG_MODULE_CUBIN 4
#define LOG_E(...) do{ fprintf(stderr,"[E] "); fprintf(stderr, __VA_ARGS__); fputc('\n',stderr);}while(0)
#define LOG_W(...) do{ fprintf(stderr,"[W] "); fprintf(stderr, __VA_ARGS__); fputc('\n',stderr);}while(0)
#define LOG_I(...) do{ fprintf(stderr,"[I] "); fprintf(stderr, __VA_ARGS__); fputc('\n',stderr);}while(0)
#define LOG_D(...) do{ fprintf(stderr,"[D] "); fprintf(stderr, __VA_ARGS__); fputc('\n',stderr);}while(0)
#endif
