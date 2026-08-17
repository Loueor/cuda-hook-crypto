#ifndef HOOK_UVA_PAGE_H
#define HOOK_UVA_PAGE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct uva_page_range_s uva_page_range_t;

void   uva_page_init(void);
void   uva_page_install_handler(void);
int    uva_page_enabled(void);
void*  uva_page_alloc_shadow(size_t logical_size, size_t* mapped_size_out);
void   uva_page_free_shadow(void* pointer, size_t mapped_size);

uva_page_range_t* uva_page_register(void* pointer, size_t mapped_size);
void   uva_page_remove(uva_page_range_t* range);
void   uva_page_protect_clean(uva_page_range_t* range);
void   uva_page_unprotect(uva_page_range_t* range);
void   uva_page_mark_dirty(uva_page_range_t* range);
int    uva_page_is_dirty(const uva_page_range_t* range);
unsigned long long uva_page_fault_count(void);

#ifdef __cplusplus
}
#endif

#endif
