#include "hook_uva_page.h"

#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

struct uva_page_range_s {
    uintptr_t base;
    size_t size;
    _Atomic int active;
    _Atomic int dirty;
    struct uva_page_range_s* next;
};

static _Atomic(uva_page_range_t*) g_ranges = NULL;
static struct sigaction g_previous_segv;
static size_t g_page_size = 4096;
static int g_page_enabled = 0;
static int g_handler_installed = 0;
static _Atomic unsigned long long g_page_faults = 0;

static void chain_segv(int signal_number, siginfo_t* info, void* context)
{
    if ((g_previous_segv.sa_flags & SA_SIGINFO) &&
        g_previous_segv.sa_sigaction &&
        g_previous_segv.sa_sigaction != (void*)SIG_DFL &&
        g_previous_segv.sa_sigaction != (void*)SIG_IGN) {
        g_previous_segv.sa_sigaction(signal_number, info, context);
        return;
    }
    if (g_previous_segv.sa_handler == SIG_IGN) return;
    if (g_previous_segv.sa_handler && g_previous_segv.sa_handler != SIG_DFL) {
        g_previous_segv.sa_handler(signal_number);
        return;
    }
    sigaction(SIGSEGV, &g_previous_segv, NULL);
    raise(SIGSEGV);
}

static void page_fault_handler(int signal_number, siginfo_t* info, void* context)
{
    uintptr_t fault = (uintptr_t)(info ? info->si_addr : NULL);
    for (uva_page_range_t* range = atomic_load_explicit(
             &g_ranges, memory_order_acquire);
         range; range = range->next) {
        if (!atomic_load_explicit(&range->active, memory_order_relaxed)) continue;
        if (fault < range->base || fault - range->base >= range->size) continue;
        atomic_fetch_add_explicit(&g_page_faults, 1, memory_order_relaxed);
        atomic_store_explicit(&range->dirty, 1, memory_order_relaxed);
        uintptr_t page = fault & ~((uintptr_t)g_page_size - 1u);
        if (mprotect((void*)page, g_page_size, PROT_READ | PROT_WRITE) == 0)
            return;
        break;
    }
    chain_segv(signal_number, info, context);
}

void uva_page_init(void)
{
    const char* value = getenv("HOOK_UVA_PAGE_TRACK");
    g_page_enabled = value && value[0] == '1';
    long detected = sysconf(_SC_PAGESIZE);
    if (detected > 0) g_page_size = (size_t)detected;
}

void uva_page_install_handler(void)
{
    if (!g_page_enabled || g_handler_installed) return;

    struct sigaction action;
    memset(&action, 0, sizeof(action));
    sigemptyset(&action.sa_mask);
    action.sa_sigaction = page_fault_handler;
    action.sa_flags = SA_SIGINFO | SA_NODEFER;
    if (sigaction(SIGSEGV, &action, &g_previous_segv) == 0) {
        g_handler_installed = 1;
        dprintf(STDERR_FILENO,
                "[UVA-PAGE] enabled page_size=%zu (owned mmap shadows only)\n",
                g_page_size);
    } else {
        g_page_enabled = 0;
        dprintf(STDERR_FILENO, "[UVA-PAGE] sigaction failed; disabled\n");
    }
}

int uva_page_enabled(void)
{
    return g_page_enabled && g_handler_installed;
}

void* uva_page_alloc_shadow(size_t logical_size, size_t* mapped_size_out)
{
    if (mapped_size_out) *mapped_size_out = 0;
    if (!logical_size) return NULL;
    if (!uva_page_enabled()) return malloc(logical_size);
    size_t mapped = (logical_size + g_page_size - 1) & ~(g_page_size - 1);
    void* pointer = mmap(NULL, mapped, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pointer == MAP_FAILED) return NULL;
    if (mapped_size_out) *mapped_size_out = mapped;
    return pointer;
}

void uva_page_free_shadow(void* pointer, size_t mapped_size)
{
    if (!pointer) return;
    if (mapped_size) munmap(pointer, mapped_size);
    else free(pointer);
}

uva_page_range_t* uva_page_register(void* pointer, size_t mapped_size)
{
    if (!uva_page_enabled() || !pointer || !mapped_size) return NULL;
    uva_page_range_t* range = (uva_page_range_t*)calloc(1, sizeof(*range));
    if (!range) return NULL;
    range->base = (uintptr_t)pointer;
    range->size = mapped_size;
    atomic_store_explicit(&range->active, 1, memory_order_relaxed);
    atomic_store_explicit(&range->dirty, 1, memory_order_relaxed);
    uva_page_range_t* head = atomic_load_explicit(&g_ranges, memory_order_relaxed);
    do {
        range->next = head;
    } while (!atomic_compare_exchange_weak_explicit(
        &g_ranges, &head, range, memory_order_release, memory_order_relaxed));
    return range;
}

void uva_page_remove(uva_page_range_t* range)
{
    if (!range) return;
    mprotect((void*)range->base, range->size, PROT_READ | PROT_WRITE);
    atomic_store_explicit(&range->active, 0, memory_order_release);
    /* Nodes are intentionally retained so the SIGSEGV handler never observes
       freed metadata. Allocation count is small relative to model objects. */
}

void uva_page_protect_clean(uva_page_range_t* range)
{
    if (!range || !atomic_load_explicit(&range->active, memory_order_relaxed)) return;
    if (mprotect((void*)range->base, range->size, PROT_READ) == 0)
        atomic_store_explicit(&range->dirty, 0, memory_order_release);
}

void uva_page_unprotect(uva_page_range_t* range)
{
    if (!range || !atomic_load_explicit(&range->active, memory_order_relaxed)) return;
    mprotect((void*)range->base, range->size, PROT_READ | PROT_WRITE);
}

void uva_page_mark_dirty(uva_page_range_t* range)
{
    if (range) atomic_store_explicit(&range->dirty, 1, memory_order_release);
}

int uva_page_is_dirty(const uva_page_range_t* range)
{
    return !range || atomic_load_explicit(&range->dirty, memory_order_acquire);
}

unsigned long long uva_page_fault_count(void)
{
    return atomic_load_explicit(&g_page_faults, memory_order_relaxed);
}
