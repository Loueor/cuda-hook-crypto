#include "hook_uva_observe.h"

#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define OBS_DEVICEMAP_FLAG 0x02u

typedef struct obs_alloc_s {
    uint64_t id;
    uva_obs_kind_t kind;
    uintptr_t base;
    size_t size;
    uintptr_t host_base;
    uintptr_t device_alias;
    unsigned int flags;
    unsigned long long handle;
    int location_type;
    int location_id;
    int mapped;
    int host_visible;
    int dumped;
    int access_count;
    uint64_t creator_backtrace_id;
    uint64_t alias_backtrace_id;
    uint64_t first_launch_backtrace_id;
    int free_pending;
    void* free_stream;
    struct obs_alloc_s* next;
} obs_alloc_t;

typedef struct obs_handle_s {
    unsigned long long handle;
    size_t size;
    int alloc_type;
    int location_type;
    int location_id;
    unsigned long long requested_handle_types;
    unsigned long long flags;
    int released;
    uint64_t creator_backtrace_id;
    struct obs_handle_s* next;
} obs_handle_t;

typedef struct obs_backtrace_s {
    uint64_t id;
    int depth;
    void* frames[24];
    struct obs_backtrace_s* next;
} obs_backtrace_t;

static pthread_mutex_t g_obs_lock = PTHREAD_MUTEX_INITIALIZER;
static obs_alloc_t* g_obs_allocs = NULL;
static obs_handle_t* g_obs_handles = NULL;
static uint64_t g_obs_next_id = 1;
static uint64_t g_obs_created = 0;
static uint64_t g_obs_removed = 0;
static uint64_t g_obs_aliases = 0;
static uint64_t g_obs_launch_hits = 0;
static uint64_t g_obs_graph_arg_hits = 0;
static uint64_t g_obs_graph_replay_hits = 0;
static uint64_t g_obs_dump_files = 0;
static uint64_t g_obs_dump_bytes = 0;
static obs_backtrace_t* g_obs_backtraces = NULL;
static uint64_t g_obs_next_backtrace_id = 1;
static uint64_t g_obs_event_seq = 0;

/* Hot-path interval index.  Allocation lifecycle remains owned by the linked
 * list; this sorted, augmented view is rebuilt lazily after mutations. */
typedef struct obs_interval_s {
    uintptr_t start;
    uintptr_t end;            /* exclusive, saturated at UINTPTR_MAX */
    uintptr_t prefix_max_end; /* max(end) in [0..this] */
    obs_alloc_t* item;
    int via_alias;
} obs_interval_t;

static obs_interval_t* g_obs_intervals = NULL;
static size_t g_obs_interval_count = 0;
static size_t g_obs_interval_cap = 0;
static int g_obs_interval_dirty = 1;
static uint64_t g_obs_interval_rebuilds = 0;
static uint64_t g_obs_interval_lookups = 0;
static uint64_t g_obs_interval_fallbacks = 0;

static int g_obs_on = 1;
static char g_dump_dir[512] = {0};
static uint64_t g_dump_max_bytes = 0;
static uint64_t g_dump_max_files = 100;
static int g_dump_once = 1;
static uva_obs_snapshot_fn g_snapshot_fn = NULL;
static uva_obs_pointer_attr_fn g_pointer_attr_fn = NULL;
static char g_provenance_dir[512] = {0};
static int g_provenance_fd = -1;
static pid_t g_provenance_pid = 0;
static int g_provenance_bt_max = 16;

static uintptr_t interval_end(uintptr_t start, size_t size)
{
    if (size > (size_t)(UINTPTR_MAX - start)) return UINTPTR_MAX;
    return start + (uintptr_t)size;
}

static int interval_compare(const void* a_raw, const void* b_raw)
{
    const obs_interval_t* a = (const obs_interval_t*)a_raw;
    const obs_interval_t* b = (const obs_interval_t*)b_raw;
    if (a->start < b->start) return -1;
    if (a->start > b->start) return 1;
    if (a->item->id < b->item->id) return -1;
    if (a->item->id > b->item->id) return 1;
    return a->via_alias - b->via_alias;
}

/* g_obs_lock must be held.  On allocation failure the caller falls back to
 * the authoritative linked list, preserving correctness. */
static int rebuild_interval_index_locked(void)
{
    if (!g_obs_interval_dirty) return 1;
    size_t needed = 0;
    for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
        if (!item->size || !item->base) continue;
        needed++;
        if (item->device_alias && item->device_alias != item->base) needed++;
    }
    if (needed > g_obs_interval_cap) {
        size_t cap = g_obs_interval_cap ? g_obs_interval_cap : 64;
        while (cap < needed) {
            if (cap > SIZE_MAX / 2) { cap = needed; break; }
            cap *= 2;
        }
        if (cap > SIZE_MAX / sizeof(*g_obs_intervals)) {
            g_obs_interval_fallbacks++;
            return 0;
        }
        obs_interval_t* grown = (obs_interval_t*)realloc(
            g_obs_intervals, cap * sizeof(*grown));
        if (!grown) {
            g_obs_interval_fallbacks++;
            return 0;
        }
        g_obs_intervals = grown;
        g_obs_interval_cap = cap;
    }
    size_t n = 0;
    for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
        if (!item->size || !item->base) continue;
        g_obs_intervals[n++] = (obs_interval_t){
            item->base, interval_end(item->base, item->size), 0, item, 0
        };
        if (item->device_alias && item->device_alias != item->base) {
            g_obs_intervals[n++] = (obs_interval_t){
                item->device_alias,
                interval_end(item->device_alias, item->size), 0, item, 1
            };
        }
    }
    if (n > 1)
        qsort(g_obs_intervals, n, sizeof(*g_obs_intervals), interval_compare);
    uintptr_t max_end = 0;
    for (size_t i = 0; i < n; ++i) {
        if (g_obs_intervals[i].end > max_end) max_end = g_obs_intervals[i].end;
        g_obs_intervals[i].prefix_max_end = max_end;
    }
    g_obs_interval_count = n;
    g_obs_interval_dirty = 0;
    g_obs_interval_rebuilds++;
    return 1;
}

static unsigned long long monotonic_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (unsigned long long)ts.tv_sec * 1000000000ull +
           (unsigned long long)ts.tv_nsec;
}

static long current_tid(void)
{
    return (long)syscall(SYS_gettid);
}

static int provenance_fd_locked(void)
{
    if (!g_provenance_dir[0]) return -1;
    pid_t pid = getpid();
    if (g_provenance_fd >= 0 && g_provenance_pid == pid)
        return g_provenance_fd;
    if (g_provenance_fd >= 0) close(g_provenance_fd);
    char path[768];
    snprintf(path, sizeof(path), "%s/hook-provenance-pid%d.jsonl",
             g_provenance_dir, (int)pid);
    g_provenance_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    g_provenance_pid = pid;
    return g_provenance_fd;
}

static uint64_t provenance_seq_locked(void)
{
    return ++g_obs_event_seq;
}

static void json_escape(char* dst, size_t cap, const char* src)
{
    if (!dst || !cap) return;
    size_t out = 0;
    if (!src) src = "";
    for (const unsigned char* p = (const unsigned char*)src;
         *p && out + 2 < cap; ++p) {
        if (*p == '"' || *p == '\\') {
            dst[out++] = '\\';
            dst[out++] = (char)*p;
        } else if (*p >= 0x20) {
            dst[out++] = (char)*p;
        }
    }
    dst[out] = '\0';
}

static uint64_t capture_backtrace_locked(int skip)
{
    if (provenance_fd_locked() < 0) return 0;
    void* all_frames[32];
    int total = backtrace(all_frames, 32);
    if (skip < 0) skip = 0;
    if (skip >= total) return 0;
    int depth = total - skip;
    if (depth > g_provenance_bt_max) depth = g_provenance_bt_max;
    void** frames = all_frames + skip;
    for (obs_backtrace_t* bt = g_obs_backtraces; bt; bt = bt->next) {
        if (bt->depth == depth &&
            memcmp(bt->frames, frames, (size_t)depth * sizeof(void*)) == 0)
            return bt->id;
    }
    obs_backtrace_t* bt = (obs_backtrace_t*)calloc(1, sizeof(*bt));
    if (!bt) return 0;
    bt->id = g_obs_next_backtrace_id++;
    bt->depth = depth;
    memcpy(bt->frames, frames, (size_t)depth * sizeof(void*));
    bt->next = g_obs_backtraces;
    g_obs_backtraces = bt;

    int fd = provenance_fd_locked();
    uint64_t seq = provenance_seq_locked();
    dprintf(fd,
            "{\"schema\":1,\"event\":\"backtrace\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"backtrace_id\":%llu,\"frames\":[",
            (unsigned long long)seq, monotonic_ns(), (int)getpid(), current_tid(),
            (unsigned long long)bt->id);
    for (int i = 0; i < depth; ++i)
        dprintf(fd, "%s\"%p\"", i ? "," : "", bt->frames[i]);
    dprintf(fd, "],\"symbols\":[");
    char** symbols = backtrace_symbols(bt->frames, depth);
    for (int i = 0; i < depth; ++i) {
        char escaped[1536];
        json_escape(escaped, sizeof(escaped), symbols ? symbols[i] : "");
        dprintf(fd, "%s\"%s\"", i ? "," : "", escaped);
    }
    free(symbols);
    dprintf(fd, "]}\n");
    return bt->id;
}

static const char* kind_name(uva_obs_kind_t kind)
{
    switch (kind) {
        case UVA_OBS_PINNED:            return "pinned";
        case UVA_OBS_PINNED_REGISTERED: return "pinned_registered";
        case UVA_OBS_MANAGED:           return "managed";
        case UVA_OBS_VMM_RESERVATION:   return "vmm_reservation";
        case UVA_OBS_VMM_MAPPING:       return "vmm_mapping";
        case UVA_OBS_DEVICE:            return "device";
        default:                        return "unknown";
    }
}

static uint64_t env_u64(const char* name, uint64_t fallback)
{
    const char* value = getenv(name);
    if (!value || !*value) return fallback;
    char* end = NULL;
    unsigned long long parsed = strtoull(value, &end, 10);
    return (end && end != value) ? (uint64_t)parsed : fallback;
}

void uva_obs_init(void)
{
    const char* track = getenv("HOOK_UVA_TRACK");
    if (track && (track[0] == '0' || !strcasecmp(track, "false") ||
                  !strcasecmp(track, "off"))) {
        g_obs_on = 0;
    }
    const char* dir = getenv("HOOK_UVA_DUMP_DIR");
    if (dir && *dir) {
        snprintf(g_dump_dir, sizeof(g_dump_dir), "%s", dir);
        if (mkdir(g_dump_dir, 0700) != 0 && errno != EEXIST) {
            dprintf(STDERR_FILENO,
                    "[UVA-OBS] cannot create dump dir '%s': %s; dump disabled\n",
                    g_dump_dir, strerror(errno));
            g_dump_dir[0] = '\0';
        }
    }
    g_dump_max_bytes = env_u64("HOOK_UVA_DUMP_MAX_BYTES", 0);
    g_dump_max_files = env_u64("HOOK_UVA_DUMP_MAX_FILES", 100);
    const char* once = getenv("HOOK_UVA_DUMP_ONCE");
    g_dump_once = !(once && once[0] == '0');

    const char* provenance_dir = getenv("HOOK_UVA_PROVENANCE_DIR");
    if (provenance_dir && *provenance_dir) {
        snprintf(g_provenance_dir, sizeof(g_provenance_dir), "%s",
                 provenance_dir);
        if (mkdir(g_provenance_dir, 0700) != 0 && errno != EEXIST) {
            dprintf(STDERR_FILENO,
                    "[UVA-PROV] cannot create provenance dir '%s': %s; disabled\n",
                    g_provenance_dir, strerror(errno));
            g_provenance_dir[0] = '\0';
        }
    }
    g_provenance_bt_max = (int)env_u64("HOOK_UVA_PROVENANCE_BT_MAX", 16);
    if (g_provenance_bt_max < 1) g_provenance_bt_max = 1;
    if (g_provenance_bt_max > 24) g_provenance_bt_max = 24;
    dprintf(STDERR_FILENO,
            "[UVA-OBS] track=%d dump_dir=%s max_bytes=%llu max_files=%llu once=%d\n",
            g_obs_on, g_dump_dir[0] ? g_dump_dir : "(disabled)",
            (unsigned long long)g_dump_max_bytes,
            (unsigned long long)g_dump_max_files, g_dump_once);
    if (g_provenance_dir[0]) {
        pthread_mutex_lock(&g_obs_lock);
        int fd = provenance_fd_locked();
        if (fd >= 0) {
            uint64_t seq = provenance_seq_locked();
            dprintf(fd,
                    "{\"schema\":1,\"event\":\"process_start\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"backtrace_max\":%d}\n",
                    (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                    current_tid(), g_provenance_bt_max);
        }
        pthread_mutex_unlock(&g_obs_lock);
        dprintf(STDERR_FILENO, "[UVA-PROV] dir=%s backtrace_max=%d\n",
                g_provenance_dir, g_provenance_bt_max);
    }
}

void uva_obs_set_snapshot_fn(uva_obs_snapshot_fn snapshot_fn)
{
    g_snapshot_fn = snapshot_fn;
}

void uva_obs_set_pointer_attr_fn(uva_obs_pointer_attr_fn pointer_attr_fn)
{
    g_pointer_attr_fn = pointer_attr_fn;
}

static obs_alloc_t* add_alloc_locked(uva_obs_kind_t kind, uintptr_t base,
                                     size_t size, unsigned int flags)
{
    obs_alloc_t* item = (obs_alloc_t*)calloc(1, sizeof(*item));
    if (!item) return NULL;
    item->id = g_obs_next_id++;
    item->kind = kind;
    item->base = base;
    item->size = size;
    item->flags = flags;
    item->host_base = (kind == UVA_OBS_PINNED ||
                       kind == UVA_OBS_PINNED_REGISTERED ||
                       kind == UVA_OBS_MANAGED) ? base : 0;
    item->mapped = (flags & OBS_DEVICEMAP_FLAG) ? 1 : 0;
    item->host_visible = item->host_base != 0;
    item->next = g_obs_allocs;
    g_obs_allocs = item;
    g_obs_interval_dirty = 1;
    g_obs_created++;
    return item;
}

uint64_t uva_obs_add_host(void* base, size_t size, unsigned int flags,
                          uva_obs_kind_t kind)
{
    if (!g_obs_on || !base || size == 0) return 0;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* item = add_alloc_locked(kind, (uintptr_t)base, size, flags);
    uint64_t creator_bt = capture_backtrace_locked(3);
    if (item) item->creator_backtrace_id = creator_bt;
    uint64_t id = item ? item->id : 0;
    int fd = provenance_fd_locked();
    if (item && fd >= 0) {
        uint64_t seq = provenance_seq_locked();
        dprintf(fd,
                "{\"schema\":1,\"event\":\"allocation\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"kind\":\"%s\",\"base\":\"0x%llx\",\"host_base\":\"0x%llx\",\"size\":%zu,\"flags\":%u,\"mapped\":%d,\"creator_backtrace_id\":%llu}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                current_tid(), (unsigned long long)item->id,
                kind_name(item->kind), (unsigned long long)item->base,
                (unsigned long long)item->host_base, item->size, item->flags,
                item->mapped, (unsigned long long)creator_bt);
    }
    pthread_mutex_unlock(&g_obs_lock);
    if (id) {
        dprintf(STDERR_FILENO,
                "[UVA-TRACK] alloc id=%llu kind=%s base=%p size=%zu flags=0x%x mapped=%d\n",
                (unsigned long long)id, kind_name(kind), base, size, flags,
                !!(flags & OBS_DEVICEMAP_FLAG));
    }
    return id;
}

uint64_t uva_obs_add_managed(CUdeviceptr base, size_t size, unsigned int flags)
{
    return uva_obs_add_host((void*)(uintptr_t)base, size, flags, UVA_OBS_MANAGED);
}

uint64_t uva_obs_add_device(CUdeviceptr base, size_t size,
                            const char* creation_api, void* stream)
{
    if (!g_obs_on || !base || !size) return 0;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* item = NULL;
    for (obs_alloc_t* p = g_obs_allocs; p; p = p->next) {
        if (p->kind == UVA_OBS_DEVICE && p->base == (uintptr_t)base) {
            item = p; break;
        }
    }
    int deduplicated = item != NULL;
    if (!item) item = add_alloc_locked(UVA_OBS_DEVICE, (uintptr_t)base, size, 0);
    uint64_t bt = capture_backtrace_locked(3);
    if (item && !item->creator_backtrace_id) item->creator_backtrace_id = bt;
    if (item) { item->free_pending = 0; item->free_stream = NULL; }
    int fd = provenance_fd_locked();
    if (item && fd >= 0) {
        char api[256]; json_escape(api, sizeof(api), creation_api);
        uint64_t seq = provenance_seq_locked();
        dprintf(fd, "{\"schema\":1,\"event\":\"device_allocation\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"kind\":\"device\",\"base\":\"0x%llx\",\"size\":%zu,\"creation_api\":\"%s\",\"observed_via\":\"driver\",\"stream\":\"%p\",\"deduplicated\":%s,\"creator_backtrace_id\":%llu}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(), current_tid(),
                (unsigned long long)item->id, (unsigned long long)item->base,
                item->size, api, stream, deduplicated ? "true" : "false",
                (unsigned long long)item->creator_backtrace_id);
    }
    uint64_t id = item ? item->id : 0;
    pthread_mutex_unlock(&g_obs_lock);
    return id;
}

void uva_obs_free_device(CUdeviceptr base, const char* free_api,
                         void* stream, int pending)
{
    if (!g_obs_on || !base) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t** link = &g_obs_allocs;
    while (*link && !((*link)->kind == UVA_OBS_DEVICE &&
                      (*link)->base == (uintptr_t)base)) link = &(*link)->next;
    obs_alloc_t* item = *link;
    if (item) {
        uint64_t bt = capture_backtrace_locked(3);
        int fd = provenance_fd_locked();
        if (fd >= 0) {
            char api[256]; json_escape(api, sizeof(api), free_api);
            uint64_t seq = provenance_seq_locked();
            dprintf(fd, "{\"schema\":1,\"event\":\"device_free\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"base\":\"0x%llx\",\"size\":%zu,\"free_api\":\"%s\",\"stream\":\"%p\",\"state\":\"%s\",\"caller_backtrace_id\":%llu}\n",
                    (unsigned long long)seq, monotonic_ns(), (int)getpid(), current_tid(),
                    (unsigned long long)item->id, (unsigned long long)item->base,
                    item->size, api, stream, pending ? "free_pending" : "freed",
                    (unsigned long long)bt);
        }
        if (pending) { item->free_pending = 1; item->free_stream = stream; }
        else {
            *link = item->next;
            g_obs_interval_dirty = 1;
            free(item);
            g_obs_removed++;
        }
    }
    pthread_mutex_unlock(&g_obs_lock);
}

static obs_alloc_t* find_host_locked(uintptr_t p)
{
    for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
        if (!item->host_base || item->size == 0) continue;
        if (p >= item->host_base && p - item->host_base < item->size) return item;
    }
    return NULL;
}

void uva_obs_link_device_alias(void* host_ptr, CUdeviceptr device_ptr)
{
    if (!g_obs_on || !host_ptr || !device_ptr) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* item = find_host_locked((uintptr_t)host_ptr);
    if (item) {
        size_t offset = (uintptr_t)host_ptr - item->host_base;
        item->device_alias = (uintptr_t)device_ptr - offset;
        item->mapped = 1;
        g_obs_interval_dirty = 1;
        uint64_t alias_bt = capture_backtrace_locked(3);
        item->alias_backtrace_id = alias_bt;
        g_obs_aliases++;
        int fd = provenance_fd_locked();
        if (fd >= 0) {
            uint64_t seq = provenance_seq_locked();
            dprintf(fd,
                    "{\"schema\":1,\"event\":\"alias\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"host_ptr\":\"0x%llx\",\"host_base\":\"0x%llx\",\"device_ptr\":\"0x%llx\",\"device_base\":\"0x%llx\",\"offset\":%zu,\"mapping_backtrace_id\":%llu}\n",
                    (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                    current_tid(), (unsigned long long)item->id,
                    (unsigned long long)(uintptr_t)host_ptr,
                    (unsigned long long)item->host_base,
                    (unsigned long long)(uintptr_t)device_ptr,
                    (unsigned long long)item->device_alias, offset,
                    (unsigned long long)alias_bt);
        }
        dprintf(STDERR_FILENO,
                "[UVA-TRACK] alias id=%llu host_base=%p device_base=%p size=%zu\n",
                (unsigned long long)item->id, (void*)item->host_base,
                (void*)item->device_alias, item->size);
    } else {
        dprintf(STDERR_FILENO,
                "[UVA-TRACK] alias-unmatched host=%p device=%p\n",
                host_ptr, (void*)(uintptr_t)device_ptr);
    }
    pthread_mutex_unlock(&g_obs_lock);
}

static int kind_matches_remove(uva_obs_kind_t actual, int requested)
{
    if (requested == 0) {
        return actual == UVA_OBS_PINNED || actual == UVA_OBS_PINNED_REGISTERED;
    }
    return actual == (uva_obs_kind_t)requested;
}

static void remove_base(uintptr_t base, int requested_kind)
{
    if (!g_obs_on || !base) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t** link = &g_obs_allocs;
    while (*link) {
        obs_alloc_t* item = *link;
        if (item->base == base && kind_matches_remove(item->kind, requested_kind)) {
            *link = item->next;
            g_obs_interval_dirty = 1;
            int fd = provenance_fd_locked();
            if (fd >= 0) {
                uint64_t seq = provenance_seq_locked();
                dprintf(fd,
                        "{\"schema\":1,\"event\":\"free\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"kind\":\"%s\",\"base\":\"0x%llx\",\"size\":%zu}\n",
                        (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                        current_tid(), (unsigned long long)item->id,
                        kind_name(item->kind), (unsigned long long)item->base,
                        item->size);
            }
            dprintf(STDERR_FILENO,
                    "[UVA-TRACK] free id=%llu kind=%s base=%p size=%zu\n",
                    (unsigned long long)item->id, kind_name(item->kind),
                    (void*)item->base, item->size);
            free(item);
            g_obs_removed++;
            break;
        }
        link = &item->next;
    }
    pthread_mutex_unlock(&g_obs_lock);
}

void uva_obs_remove_host(void* base) { remove_base((uintptr_t)base, 0); }
void uva_obs_remove_managed(CUdeviceptr base)
{ remove_base((uintptr_t)base, UVA_OBS_MANAGED); }

void uva_obs_vmm_reserve(CUdeviceptr base, size_t size, size_t alignment,
                         CUdeviceptr requested, unsigned long long flags)
{
    if (!g_obs_on || !base || !size) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* item = add_alloc_locked(UVA_OBS_VMM_RESERVATION,
                                         (uintptr_t)base, size, 0);
    uint64_t creator_bt = capture_backtrace_locked(3);
    if (item) item->creator_backtrace_id = creator_bt;
    uint64_t id = item ? item->id : 0;
    int fd = provenance_fd_locked();
    if (item && fd >= 0) {
        uint64_t seq = provenance_seq_locked();
        dprintf(fd,
                "{\"schema\":1,\"event\":\"vmm_reserve\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"base\":\"0x%llx\",\"size\":%zu,\"alignment\":%zu,\"requested\":\"0x%llx\",\"flags\":%llu,\"creator_backtrace_id\":%llu}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                current_tid(), (unsigned long long)item->id,
                (unsigned long long)item->base, size, alignment,
                (unsigned long long)requested, flags,
                (unsigned long long)creator_bt);
    }
    pthread_mutex_unlock(&g_obs_lock);
    dprintf(STDERR_FILENO,
            "[UVA-VMM] reserve id=%llu base=%p size=%zu alignment=%zu requested=%p flags=0x%llx\n",
            (unsigned long long)id, (void*)(uintptr_t)base, size, alignment,
            (void*)(uintptr_t)requested, flags);
}

void uva_obs_vmm_address_free(CUdeviceptr base, size_t size)
{
    (void)size;
    remove_base((uintptr_t)base, UVA_OBS_VMM_RESERVATION);
}

void uva_obs_vmm_create(unsigned long long handle, size_t size,
                        const void* prop_raw,
                        unsigned long long flags)
{
    if (!g_obs_on || !handle) return;
    obs_handle_t* item = (obs_handle_t*)calloc(1, sizeof(*item));
    if (!item) return;
    item->handle = handle;
    item->size = size;
    item->flags = flags;
    const uva_obs_mem_allocation_prop_t* prop =
        (const uva_obs_mem_allocation_prop_t*)prop_raw;
    if (prop) {
        item->alloc_type = (int)prop->type;
        item->location_type = (int)prop->location.type;
        item->location_id = prop->location.id;
        item->requested_handle_types =
            (unsigned long long)(unsigned int)prop->requested_handle_types;
    }
    pthread_mutex_lock(&g_obs_lock);
    item->creator_backtrace_id = capture_backtrace_locked(3);
    item->next = g_obs_handles;
    g_obs_handles = item;
    int fd = provenance_fd_locked();
    if (fd >= 0) {
        uint64_t seq = provenance_seq_locked();
        dprintf(fd,
                "{\"schema\":1,\"event\":\"vmm_create\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"handle\":\"0x%llx\",\"size\":%zu,\"alloc_type\":%d,\"location_type\":%d,\"location_id\":%d,\"requested_handle_types\":%llu,\"flags\":%llu,\"creator_backtrace_id\":%llu}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                current_tid(), handle, size, item->alloc_type,
                item->location_type, item->location_id,
                item->requested_handle_types, item->flags,
                (unsigned long long)item->creator_backtrace_id);
    }
    pthread_mutex_unlock(&g_obs_lock);
    dprintf(STDERR_FILENO,
            "[UVA-VMM] create handle=0x%llx size=%zu alloc_type=%d location_type=%d location_id=%d requested_handles=0x%llx flags=0x%llx\n",
            handle, size, item->alloc_type, item->location_type, item->location_id,
            item->requested_handle_types, flags);
}

static obs_handle_t* find_handle_locked(unsigned long long handle)
{
    for (obs_handle_t* item = g_obs_handles; item; item = item->next)
        if (item->handle == handle) return item;
    return NULL;
}

void uva_obs_vmm_map(CUdeviceptr base, size_t size, size_t offset,
                     unsigned long long handle, unsigned long long flags)
{
    if (!g_obs_on || !base || !size) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* mapping = add_alloc_locked(UVA_OBS_VMM_MAPPING,
                                            (uintptr_t)base, size, 0);
    uint64_t creator_bt = capture_backtrace_locked(3);
    obs_handle_t* h = find_handle_locked(handle);
    if (mapping) {
        mapping->creator_backtrace_id = creator_bt;
        mapping->handle = handle;
        mapping->mapped = 1;
        if (h) {
            mapping->location_type = h->location_type;
            mapping->location_id = h->location_id;
            mapping->host_visible =
                h->location_type == UVA_OBS_MEM_LOCATION_TYPE_HOST ||
                h->location_type == UVA_OBS_MEM_LOCATION_TYPE_HOST_NUMA ||
                h->location_type == UVA_OBS_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT;
        }
    }
    uint64_t id = mapping ? mapping->id : 0;
    int lt = mapping ? mapping->location_type : 0;
    int li = mapping ? mapping->location_id : 0;
    int hv = mapping ? mapping->host_visible : 0;
    int fd = provenance_fd_locked();
    if (mapping && fd >= 0) {
        uint64_t seq = provenance_seq_locked();
        dprintf(fd,
                "{\"schema\":1,\"event\":\"vmm_map\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"base\":\"0x%llx\",\"size\":%zu,\"mapping_offset\":%zu,\"handle\":\"0x%llx\",\"flags\":%llu,\"location_type\":%d,\"location_id\":%d,\"host_visible\":%d,\"creator_backtrace_id\":%llu}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                current_tid(), (unsigned long long)mapping->id,
                (unsigned long long)mapping->base, size, offset, handle,
                flags, lt, li, hv, (unsigned long long)creator_bt);
    }
    pthread_mutex_unlock(&g_obs_lock);
    dprintf(STDERR_FILENO,
            "[UVA-VMM] map id=%llu base=%p size=%zu offset=%zu handle=0x%llx flags=0x%llx location_type=%d location_id=%d host_visible=%d\n",
            (unsigned long long)id, (void*)(uintptr_t)base, size, offset,
            handle, flags, lt, li, hv);
}

void uva_obs_vmm_set_access(CUdeviceptr base, size_t size,
                            const void* desc_raw, size_t count)
{
    const uva_obs_mem_access_desc_t* desc =
        (const uva_obs_mem_access_desc_t*)desc_raw;
    if (!g_obs_on) return;
    pthread_mutex_lock(&g_obs_lock);
    for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
        if (item->kind == UVA_OBS_VMM_MAPPING &&
            (uintptr_t)base >= item->base &&
            (uintptr_t)base - item->base < item->size) {
            item->access_count = (int)count;
            break;
        }
    }
    pthread_mutex_unlock(&g_obs_lock);
    if (desc && count) {
        dprintf(STDERR_FILENO,
                "[UVA-VMM] access base=%p size=%zu count=%zu first_location_type=%d first_location_id=%d first_flags=0x%llx\n",
                (void*)(uintptr_t)base, size, count,
                (int)desc[0].location.type, desc[0].location.id,
                (unsigned long long)desc[0].flags);
    } else {
        dprintf(STDERR_FILENO, "[UVA-VMM] access base=%p size=%zu count=%zu\n",
                (void*)(uintptr_t)base, size, count);
    }
}

void uva_obs_vmm_unmap(CUdeviceptr base, size_t size)
{
    (void)size;
    remove_base((uintptr_t)base, UVA_OBS_VMM_MAPPING);
}

void uva_obs_vmm_release(unsigned long long handle)
{
    if (!g_obs_on) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_handle_t* item = find_handle_locked(handle);
    if (item) item->released = 1;
    int fd = provenance_fd_locked();
    if (fd >= 0) {
        uint64_t seq = provenance_seq_locked();
        dprintf(fd,
                "{\"schema\":1,\"event\":\"vmm_release\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"handle\":\"0x%llx\"}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                current_tid(), handle);
    }
    pthread_mutex_unlock(&g_obs_lock);
    dprintf(STDERR_FILENO, "[UVA-VMM] release handle=0x%llx\n", handle);
}

static int fill_match(obs_alloc_t* item, uintptr_t candidate,
                      int via_alias, uva_obs_match_t* out)
{
    if (!item || !out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = item->id;
    out->kind = item->kind;
    out->base = item->base;
    out->size = item->size;
    out->host_base = item->host_base;
    out->device_alias = item->device_alias;
    out->flags = item->flags;
    out->handle = item->handle;
    out->location_type = item->location_type;
    out->location_id = item->location_id;
    out->mapped = item->mapped;
    out->host_visible = item->host_visible;
    out->offset = candidate - (via_alias ? item->device_alias : item->base);
    return 1;
}

int uva_obs_lookup(uintptr_t candidate, uva_obs_match_t* out)
{
    if (!g_obs_on || !candidate || !out) return 0;
    int found = 0;
    pthread_mutex_lock(&g_obs_lock);
    g_obs_interval_lookups++;
    if (rebuild_interval_index_locked()) {
        size_t lo = 0, hi = g_obs_interval_count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (g_obs_intervals[mid].start <= candidate) lo = mid + 1;
            else hi = mid;
        }
        obs_interval_t* best = NULL;
        size_t pos = lo;
        while (pos > 0) {
            obs_interval_t* iv = &g_obs_intervals[--pos];
            if (iv->start <= candidate && candidate < iv->end &&
                iv->item->kind != UVA_OBS_VMM_RESERVATION &&
                (!best || iv->item->id > best->item->id ||
                 (iv->item->id == best->item->id &&
                  best->via_alias && !iv->via_alias)))
                best = iv;
            if (pos == 0 || g_obs_intervals[pos - 1].prefix_max_end <= candidate)
                break;
        }
        if (best) found = fill_match(best->item, candidate, best->via_alias, out);
    } else {
        for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
            if (item->kind == UVA_OBS_VMM_RESERVATION) continue;
            if (item->size && candidate >= item->base &&
                candidate - item->base < item->size) {
                found = fill_match(item, candidate, 0, out); break;
            }
            if (item->device_alias && item->size &&
                candidate >= item->device_alias &&
                candidate - item->device_alias < item->size) {
                found = fill_match(item, candidate, 1, out); break;
            }
        }
    }
    pthread_mutex_unlock(&g_obs_lock);
    return found;
}

int uva_obs_lookup_reservation(uintptr_t candidate, uva_obs_match_t* out)
{
    if (!g_obs_on || !candidate || !out) return 0;
    int found = 0;
    pthread_mutex_lock(&g_obs_lock);
    g_obs_interval_lookups++;
    if (rebuild_interval_index_locked()) {
        size_t lo = 0, hi = g_obs_interval_count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (g_obs_intervals[mid].start <= candidate) lo = mid + 1;
            else hi = mid;
        }
        obs_interval_t* best = NULL;
        size_t pos = lo;
        while (pos > 0) {
            obs_interval_t* iv = &g_obs_intervals[--pos];
            if (iv->start <= candidate && candidate < iv->end &&
                iv->item->kind == UVA_OBS_VMM_RESERVATION &&
                (!best || iv->item->id > best->item->id))
                best = iv;
            if (pos == 0 || g_obs_intervals[pos - 1].prefix_max_end <= candidate)
                break;
        }
        if (best) found = fill_match(best->item, candidate, 0, out);
    } else {
        for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
            if (item->kind != UVA_OBS_VMM_RESERVATION) continue;
            if (item->size && candidate >= item->base &&
                candidate - item->base < item->size) {
                found = fill_match(item, candidate, 0, out); break;
            }
        }
    }
    pthread_mutex_unlock(&g_obs_lock);
    return found;
}

static int eligible_for_plain_dump(const obs_alloc_t* item)
{
    if (!item || !g_dump_dir[0]) return 0;
    if (item->kind == UVA_OBS_MANAGED) return 1;
    if ((item->kind == UVA_OBS_PINNED ||
         item->kind == UVA_OBS_PINNED_REGISTERED) && item->mapped) return 1;
    if (item->kind == UVA_OBS_VMM_MAPPING && item->host_visible && g_snapshot_fn)
        return 1;
    return 0;
}

static void append_manifest(const obs_alloc_t* item, void* function,
                            int arg_index, uintptr_t candidate,
                            const char* file_name, size_t dumped,
                            const char* status)
{
    char path[768];
    snprintf(path, sizeof(path), "%s/manifest.jsonl", g_dump_dir);
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) return;
    dprintf(fd,
            "{\"pid\":%d,\"allocation_id\":%llu,\"kind\":\"%s\",\"base\":\"0x%llx\",\"size\":%zu,\"flags\":%u,\"mapped\":%d,\"location_type\":%d,\"location_id\":%d,\"function\":\"%p\",\"arg_index\":%d,\"candidate\":\"0x%llx\",\"dumped_bytes\":%zu,\"file\":\"%s\",\"status\":\"%s\"}\n",
            (int)getpid(), (unsigned long long)item->id, kind_name(item->kind),
            (unsigned long long)item->base, item->size, item->flags, item->mapped,
            item->location_type, item->location_id, function, arg_index,
            (unsigned long long)candidate, dumped, file_name ? file_name : "",
            status ? status : "unknown");
    close(fd);
}

static void dump_plain_locked(obs_alloc_t* item, void* function,
                              int arg_index, uintptr_t candidate)
{
    if (!eligible_for_plain_dump(item)) {
        if (item->kind == UVA_OBS_VMM_MAPPING && item->host_visible)
            append_manifest(item, function, arg_index, candidate, "", 0,
                            "vmm_host_snapshot_requires_driver_copy");
        return;
    }
    if (g_dump_once && item->dumped) return;
    if (g_obs_dump_files >= g_dump_max_files) return;

    size_t amount = item->size;
    if (g_dump_max_bytes && amount > g_dump_max_bytes)
        amount = (size_t)g_dump_max_bytes;
    uintptr_t source = item->host_base ? item->host_base : item->base;
    void* snapshot = NULL;
    if (item->kind == UVA_OBS_VMM_MAPPING) {
        snapshot = malloc(amount);
        if (!snapshot) {
            append_manifest(item, function, arg_index, candidate, "", 0,
                            "snapshot_alloc_failed");
            return;
        }
        CUresult snapshot_rc = g_snapshot_fn(snapshot, (CUdeviceptr)item->base, amount);
        if (snapshot_rc != 0) {
            append_manifest(item, function, arg_index, candidate, "", 0,
                            "driver_snapshot_failed");
            free(snapshot);
            return;
        }
        source = (uintptr_t)snapshot;
    }
    if (!source || !amount) {
        free(snapshot);
        return;
    }

    char name[256];
    snprintf(name, sizeof(name), "pid%d_alloc%llu_%s_prelaunch.bin",
             (int)getpid(), (unsigned long long)item->id, kind_name(item->kind));
    char path[768];
    snprintf(path, sizeof(path), "%s/%s", g_dump_dir, name);
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        append_manifest(item, function, arg_index, candidate, name, 0,
                        errno == EEXIST ? "already_exists" : "open_failed");
        item->dumped = 1;
        free(snapshot);
        return;
    }
    const uint8_t* cursor = (const uint8_t*)source;
    size_t left = amount;
    int ok = 1;
    while (left) {
        ssize_t written = write(fd, cursor, left);
        if (written <= 0) { ok = 0; break; }
        cursor += written;
        left -= (size_t)written;
    }
    close(fd);
    free(snapshot);
    item->dumped = 1;
    g_obs_dump_files++;
    g_obs_dump_bytes += amount - left;
    append_manifest(item, function, arg_index, candidate, name,
                    amount - left, ok ? "ok" : "write_failed");
    dprintf(STDERR_FILENO,
            "[UVA-DUMP] id=%llu kind=%s bytes=%zu file=%s status=%s\n",
            (unsigned long long)item->id, kind_name(item->kind), amount - left,
            path, ok ? "ok" : "write_failed");
}

void uva_obs_note_launch(void* function, const char* kernel_name,
                         int arg_index, uintptr_t candidate,
                         void* stream, const uva_obs_match_t* match)
{
    if (!g_obs_on || !match) return;
    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* item = g_obs_allocs;
    while (item && item->id != match->id) item = item->next;
    if (item) {
        g_obs_launch_hits++;
        int first_use = item->first_launch_backtrace_id == 0;
        uint64_t launch_bt = first_use ? capture_backtrace_locked(4)
                                       : item->first_launch_backtrace_id;
        if (first_use) item->first_launch_backtrace_id = launch_bt;
        int fd = provenance_fd_locked();
        if (fd >= 0) {
            char escaped_name[1024];
            json_escape(escaped_name, sizeof(escaped_name), kernel_name);
            uint64_t seq = provenance_seq_locked();
            dprintf(fd,
                    "{\"schema\":1,\"event\":\"launch_use\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"allocation_id\":%llu,\"kind\":\"%s\",\"function\":\"%p\",\"kernel_name\":\"%s\",\"arg_index\":%d,\"candidate\":\"0x%llx\",\"offset\":%zu,\"allocation_size\":%zu,\"stream\":\"%p\",\"first_use\":%s,\"first_launch_backtrace_id\":%llu}\n",
                    (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                    current_tid(), (unsigned long long)item->id,
                    kind_name(item->kind), function, escaped_name, arg_index,
                    (unsigned long long)candidate, match->offset, item->size,
                    stream, first_use ? "true" : "false",
                    (unsigned long long)item->first_launch_backtrace_id);
        }
        dprintf(STDERR_FILENO,
                "[UVA-LAUNCH-MAP] function=%p kernel=%s arg=%d ptr=%p id=%llu kind=%s offset=%zu size=%zu mapped=%d location_type=%d location_id=%d\n",
                function, kernel_name ? kernel_name : "(unknown)", arg_index,
                (void*)candidate,
                (unsigned long long)item->id, kind_name(item->kind),
                match->offset, item->size, item->mapped,
                item->location_type, item->location_id);
        dump_plain_locked(item, function, arg_index, candidate);
    }
    pthread_mutex_unlock(&g_obs_lock);
}

void uva_obs_note_graph_arg(void* graph, void* exec, void* node,
                            void* parent_node, unsigned int child_depth,
                            void* function, const char* kernel_name,
                            int arg_index, uintptr_t candidate,
                            const uva_obs_match_t* match,
                            const char* fallback_kind,
                            const char* phase, int direct_pcie,
                            int capture_replay_backtrace)
{
    if (!g_obs_on || !candidate) return;
    if (!phase) phase = "unknown";
    if (!fallback_kind) fallback_kind = "unknown";
    pthread_mutex_lock(&g_obs_lock);
    if (capture_replay_backtrace) g_obs_graph_replay_hits++;
    else g_obs_graph_arg_hits++;
    uint64_t replay_bt = capture_replay_backtrace
                       ? capture_backtrace_locked(4) : 0;
    int fd = provenance_fd_locked();
    const char* kind = match ? kind_name(match->kind) : fallback_kind;
    if (fd >= 0) {
        char escaped_name[1024];
        char escaped_phase[128];
        json_escape(escaped_name, sizeof(escaped_name), kernel_name);
        json_escape(escaped_phase, sizeof(escaped_phase), phase);
        uint64_t seq = provenance_seq_locked();
        dprintf(fd,
                "{\"schema\":1,\"event\":\"graph_kernel_arg\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"phase\":\"%s\",\"graph\":\"%p\",\"exec\":\"%p\",\"node\":\"%p\",\"parent_node\":\"%p\",\"child_depth\":%u,\"allocation_id\":%llu,\"kind\":\"%s\",\"function\":\"%p\",\"kernel_name\":\"%s\",\"module_hash\":\"unknown\",\"arg_index\":%d,\"candidate\":\"0x%llx\",\"offset\":%zu,\"allocation_size\":%zu,\"mapped\":%d,\"host_visible\":%d,\"location_type\":%d,\"location_id\":%d,\"direct_pcie\":%s,\"first_replay_backtrace_id\":%llu}\n",
                (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                current_tid(), escaped_phase, graph, exec, node, parent_node,
                child_depth,
                (unsigned long long)(match ? match->id : 0), kind, function,
                escaped_name, arg_index, (unsigned long long)candidate,
                match ? match->offset : 0, match ? match->size : 0,
                match ? match->mapped : 0, match ? match->host_visible : 1,
                match ? match->location_type : 0,
                match ? match->location_id : -1,
                direct_pcie > 0 ? "true" :
                direct_pcie == 0 ? "false" : "null",
                (unsigned long long)replay_bt);
    }
    dprintf(STDERR_FILENO,
            "[UVA-GRAPH-KERNEL-ARG] phase=%s graph=%p exec=%p node=%p parent=%p depth=%u function=%p kernel=%s arg=%d ptr=%p id=%llu kind=%s offset=%zu size=%zu mapped=%d host_visible=%d location_type=%d location_id=%d direct_pcie=%d replay_bt=%llu\n",
            phase, graph, exec, node, parent_node, child_depth, function,
            kernel_name ? kernel_name : "(unknown)", arg_index,
            (void*)candidate, (unsigned long long)(match ? match->id : 0),
            kind, match ? match->offset : 0, match ? match->size : 0,
            match ? match->mapped : 0, match ? match->host_visible : 1,
            match ? match->location_type : 0,
            match ? match->location_id : -1, direct_pcie,
            (unsigned long long)replay_bt);
    pthread_mutex_unlock(&g_obs_lock);
}

void uva_obs_note_copy_ex(const char* api, const char* direction,
                          uintptr_t src, uintptr_t dst, size_t size,
                          void* stream, CUresult result,
                          int protected_copy, const char* protection_result)
{
    if (!g_obs_on || !size) return;
    uva_obs_match_t src_match, dst_match;
    memset(&src_match, 0, sizeof(src_match));
    memset(&dst_match, 0, sizeof(dst_match));
    int src_found = uva_obs_lookup(src, &src_match);
    int dst_found = uva_obs_lookup(dst, &dst_match);
    unsigned int src_memory_type = 0, dst_memory_type = 0;
    CUresult src_attr_result = -1, dst_attr_result = -1;
    if (!src_found && g_pointer_attr_fn)
        src_attr_result = g_pointer_attr_fn(&src_memory_type,
                                            CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                            (CUdeviceptr)src);
    if (!dst_found && g_pointer_attr_fn)
        dst_attr_result = g_pointer_attr_fn(&dst_memory_type,
                                            CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                            (CUdeviceptr)dst);
    if (!src_found && !dst_found && src_attr_result != 0 && dst_attr_result != 0)
        return;

    pthread_mutex_lock(&g_obs_lock);
    obs_alloc_t* src_item = g_obs_allocs;
    while (src_item && (!src_found || src_item->id != src_match.id))
        src_item = src_item->next;
    obs_alloc_t* dst_item = g_obs_allocs;
    while (dst_item && (!dst_found || dst_item->id != dst_match.id))
        dst_item = dst_item->next;
    /* Keep the provenance focused: at least one endpoint must belong to a
     * tracked UVA allocation.  Unmapped reservations are intentionally not
     * considered copy endpoints by uva_obs_lookup(). */
    if (src_item || dst_item) {
        uint64_t caller_bt = capture_backtrace_locked(4);
        int fd = provenance_fd_locked();
        if (fd >= 0) {
            char escaped_api[256], escaped_direction[64];
            char escaped_protection_result[64];
            json_escape(escaped_api, sizeof(escaped_api), api);
            json_escape(escaped_direction, sizeof(escaped_direction), direction);
            json_escape(escaped_protection_result,
                        sizeof(escaped_protection_result),
                        protection_result ? protection_result : "unknown");
            uint64_t seq = provenance_seq_locked();
            dprintf(fd,
                    "{\"schema\":1,\"event\":\"copy\",\"seq\":%llu,\"time_ns\":%llu,\"pid\":%d,\"tid\":%ld,\"api\":\"%s\",\"direction\":\"%s\",\"protected\":%s,\"protection_result\":\"%s\",\"src\":\"0x%llx\",\"src_tracked\":%s,\"src_allocation_id\":%llu,\"src_kind\":\"%s\",\"src_offset\":%zu,\"src_driver_memory_type\":%u,\"src_driver_query_result\":%d,\"dst\":\"0x%llx\",\"dst_tracked\":%s,\"dst_allocation_id\":%llu,\"dst_kind\":\"%s\",\"dst_offset\":%zu,\"dst_driver_memory_type\":%u,\"dst_driver_query_result\":%d,\"size\":%zu,\"stream\":\"%p\",\"result\":%d,\"caller_backtrace_id\":%llu}\n",
                    (unsigned long long)seq, monotonic_ns(), (int)getpid(),
                    current_tid(), escaped_api, escaped_direction,
                    protected_copy ? "true" : "false",
                    escaped_protection_result,
                    (unsigned long long)src, src_item ? "true" : "false",
                    (unsigned long long)(src_item ? src_item->id : 0),
                    src_item ? kind_name(src_item->kind) : "untracked",
                    src_item ? src_match.offset : 0, src_memory_type, src_attr_result,
                    (unsigned long long)dst, dst_item ? "true" : "false",
                    (unsigned long long)(dst_item ? dst_item->id : 0),
                    dst_item ? kind_name(dst_item->kind) : "untracked",
                    dst_item ? dst_match.offset : 0, dst_memory_type, dst_attr_result,
                    size, stream, (int)result,
                    (unsigned long long)caller_bt);
        }
        dprintf(STDERR_FILENO,
                "[UVA-COPY] api=%s direction=%s protected=%d protection_result=%s src=%p src_kind=%s src_id=%llu src_offset=%zu dst=%p dst_kind=%s dst_id=%llu dst_offset=%zu bytes=%zu stream=%p result=%d\n",
                api ? api : "(unknown)", direction ? direction : "unknown",
                protected_copy,
                protection_result ? protection_result : "unknown",
                (void*)src, src_item ? kind_name(src_item->kind) : "untracked",
                (unsigned long long)(src_item ? src_item->id : 0),
                src_item ? src_match.offset : 0, (void*)dst,
                dst_item ? kind_name(dst_item->kind) : "untracked",
                (unsigned long long)(dst_item ? dst_item->id : 0),
                dst_item ? dst_match.offset : 0, size, stream, (int)result);
    }
    pthread_mutex_unlock(&g_obs_lock);
}

void uva_obs_note_copy(const char* api, const char* direction,
                       uintptr_t src, uintptr_t dst, size_t size,
                       void* stream, CUresult result)
{
    uva_obs_note_copy_ex(api, direction, src, dst, size, stream, result,
                         0, "passthrough");
}

void uva_obs_dump_summary(FILE* out)
{
    if (!out) out = stderr;
    pthread_mutex_lock(&g_obs_lock);
    uint64_t active = 0, pinned = 0, managed = 0, reservations = 0, mappings = 0, devices = 0, pending = 0;
    for (obs_alloc_t* item = g_obs_allocs; item; item = item->next) {
        active++;
        switch (item->kind) {
            case UVA_OBS_PINNED:
            case UVA_OBS_PINNED_REGISTERED: pinned++; break;
            case UVA_OBS_MANAGED: managed++; break;
            case UVA_OBS_VMM_RESERVATION: reservations++; break;
            case UVA_OBS_VMM_MAPPING: mappings++; break;
            case UVA_OBS_DEVICE: devices++; if (item->free_pending) pending++; break;
            default: break;
        }
    }
    uint64_t handles = 0, released = 0;
    for (obs_handle_t* h = g_obs_handles; h; h = h->next) {
        handles++;
        if (h->released) released++;
    }
    fprintf(out,
            "\n  [UVA OBS REGISTRY] created=%lu removed=%lu active=%lu aliases=%lu launch_hits=%lu graph_arg_hits=%lu graph_replay_hits=%lu\n"
            "    pinned=%lu managed=%lu device=%lu device_free_pending=%lu vmm_reservations=%lu vmm_mappings=%lu handles=%lu released_handles=%lu\n"
            "    interval_index=%zu entries rebuilds=%lu lookups=%lu fallbacks=%lu dirty=%d\n"
            "    dump_files=%lu dump_bytes=%lu dump_dir=%s\n",
            (unsigned long)g_obs_created, (unsigned long)g_obs_removed,
            (unsigned long)active, (unsigned long)g_obs_aliases,
            (unsigned long)g_obs_launch_hits,
            (unsigned long)g_obs_graph_arg_hits,
            (unsigned long)g_obs_graph_replay_hits, (unsigned long)pinned,
            (unsigned long)managed, (unsigned long)devices, (unsigned long)pending, (unsigned long)reservations,
            (unsigned long)mappings, (unsigned long)handles,
            (unsigned long)released, g_obs_interval_count,
            (unsigned long)g_obs_interval_rebuilds,
            (unsigned long)g_obs_interval_lookups,
            (unsigned long)g_obs_interval_fallbacks, g_obs_interval_dirty,
            (unsigned long)g_obs_dump_files,
            (unsigned long)g_obs_dump_bytes,
            g_dump_dir[0] ? g_dump_dir : "(disabled)");
    pthread_mutex_unlock(&g_obs_lock);
}
