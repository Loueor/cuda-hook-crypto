#ifndef HOOK_GRAPH_NATIVE_H
#define HOOK_GRAPH_NATIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hook_graph_native_arg_s {
    void* original_node;
    int arg_index;
    uint64_t candidate;
    uint64_t allocation_base;
    uint64_t host_base;
    size_t allocation_size;
} hook_graph_native_arg_t;

int hook_graph_native_prepare_mapped(
    void* original_graph, void* context,
    const hook_graph_native_arg_t* arguments, size_t argument_count,
    void** transformed_graph, void** native_plan);
int hook_graph_native_attach_exec(void* native_plan, void* primary_exec);
void hook_graph_native_destroy(void* native_plan);
int hook_graph_native_before_launch(void* native_plan, void* stream,
                                    int per_thread, void** selected_exec);
void hook_graph_native_after_launch(void* native_plan, void* selected_exec,
                                    int launch_result);
int hook_graph_native_complete_stream(void* native_plan, void* stream,
                                      int per_thread);
int hook_graph_native_complete_context(void* native_plan);
int hook_graph_native_is_in_flight(void* native_plan);

#ifdef __cplusplus
}
#endif

#endif
