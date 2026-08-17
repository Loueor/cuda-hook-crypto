#ifndef HOOK_GRAPH_COPY_H
#define HOOK_GRAPH_COPY_H

#include "hook_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hook_graph_copy_prepare_s hook_graph_copy_prepare_t;

void hook_graph_copy_register(void);
int hook_graph_copy_enabled(void);

CUresult hook_graph_copy_prepare(CUgraph graph, uint64_t instantiate_flags,
                                 hook_graph_copy_prepare_t** out_prepare);
CUresult hook_graph_copy_finish(hook_graph_copy_prepare_t* prepare,
                                CUresult instantiate_result,
                                CUgraphExec exec);

CUresult hook_graph_copy_before_launch(CUgraphExec exec, CUstream stream,
                                       int per_thread);
CUresult hook_graph_copy_after_launch(CUgraphExec exec, CUstream stream,
                                      int per_thread,
                                      CUresult graph_launch_result);

#ifdef __cplusplus
}
#endif

#endif
