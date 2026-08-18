#ifndef HOOK_GRAPH_COPY_H
#define HOOK_GRAPH_COPY_H

#include "hook_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hook_graph_copy_prepare_s hook_graph_copy_prepare_t;

void hook_graph_copy_register(void);
int hook_graph_copy_enabled(void);
// True when either Graph memcpy protection or Graph-UVA kernel-argument
// observation/fail-closed enforcement needs instantiate/launch interception.
int hook_graph_lifecycle_enabled(void);

CUresult hook_graph_copy_prepare(CUgraph graph, uint64_t instantiate_flags,
                                 hook_graph_copy_prepare_t** out_prepare);
CUresult hook_graph_copy_finish(hook_graph_copy_prepare_t* prepare,
                                CUresult instantiate_result,
                                CUgraphExec exec);
CUgraph hook_graph_copy_instantiate_graph(hook_graph_copy_prepare_t* prepare,
                                          CUgraph original_graph);

CUresult hook_graph_copy_before_launch(CUgraphExec exec, CUstream stream,
                                       int per_thread,
                                       CUgraphExec* selected_exec);
CUresult hook_graph_copy_after_launch(CUgraphExec exec,
                                      CUgraphExec selected_exec,
                                      CUstream stream,
                                      int per_thread,
                                      CUresult graph_launch_result);
CUresult hook_graph_copy_complete_stream(CUcontext context, CUstream stream,
                                         int per_thread);
CUresult hook_graph_copy_complete_context(CUcontext context);
void hook_graph_copy_release_context(CUcontext context);

#ifdef __cplusplus
}
#endif

#endif
