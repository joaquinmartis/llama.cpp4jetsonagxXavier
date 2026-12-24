#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

    // give a graph that is computed many times, without the scheduler, a new uid. the backends keep what they prepared for it
    // (e.g. a RPC server keeps the graph, so it is sent only once). call it again after any change of its nodes
    GGML_API void ggml_graph_renew_uid(struct ggml_cgraph * cgraph);

#ifdef __cplusplus
}
#endif
