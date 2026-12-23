#pragma once

// GGML_TIMELINE=<file>: appends a line "<us> <thread> <mark> <value>" for each step of the scheduler, the RPC connection and the
// CUDA stream. It shows without a profiler which device waits for what. The clock is ggml_time_us of each host

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API bool ggml_timeline_enabled(void);
GGML_API void ggml_timeline_mark(const char * mark, int64_t value);

#ifdef __cplusplus
}
#endif
