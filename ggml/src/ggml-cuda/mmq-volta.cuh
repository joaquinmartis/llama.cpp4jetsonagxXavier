#pragma once

#include "mmq-config.cuh"

// MUL_MAT_ID prompt processing on Volta GPUs with INT8 tensor cores (sm_72, Xavier). MXFP4 only.

// width of the column tiles, 0 if the matrix multiplication cannot use this kernel
int ggml_cuda_mmq_volta_get_J(const ggml_tensor * src0, const ggml_tensor * dst, int cc, size_t smpbo);

// args.ntj and args.tile_spec must be made for tiles of args.J_best columns
void ggml_cuda_mul_mat_id_q_volta(const mmq_args & args, cudaStream_t stream);
