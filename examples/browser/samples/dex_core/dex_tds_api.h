// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Unified C API for statically compiled NVIDIA Dex baked TDS kernels (both CPU and CUDA).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Mode 0: Randomized 3D-Pose Guarded LSTM (mmp_dex_fmb_pads_v1_arm, 62 params, 6 prep segs, 3 step segs)
void dex_rand_tds_prepare_0(int N, int stride, const float* state, const float* control, const float* contacts,
                            const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_rand_tds_prepare_1(int N, int stride, const float* state, const float* control, const float* contacts,
                            const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_rand_tds_prepare_2(int N, int stride, const float* state, const float* control, const float* contacts,
                            const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_rand_tds_prepare_3(int N, int stride, const float* state, const float* control, const float* contacts,
                            const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_rand_tds_prepare_4(int N, int stride, const float* state, const float* control, const float* contacts,
                            const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_rand_tds_prepare_5(int N, int stride, const float* state, const float* control, const float* contacts,
                            const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_rand_tds_step_0(int N, int stride, const float* state, const float* control, const float* contacts,
                         const float* rows, const float* impulses, const float* params, float* next_state,
                         float* impulses_next, float* scratch, int iters, void* stream);
void dex_rand_tds_step_1(int N, int stride, const float* state, const float* control, const float* contacts,
                         const float* rows, const float* impulses, const float* params, float* next_state,
                         float* impulses_next, float* scratch, int iters, void* stream);
void dex_rand_tds_step_2(int N, int stride, const float* state, const float* control, const float* contacts,
                         const float* rows, const float* impulses, const float* params, float* next_state,
                         float* impulses_next, float* scratch, int iters, void* stream);
void dex_rand_tds_links_0(int N, int stride, const float* state, float* links, float* scratch, int iters, void* stream);

// Mode 1: Upright Assisted MLP (mmp_dex_fmb_v1, 4 params, 5 prep segs, 3 step segs)
void dex_up_tds_prepare_0(int N, int stride, const float* state, const float* control, const float* contacts,
                          const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_up_tds_prepare_1(int N, int stride, const float* state, const float* control, const float* contacts,
                          const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_up_tds_prepare_2(int N, int stride, const float* state, const float* control, const float* contacts,
                          const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_up_tds_prepare_3(int N, int stride, const float* state, const float* control, const float* contacts,
                          const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_up_tds_prepare_4(int N, int stride, const float* state, const float* control, const float* contacts,
                          const float* params, float* rows, float* scratch, int iters, void* stream);
void dex_up_tds_step_0(int N, int stride, const float* state, const float* control, const float* contacts,
                       const float* rows, const float* impulses, const float* params, float* next_state,
                       float* impulses_next, float* scratch, int iters, void* stream);
void dex_up_tds_step_1(int N, int stride, const float* state, const float* control, const float* contacts,
                       const float* rows, const float* impulses, const float* params, float* next_state,
                       float* impulses_next, float* scratch, int iters, void* stream);
void dex_up_tds_step_2(int N, int stride, const float* state, const float* control, const float* contacts,
                       const float* rows, const float* impulses, const float* params, float* next_state,
                       float* impulses_next, float* scratch, int iters, void* stream);
void dex_up_tds_links_0(int N, int stride, const float* state, float* links, float* scratch, int iters, void* stream);

#ifdef __cplusplus
}
#endif
