// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Statically linked C ABI for Bullet 4's pure CUDA Wuji Hand 2 RL policy evaluator
// (implemented in examples/cpp_rl/wuji_eval.cu + wuji_core/cuda/{hand_task.cu,kernels_cuda.cu}).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void* wuji_eval_create(int device, int num_envs, unsigned int seed, int bf16, const char* data_bin_path,
                       const long long* offsets_and_bytes_26);
int wuji_eval_step(void* handle, int num_steps);
int wuji_eval_sync(void* handle);
int wuji_eval_stats(void* handle, double* out6);
int wuji_eval_write_vbo(void* handle, int render_n, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                        const int* link_ids, int num_links, int first_slot, uint64_t vbo_pos_ptr,
                        uint64_t vbo_orn_ptr);
int wuji_eval_read_transforms(void* handle, int render_n, int grid_cols, int grid_rows, float spacing_x,
                              float spacing_y, const int* link_ids, int num_links, float* out_pos3, float* out_orn4);
int wuji_eval_read_cubes(void* handle, int render_n, int grid_cols, int grid_rows, float spacing_x, float spacing_y,
                         float* out_pos3, float* out_orn4);
int wuji_eval_set_pick(void* handle, int env_idx, const float* target_xyz, const float* local_a_xyz, float hertz,
                       float damping_ratio, float max_force);
int wuji_eval_clear_pick(void* handle);
int wuji_eval_get_pick_anchor(void* handle, int env_idx, int grid_cols, int grid_rows, float spacing_x,
                              float spacing_y, const float* local_a_xyz, float* out_world_xyz);
void wuji_eval_destroy(void* handle);

#ifdef __cplusplus
}
#endif
