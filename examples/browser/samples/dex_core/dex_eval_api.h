// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Statically linked C ABI for Bullet 4's NVIDIA Dex (Rizon 4s + Sharpa Wave FMB peg-insertion)
// pre-trained RL policy evaluator — unified across CUDA (dex_cuda_eval.cu) and portable CPU
// (dex_cpu_core.cpp), zero .so/.dll files, zero .cubin files, zero Python/PyTorch.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Common link table metadata (52 robot links + peg93 at index 52).
int dex_eval_num_robot_links(void);
const char* dex_eval_robot_link_name(int index);

// Create evaluator from a directory containing fmb_geometry.bin + dex_rand_policy.npz / dex_upright_policy.npz
// (or optional explicit checkpoint override).
//   device:      CUDA device ordinal (ignored on CPU backend)
//   num_envs:    number of parallel environments
//   policy_mode: 0 = Randomized 3D Pose (Guarded LSTM), 1 = Upright Assisted (MLP)
//   seed:        episode RNG seed (0 -> default for mode)
//   jitter_mm:   table/XY jitter in mm (used by Upright Assisted mode)
//   bf16:        enable BF16 Tensor Cores (used by CUDA backend)
//   data_dir:    directory containing fmb_geometry.bin and dex_*_policy.npz
//   ckpt_path:   optional explicit checkpoint .npz override (nullptr/empty -> mode default in data_dir)
void* dex_eval_create(int device, int num_envs, int policy_mode, unsigned int seed, float jitter_mm, int bf16,
                      const char* data_dir, const char* ckpt_path);
int dex_eval_step(void* handle, int num_steps);
int dex_eval_sync(void* handle);
int dex_eval_write_vbo(void* handle, int render_n, const float* xy_offsets_2f, const int* part_link_idx, int n_parts,
                       int first_slot, uint64_t vbo_pos_ptr, uint64_t vbo_orn_ptr);
int dex_eval_read_transforms(void* handle, int render_n, const float* xy_offsets_2f, const int* part_link_idx,
                             int n_parts, float* out_pos3, float* out_orn4);
int dex_eval_read_pegs(void* handle, int render_n, const float* xy_offsets_2f, float* out_pos3);
int dex_eval_set_pick(void* handle, int world_idx, const float* local_target_xyz, const float* grid_xy);
int dex_eval_clear_pick(void* handle);
int dex_eval_get_pick_anchor(void* handle, float* out_world_xyz);
int dex_eval_stats(void* handle, double* out8);
void dex_eval_destroy(void* handle);

#ifdef __cplusplus
}
#endif
