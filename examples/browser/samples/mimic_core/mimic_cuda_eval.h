// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Statically linked C ABI for Bullet 4's pure CUDA MimicKit DeepMimic evaluator
// (implemented in examples/browser/samples/mimic_core/{mimic_step.cu,mimic_train.cu,mimic_view.cu}).
#pragma once

#include "mmp_ppo.h"

#ifdef __cplusplus
extern "C" {
#endif

struct MimicRewardCfg {
  float w_pose, w_vel, w_root, w_rootv, w_key;
  float s_pose, s_vel, s_root, s_rootv, s_key;
  float rot, angvel, w_torque, max_dist, fall;
};

void* mt_create(const MmpPpoConfig* c, const float* state, const float* ref, const float* pos, const float* tar,
                int nbin, int nsub, const float* delta, unsigned seed, const MimicRewardCfg* rew);
void* mt_ppo(void* h);
const void* mt_env(void* h);
void* mt_stream(void* h);
int mt_reset(void* h, unsigned seed, int stagger, int eval);
int mt_eager_eval(void* h, int lod);
int mt_capture(void* h, int kind, int lod, int iters);
int mt_run(void* h, int g, int times);
int mt_sync(void* h);

void* mv_create(const void* e, void* stream, int shown, int side, float spacing, int sticks);
void mv_destroy(void* h);
const void* mv_bodies(void* h);
const float* mv_note(void* h);
int mv_focus(void* h);
int mv_start(void* h);
int mv_control(void* h, int held, const float* target, float force, float rate, float top);
int mv_draw(void* h, float u, int sticks, int frame, int stepped);
float mv_pick(void* h, const float* o, const float* d);
void mv_release(void* h);

#ifdef __cplusplus
}
#endif
