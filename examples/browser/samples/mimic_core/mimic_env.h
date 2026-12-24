// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The environment's buffers and entry points (C ABI).
#pragma once
#include <cstdint>
#ifndef __CUDACC__
#define __device__
#define __forceinline__ inline
#endif
#include "reward.h"
#define MIMIC_OBS 464
#define MIMIC_ACT 28
#define MIMIC_ACT_ROW 32  // mmp_ppo's action rows
#define MIMIC_EP_STEPS 300
struct MimicTables {  // tools/gen_motion.py
  const float *state, *ref, *pos, *tar;
  int nbin, stride;  // bins of the clip; bins a control step advances (2 frames)
  float delta[2];    // the root's displacement a loop
};
struct MimicEnv {
  float *state, *action, *obs, *reward;
  uint8_t *done, *timeout;
  float* eval;  // (n, 4): the first episode's return, length, finished, failed
  MimicTables tab;
  int n;
  uint32_t seed;
  RewardCfg rew;
  int* list;  // (n + 4): worlds that need the full contact model, their number, the sum over the steps, steps
};
extern "C" {
int mimic_step(const MimicEnv* e, int lod, int eval, void* stream);
int mimic_reset(const MimicEnv* e, unsigned seed, int stagger, int eval, void* stream);
int mimic_observe(const MimicEnv* e, void* stream);
}
