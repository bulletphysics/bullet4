// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The reward and the termination: the file to edit for another objective (then `make`: only the env kernels rebuild).
// Weights and scales are runtime settings: Trainer(reward=dict(w_pose=..., ...)) needs no rebuild.
// Values that reward() and failed() do not use cost nothing: the compiler removes their computation.
#pragma once
struct RewardCfg {  // mimic_rl.py REWARD has the names and MimicKit's values, in this order
  float w_pose, w_vel, w_root, w_rootv, w_key;  // weights
  float s_pose, s_vel, s_root, s_rootv, s_key;  // scales
  float rot, angvel;                            // of the root's rotation / angular velocity errors against position / velocity
  float w_torque;                               // penalty on the squared joint torques (0: off)
  float max_dist;                               // a body further from the reference ends the episode [m]
  float fall;                                   // 1: ground contact of any body but the feet ends the episode
};
struct Track {        // errors against the reference motion after the step; all squared
  float pose, vel;    // joint rotations / velocities, weighted per joint
  float pos, rot;     // root position, root rotation angle
  float linv, angv;   // root velocity (of its center of mass), angular velocity
  float key;          // the hands', feet's and head's positions relative to the root, summed
  float torque;       // joint torques, summed
  float dist;         // the furthest body's distance from its reference
  bool ground;        // a body other than the feet touches the ground
};
__device__ __forceinline__ float reward(const Track& e, const RewardCfg& c) {
  return c.w_pose * expf(-c.s_pose * e.pose) + c.w_vel * expf(-c.s_vel * e.vel) + c.w_root * expf(-c.s_root * (e.pos + c.rot * e.rot)) +
         c.w_rootv * expf(-c.s_rootv * (e.linv + c.angvel * e.angv)) + c.w_key * expf(-c.s_key * e.key) - c.w_torque * e.torque;
}
__device__ __forceinline__ bool failed(const Track& e, const RewardCfg& c) {
  return (e.ground && c.fall > 0.0f) || !(e.dist <= c.max_dist * c.max_dist);  // (a NaN fails too)
}
