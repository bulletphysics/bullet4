// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The C API of the wuji core (one Wuji Hand 2 world; see README.md). In the WebAssembly module every function here
// is an export; pointers are offsets into its memory.
#pragma once
#include <cstdint>

#if defined(_MSC_VER)
#define WUJI_API
#elif defined(__wasm__)
#define WUJI_API __attribute__((visibility("default")))
#else
#define WUJI_API
#endif

#define WUJI_DATA_MAX (2 << 20)  // the data blob's buffer (web/wuji/wuji_data.bin is 1.2 MB)

// wuji_step's flags: bit 0 a step was taken; then what ended or happened at it
#define WUJI_DONE 2
#define WUJI_TIME_OUT 4
#define WUJI_DROPPED 8
#define WUJI_GOAL 16

extern "C" {
uint8_t* wuji_data_buffer(void);
int wuji_data_capacity(void);
char* wuji_scratch(void);
int wuji_load(int bytes);
int wuji_reset(unsigned seed, int salt);
int wuji_reset64(unsigned seed_lo, unsigned seed_hi, int salt);
int wuji_act(void);
int wuji_env_step(void);
int wuji_step(void);
int wuji_steps(int n);
const float* wuji_poses(void);
int wuji_num_bodies(void);
int wuji_num_links(void);
float wuji_cube_half(void);
float wuji_pitch(void);
float wuji_ori_error(void);
int wuji_goals(void);
int wuji_goals_total(void);
int wuji_last_episode_goals(void);
int wuji_episode_steps(void);
float wuji_episode_time(void);
float wuji_step_dt(void);
int wuji_episodes(void);
int wuji_drops(void);
int wuji_timeouts(void);
double wuji_steps_total(void);
int wuji_episode_length(void);
float* wuji_obs(void);
float* wuji_actions(void);
float* wuji_state(void);
float* wuji_params(void);
int wuji_num_params(void);
const char* wuji_param_name(int k);
int wuji_param_index(const char* name);
int wuji_use_params(int train);
const void* wuji_model(void);
void* wuji_array(const char* name, int* count, int* dtype);
int wuji_num_arrays(void);
const char* wuji_array_name(int k);
void wuji_k_pre(void);
void wuji_k_collide(void);
void wuji_k_prepare(void);
void wuji_k_substep(int first);
void wuji_k_step(void);
void wuji_k_post(void);
void wuji_set_pick(const float target[3], const float local_a[3], float hertz, float damping_ratio, float max_force);
void wuji_clear_pick(void);
int wuji_pick_anchor(float out_world_a[3]);
}
