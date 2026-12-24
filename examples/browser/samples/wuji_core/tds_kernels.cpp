// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// tds_bake's generated CPU kernels for Wuji Hand 2 compiled in single precision on standard C++17.
// Prefix exported C symbols so they never collide with other baked TDS worlds (e.g. microduck_ski).
#define TDS_KERNELS_FLOAT
#define tds_kernel_prepare_0_float wuji_tds_kernel_prepare_0_float
#define tds_kernel_step_0_float wuji_tds_kernel_step_0_float
#define tds_kernel_poses_0_float wuji_tds_kernel_poses_0_float
#define tds_kernel_links_0_float wuji_tds_kernel_links_0_float
#include "gen/kernels_cpu.cpp"
