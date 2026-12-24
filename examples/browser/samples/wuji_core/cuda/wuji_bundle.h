// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#define WUJI_PREPARE_SEGS 2
#define WUJI_STEP_SEGS 3
#define WUJI_USE_KF_COLLIDE 1
constexpr int kWujiOA = 207;
constexpr int kWujiOC = 413;
constexpr int kWujiActDim = 20;
constexpr int kWujiDecimation = 2;
constexpr int kWujiSubsteps = 2;
constexpr int kWujiSlotPoints = 4;
constexpr int kWujiStateDim = 53;
constexpr int kWujiControlDim = 80;
constexpr int kWujiContactsDim = 972;
constexpr int kWujiParamsDim = 4;
constexpr int kWujiRowsDim = 2675;
constexpr int kWujiImpulsesDim = 189;
constexpr int kWujiPrepareSegs = 2;
constexpr int kWujiPrepareScratch = 15;
constexpr int kWujiStepSegs = 3;
constexpr int kWujiStepScratch = 132;
constexpr int kWujiModelBytes = 5752;
constexpr int kWujiHullsBytes = 57888;
constexpr int kWujiNumTaskParams = 71;
constexpr int kWujiLogWidth = 42;
constexpr int kWujiIStatsWidth = 32;
constexpr int kWujiUseKfCollide = 1;
