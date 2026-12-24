// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solveFriction.cl
Originally written by Takahiro Harada (AMD).
*/
#ifndef B4_SOLVE_FRICTION_CUDA_H
#define B4_SOLVE_FRICTION_CUDA_H

#include "bullet4/shared/solver_prelude.h"

namespace b4_cuda
{
// One block per cell; blockSize must be B4_SOLVER_BATCH_WG_SIZE.
void BatchSolveKernelFriction(int blocks, int blockSize, Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
							  int* gN, int* gOffsets, int* batchSizes, int maxBatch1, int cellBatch, b4_cuInt4 nSplit,
							  cudaStream_t stream = 0);

void solveSingleFrictionKernel(int blocks, int blockSize, Body* gBodies, Shape* gShapes, Constraint4* gConstraints,
							   int cellIdx, int batchOffset, int numConstraintsInBatch, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_SOLVE_FRICTION_CUDA_H
