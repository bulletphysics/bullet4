// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solverSetup.cl
Originally written by Takahiro Harada (AMD).
*/
#ifndef B4_SOLVER_SETUP_CUDA_H
#define B4_SOLVER_SETUP_CUDA_H

#include "bullet4/shared/convert_constraint4.h"

namespace b4_cuda
{
const int B4_SOLVER_SETUP_WG_SIZE = 64;

void ContactToConstraintKernel(int blocks, int blockSize, struct b4_cuContact4Data* gContact,
							   b4_cuRigidBodyData_t* gBodies, b4_cuInertiaData_t* gShapes,
							   b4_cuContactConstraint4_t* gConstraintOut, int nContacts, float dt, float positionDrift,
							   float positionConstraintCoeff, cudaStream_t stream = 0, const int* gCount = 0);

}  // namespace b4_cuda

#endif  //B4_SOLVER_SETUP_CUDA_H
