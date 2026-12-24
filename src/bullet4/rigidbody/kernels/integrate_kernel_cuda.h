// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/integrateKernel.cl
Originally written by Erwin Coumans.
*/
#ifndef B4_INTEGRATE_KERNEL_CUDA_H
#define B4_INTEGRATE_KERNEL_CUDA_H

#include "bullet4/shared/integrate_transforms.h"

namespace b4_cuda
{
void integrateTransformsKernel(int blocks, int blockSize, b4_cuRigidBodyData_t* bodies, int numNodes, float timeStep,
							   float angularDamping, b4_cuFloat4 gravityAcceleration, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_INTEGRATE_KERNEL_CUDA_H
