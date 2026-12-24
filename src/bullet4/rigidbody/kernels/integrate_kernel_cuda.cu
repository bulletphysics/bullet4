// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/integrateKernel.cl
Originally written by Erwin Coumans.
*/
#include "integrate_kernel_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
__global__ void integrateTransformsKernelImpl(b4_cuRigidBodyData_t* bodies, const int numNodes, float timeStep,
											  float angularDamping, b4_cuFloat4 gravityAcceleration)
{
	int nodeID = get_global_id(0);

	if (nodeID < numNodes)
	{
		b4_cuIntegrateSingleTransform(bodies, nodeID, timeStep, angularDamping, gravityAcceleration);
	}
}

}  // namespace

void integrateTransformsKernel(int blocks, int blockSize, b4_cuRigidBodyData_t* bodies, int numNodes, float timeStep,
							   float angularDamping, b4_cuFloat4 gravityAcceleration, cudaStream_t stream)
{
	B4_LAUNCH(integrateTransformsKernelImpl, blocks, blockSize, 0, stream)(bodies, numNodes, timeStep, angularDamping,
																	gravityAcceleration);
}

}  // namespace b4_cuda
