// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_DEFORMABLE_KERNELS_CUDA_H
#define B4_DEFORMABLE_KERNELS_CUDA_H

#include "bullet4/shared/rigid_body_data.h"

namespace b4_cuda::deformable
{
struct Matrix
{
	b4_cuFloat4 x, y, z;  // columns, fourth lane zero
};

struct Tet
{
	int nodes[4];
	b4_cuFloat4 gradient[3];  // gradients of N1..N3, rest volume in gradient[0].w
};

struct Instance
{
	int firstBody, numNodes, firstNode;
	int colorOffset, numColors, corotated;
	float mu, lambda, damping;
};

struct Scratch
{
	b4_cuFloat4 direction, residual, action;
};

struct Batch
{
	const Instance* instances;
	const Tet* tets;
	const int* offsets;
	Matrix* deformation;
	Scratch* nodes;
};

void solve(int count, Batch batch, b4_cuRigidBodyData* bodies, float dt, int iterations, cudaStream_t stream);
void forces(int count, Batch batch, const b4_cuRigidBodyData* bodies, float* output, cudaStream_t stream);
}
#endif
