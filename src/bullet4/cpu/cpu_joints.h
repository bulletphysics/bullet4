// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's soft joints, which its contact solver's stages solve with the contacts (b4_CpuContactSolver.h): a
batch of them as the pipeline prepared it (b4_GpuPgsConstraintSolverCUDA::prepareJoints) - the joints sorted into
cells and batched there, or a single joint. The manifold step asks the pipeline for its batches
(b4_GpuPgsContactSolverCUDA::setCpuJoints).
*/
#ifndef B4_CPU_JOINTS_H
#define B4_CPU_JOINTS_H

#include "bullet4/common/array.h"
#include "bullet4/shared/cuda_math.h"

struct b4_cuContact4Data;
namespace b4_cuda
{
namespace joint
{
struct b4_GpuGenericConstraint;
struct SoftJointState;
}  // namespace joint
}  // namespace b4_cuda

namespace b4_cpu
{
struct JointBatch
{
	b4_cuda::joint::b4_GpuGenericConstraint* constraints;
	b4_cuda::joint::SoftJointState* states;
	int count;
	int iterations;  //	of the sweeps' joint solves, how many it takes part in (spread over them as the pipeline does)
	bool dissipationOnly;
	//	per cell, its joints by batch (records null: one joint, solved as solveSingleSoftJoint does)
	const b4_cuContact4Data* records;
	const unsigned int* counts;
	const unsigned int* offsets;
	const int* batches;
	b4_cuInt4 split;  //	the cells' grid; with numGroups, the body groups instead
	int numGroups;
	//	The joints by graph colour (b4_GpuPgsConstraintSolverCUDA::updateJointColours), colour c's colourJoints[
	//	colourOffsets[c] .. colourOffsets[c + 1]): no two of a colour share a dynamic body. numColours 0: by the cells.
	const int* colourJoints = nullptr;
	const int* colourOffsets = nullptr;
	int numColours = 0;
};

//	The pipeline's soft joint batches, prepared, into *batches; false if a batch is solved otherwise (DVI, a
//	custom solver), so the kernels must run. With batches null, only whether.
struct JointBatches
{
	bool (*fn)(void* ctx, b4_Array<JointBatch>* batches) = nullptr;
	void* ctx = nullptr;

	explicit operator bool() const { return fn != nullptr; }
	bool operator()(b4_Array<JointBatch>* batches) const { return fn(ctx, batches); }
};
}  // namespace b4_cpu

#endif  //B4_CPU_JOINTS_H
