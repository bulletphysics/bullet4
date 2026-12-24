// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_GPU_JOINT_SOLVER_CUDA_H
#define B4_GPU_JOINT_SOLVER_CUDA_H

#include "gpu_step_solver_cuda.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/rigidbody/gpu_generic_constraint.h"

enum b4_JointSolverTypeCUDA
{
	B4_JOINT_SOLVER_DEFAULT = -1,
	B4_JOINT_SOLVER_PGS = 0,
	B4_JOINT_SOLVER_DVI = 1,
	//	(2 was M-ABD, removed: distance joints and point-joint springs are PGS soft joints)
	B4_JOINT_SOLVER_CUSTOM_FIRST = 100
};

// A joint backend operates on a selected, contiguous constraint batch and the
// world's shared bodies. Gravity and world inertia have already been updated.
// Update velocities and constraint flags only: never advance poses or apply
// gravity. All device work must use args.stream. Pointers are valid for this
// call only; reset cached topology when UIDs/endpoints change. hostJoints is
// topology only (device motor targets and enabled flags can be more recent).
// Each call replaces the batch's previous response: solve from zero own
// impulses against the supplied velocities, even within the same timestep.
// Only the selected joints' endpoint velocities/flags may be changed.
// In the PGS manifold model, timeStep is the substep duration and jointBiasScale is zero
// during relaxation: suppress position-error correction, retaining motor targets
// and their torque*timeStep limits. Inertia is the frozen per-frame mass data.
class b4_GpuJointSolverCUDA
{
public:
	virtual ~b4_GpuJointSolverCUDA() {}
	virtual void solveJointVelocities(const b4_GpuStepSolverArgsCUDA& args,
		const b4_AlignedObjectArray<b4_GpuGenericConstraint>& hostJoints,
		b4_GpuGenericConstraint* deviceJoints, int iterations) = 0;
};

#endif
