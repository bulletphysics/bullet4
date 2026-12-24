// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Inverse kinematics of robots with built-in dynamics (b4_RobotDynamicsCUDA.h) on
the GPU: Tiny Differentiable Simulator's TinyInverseKinematics
(src/tiny_inverse_kinematics.h, inspired by RBDL's), one thread per problem.

A problem is a robot of a group and targets: points fixed to links (bodyPoint, in
the link's frame) that should reach positions in the robot's frame, as TDS's
TinyIKTarget - such as the four feet of laikago_footstep_ik.cpp. A target can
also ask for the link's orientation (an extension for pybullet's
calculateInverseKinematics): three more rows, the rotation vector from the link's
orientation to the target's, with the joints' axes as their Jacobian.

Each iteration, as TinyInverseKinematics::compute:
    forward kinematics of the joints q (the base where the robot is: fixed, or a
    floating base's pose in the robot's q - its degrees of freedom do not take part)
    J and e = target - actual of all targets' rows
    residual |e| < targetTolerance: REACHED
    delta = J^T e                              (JACOBIAN_TRANSPOSE)
          = J^+ e = J^T (J J^T)^+ e            (PSEUDO_INVERSE: (J J^T)^+ from its eigenvalues)
          = J^T (J J^T + lambda^2 I)^-1 e      (DAMPED_LEAST_SQUARES, Levenberg-Marquardt)
    q += alpha delta, and with a reference q += referenceWeight (reference - q)
    |delta| < stepTolerance: CONVERGED
FAILED after maxIterations. Extensions: nullspace projects the reference's pull
into J's null space (J v removed through the same solve), so it does not fight
the targets (pybullet's rest poses); clamp keeps q in the joints' ranges (the
problem's lower and upper, else the model's).
*/
#ifndef B4_ROBOT_IK_CUDA_H
#define B4_ROBOT_IK_CUDA_H

#include <cuda_runtime.h>

#include "robot_dynamics_cuda.h"

namespace b4_cuda
{
namespace robot
{
enum IkMethod
{
	IK_JACOBIAN_TRANSPOSE = 0,
	IK_PSEUDO_INVERSE = 1,
	IK_DAMPED_LEAST_SQUARES = 2,
};

enum IkStatus
{
	IK_FAILED = 0,
	IK_CONVERGED = 1,
	IK_REACHED = 2,
};

//	The rows of a problem: 3 per target, 6 with its orientation.
const int kIkMaxRows = 24;

///	A target of a problem.
struct IkTarget
{
	int link;
	int orientation;  // 1: the link's orientation too
	int pad[2];
	b4_cuFloat4 bodyPoint;  // in the link's frame
	b4_cuFloat4 position;   // in the robot's frame
	b4_cuFloat4 rotation;   // the link's, quaternion x y z w in the robot's frame (orientation)
};

struct IkSettings
{
	int method = IK_DAMPED_LEAST_SQUARES;
	int maxIterations = 20;
	float lambda = 0.02f;  // damping of DAMPED_LEAST_SQUARES
	float alpha = 1.f;     // step size
	float targetTolerance = 1e-3f;
	float stepTolerance = 1e-8f;
	float referenceWeight = 0.2f;
	int nullspace = 0;
	int clamp = 0;
};

///	Problems of robots of one model, numTargets each. Arrays per problem
///	(numJoints floats each) may be null.
struct IkBatch
{
	int numProblems;
	int numTargets;
	int numJoints;
	int numBodies;
	const int* robots;         // per problem: its robot in Tables::robots
	const IkTarget* targets;   // numTargets per problem
	const float* seeds;        // the initial q, or null: the robot's
	const float* references;   // or null: none
	const float* lower;        // the ranges of clamp, or null: the model's
	const float* upper;
	float* q;                  // out: the solutions
	float* results;            // out, 4 per problem: iterations, IkStatus, residual, 0
	float* scratch;            // scratchFloats per problem
	int writeTargets;          // also write q into the robots' control targets
};

///	Floats of scratch per problem.
__host__ __device__ inline int ikScratchFloats(int numBodies, int numJoints, int numRows)
{
	return (8 * numBodies + numRows * numJoints + 2 * numJoints + 3) & ~3;
}

void solveIk(const Tables& tables, const IkBatch& batch, const IkSettings& settings, cudaStream_t stream);

}  // namespace robot
}  // namespace b4_cuda

#endif  //B4_ROBOT_IK_CUDA_H
