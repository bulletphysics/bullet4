// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/jointSolver.cl
Originally written by Erwin Coumans.

This file declares its own Matrix3x3/Quaternion helpers and its own solver data
structures, all distinct from the contact solver's, so nothing here comes from
b4_SolverPrelude.h.
*/
#ifndef B4_JOINT_SOLVER_CUDA_H
#define B4_JOINT_SOLVER_CUDA_H

#include "bullet4/shared/cuda_math.h"
#include "bullet4/shared/contact4_data.h"
#ifdef B4_CPU
#include "bullet4/common/array.h"
#endif

namespace b4_cuda
{
namespace joint
{
#define B4_CONSTRAINT_FLAG_ENABLED 1
#define B4_CONSTRAINT_FLAG_MOTOR 2
#define B4_CONSTRAINT_FLAG_LIMIT 4
#define B4_CONSTRAINT_FLAG_SPRING 8
#define B4_CONSTRAINT_FLAG_D6_LIMITS 16
#define B4_CONSTRAINT_FLAG_ANGULAR_DRIVE 32
#define B4_CONSTRAINT_FLAG_POINT_SPRING 64
#define B4_GPU_POINT2POINT_CONSTRAINT_TYPE 3
#define B4_GPU_FIXED_CONSTRAINT_TYPE 4
#define B4_GPU_HINGE_CONSTRAINT_TYPE 5
#define B4_GPU_SLIDER_CONSTRAINT_TYPE 6
#define B4_GPU_DISTANCE_CONSTRAINT_TYPE 7
#define B4_GPU_D6_CONSTRAINT_TYPE 8
#define B4_GPU_SOFT_DISTANCE_CONSTRAINT_TYPE 9
#define B4_GPU_GEAR_CONSTRAINT_TYPE 10
#define B4_GPU_RACK_AND_PINION_CONSTRAINT_TYPE 11
//	SoftJointState::flags bit (not a constraint flag): a gear's / rack's travel accumulators (impulse[6..11]) are set.
#define B4_SOFT_STATE_TRAVEL (1 << 30)

typedef b4_cuFloat4 Quaternion;

struct Matrix3x3
{
	b4_cuFloat4 m_row[3];
};

struct BodyInertia
{
	Matrix3x3 m_invInertiaWorld;
	Matrix3x3 m_initInvInertia;
};

struct b4_GpuSolverBody
{
	b4_cuFloat4 m_deltaLinearVelocity;
	b4_cuFloat4 m_deltaAngularVelocity;
	b4_cuFloat4 m_angularFactor;
	b4_cuFloat4 m_linearFactor;
	b4_cuFloat4 m_invMass;
	b4_cuFloat4 m_pushVelocity;
	b4_cuFloat4 m_turnVelocity;
	b4_cuFloat4 m_linearVelocity;
	b4_cuFloat4 m_angularVelocity;

	union
	{
		void* m_originalBody;
		int m_originalBodyIndex;
	};
	int padding[3];
};

struct b4_RigidBodyCL
{
	b4_cuFloat4 m_pos;
	Quaternion m_quat;
	b4_cuFloat4 m_linVel;
	b4_cuFloat4 m_angVel;

	unsigned int m_shapeIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

struct b4_SolverConstraint
{
	b4_cuFloat4 m_relpos1CrossNormal;
	b4_cuFloat4 m_contactNormal;

	b4_cuFloat4 m_relpos2CrossNormal;

	b4_cuFloat4 m_angularComponentA;
	b4_cuFloat4 m_angularComponentB;

	float m_appliedPushImpulse;
	float m_appliedImpulse;
	int m_padding1;
	int m_padding2;
	float m_friction;
	float m_jacDiagABInv;
	float m_rhs;
	float m_cfm;

	float m_lowerLimit;
	float m_upperLimit;
	float m_rhsPenetration;
	int m_originalConstraint;

	int m_overrideNumSolverIterations;
	int m_frictionIndex;
	int m_solverBodyIdA;
	int m_solverBodyIdB;
};

struct SoftJointState
{
    // 0-5: primary rows (linear/angular/motor), 6-11: limits, springs, point dissipation, D6 auxiliary rows.
    // D6 limits: 0-5 a limited DOF's lower bound (the cone's when both swings are limited), 6-11 its upper bound.
    // Gear / rack: 0 the coupling row; 6, 7 the bodies' last twist angles, 8-10 the rack's last position, 11 the
    // accumulated position error (not impulses: never applied, kept across steps without warm starting).
    // Angular drive (B4_CONSTRAINT_FLAG_ANGULAR_DRIVE): 0 twist, 1 swing Y, 2 swing Z (joint frame B's axes).
    float impulse[12];
    int flags;
    // D6 friction (0-2) and damping (3-5) on the bodies' relative spin, about the world axes (setJointDissipation);
    // re-applied by the warm start, zeroed by prepareSoftJoints when the D6 has none.
    float dissipation[6];
};

struct b4_BatchConstraint
{
	int m_bodyAPtrAndSignBit;
	int m_bodyBPtrAndSignBit;
	int m_originalConstraintIndex;
	int m_batchId;
};

struct b4_GpuGenericConstraint
{
	int m_constraintType;
	int m_rbA;
	int m_rbB;
	float m_breakingImpulseThreshold;

	b4_cuFloat4 m_pivotInA;
	b4_cuFloat4 m_pivotInB;
	Quaternion m_relTargetAB;

	//	Hinge axis in each body's local frame; only the hinge type reads them.
	b4_cuFloat4 m_axisInA;
	b4_cuFloat4 m_axisInB;

	//	Hinge/slider: target position, target velocity, position gain, max force.
	//	Point joint: x angular damping (N*m*s/rad), y angular friction torque (N*m).
	b4_cuFloat4 m_motor;
	int m_flags;
	int m_uid;
	float m_springStiffness;
	float m_springDamping;
	b4_cuFloat4 m_limit;
	b4_cuFloat4 m_spring;
	Quaternion m_frameInA;
};

}  // namespace joint

// Body-pair records consumed by the same GPU batcher as contacts. Keys use
// the minimum endpoint cell; non-neighbouring dynamic endpoints go to overflow.
void setJointBatchKeys(int sortSize, joint::b4_GpuGenericConstraint* constraints,
                      joint::b4_RigidBodyCL* bodies, int count, float cellSize,
                      b4_cuInt4 split, b4_cuContact4Data* records, b4_cuInt2* keys,
                      cudaStream_t stream = 0, const int* bodyGroups = nullptr, int numGroups = 0);

// One block per cell, eight checkerboard passes plus a separate overflow pass.
// solveWidth is 32 or 64; 64 requires batches with no shared dynamic bodies.
void solveJointCells(joint::b4_GpuSolverBody* bodies, joint::b4_SolverConstraint* rows,
                     unsigned int* rowCounts, unsigned int* rowOffsets,
                     joint::b4_GpuGenericConstraint* constraints, b4_cuContact4Data* records,
                     const unsigned int* counts, const unsigned int* offsets,
                     const int* batches, b4_cuInt4 split, int colour, cudaStream_t stream = 0, int solveWidth = 32);

void solveJointConstraintRows(int blocks, int blockSize, joint::b4_GpuSolverBody* solverBodies,
							  joint::b4_BatchConstraint* batchConstraints, joint::b4_SolverConstraint* rows,
							  unsigned int* numConstraintRowsInfo1, unsigned int* rowOffsets,
							  joint::b4_GpuGenericConstraint* constraints, int batchOffset,
							  int numConstraintsInBatch, cudaStream_t stream = 0);

void initSolverBodies(int blocks, int blockSize, joint::b4_GpuSolverBody* solverBodies,
					  joint::b4_RigidBodyCL* bodiesCL, int numBodies, cudaStream_t stream = 0);

void prepareSoftJoints(int count, joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states,
                       bool clear, bool warmStarting, float h, cudaStream_t stream);
void solveSingleSoftJoint(joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, cudaStream_t stream,
    bool dissipationOnly = false);
void solveSoftJointCells(joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches,
    b4_cuInt4 split, int colour, float h, float biasRate, float massScale, float impulseScale,
    bool warmStart, cudaStream_t stream, int width, int numGroups = 0, bool dissipationOnly = false);
#ifndef B4_CPU
void collectSoftJointActiveCells(const unsigned int* counts, b4_cuInt4 split, int* activeCells,
    int* activeCounts, int maxPerColour, cudaStream_t stream);
void solveSoftJointAllColours(joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches,
    const int* activeCells, const int* activeCounts, int maxPerColour,
    float h, float biasRate, float massScale, float impulseScale,
    bool warmStart, cudaStream_t stream, bool dissipationOnly = false);
//	All graph colours of a few soft joints (offsets: numColours + 1 into ids) in one block.
void solveSoftJointColoursFused(const int* ids, const int* offsets, int numColours, joint::b4_RigidBodyCL* bodies,
    const joint::BodyInertia* inertias, joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart, cudaStream_t stream,
    bool dissipationOnly = false);
//	One graph colour of soft joints (ids: count joint indices sharing no dynamic body), a thread each.
void solveSoftJointList(const int* ids, int count, joint::b4_RigidBodyCL* bodies, const joint::BodyInertia* inertias,
    joint::b4_GpuGenericConstraint* constraints, joint::SoftJointState* states, float h, float biasRate,
    float massScale, float impulseScale, bool warmStart, cudaStream_t stream, bool dissipationOnly = false);
#endif

#ifdef B4_CPU
namespace joint
{
//	The CPU backend's soft joint passes, for its contact solver's stages (cpu/b4_CpuContactSolver.h): what
//	solveSoftJointCells' launches solve, cell by cell, and solveSingleSoftJoint.
namespace cpu
{
//	The cells with joints of solveSoftJointCells' launch for colour (with numGroups, of the body groups instead).
void softJointCells(const unsigned int* counts, b4_cuInt4 split, int colour, int numGroups, b4_Array<int>& cells);
//	Those cells' joints, batch after batch, as the launch solves them.
void solveSoftJointCells(const int* cells, int numCells, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, const b4_cuContact4Data* records,
    const unsigned int* counts, const unsigned int* offsets, const int* batches, float h, float biasRate,
    float massScale, float impulseScale, bool warmStart, bool dissipationOnly);
void solveSingleSoftJoint(b4_RigidBodyCL* bodies, const BodyInertia* inertias, b4_GpuGenericConstraint* constraints,
    SoftJointState* states, float h, float biasRate, float massScale, float impulseScale, bool warmStart,
    bool dissipationOnly);
//	The joints ids[0..count), one after the other, as solveSoftJointList's threads: of a graph colour, no two of them
//	share a dynamic body, so a colour's lists run in parallel.
void solveSoftJointList(const int* ids, int count, b4_RigidBodyCL* bodies, const BodyInertia* inertias,
    b4_GpuGenericConstraint* constraints, SoftJointState* states, float h, float biasRate, float massScale,
    float impulseScale, bool warmStart, bool dissipationOnly);
}  // namespace cpu
}  // namespace joint
#endif

void breakViolatedConstraintsKernel(int blocks, int blockSize, joint::b4_GpuGenericConstraint* constraints,
									unsigned int* numConstraintRows, unsigned int* rowOffsets,
									joint::b4_SolverConstraint* rows, int numConstraints, cudaStream_t stream = 0);

void getInfo1Kernel(int blocks, int blockSize, unsigned int* infos, joint::b4_GpuGenericConstraint* constraints,
					int numConstraints, cudaStream_t stream = 0);

void initBatchConstraintsKernel(int blocks, int blockSize, unsigned int* numConstraintRows, unsigned int* rowOffsets,
								joint::b4_BatchConstraint* batchConstraints,
								joint::b4_GpuGenericConstraint* constraints, joint::b4_RigidBodyCL* bodies,
								int numConstraints, cudaStream_t stream = 0);

void writeBackVelocitiesKernel(int blocks, int blockSize, joint::b4_RigidBodyCL* bodies,
							   joint::b4_GpuSolverBody* solverBodies, int numBodies, cudaStream_t stream = 0);

void getInfo2Kernel(int blocks, int blockSize, joint::b4_SolverConstraint* solverConstraintRows, unsigned int* infos,
					unsigned int* constraintRowOffsets, joint::b4_GpuGenericConstraint* constraints,
					joint::b4_RigidBodyCL* bodies,
					joint::BodyInertia* inertias, joint::b4_GpuSolverBody* solverBodies, float timeStep,
					float globalErp, float globalCfm, float globalDamping, int globalNumIterations,
					int numConstraints, cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_JOINT_SOLVER_CUDA_H
