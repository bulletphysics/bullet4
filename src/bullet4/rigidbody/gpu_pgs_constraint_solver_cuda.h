// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuPgsConstraintSolver.h
Originally written by Erwin Coumans.

This is the joint (non-contact constraint) solver. The original keeps a host
mirror of each stage behind useGpuInitSolverBodies / useGpuInfo1 / useGpuInfo2 /
useGpuSolveJointConstraintRows / useGpuWriteBackVelocities / gpuBreakConstraints,
all of which default to the GPU path; only that path is carried over. Contacts
and joints share GPU spatial sorting and graph colouring through b4_SolverCUDA.
*/
#ifndef B4_GPU_PGS_CONSTRAINT_SOLVER_CUDA_H
#define B4_GPU_PGS_CONSTRAINT_SOLVER_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/rigidbody/solver_cuda.h"

#include "bullet4/common/array.h"
#include "bullet4/dynamics/constraint_solver/contact_solver_info.h"
#include "bullet4/dynamics/constraint_solver/typed_constraint.h"
#include "bullet4/rigidbody/gpu_generic_constraint.h"
#include "bullet4/rigidbody/gpu_solver_body.h"
#include "bullet4/rigidbody/gpu_solver_constraint.h"

struct b4_RigidBodyData;
struct b4_InertiaData;
#ifdef B4_CPU
namespace b4_cpu
{
struct JointBatch;
}
#endif

class b4_GpuPgsConstraintSolverCUDA
{
protected:
	struct b4_GpuPgsJacobiSolverInternalDataCUDA* m_gpuData;

public:
	b4_GpuPgsConstraintSolverCUDA(bool usePgs, cudaStream_t stream = 0);
	virtual ~b4_GpuPgsConstraintSolverCUDA();

	virtual b4_Scalar solveGroupCacheFriendlyIterations(b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints1,
													   int numConstraints, const b4_ContactSolverInfo& infoGlobal);
	virtual b4_Scalar solveGroupCacheFriendlySetup(b4_CudaArray<b4_RigidBodyData>* gpuBodies,
												  b4_CudaArray<b4_InertiaData>* gpuInertias, int numBodies,
												  b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints,
												  int numConstraints, const b4_ContactSolverInfo& infoGlobal);
	b4_Scalar solveGroupCacheFriendlyFinish(b4_CudaArray<b4_RigidBodyData>* gpuBodies,
										   b4_CudaArray<b4_InertiaData>* gpuInertias, int numBodies,
										   b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints, int numConstraints,
										   const b4_ContactSolverInfo& infoGlobal);

	b4_Scalar solveGroup(b4_CudaArray<b4_RigidBodyData>* gpuBodies, b4_CudaArray<b4_InertiaData>* gpuInertias, int numBodies,
						b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints, int numConstraints,
						const b4_ContactSolverInfo& infoGlobal);
	void solveJoints(int numBodies, b4_CudaArray<b4_RigidBodyData>* gpuBodies, b4_CudaArray<b4_InertiaData>* gpuInertias,
					 int numConstraints, b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints,
                     float timeStep = 1.f / 60.f, int iterations = 4, float biasScale = 1.f);

	void setBatchingMode(b4_BatchingModeCUDA mode);
	// Sub-step schedule: prepare/batch once per frame, warm-start each substep,
	// then update joint geometry and effective mass in each block solve.
	void prepareJoints(int numBodies, b4_CudaArray<b4_RigidBodyData>* bodies,
		b4_CudaArray<b4_InertiaData>* inertias, int numConstraints,
		b4_CudaArray<b4_GpuGenericConstraint>* constraints, float timeStep, bool warmStarting);
	void iteratePreparedJoints(int numBodies, b4_CudaArray<b4_RigidBodyData>* bodies,
		b4_CudaArray<b4_InertiaData>* inertias, int numConstraints, b4_CudaArray<b4_GpuGenericConstraint>* constraints,
		float h, float biasRate, float massScale, float impulseScale, bool warmStart);
	//	Solve only point joints' angular friction/damping (their anchor rows belong to DVI).
	void setDissipationOnly(bool only);
	//	CUDA: solve the joints by graph colour - joints of one colour share no dynamic body, a thread each, a launch
	//	per colour - instead of by spatial cells (whose dense cells run as long chains of batches). Colours the
	//	joints (a host greedy colouring, static bodies conflicting with nothing) when they or which of their bodies are
	//	static changed; call before prepareJoints. Two or more joints and at most 32 colours (up to 256 joints: all
	//	colours in one block), no solver groups;
	//	B4_SOFT_JOINT_COLOURS=0 keeps the cells. CPU: nothing (its native stages schedule the joints).
	void updateJointColours(const b4_GpuGenericConstraint* joints, int numJoints, const b4_RigidBodyData* bodies,
							int numBodies);
	unsigned long long preparedGraphKey() const;
#ifdef B4_CPU
	//	The CPU backend: the prepared joints (prepareJoints) as its contact solver's stages take them
	//	(cpu/b4_CpuJoints.h), but for the constraints, count and iterations, which are the caller's.
	void describePreparedJoints(int numConstraints, b4_cpu::JointBatch& batch);
#endif
	unsigned long long getSoftPreparationCount() const;
	void setGridDimensions(int x, int y, int z);
	void setBatchCellSize(float size);
	void setIndependentGroups(const int* bodyGroups, int count);
	void recomputeBatches();
	///	The soft joints' state between steps (their accumulated impulses, the warm start; SoftJointState per joint), as
	///	bytes, for another solver of the same joints (World.to); importSoftJoints sets it, so the next prepareJoints
	///	keeps it. Export: false (nothing) before the first prepareJoints. Both wait for the solver's stream.
	bool exportSoftJoints(b4_Array<unsigned char>& bytes) const;
	bool importSoftJoints(const b4_Array<unsigned char>& bytes);
	static size_t softJointStateSize();
};

#endif  //B4_GPU_PGS_CONSTRAINT_SOLVER_CUDA_H
