// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Semi-implicit DVI: sparse LDL^T bilateral solve and matrix-free cone Jacobi.
#ifndef B4_GPU_DVI_SOLVER_CUDA_H
#define B4_GPU_DVI_SOLVER_CUDA_H

#include "bullet4/rigidbody/gpu_step_solver_cuda.h"
template<class T> class b4_AlignedObjectArray;

struct b4_GpuGenericConstraint;

class b4_GpuDviSolverCUDA : public b4_GpuStepSolverCUDA
{
public:
	struct Settings
	{
		int iterations = 80;          // Projected iterations per coupling sweep.
		int couplingIterations = 2;   // Motors, bilateral joints, contacts.
		float alpha = 0.005f;         // Stabilization time [s]: b = phi / (h + alpha).
		float regularization = 1.e-6f;
		float contactCompliance = 0.f; // Added diagonal E, in inverse-mass units.
		float relaxation = 0.9f;      // (0,1], with an incidence-based step bound.
		float contactSlop = 0.001f;   // Allowed penetration [m].
		float maxRecoverySpeed = 3.f; // Penetration recovery cap [m/s].
		bool postStabilizeJoints = true; // Final bilateral solve against contact impulses.
		float tolerance = 1.e-5f;     // Motor iterations stop early once no impulse changes by more than this [N*s] (~0.01 N*m at 240 Hz). 0: always run all.
		bool singlePrecision = false; // Factor/invert/solve the bilateral block in float: ~2x faster on GPUs with slow FP64,
		                              // less accurate for ill-conditioned mechanisms (extreme mass ratios).
		bool warmStartMotors = true;  // Reused solves (sub-step coupling sweeps) start from the previous sweep's motor impulses.
	};

	explicit b4_GpuDviSolverCUDA(cudaStream_t stream = 0);
	~b4_GpuDviSolverCUDA() override;
	const char* getName() const override { return "dvi"; }
	void solveAndIntegrate(const b4_GpuStepSolverArgsCUDA& args) override;
	// Uses already predicted velocities; leaves poses untouched.
	void solveVelocities(const b4_GpuStepSolverArgsCUDA& args);
	// Reserve joint-only scratch before an enclosing graph capture, and return
	// a key covering topology, storage, settings and launch-path switches.
	unsigned long long prepareJointGraph(int numBodies);
	void reset() override;
	Settings& settings() { return m_settings; }
	const Settings& settings() const { return m_settings; }

	// Host topology only. Numerical joint parameters/flags are read from the
	// device every step. Static bodies do not connect otherwise separate islands.
	void setJoints(const b4_AlignedObjectArray<b4_GpuGenericConstraint>& joints,
		const b4_RigidBodyData* hostBodies, int numBodies, b4_GpuGenericConstraint* deviceJoints);
	int getNumBilateralRows() const;
	int getFactorNonzeros() const;
	int getNumIslands() const;

private:
	void solve(const b4_GpuStepSolverArgsCUDA& args, bool advance);
	struct Data;
	Data* m_data;
	Settings m_settings;
	b4_GpuDviSolverCUDA(const b4_GpuDviSolverCUDA&) = delete;
	b4_GpuDviSolverCUDA& operator=(const b4_GpuDviSolverCUDA&) = delete;
};

#endif
