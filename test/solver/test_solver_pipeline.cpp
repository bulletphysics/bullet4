// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Pipeline-level constraint solver parity, switching, custom plugin, and mechanism tests
(zero STL, zero RTTI, zero exceptions).

Verifies end-to-end solver integration through b4_GpuRigidBodyPipelineCUDA on CPU and CUDA:
  1. Multi-solver parity on identical stack & sliding-friction scenes (PGS Manifold, PGS Classic,
     DVI, Primal Newton)
  2. Runtime solver switching (PGS -> DVI -> Primal Newton -> PGS) & warm-start reset after teleport
  3. Custom b4_GpuStepSolverCUDA plugin via setStepSolver()
  4. Closed-loop 4-bar / dual-anchor mechanism stability (PGS Manifold & DVI)
  5. Gear constraint (ratio * wA.axisA + wB.axisB == 0) & Rack-and-Pinion constraint
     (wA.axisA == ratio * vB.axisB)
*/

#ifdef B4_CPU
#include "bullet4/broadphase/dynamic_bvh_broadphase.h"
#endif
#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/array.h"
#include "bullet4/common/matrix3x3.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/common/vector3.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/rigidbody/gpu_step_solver_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

namespace
{
int g_failures = 0;

void check(bool cond, const char* msg)
{
	if (!cond)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_solver_pipeline: %s\n", msg);
	}
}

void checkNear(float got, float want, float tol, const char* msg)
{
	if (!std::isfinite(got) || std::fabs(got - want) > tol)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_solver_pipeline: %s (got %.6f, want %.6f, tol %.6f)\n", msg, double(got),
					 double(want), double(tol));
	}
}

struct PipelineFixture
{
	b4_Config cfg;
	b4_GpuBroadphaseInterfaceCUDA* bp = nullptr;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* pipe = nullptr;

	PipelineFixture()
	{
		cfg.m_maxConvexBodies = 256;
		cfg.m_maxConvexShapes = 128;
		cfg.m_maxBroadphasePairs = 2048;
		cfg.m_maxContactCapacity = 2048;
#ifdef B4_CPU
		bp = new b4_DynamicBvhBroadphase(0);
#else
		bp = new b4_GpuParallelLinearBvhBroadphaseCUDA(0);
#endif
		np = new b4_GpuNarrowPhaseCUDA(cfg, 0);
		pipe = new b4_GpuRigidBodyPipelineCUDA(np, bp, cfg, 0);
		const float g[3] = {0.f, -9.81f, 0.f};
		pipe->setGravity(g);
	}

	~PipelineFixture()
	{
		delete pipe;
		delete np;
		delete bp;
	}

	int addBoxShape(float hx, float hy, float hz)
	{
		const float v[24] = {
			-hx, -hy, -hz, +hx, -hy, -hz, +hx, +hy, -hz, -hx, +hy, -hz,
			-hx, -hy, +hz, +hx, -hy, +hz, +hx, +hy, +hz, -hx, +hy, +hz,
		};
		const float s[3] = {1.f, 1.f, 1.f};
		return np->registerConvexHullShape(v, 3 * int(sizeof(float)), 8, s);
	}

	void finalize()
	{
		np->writeAllBodiesToGpu();
		bp->writeAabbsToGpu();
		pipe->writeAllInstancesToGpu();
	}

	int addBody(int shape, float mass, float x, float y, float z)
	{
		const float p[3] = {x, y, z};
		const float q[4] = {0.f, 0.f, 0.f, 1.f};
		return pipe->registerPhysicsInstance(mass, p, q, shape, 0, false);
	}
};

// ---------------------------------------------------------------------------
// 1. Multi-solver parity on 3-box stack & sliding friction block
// ---------------------------------------------------------------------------
void testMultiSolverParity()
{
	struct ModeSpec
	{
		const char* name;
		b4_SolverTypeCUDA type;
		bool manifoldModel;
	};
	const ModeSpec modes[4] = {
		{"PGS_Manifold", B4_SOLVER_PGS, true},
		{"PGS_Classic", B4_SOLVER_PGS, false},
		{"DVI", B4_SOLVER_DVI, true},
		{"PrimalNewton", B4_SOLVER_PRIMAL_NEWTON, true},
	};

	for (int m = 0; m < 4; ++m)
	{
		PipelineFixture f;
		const int floorShape = f.np->registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 0.f);
		const int boxShape = f.addBoxShape(0.5f, 0.5f, 0.5f);
		f.addBody(floorShape, 0.f, 0.f, 0.f, 0.f);
		const int b1 = f.addBody(boxShape, 1.f, 0.f, 0.5f, 0.f);
		const int b2 = f.addBody(boxShape, 1.f, 0.f, 1.5f, 0.f);
		const int b3 = f.addBody(boxShape, 1.f, 0.f, 2.5f, 0.f);
		const int slider = f.addBody(boxShape, 1.f, 6.f, 0.5f, 0.f);
		f.finalize();

		float vel[3] = {4.f, 0.f, 0.f}, ang[3] = {0.f, 0.f, 0.f};
		f.np->setObjectVelocityCpu(vel, ang, slider);
		f.np->writeAllBodiesToGpu();

		f.pipe->setSolverType(modes[m].type);
		if (modes[m].type == B4_SOLVER_PGS)
		{
			b4_GpuPgsContactSolverCUDA::Options opt = f.pipe->getPgsContactSolver()->getOptions();
			opt.manifoldModel = modes[m].manifoldModel;
			opt.substeps = modes[m].manifoldModel ? 4 : 1;
			f.pipe->getPgsContactSolver()->setOptions(opt);
			if (!modes[m].manifoldModel) f.pipe->setNumSolverIterations(20);
		}

		for (int s = 0; s < 60; ++s) f.pipe->stepSimulation(1.f / 60.f);
		f.np->readbackAllBodiesToCpu();

		const b4_RigidBodyData* bodies = f.np->getBodiesCpu();
		check(bodies[b1].m_pos.y > 0.42f && bodies[b1].m_pos.y < 0.55f, modes[m].name);
		check(bodies[b2].m_pos.y > 1.40f && bodies[b2].m_pos.y < 1.56f, modes[m].name);
		check(bodies[b3].m_pos.y > 2.38f && bodies[b3].m_pos.y < 2.58f, modes[m].name);
		// Sliding block (v0=4 m/s, mu=0.5, g=9.81 -> stops in ~0.82 s) must decelerate strongly in 1.0 s.
		check(bodies[slider].m_pos.x > 6.8f && bodies[slider].m_pos.x < 9.5f, modes[m].name);
		check(std::fabs(bodies[slider].m_linVel.x) < 1.0f, modes[m].name);
	}
	std::printf("  [PASS] Pipeline Multi-Solver Parity (PGS Manifold/Classic, DVI, Primal Newton)\n");
}

// ---------------------------------------------------------------------------
// 2. Runtime Solver Switching & Teleport Reset
// ---------------------------------------------------------------------------
void testRuntimeSolverSwitching()
{
	PipelineFixture f;
	const int floorShape = f.np->registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 0.f);
	const int boxShape = f.addBoxShape(0.5f, 0.5f, 0.5f);
	f.addBody(floorShape, 0.f, 0.f, 0.f, 0.f);
	const int b1 = f.addBody(boxShape, 1.f, 0.f, 0.5f, 0.f);
	f.finalize();

	const b4_SolverTypeCUDA seq[4] = {B4_SOLVER_PGS, B4_SOLVER_DVI, B4_SOLVER_PRIMAL_NEWTON, B4_SOLVER_PGS};
	for (int k = 0; k < 4; ++k)
	{
		f.pipe->setSolverType(seq[k]);
		for (int s = 0; s < 20; ++s) f.pipe->stepSimulation(1.f / 60.f);
		f.np->readbackAllBodiesToCpu();
		const b4_RigidBodyData& b = f.np->getBodiesCpu()[b1];
		check(std::isfinite(b.m_pos.y) && b.m_pos.y > 0.44f && b.m_pos.y < 0.55f, "runtime switch stays stable");

		// Teleport box upward & clear warm-start state; verify clean drop without upward kick.
		float pos[3] = {0.f, 2.0f, 0.f}, orn[4] = {0.f, 0.f, 0.f, 1.f}, zero[3] = {0.f, 0.f, 0.f};
		f.np->setObjectTransformCpu(pos, orn, b1);
		f.np->setObjectVelocityCpu(zero, zero, b1);
		f.np->writeAllBodiesToGpu();
		if (f.pipe->getStepSolver()) f.pipe->getStepSolver()->reset();
		f.pipe->stepSimulation(1.f / 60.f);
		f.np->readbackAllBodiesToCpu();
		check(f.np->getBodiesCpu()[b1].m_linVel.y < -0.05f, "after teleport + reset, gravity pulls down cleanly");
		// Place back on floor for next solver phase.
		pos[1] = 0.5f;
		f.np->setObjectTransformCpu(pos, orn, b1);
		f.np->setObjectVelocityCpu(zero, zero, b1);
		f.np->writeAllBodiesToGpu();
		if (f.pipe->getStepSolver()) f.pipe->getStepSolver()->reset();
	}
	std::printf("  [PASS] Runtime Solver Switching & Teleport Reset\n");
}

// ---------------------------------------------------------------------------
// 3. Custom b4_GpuStepSolverCUDA Plugin
// ---------------------------------------------------------------------------
class CountingGravityStepSolver : public b4_GpuStepSolverCUDA
{
public:
	int calls = 0;
	int resets = 0;
	int lastNumBodies = -1;
	int lastNumContacts = -1;

	const char* getName() const override { return "test_counting_custom"; }
	void reset() override { ++resets; }
	void solveAndIntegrate(const b4_GpuStepSolverArgsCUDA& args) override
	{
		++calls;
		lastNumBodies = args.numBodies;
		lastNumContacts = args.numContacts;
		// Host round-trip simple symplectic Euler integration (valid on both CPU & CUDA).
		b4_Array<b4_RigidBodyData> tmp;
		tmp.resize(size_t(args.numBodies));
		cudaMemcpyAsync(tmp.data(), args.bodies, size_t(args.numBodies) * sizeof(b4_RigidBodyData),
						cudaMemcpyDeviceToHost, args.stream);
		cudaStreamSynchronize(args.stream);
		for (int i = 0; i < args.numBodies; ++i)
		{
			if (tmp[size_t(i)].m_invMass == 0.f) continue;
			tmp[size_t(i)].m_linVel.y += args.gravity[1] * args.timeStep;
			tmp[size_t(i)].m_pos.y += tmp[size_t(i)].m_linVel.y * args.timeStep;
		}
		cudaMemcpyAsync(args.bodies, tmp.data(), size_t(args.numBodies) * sizeof(b4_RigidBodyData),
						cudaMemcpyHostToDevice, args.stream);
	}
};

void testCustomStepSolverPlugin()
{
	PipelineFixture f;
	const int boxShape = f.addBoxShape(0.5f, 0.5f, 0.5f);
	const int b0 = f.addBody(boxShape, 0.f, 0.f, -10.f, 0.f);
	const int b1 = f.addBody(boxShape, 1.f, 0.f, 5.f, 0.f);
	(void)b0;
	f.finalize();

	CountingGravityStepSolver custom;
	f.pipe->setStepSolver(&custom);
	check(f.pipe->getStepSolver() == &custom, "getStepSolver returns installed custom solver");
	for (int s = 0; s < 10; ++s) f.pipe->stepSimulation(1.f / 60.f);
	f.pipe->getStepSolver()->reset();
	f.np->readbackAllBodiesToCpu();

	check(custom.calls == 10, "custom step solver invoked 10 times");
	check(custom.resets >= 1, "custom step solver reset() invoked");
	check(custom.lastNumBodies == 2, "custom step solver sees 2 bodies");
	checkNear(f.np->getBodiesCpu()[b1].m_linVel.y, -9.81f * (10.f / 60.f), 1e-3f,
			  "custom step solver integrated velocity");

	// Detach custom solver before destruction so pipeline doesn't hold dangling pointer.
	f.pipe->setStepSolver(nullptr);
	std::printf("  [PASS] Custom b4_GpuStepSolverCUDA Plugin\n");
}

// ---------------------------------------------------------------------------
// 4. Closed-Loop 4-Bar Linkage (PGS Manifold & DVI)
// ---------------------------------------------------------------------------
void testClosedLoopFourBar()
{
	const b4_SolverTypeCUDA solvers[2] = {B4_SOLVER_PGS, B4_SOLVER_DVI};
	const char* names[2] = {"4-bar PGS", "4-bar DVI"};
	for (int si = 0; si < 2; ++si)
	{
		PipelineFixture f;
		const int barShape = f.addBoxShape(0.5f, 0.1f, 0.1f);
		// Static ground frame at (0, 3, 0); left crank, coupler, right rocker form a closed rectangle loop.
		const int gnd = f.addBody(barShape, 0.f, 0.f, 3.f, 0.f);
		const int left = f.addBody(barShape, 1.f, -1.f, 2.5f, 0.f);
		const int top = f.addBody(barShape, 1.f, 0.f, 2.0f, 0.f);
		const int right = f.addBody(barShape, 1.f, +1.f, 2.5f, 0.f);
		f.finalize();

		const float axisZ[3] = {0.f, 0.f, 1.f};
		const float pGndL[3] = {-1.f, 0.f, 0.f}, pLeftTop[3] = {0.f, 0.5f, 0.f};
		const float pLeftBot[3] = {0.f, -0.5f, 0.f}, pTopL[3] = {-1.f, 0.f, 0.f};
		const float pTopR[3] = {+1.f, 0.f, 0.f}, pRightBot[3] = {0.f, -0.5f, 0.f};
		const float pRightTop[3] = {0.f, 0.5f, 0.f}, pGndR[3] = {+1.f, 0.f, 0.f};

		f.pipe->createHingeConstraint(gnd, left, pGndL, pLeftTop, axisZ, axisZ, 1e30f);
		f.pipe->createHingeConstraint(left, top, pLeftBot, pTopL, axisZ, axisZ, 1e30f);
		f.pipe->createHingeConstraint(top, right, pTopR, pRightBot, axisZ, axisZ, 1e30f);
		f.pipe->createHingeConstraint(gnd, right, pGndR, pRightTop, axisZ, axisZ, 1e30f);
		f.pipe->setSolverType(solvers[si]);

		// Give coupler a lateral velocity impulse so the 4-bar swings as a parallelogram.
		float v[3] = {2.0f, 0.f, 0.f}, w[3] = {0.f, 0.f, 0.f};
		f.np->setObjectVelocityCpu(v, w, top);
		f.np->writeAllBodiesToGpu();

		for (int s = 0; s < 60; ++s) f.pipe->stepSimulation(1.f / 60.f);
		f.np->readbackAllBodiesToCpu();

		const b4_RigidBodyData* b = f.np->getBodiesCpu();
		auto wpt = [&](int id, const float loc[3]) {
			const b4_Quaternion q(b[id].m_quat.x, b[id].m_quat.y, b[id].m_quat.z, b[id].m_quat.w);
			return b4_MakeVector3(b[id].m_pos.x, b[id].m_pos.y, b[id].m_pos.z) +
				   b4_Matrix3x3(q) * b4_MakeVector3(loc[0], loc[1], loc[2]);
		};
		checkNear((wpt(gnd, pGndL) - wpt(left, pLeftTop)).length(), 0.f, 0.02f, names[si]);
		checkNear((wpt(left, pLeftBot) - wpt(top, pTopL)).length(), 0.f, 0.02f, names[si]);
		checkNear((wpt(top, pTopR) - wpt(right, pRightBot)).length(), 0.f, 0.02f, names[si]);
		checkNear((wpt(gnd, pGndR) - wpt(right, pRightTop)).length(), 0.f, 0.02f, names[si]);
	}
	std::printf("  [PASS] Closed-Loop 4-Bar Mechanism (PGS Manifold & DVI)\n");
}

// ---------------------------------------------------------------------------
// 5. Gear & Rack-and-Pinion Constraints
// ---------------------------------------------------------------------------
void testGearAndRackAndPinion()
{
	// (a) Gear constraint: ratio = 2.0 -> 2 * wA.z + wB.z = 0 (so wB.z == -2 * wA.z).
	{
		PipelineFixture f;
		const float zeroG[3] = {0.f, 0.f, 0.f};
		f.pipe->setGravity(zeroG);
		const int gearShape = f.addBoxShape(0.4f, 0.4f, 0.1f);
		const int frame = f.addBody(gearShape, 0.f, 0.f, 0.f, 0.f);
		const int gearA = f.addBody(gearShape, 1.f, -1.f, 0.f, 0.f);
		const int gearB = f.addBody(gearShape, 1.f, +1.f, 0.f, 0.f);
		f.finalize();

		const float axisZ[3] = {0.f, 0.f, 1.f};
		const float pFrameA[3] = {-1.f, 0.f, 0.f}, pFrameB[3] = {+1.f, 0.f, 0.f}, zero[3] = {0.f, 0.f, 0.f};
		const int hA = f.pipe->createHingeConstraint(frame, gearA, pFrameA, zero, axisZ, axisZ, 1e30f);
		f.pipe->createHingeConstraint(frame, gearB, pFrameB, zero, axisZ, axisZ, 1e30f);
		const int gearUid = f.pipe->createGearConstraint(gearA, gearB, axisZ, axisZ, 2.0f, 1e30f);
		check(gearUid >= 0, "createGearConstraint succeeded");

		const float posTarget = 0.f, velTarget = 3.0f;
		f.pipe->setHingeMotors(1, &hA, &posTarget, &velTarget, 0.f, 50.f, true);

		for (int s = 0; s < 40; ++s) f.pipe->stepSimulation(1.f / 60.f);
		f.np->readbackAllBodiesToCpu();

		const float wA = f.np->getBodiesCpu()[gearA].m_angVel.z;
		const float wB = f.np->getBodiesCpu()[gearB].m_angVel.z;
		checkNear(wA, 3.0f, 0.3f, "Gear: driven gearA angVel ~ 3 rad/s");
		checkNear(2.0f * wA + wB, 0.f, 0.25f, "Gear: 2*wA + wB == 0");
	}

	// (b) Rack and pinion: pinion rotates about Z, rack translates along X.
	{
		PipelineFixture f;
		const float zeroG[3] = {0.f, 0.f, 0.f};
		f.pipe->setGravity(zeroG);
		const int shape = f.addBoxShape(0.3f, 0.3f, 0.1f);
		// Place static frame at z=-2 so it never collides with pinion (y=1, z=0) or rack (y=0, z=0).
		const int frame = f.addBody(shape, 0.f, 0.f, 0.f, -2.f);
		const int pinion = f.addBody(shape, 1.f, 0.f, 1.f, 0.f);
		const int rack = f.addBody(shape, 1.f, 0.f, 0.f, 0.f);
		f.finalize();

		const float axisZ[3] = {0.f, 0.f, 1.f}, axisX[3] = {1.f, 0.f, 0.f};
		const float pPin[3] = {0.f, 1.f, 2.f}, pRack[3] = {0.f, 0.f, 2.f}, zero[3] = {0.f, 0.f, 0.f};
		const int hPin = f.pipe->createHingeConstraint(frame, pinion, pPin, zero, axisZ, axisZ, 1e30f);
		f.pipe->createSliderConstraint(frame, rack, pRack, zero, axisX, 1e30f);

		const float ratio = b4_GpuRigidBodyPipelineCUDA::rackAndPinionRatio(20, 10, 2.f);
		check(ratio > 0.f, "rackAndPinionRatio > 0");
		const int rpUid = f.pipe->createRackAndPinionConstraint(pinion, rack, zero, axisZ, zero, axisX, ratio, 1e30f);
		check(rpUid >= 0, "createRackAndPinionConstraint succeeded");

		const float posTarget = 0.f, velTarget = 4.0f;
		f.pipe->setHingeMotors(1, &hPin, &posTarget, &velTarget, 0.f, 50.f, true);

		for (int s = 0; s < 40; ++s) f.pipe->stepSimulation(1.f / 60.f);
		f.np->readbackAllBodiesToCpu();

		const float wPin = f.np->getBodiesCpu()[pinion].m_angVel.z;
		const float vRack = f.np->getBodiesCpu()[rack].m_linVel.x;
		checkNear(wPin, 4.0f, 0.3f, "RackAndPinion: pinion angVel ~ 4 rad/s");
		// Near rim of pinion at y=1 rotating +Z pushes rack at y=0 in +X -> |wPin| == ratio * |vRack|.
		checkNear(std::fabs(wPin), ratio * std::fabs(vRack), 0.35f, "RackAndPinion: |wA| == ratio * |vB|");
		check(vRack > 0.2f, "RackAndPinion: rack translates in +X with pinion near rim");
	}
	std::printf("  [PASS] Gear & Rack-and-Pinion Constraints\n");
}
}  // namespace

int main()
{
#ifdef B4_CPU
	std::printf("=== Bullet 4 Pipeline Constraint Solver Tests (CPU) ===\n");
#else
	std::printf("=== Bullet 4 Pipeline Constraint Solver Tests (CUDA) ===\n");
#endif
	testMultiSolverParity();
	testRuntimeSolverSwitching();
	testCustomStepSolverPlugin();
	testClosedLoopFourBar();
	testGearAndRackAndPinion();

	if (g_failures > 0)
	{
		std::fprintf(stderr, "FAILED: %d check(s) failed in test_solver_pipeline\n", g_failures);
		return 1;
	}
	std::printf("ALL PIPELINE SOLVER TESTS PASSED\n");
	return 0;
}
