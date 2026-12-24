// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Coupled Articulated + Rigid-Body Primal Newton Solver Tests.

Verifies b4_GpuPrimalNewtonSolverCUDA coupled directly with b4_GpuArticulationsCUDA
over Bullet 4's arbitrary contact manifolds (planes, boxes, convex hulls):
  1. Floating 2-link articulated robot landing on a ground plane with PD joint hold.
  2. Fixed-base articulated arm striking a free dynamic convex-hull box (checks
     momentum transfer to the rigid body AND Newton's 3rd-law reaction on the arm).
  3. Heavy dynamic convex-hull block resting on top of a floating articulated robot
     resting on the ground (simultaneous ground <-> robot <-> rigid-body coupling).
  4. Determinism / repeatability check across two independent runs.
*/

#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_primal_newton_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace
{

int gFailures = 0;

void check(bool cond, const char* msg)
{
	if (!cond)
	{
		std::fprintf(stderr, "FAIL: %s\n", msg);
		++gFailures;
	}
}

b4_Config makeConfig(int maxBodies)
{
	b4_Config cfg;
	cfg.m_maxConvexBodies = maxBodies + 32;
	cfg.m_maxConvexShapes = 64;
	cfg.m_maxBroadphasePairs = 4096;
	cfg.m_maxContactCapacity = 4096;
	cfg.m_maxCompoundChildShapes = 64;
	cfg.m_maxVerticesPerFace = 64;
	cfg.m_maxFacesPerShape = 64;
	return cfg;
}

struct World
{
	b4_Config cfg;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_GpuSapBroadphaseCUDA* bp = nullptr;
	b4_GpuRigidBodyPipelineCUDA* pipe = nullptr;

	explicit World(int maxBodies) : cfg(makeConfig(maxBodies))
	{
		np = new b4_GpuNarrowPhaseCUDA(cfg);
		bp = new b4_GpuSapBroadphaseCUDA();
		pipe = new b4_GpuRigidBodyPipelineCUDA(np, bp, cfg);
		pipe->setSolverType(B4_SOLVER_PRIMAL_NEWTON);
		b4_GpuPrimalNewtonSolverCUDA::Settings s;
		s.iterations = 12;
		s.cgIterations = 32;
		s.tolerance = 1.e-6f;
		pipe->getPrimalNewtonSolver()->setSettings(s);
		const float grav[3] = {0.f, 0.f, -9.81f};
		pipe->setGravity(grav);
	}

	~World()
	{
		delete pipe;
		delete bp;
		delete np;
	}

	int addGround()
	{
		int shape = np->registerPlaneShape(b4_MakeVector3(0.f, 0.f, 1.f), 0.f);
		float p[3] = {0.f, 0.f, 0.f};
		float q[4] = {0.f, 0.f, 0.f, 1.f};
		return pipe->registerPhysicsInstance(0.f, p, q, shape, 0, false);
	}

	int addBoxShape(float hx, float hy, float hz)
	{
		float v[8 * 3] = {
			-hx, -hy, -hz,  hx, -hy, -hz,  hx,  hy, -hz, -hx,  hy, -hz,
			-hx, -hy,  hz,  hx, -hy,  hz,  hx,  hy,  hz, -hx,  hy,  hz,
		};
		return np->registerConvexHullShape(v, 3 * sizeof(float), 8, b4_MakeVector3(1.f, 1.f, 1.f));
	}

	int addOctaBoxHullShape(float hx, float hy, float hz)
	{
		// Chamfered 16-vertex convex hull (exercises general convex-hull SAT narrowphase).
		const float cx = hx * 0.9f, cy = hy * 0.9f;
		float v[16 * 3] = {
			-hx, -cy, -hz,  hx, -cy, -hz,  hx,  cy, -hz, -hx,  cy, -hz,
			-cx, -hy, -hz,  cx, -hy, -hz,  cx,  hy, -hz, -cx,  hy, -hz,
			-hx, -cy,  hz,  hx, -cy,  hz,  hx,  cy,  hz, -hx,  cy,  hz,
			-cx, -hy,  hz,  cx, -hy,  hz,  cx,  hy,  hz, -cx,  hy,  hz,
		};
		return np->registerConvexHullShape(v, 3 * sizeof(float), 16, b4_MakeVector3(1.f, 1.f, 1.f));
	}

	int addBody(float mass, float x, float y, float z, int shape, float friction = 0.6f)
	{
		float p[3] = {x, y, z};
		float q[4] = {0.f, 0.f, 0.f, 1.f};
		int id = pipe->registerPhysicsInstance(mass, p, q, shape, 0, false);
		(*np->getInternalData()->m_bodyBufferCPU)[id].m_frictionCoeff = friction;
		return id;
	}

	void finalize()
	{
		pipe->writeAllInstancesToGpu();
		np->writeAllBodiesToGpu();
		bp->writeAabbsToGpu();
		pipe->syncArticulations();
	}

	void step(float dt)
	{
		pipe->stepSimulation(dt);
	}

	b4_RigidBodyData readBody(int index)
	{
		b4_RigidBodyData out{};
		B4_CUDA_CHECK(cudaMemcpy(&out, pipe->getBodiesGpu() + index, sizeof(out), cudaMemcpyDeviceToHost));
		return out;
	}
};

// Build a 2-body (base + 1 revolute arm) robot model.
b4_GpuArticulationsCUDA::RobotModel makeTwoLinkModel(bool floating, float armOffsetZ, float axisX, float axisY,
													 float axisZ, float baseX = 0.f, float baseY = 0.f,
													 float baseZ = 0.f)
{
	b4_GpuArticulationsCUDA::RobotModel m;
	m.floating = floating;
	m.parent = {-1, 0};
	m.joint = {b4_cuda::robot::kJointBase, b4_cuda::robot::kJointRevolute};
	m.rotation = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
	m.translation = {0.f, 0.f, 0.f, 0.f, 0.f, armOffsetZ};
	m.axis = {0.f, 0.f, 1.f, axisX, axisY, axisZ};
	m.armature = {0.f, 0.01f};
	m.effortLimit = {-1.f, 50.f};
	m.damping = {0.f, 0.2f};
	m.mass = {4.f, 1.f};
	m.com = {0.f, 0.f, 0.f, 0.2f, 0.f, 0.f};
	m.inertia = {0.06f, 0.06f, 0.06f, 0.f, 0.f, 0.f, 0.01f, 0.02f, 0.02f, 0.f, 0.f, 0.f};
	m.linkBody = {0, 1};
	m.linkRotation = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
	m.linkTranslation = {0.f, 0.f, 0.f, 0.2f, 0.f, 0.f};
	m.basePosition[0] = baseX;
	m.basePosition[1] = baseY;
	m.basePosition[2] = baseZ;
	return m;
}

void testFloatingRobotDrop(float& outBaseZ, float& outJointQ)
{
	World w(16);
	w.addGround();
	const int baseShape = w.addBoxShape(0.20f, 0.20f, 0.10f);
	const int armShape = w.addBoxShape(0.20f, 0.04f, 0.04f);
	const int baseBody = w.addBody(4.f, 0.f, 0.f, 0.35f, baseShape, 0.8f);
	const int armBody = w.addBody(1.f, 0.2f, 0.f, 0.50f, armShape, 0.8f);

	auto* art = w.pipe->getArticulations();
	auto model = makeTwoLinkModel(true, 0.16f, 0.f, 1.f, 0.f);
	int modelId = art->addRobotModel(model);
	b4_Array<int> linkBodies = {baseBody, armBody};
	b4_Array<int> colours = {0};
	b4_Array<float> origins = {0.f, 0.f, 0.f};
	int group = art->addRobotGroup(modelId, 1, linkBodies.span(), colours.span(), origins.span());

	int qPer = 0, ctrlPer = 0;
	float* qDev = art->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_Q, &qPer);
	float* ctrlDev = art->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &ctrlPer);
	float qInit[8] = {0.f, 0.f, 0.35f, 0.f, 0.f, 0.f, 1.f, 0.f};
	float ctrl[4] = {-0.35f, 40.f, 4.f, 0.f};  // hold arm pitched upward (-0.35 rad)
	B4_CUDA_CHECK(cudaMemcpy(qDev, qInit, sizeof(qInit), cudaMemcpyHostToDevice));
	B4_CUDA_CHECK(cudaMemcpy(ctrlDev, ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));

	w.finalize();
	check(b4_GetLastErrorStatus() == B4_OK, "floating robot drop finalize clean");
	for (int i = 0; i < 360; ++i)
		w.step(1.f / 240.f);
	check(b4_GetLastErrorStatus() == B4_OK, "floating robot drop step clean");

	float qFinal[8] = {};
	B4_CUDA_CHECK(cudaMemcpy(qFinal, qDev, sizeof(qFinal), cudaMemcpyDeviceToHost));
	b4_RigidBodyData baseState = w.readBody(baseBody);

	outBaseZ = qFinal[2];
	outJointQ = qFinal[7];
	std::printf("  [1] floating_robot_drop : base_z=%.5f m (body=%.5f) joint_q=%.4f rad vz=%.5f\n",
				qFinal[2], baseState.m_pos.z, qFinal[7], baseState.m_linVel.z);

	check(std::isfinite(qFinal[2]) && std::fabs(qFinal[2] - 0.10f) < 0.015f,
		  "floating robot base settles on ground at z ~ 0.10 m");
	check(std::fabs(baseState.m_pos.z - qFinal[2]) < 1.e-4f,
		  "proxy body pose matches robot base q");
	check(std::fabs(baseState.m_linVel.z) < 0.05f, "floating robot base vertical velocity settled");
	check(std::fabs(qFinal[7] - (-0.35f)) < 0.08f, "floating robot PD joint tracks target");
}

void runArmSweep(bool withBox, float& outArmQ, float& outBoxX, float& outBoxY)
{
	World w(16);
	w.addGround();
	const int baseShape = w.addBoxShape(0.08f, 0.08f, 0.08f);
	const int armShape = w.addBoxShape(0.22f, 0.04f, 0.05f);
	const int baseBody = w.addBody(1.f, 0.f, 0.f, 0.10f, baseShape, 0.5f);
	const int armBody = w.addBody(1.f, 0.2f, 0.f, 0.10f, armShape, 0.5f);

	int boxBody = -1;
	if (withBox)
	{
		const int hullShape = w.addOctaBoxHullShape(0.07f, 0.07f, 0.07f);
		boxBody = w.addBody(1.5f, 0.25f, 0.14f, 0.07f, hullShape, 0.3f);
	}

	auto* art = w.pipe->getArticulations();
	// Fixed base at (0, 0, 0.10), revolute arm rotating about +Z sweeping from q=0 toward +Y (q=+1.2 rad).
	auto model = makeTwoLinkModel(false, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.10f);
	int modelId = art->addRobotModel(model);
	b4_Array<int> linkBodies = {baseBody, armBody};
	b4_Array<int> colours = {0};
	b4_Array<float> origins = {0.f, 0.f, 0.f};
	int group = art->addRobotGroup(modelId, 1, linkBodies.span(), colours.span(), origins.span());

	int qPer = 0, ctrlPer = 0;
	float* qDev = art->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_Q, &qPer);
	float* ctrlDev = art->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &ctrlPer);
	float qInit[1] = {0.f};
	float ctrl[4] = {1.2f, 12.f, 1.0f, 0.f};
	B4_CUDA_CHECK(cudaMemcpy(qDev, qInit, sizeof(qInit), cudaMemcpyHostToDevice));
	B4_CUDA_CHECK(cudaMemcpy(ctrlDev, ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));

	w.finalize();
	float impactQ = 0.f;
	for (int i = 0; i < 120; ++i)
	{
		w.step(1.f / 240.f);
		if (i == 24)
			B4_CUDA_CHECK(cudaMemcpy(&impactQ, qDev, sizeof(float), cudaMemcpyDeviceToHost));
	}

	outArmQ = impactQ;
	if (withBox)
	{
		b4_RigidBodyData boxState = w.readBody(boxBody);
		outBoxX = boxState.m_pos.x;
		outBoxY = boxState.m_pos.y;
	}
	else
	{
		outBoxX = outBoxY = 0.f;
	}
}

void testArmStrikesConvexHull()
{
	float freeQ = 0.f, hitQ = 0.f, boxX = 0.f, boxY = 0.f, dummyX = 0.f, dummyY = 0.f;
	runArmSweep(false, freeQ, dummyX, dummyY);
	runArmSweep(true, hitQ, boxX, boxY);

	const float disp = std::sqrt((boxX - 0.25f) * (boxX - 0.25f) + (boxY - 0.14f) * (boxY - 0.14f));
	std::printf("  [2] arm_strikes_hull    : free_q=%.4f hit_q=%.4f box=(%.4f, %.4f) disp=%.4f m\n",
				freeQ, hitQ, boxX, boxY, disp);

	check(std::isfinite(freeQ) && std::isfinite(hitQ) && std::isfinite(disp), "arm strike values finite");
	check(disp > 0.10f, "articulated arm pushes free dynamic convex hull (> 0.10 m)");
	check(hitQ < freeQ - 0.05f, "Newton 3rd law: dynamic convex hull resists and slows the articulated arm");
}

void testHullStackedOnFloatingRobot()
{
	World w(16);
	w.addGround();
	const int baseShape = w.addBoxShape(0.25f, 0.25f, 0.10f);
	const int armShape = w.addBoxShape(0.10f, 0.03f, 0.03f);
	const int baseBody = w.addBody(4.f, 0.f, 0.f, 0.105f, baseShape, 0.8f);
	const int armBody = w.addBody(1.f, 0.35f, 0.f, 0.105f, armShape, 0.8f);
	const int blockShape = w.addOctaBoxHullShape(0.10f, 0.10f, 0.10f);
	const int blockBody = w.addBody(3.f, 0.f, 0.f, 0.32f, blockShape, 0.8f);

	auto* art = w.pipe->getArticulations();
	auto model = makeTwoLinkModel(true, 0.0f, 0.f, 0.f, 1.f);
	// Move arm out to side (+X) so top of robot base is clear for the stacked convex hull.
	model.translation[3] = 0.28f;
	model.linkTranslation[3] = 0.08f;
	model.com[3] = 0.08f;
	int modelId = art->addRobotModel(model);
	b4_Array<int> linkBodies = {baseBody, armBody};
	b4_Array<int> colours = {0};
	b4_Array<float> origins = {0.f, 0.f, 0.f};
	int group = art->addRobotGroup(modelId, 1, linkBodies.span(), colours.span(), origins.span());

	int qPer = 0, ctrlPer = 0;
	float* qDev = art->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_Q, &qPer);
	float* ctrlDev = art->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &ctrlPer);
	float qInit[8] = {0.f, 0.f, 0.105f, 0.f, 0.f, 0.f, 1.f, 0.f};
	float ctrl[4] = {0.f, 20.f, 2.f, 0.f};
	B4_CUDA_CHECK(cudaMemcpy(qDev, qInit, sizeof(qInit), cudaMemcpyHostToDevice));
	B4_CUDA_CHECK(cudaMemcpy(ctrlDev, ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));

	w.finalize();
	for (int i = 0; i < 360; ++i)
		w.step(1.f / 240.f);

	b4_RigidBodyData baseState = w.readBody(baseBody);
	b4_RigidBodyData blockState = w.readBody(blockBody);
	std::printf("  [3] hull_on_robot_stack : base_z=%.5f m (exp ~0.10) block_z=%.5f m (exp ~0.30)\n",
				baseState.m_pos.z, blockState.m_pos.z);

	check(std::isfinite(baseState.m_pos.z) && std::fabs(baseState.m_pos.z - 0.10f) < 0.015f,
		  "robot base supports dynamic hull without sinking through ground");
	check(std::isfinite(blockState.m_pos.z) && std::fabs(blockState.m_pos.z - 0.30f) < 0.02f,
		  "dynamic convex hull rests cleanly on top of floating articulated robot");
}

}  // namespace

int main()
{
	std::printf("=== Bullet 4 Coupled Articulated Primal Newton Tests ===\n");
	float z1 = 0.f, q1 = 0.f, z2 = 0.f, q2 = 0.f;
	testFloatingRobotDrop(z1, q1);
	testArmStrikesConvexHull();
	testHullStackedOnFloatingRobot();
	testFloatingRobotDrop(z2, q2);
	check(std::fabs(z1 - z2) < 1.e-6f && std::fabs(q1 - q2) < 1.e-6f,
		  "articulated primal_newton is repeatable across runs");

	if (gFailures > 0)
	{
		std::fprintf(stderr, "FAILED (%d assertions)\n", gFailures);
		return 1;
	}
	std::printf("ALL COUPLED ARTICULATED PRIMAL NEWTON TESTS PASSED\n");
	return 0;
}
