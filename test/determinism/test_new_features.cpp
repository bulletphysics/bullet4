// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Feature verification suite for CPU & CUDA backends (zero-STL, -fno-rtti, -fno-exceptions).

Verifies:
  1. Kinematic velocity transfer (moving kinematic floor carries dynamic box).
  2. Surface tangent velocity (conveyor belt accelerates resting dynamic box).
  3. Rolling resistance (brakes rolling sphere relative to zero-resistance sphere).
  4. Collision bitmasks, filter pairs, sensors, disabled bodies, and contact events.
  5. TGS Split Push + Friction Anchors box stack stability.
  6. Joint limits, springs, and unified D6 / SoftDistance / MotionLock / Motor / Wheel joints.
  7. Spatial queries (overlapAabb/Sphere/Capsule/Box, castSphere/Capsule/Box).
  8. Bullet4Extras (radial explosion, buoyancy, wind, character mover, raycast vehicle).
  9. Pluggable b4_JobSystem dispatch hook.
*/

#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/common/job_system.h"
#include "bullet4/extras/character/character_mover.h"
#include "bullet4/extras/debug/debug_draw_data.h"
#include "bullet4/extras/forces/external_forces.h"
#include "bullet4/extras/vehicle/raycast_vehicle.h"
#include "bullet4/geometry/mass_properties.h"
#include "bullet4/query/shape_cast.h"
#include "bullet4/query/shape_pair_query_cuda.h"
#include "bullet4/query/spatial_query_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/narrowphase/kernels/support_contacts_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace
{

struct PipelineFixture
{
	cudaStream_t stream = nullptr;
	b4_GpuSapBroadphaseCUDA* bp = nullptr;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* pipeline = nullptr;

	explicit PipelineFixture(int maxBodies = 256, int maxShapes = 64, int maxFacesPerShape = 12)
	{
		cudaStreamCreate(&stream);
		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = maxShapes;
		cfg.m_maxBroadphasePairs = maxBodies > 256 ? 16 * maxBodies : 4096;
		cfg.m_maxContactCapacity = cfg.m_maxBroadphasePairs;
		cfg.m_maxFacesPerShape = maxFacesPerShape;
		bp = new b4_GpuSapBroadphaseCUDA(stream);
		np = new b4_GpuNarrowPhaseCUDA(cfg, stream);
		pipeline = new b4_GpuRigidBodyPipelineCUDA(np, bp, cfg, stream);
		const float g[3] = {0.f, -9.81f, 0.f};
		pipeline->setGravity(g);
		pipeline->setBatchCellSize(4.f);
	}

	~PipelineFixture()
	{
		delete pipeline;
		delete np;
		delete bp;
		if (stream)
			cudaStreamDestroy(stream);
	}

	int registerBox(float hx, float hy, float hz)
	{
		const float verts[8][4] = {
			{-1.f, -1.f, -1.f, 0.f}, {1.f, -1.f, -1.f, 0.f},
			{1.f, 1.f, -1.f, 0.f},   {-1.f, 1.f, -1.f, 0.f},
			{-1.f, -1.f, 1.f, 0.f},  {1.f, -1.f, 1.f, 0.f},
			{1.f, 1.f, 1.f, 0.f},    {-1.f, 1.f, 1.f, 0.f},
		};
		const float scale[4] = {hx, hy, hz, 1.f};
		return np->registerConvexHullShape(verts[0], sizeof(verts[0]), 8, scale);
	}

	int addBody(float mass, float x, float y, float z, int shapeIdx, float friction = 0.6f, float restitution = 0.f)
	{
		const float pos[3] = {x, y, z};
		const float orn[4] = {0.f, 0.f, 0.f, 1.f};
		int idx = pipeline->registerPhysicsInstance(mass, pos, orn, shapeIdx, 0, false);
		b4_RigidBodyData& body = np->getInternalData()->m_bodyBufferCPU->at(idx);
		body.m_frictionCoeff = friction;
		body.m_restituitionCoeff = restitution;
		return idx;
	}

	void upload()
	{
		np->writeAllBodiesToGpu();
		bp->writeAabbsToGpu();
	}

	b4_RigidBodyData getBody(int idx)
	{
		cudaStreamSynchronize(stream);
		np->readbackAllBodiesToCpu();
		return np->getBodiesCpu()[idx];
	}
};

static bool check(bool cond, const char* name)
{
	if (!cond)
	{
		std::printf("[FAIL] %s\n", name);
		return false;
	}
	std::printf("[PASS] %s\n", name);
	return true;
}

bool testKinematicVelocityTransfer()
{
	PipelineFixture f;
	int floorShape = f.registerBox(10.f, 0.5f, 10.f);
	int boxShape = f.registerBox(0.5f, 0.5f, 0.5f);

	int floor = f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape, 0.8f, 0.f);
	int box = f.addBody(1.f, 0.f, 0.52f, 0.f, boxShape, 0.8f, 0.f);
	f.pipeline->setBodyKinematic(floor, true);
	const float linV[3] = {4.f, 0.f, 0.f};
	const float angV[3] = {0.f, 0.f, 0.f};
	f.pipeline->setBodyKinematicVelocity(floor, linV, angV);
	f.upload();

	for (int s = 0; s < 30; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
	}

	b4_RigidBodyData fb = f.getBody(floor);
	b4_RigidBodyData bb = f.getBody(box);
	bool ok = (fb.m_pos.x > 1.5f) && (bb.m_pos.x > 0.65f) && (bb.m_linVel.x > 2.0f) && std::isfinite(bb.m_pos.y);
	if (!ok)
		std::printf("  floor.x=%g box.x=%g box.vx=%g\n", fb.m_pos.x, bb.m_pos.x, bb.m_linVel.x);
	return check(ok, "kinematic_velocity_transfer");
}

bool testConveyorTangentVelocity()
{
	PipelineFixture f;
	int floorShape = f.registerBox(10.f, 0.5f, 10.f);
	int boxShape = f.registerBox(0.5f, 0.5f, 0.5f);

	int floor = f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape, 0.8f, 0.f);
	int box = f.addBody(1.f, 0.f, 0.52f, 0.f, boxShape, 0.8f, 0.f);
	const float tv[3] = {4.f, 0.f, 0.f};
	f.pipeline->setBodyTangentVelocity(floor, tv);
	f.upload();

	for (int s = 0; s < 30; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
	}

	b4_RigidBodyData bb = f.getBody(box);
	bool ok = (bb.m_pos.x > 0.5f) && (bb.m_linVel.x > 1.5f) && std::isfinite(bb.m_pos.x);
	if (!ok)
		std::printf("  conveyor box.x=%g box.vx=%g\n", bb.m_pos.x, bb.m_linVel.x);
	return check(ok, "conveyor_tangent_velocity");
}

bool testRollingResistance()
{
	PipelineFixture f;
	int floorShape = f.registerBox(20.f, 0.5f, 20.f);
	int sphereShape = f.np->registerSphereShape(0.5f);

	f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape, 0.8f, 0.f);
	int sFree = f.addBody(1.f, -5.f, 0.5f, -2.f, sphereShape, 0.8f, 0.f);
	int sBrake = f.addBody(1.f, -5.f, 0.5f, 2.f, sphereShape, 0.8f, 0.f);
	f.pipeline->setBodyRollingResistance(sBrake, 0.5f);

	auto& bodies = *f.np->getInternalData()->m_bodyBufferCPU;
	bodies[sFree].m_linVel = b4_MakeFloat4(4.f, 0.f, 0.f, 0.f);
	bodies[sFree].m_angVel = b4_MakeFloat4(0.f, 0.f, -8.f, 0.f);
	bodies[sBrake].m_linVel = b4_MakeFloat4(4.f, 0.f, 0.f, 0.f);
	bodies[sBrake].m_angVel = b4_MakeFloat4(0.f, 0.f, -8.f, 0.f);
	f.upload();

	for (int s = 0; s < 60; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
	}

	b4_RigidBodyData bFree = f.getBody(sFree);
	b4_RigidBodyData bBrake = f.getBody(sBrake);
	bool ok = (bBrake.m_linVel.x + 1.0f < bFree.m_linVel.x) && (bBrake.m_pos.x + 0.5f < bFree.m_pos.x);
	if (!ok)
		std::printf("  free(x=%g,vx=%g) brake(x=%g,vx=%g)\n", bFree.m_pos.x, bFree.m_linVel.x, bBrake.m_pos.x,
					bBrake.m_linVel.x);
	return check(ok, "rolling_resistance");
}

bool testAnisotropicFriction()
{
	// 1. Ski gliding fast along +X with sideways velocity along +Z:
	//    mu_across = 1.5, scaleAlong = 0.02 (mu_along = 0.03).
	//    Exact elliptic projection kills sideways vz cleanly while keeping forward glide vx.
	//    (A naive radial shrinking projection leaves vz nearly untouched!)
	PipelineFixture f;
	int floorShape = f.registerBox(40.f, 0.5f, 40.f);
	int skiShape = f.registerBox(0.6f, 0.1f, 0.15f);

	f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape, 1.0f, 0.f);
	int skiAlong = f.addBody(1.f, 0.f, 0.1f, -3.f, skiShape, 1.5f, 0.f);
	int skiCross = f.addBody(1.f, 0.f, 0.1f, 3.f, skiShape, 1.5f, 0.f);

	const float axX[3] = {1.f, 0.f, 0.f};
	const float axZ[3] = {0.f, 0.f, 1.f};
	f.pipeline->setBodyAnisotropicFriction(skiAlong, axX, 0.02f);
	f.pipeline->setBodyAnisotropicFriction(skiCross, axZ, 0.02f);

	auto& bodies = *f.np->getInternalData()->m_bodyBufferCPU;
	// skiAlong moves fast along its low-friction axis X with small sideways slip Z.
	bodies[skiAlong].m_linVel = b4_MakeFloat4(5.0f, 0.f, 0.25f, 0.f);
	// skiCross has its low-friction axis perpendicular to its motion along X -> high friction brakes it.
	bodies[skiCross].m_linVel = b4_MakeFloat4(5.0f, 0.f, 0.f, 0.f);
	f.upload();

	for (int s = 0; s < 30; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
	}

	b4_RigidBodyData bAlong = f.getBody(skiAlong);
	b4_RigidBodyData bCross = f.getBody(skiCross);
	const bool okGlide = (bAlong.m_linVel.x > 4.2f) && (std::fabs(bAlong.m_linVel.z) < 0.03f);
	const bool okBrake = (bCross.m_linVel.x < 0.5f);
	const bool ok = okGlide && okBrake;
	if (!ok)
		std::printf("  aniso along=(vx=%g, vz=%g) cross=(vx=%g)\n", bAlong.m_linVel.x, bAlong.m_linVel.z,
					bCross.m_linVel.x);
	return check(ok, "anisotropic_friction");
}

bool testFilteringSensorsDisabledEvents()
{
	PipelineFixture f;
	int floorShape = f.registerBox(10.f, 0.5f, 10.f);
	int boxShape = f.registerBox(0.5f, 0.5f, 0.5f);

	int floor = f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape);
	int bHit = f.addBody(1.f, 0.f, 1.2f, 0.f, boxShape);
	int bGhostMask = f.addBody(1.f, 3.f, 0.8f, 0.f, boxShape);
	int bGhostPair = f.addBody(1.f, -3.f, 0.8f, 0.f, boxShape);
	int bSensor = f.addBody(0.f, 0.f, 0.6f, 0.f, boxShape);
	int bDisabled = f.addBody(1.f, 6.f, 2.f, 0.f, boxShape);

	f.pipeline->setBodyCollisionFilter(floor, 0x1u, 0x1u);
	f.pipeline->setBodyCollisionFilter(bHit, 0x1u, 0x1u);
	f.pipeline->setBodyCollisionFilter(bGhostMask, 0x2u, 0x2u);
	f.pipeline->setBodyCollisionFilter(bGhostPair, 0x1u, 0x1u);
	f.pipeline->addCollisionFilterPair(floor, bGhostPair);
	f.pipeline->setBodyCollisionFilter(bSensor, 0x1u, 0x1u);
	f.pipeline->setBodySensor(bSensor, true);
	f.pipeline->setBodyEnabled(bDisabled, false);
	f.pipeline->setEnableContactEvents(true, 0.5f);
	f.upload();

	int totalSensorHits = 0;
	int totalBeginEvents = 0;
	b4_Array<b4_ContactEvent> evs;
	for (int s = 0; s < 40; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
		totalSensorHits += f.pipeline->getSensorOverlaps(evs);
		totalBeginEvents += f.pipeline->getContactBeginEvents(evs);
	}

	b4_RigidBodyData hit = f.getBody(bHit);
	b4_RigidBodyData gMask = f.getBody(bGhostMask);
	b4_RigidBodyData gPair = f.getBody(bGhostPair);
	b4_RigidBodyData dis = f.getBody(bDisabled);

	bool ok = (hit.m_pos.y > 0.35f && hit.m_pos.y < 0.7f) &&
			  (gMask.m_pos.y < -0.5f) &&
			  (gPair.m_pos.y < -0.5f) &&
			  (std::fabs(dis.m_pos.y - 2.f) < 1e-4f) &&
			  (totalSensorHits > 0) &&
			  (totalBeginEvents > 0);
	if (!ok)
		std::printf("  hit.y=%g gMask.y=%g gPair.y=%g dis.y=%g sens=%d begin=%d\n", hit.m_pos.y, gMask.m_pos.y,
					gPair.m_pos.y, dis.m_pos.y, totalSensorHits, totalBeginEvents);
	return check(ok, "filtering_sensors_disabled_events");
}

bool testTgsSplitPushStack()
{
	PipelineFixture f;
	int floorShape = f.registerBox(10.f, 0.5f, 10.f);
	int boxShape = f.registerBox(0.5f, 0.5f, 0.5f);
	f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape, 0.7f, 0.f);
	int topIdx = -1;
	for (int i = 0; i < 5; ++i)
	{
		topIdx = f.addBody(1.f, 0.f, 0.5f + i * 1.01f, 0.f, boxShape, 0.7f, 0.f);
	}
	f.upload();

	b4_GpuPgsContactSolverCUDA::Options opt;
	opt.splitPush = true;
	opt.pushPassFriction = true;
	opt.relaxIterations = 0;
	opt.frictionAnchors = true;
	f.pipeline->setNumSolverIterations(8);
	f.pipeline->getPgsContactSolver()->setOptions(opt);

	for (int s = 0; s < 60; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
	}
	b4_RigidBodyData top = f.getBody(topIdx);
	bool ok = (top.m_pos.y > 4.2f && top.m_pos.y < 4.7f && std::fabs(top.m_pos.x) < 0.2f);
	if (!ok)
		std::printf("  tgs top=(%g,%g,%g)\n", top.m_pos.x, top.m_pos.y, top.m_pos.z);
	return check(ok, "tgs_split_push_stack");
}

bool testNewJointsAndLimits()
{
	PipelineFixture f;
	int boxShape = f.registerBox(0.4f, 0.4f, 0.4f);

	int anchor = f.addBody(0.f, 0.f, 5.f, 0.f, boxShape);
	int bHinge = f.addBody(1.f, 1.f, 5.f, 0.f, boxShape);
	int bSlider = f.addBody(1.f, 0.f, 5.f, 3.f, boxShape);
	int bSph = f.addBody(1.f, 0.f, 4.f, 6.f, boxShape);
	int bDist = f.addBody(1.f, 0.f, 3.8f, 9.f, boxShape);
	int bLock = f.addBody(1.f, 0.f, 5.f, 12.f, boxShape);
	int bMotor = f.addBody(1.f, 0.f, 5.f, 15.f, boxShape);
	int bWheel = f.addBody(1.f, 0.f, 4.5f, 18.f, boxShape);

	f.upload();

	const float zero[3] = {0.f, 0.f, 0.f};
	const float idQ[4] = {0.f, 0.f, 0.f, 1.f};
	const float axisX[3] = {1.f, 0.f, 0.f};
	const float axisY[3] = {0.f, 1.f, 0.f};
	const float axisZ[3] = {0.f, 0.f, 1.f};

	const float pHingeB[3] = {-1.f, 0.f, 0.f};
	int jHinge = f.pipeline->createHingeConstraint(anchor, bHinge, zero, pHingeB, axisZ, axisZ, 1e30f);
	f.pipeline->setHingeLimits(jHinge, -0.25f, 0.25f, true);
	f.pipeline->setHingeSpring(jHinge, 4.f, 0.8f, 0.f, true);

	const float pSliderA[3] = {0.f, 0.f, 3.f};
	int jSlider = f.pipeline->createSliderConstraint(anchor, bSlider, pSliderA, zero, axisY, 1e30f);
	f.pipeline->setSliderLimits(jSlider, -0.3f, 0.3f, true);
	f.pipeline->setSliderSpring(jSlider, 5.f, 0.9f, 0.f, true);

	const float pSphA[3] = {0.f, 0.f, 6.f};
	const float pSphB[3] = {0.f, 1.f, 0.f};
	int jSph = f.pipeline->createPoint2PointConstraint(anchor, bSph, pSphA, pSphB, 1e30f);
	f.pipeline->setSphericalLimits(jSph, axisX, axisX, 0.5f, -0.3f, 0.3f, true);
	f.pipeline->setSphericalSpring(jSph, 3.f, 0.7f, true);

	const float pDistA[3] = {0.f, 0.f, 9.f};
	const float pDistB[3] = {0.2f, 0.f, 0.f};
	f.pipeline->createSoftDistanceConstraint(anchor, bDist, pDistA, pDistB, 1.0f, 0.5f, 1.3f, true, 6.f, 0.8f, 1e30f);

	const float pLockA[3] = {0.f, 0.f, 12.f};
	f.pipeline->createMotionLockConstraint(anchor, bLock, pLockA, zero, idQ, (1u << 1) | 0x38u, 1e30f);

	const float pMotorA[3] = {0.f, 0.f, 15.f};
	f.pipeline->createMotorConstraint(anchor, bMotor, pMotorA, zero, 8.f, 1.f, 500.f, 8.f, 1.f, 500.f, 1e30f);

	const float pWheelA[3] = {0.f, 0.f, 18.f};
	int jWheel = f.pipeline->createWheelConstraint(anchor, bWheel, pWheelA, zero, idQ, axisY, axisZ, -0.6f, 0.2f, 5.f,
												   0.8f, 1e30f);
	f.pipeline->setWheelMotor(jWheel, 10.f, 50.f, true);

	for (int s = 0; s < 45; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
	}

	b4_RigidBodyData dHinge = f.getBody(bHinge);
	b4_RigidBodyData dSlider = f.getBody(bSlider);
	b4_RigidBodyData dDist = f.getBody(bDist);
	b4_RigidBodyData dLock = f.getBody(bLock);
	b4_RigidBodyData dMotor = f.getBody(bMotor);
	b4_RigidBodyData dWheel = f.getBody(bWheel);

	bool ok = (dHinge.m_pos.y > 4.4f) &&
			  (dSlider.m_pos.y > 4.5f) &&
			  (dDist.m_pos.y > 3.2f) &&
			  (std::fabs(dLock.m_pos.y - 5.f) < 0.1f) &&
			  (std::fabs(dMotor.m_pos.y - 5.f) < 0.25f) &&
			  (std::fabs(dWheel.m_angVel.z) > 1.0f) &&
			  std::isfinite(dWheel.m_pos.y);
	if (!ok)
		std::printf("  hinge.y=%g slider.y=%g dist.y=%g lock.y=%g motor.y=%g wheel.wz=%g\n", dHinge.m_pos.y,
					dSlider.m_pos.y, dDist.m_pos.y, dLock.m_pos.y, dMotor.m_pos.y, dWheel.m_angVel.z);
	return check(ok, "new_joints_and_limits");
}

bool testSpatialQueriesAndExtras()
{
	PipelineFixture f;
	int floorShape = f.registerBox(10.f, 0.5f, 10.f);
	int sphereShape = f.np->registerSphereShape(0.5f);

	int floor = f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape);
	int dyn = f.addBody(1.f, 0.f, 1.0f, 0.f, sphereShape);
	f.upload();
	f.pipeline->stepSimulation(1.f / 60.f);

	b4_Array<int> aabbHits;
	int nAabb = b4_SpatialQuery::overlapAabb(*f.pipeline, b4_MakeVector3(-1.f, -1.f, -1.f),
											 b4_MakeVector3(1.f, 2.f, 1.f), 0xFFFFFFFFu, aabbHits);

	b4_Array<b4_OverlapContact> sphHits;
	int nSph = b4_SpatialQuery::overlapSphere(*f.pipeline, b4_MakeVector3(0.f, 0.2f, 0.f), 0.5f, 0xFFFFFFFFu, sphHits);

	b4_Array<b4_OverlapContact> boxHits;
	int nBox = b4_SpatialQuery::overlapBox(*f.pipeline, b4_MakeVector3(0.f, 0.1f, 0.f),
										   b4_Quaternion(0.f, 0.f, 0.f, 1.f), b4_MakeVector3(0.4f, 0.4f, 0.4f),
										   0xFFFFFFFFu, boxHits);

	b4_ShapeCastHit castHit;
	bool hitFloor = b4_SpatialQuery::castSphere(*f.pipeline, b4_MakeVector3(2.f, 2.f, 0.f),
												b4_MakeVector3(0.f, -4.f, 0.f), 0.5f, 0xFFFFFFFFu, castHit);

	b4_ShapeCastHit boxCastHit;
	bool hitFloorBox = b4_SpatialQuery::castBox(*f.pipeline, b4_MakeVector3(-2.f, 2.f, 0.f),
												b4_Quaternion(0.f, 0.f, 0.f, 1.f), b4_MakeVector3(0.5f, 0.5f, 0.5f),
												b4_MakeVector3(0.f, -4.f, 0.f), 0xFFFFFFFFu, boxCastHit);

	b4_ApplyRadialExplosion(*f.pipeline, b4_MakeVector3(0.f, 0.f, 0.f), 5.f, 20.f, 0.f);
	b4_ApplyBuoyancy(*f.pipeline, b4_MakeVector3(0.f, 1.f, 0.f), 2.f, 1000.f, 0.5f, 0.5f, 1.f / 60.f);
	b4_ApplyWind(*f.pipeline, b4_MakeVector3(5.f, 0.f, 0.f), 0.5f, 0.1f, 1.f / 60.f);
	b4_RigidBodyData afterForces = f.getBody(dyn);

	b4_MoverResult mr = b4_CharacterMover::moveCapsule(*f.pipeline, b4_MakeVector3(3.f, 0.92f, 0.f),
													   b4_MakeVector3(2.f, -5.f, 0.f), 1.f / 60.f, 0.4f, 0.5f,
													   0xFFFFFFFFu, dyn);

	int chassis = f.addBody(10.f, -4.f, 0.5f, 0.f, sphereShape);
	f.upload();
	f.pipeline->stepSimulation(1.f / 60.f);
	b4_RaycastVehicle veh(chassis);
	b4_WheelConfig wc;
	wc.m_connectionPointLocal = b4_MakeVector3(0.f, 0.f, 0.f);
	wc.m_suspensionRestLength = 0.5f;
	wc.m_wheelRadius = 0.35f;
	veh.addWheel(wc);
	veh.update(*f.pipeline, 1.f / 60.f);

	bool ok = (nAabb >= 2) && (nSph >= 1) && (nBox >= 1) &&
			  hitFloor && (castHit.m_bodyIndex == floor) && (castHit.m_fraction > 0.3f && castHit.m_fraction < 0.45f) &&
			  hitFloorBox && (boxCastHit.m_bodyIndex == floor) &&
			  (afterForces.m_linVel.y > 0.5f) &&
			  mr.m_grounded &&
			  veh.getWheelState(0).m_inContact;
	if (!ok)
		std::printf("  aabb=%d sph=%d box=%d hit=%d(f=%g) boxHit=%d vy=%g grnd=%d whl=%d\n", nAabb, nSph, nBox,
					hitFloor ? 1 : 0, castHit.m_fraction, hitFloorBox ? 1 : 0, afterForces.m_linVel.y,
					mr.m_grounded ? 1 : 0, veh.getWheelState(0).m_inContact ? 1 : 0);
	return check(ok, "spatial_queries_and_extras");
}

struct CountingJobSystem final : public b4_JobSystem
{
	int m_calls = 0;

	int getWorkerCount() const override { return 4; }

	void parallelFor(int count, int /*grain*/, b4_ParallelForFn fn, void* userData) override
	{
		++m_calls;
		if (count > 0 && fn)
		{
			fn(0, count, 0, userData);
		}
	}
};

bool testJobSystemHook()
{
	CountingJobSystem js;
	b4_SetJobSystem(&js);
	bool installed = (b4_GetJobSystem() == &js);

	b4_Config cfg;
	cfg.m_maxConvexBodies = 2560;
	cfg.m_maxConvexShapes = 16;
	cfg.m_maxBroadphasePairs = 16384;
	cfg.m_maxContactCapacity = 16384;
	cudaStream_t stream = nullptr;
	cudaStreamCreate(&stream);
	b4_GpuSapBroadphaseCUDA bp(stream);
	b4_GpuNarrowPhaseCUDA np(cfg, stream);
	b4_GpuRigidBodyPipelineCUDA pipeline(&np, &bp, cfg, stream);
	const float g[3] = {0.f, -9.81f, 0.f};
	pipeline.setGravity(g);
	pipeline.setBatchCellSize(2.0f);

	const float verts[8][4] = {
		{-1.f, -1.f, -1.f, 0.f}, {1.f, -1.f, -1.f, 0.f}, {1.f, 1.f, -1.f, 0.f}, {-1.f, 1.f, -1.f, 0.f},
		{-1.f, -1.f, 1.f, 0.f},  {1.f, -1.f, 1.f, 0.f},  {1.f, 1.f, 1.f, 0.f},  {-1.f, 1.f, 1.f, 0.f},
	};
	const float floorScale[4] = {80.f, 0.5f, 80.f, 1.f};
	const float boxScale[4] = {0.5f, 0.5f, 0.5f, 1.f};
	int floorShape = np.registerConvexHullShape(verts[0], sizeof(verts[0]), 8, floorScale);
	int boxShape = np.registerConvexHullShape(verts[0], sizeof(verts[0]), 8, boxScale);
	const float fPos[3] = {0.f, -0.5f, 0.f};
	const float idOrn[4] = {0.f, 0.f, 0.f, 1.f};
	pipeline.registerPhysicsInstance(0.f, fPos, idOrn, floorShape, 0, false);
	for (int iy = 0; iy < 2; ++iy)
	{
		for (int ix = 0; ix < 32; ++ix)
		{
			for (int iz = 0; iz < 32; ++iz)
			{
				const float pos[3] = {(float)ix * 2.0f - 31.f, 0.49f + (float)iy * 1.02f, (float)iz * 2.0f - 31.f};
				pipeline.registerPhysicsInstance(1.f, pos, idOrn, boxShape, 0, false);
			}
		}
	}
	np.writeAllBodiesToGpu();
	bp.writeAabbsToGpu();
	for (int s = 0; s < 2; ++s)
		pipeline.stepSimulation(1.f / 60.f);
	cudaStreamDestroy(stream);

	b4_SetJobSystem(nullptr);
	bool restored = (b4_GetJobSystem() == nullptr);

#ifdef B4_CPU_BACKEND
	bool dispatched = (js.m_calls > 0);
#else
	bool dispatched = true;
#endif
	if (!(installed && restored && dispatched))
		std::printf("  installed=%d restored=%d calls=%d\n", installed ? 1 : 0, restored ? 1 : 0, js.m_calls);
	return check(installed && restored && dispatched, "pluggable_job_system_hook");
}

// Regression: GJK overlap queries centred on a symmetry axis of a box hull (the query's support ties kept the old
// hand-rolled simplex coplanar, so these reported no overlap).
bool testSymmetricGjkOverlaps()
{
	PipelineFixture f;
	int floorShape = f.registerBox(15.f, 1.f, 15.f);
	f.addBody(0.f, 0.f, -1.f, 0.f, floorShape);  // top face at y = 0
	f.upload();
	f.pipeline->stepSimulation(1.f / 60.f);

	b4_Array<b4_OverlapContact> hits;
	const int nSphere = b4_SpatialQuery::overlapSphere(*f.pipeline, b4_MakeVector3(0.f, 0.2f, 0.f), 0.5f, 0xFFFFFFFFu, hits);
	const bool sphereOk = nSphere == 1 && std::fabs(hits[0].m_penetration - 0.3f) < 0.01f && hits[0].m_normal.y > 0.99f;
	const int nInside = b4_SpatialQuery::overlapSphere(*f.pipeline, b4_MakeVector3(0.f, -0.5f, 0.f), 0.3f, 0xFFFFFFFFu, hits);
	const int nAbove = b4_SpatialQuery::overlapSphere(*f.pipeline, b4_MakeVector3(0.f, 0.6f, 0.f), 0.5f, 0xFFFFFFFFu, hits);
	const int nBox = b4_SpatialQuery::overlapBox(*f.pipeline, b4_MakeVector3(0.f, 0.2f, 0.f), b4_Quaternion(0.f, 0.f, 0.f, 1.f),
												 b4_MakeVector3(0.5f, 0.5f, 0.5f), 0xFFFFFFFFu, hits);
	const int nCapsule = b4_SpatialQuery::overlapCapsule(*f.pipeline, b4_MakeVector3(0.f, 0.2f, 0.f),
														 b4_MakeVector3(0.f, 1.2f, 0.f), 0.5f, 0xFFFFFFFFu, hits);
	const bool ok = sphereOk && nInside == 1 && nAbove == 0 && nBox == 1 && nCapsule == 1;
	if (!ok)
		std::printf("  sphere=%d inside=%d above=%d box=%d capsule=%d\n", nSphere, nInside, nAbove, nBox, nCapsule);
	return check(ok, "gjk_symmetric_overlaps");
}

// Regression: spherical joints with cone + twist limits and a spring (a ragdoll's) must not gain energy when the
// limits engage. Before the warm-start fix the limit accumulators carried over without being applied, and the
// spring shared the swing limit's slot: chains like this exploded on landing.
bool testSphericalLimitsStayBounded()
{
	PipelineFixture f;
	int floorShape = f.registerBox(20.f, 0.5f, 20.f);
	int linkShape = f.registerBox(0.1f, 0.3f, 0.1f);
	f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape);
	const int links = 6;
	int ids[links];
	for (int i = 0; i < links; ++i)
		ids[i] = f.addBody(1.f, 0.6f * (float)i, 2.f, 0.f, linkShape);
	f.upload();
	const float axisY[3] = {0.f, 1.f, 0.f};
	for (int i = 0; i + 1 < links; ++i)
	{
		const float pa[3] = {0.3f, 0.f, 0.f};
		const float pb[3] = {-0.3f, 0.f, 0.f};
		int uid = f.pipeline->createPoint2PointConstraint(ids[i], ids[i + 1], pa, pb, 1e30f);
		f.pipeline->setSphericalLimits(uid, axisY, axisY, 0.2f, -0.2f, 0.2f, true);
		f.pipeline->setSphericalSpring(uid, 2.f, 0.7f, true);
	}
	float maxSpeed = 0.f, minY = 1e30f;
	for (int s = 0; s < 240; ++s)
	{
		f.pipeline->stepSimulation(1.f / 60.f);
		if (s >= 180)
		{
			for (int i = 0; i < links; ++i)
			{
				const b4_RigidBodyData b = f.getBody(ids[i]);
				const float v = std::sqrt(b.m_linVel.x * b.m_linVel.x + b.m_linVel.y * b.m_linVel.y + b.m_linVel.z * b.m_linVel.z);
				maxSpeed = std::max(maxSpeed, v);
				minY = std::min(minY, b.m_pos.y);
			}
		}
	}
	const bool ok = maxSpeed < 1.f && minY > -0.5f;
	if (!ok)
		std::printf("  maxSpeed=%.3f minY=%.3f\n", maxSpeed, minY);
	return check(ok, "spherical_limits_bounded");
}

// Regression: a weld between differently oriented bodies must stay a weld when the pair rotates together (the
// solver used to hold qA * qB^-1 in world space, which is not invariant under a common rotation).
bool testRotatingWeldKeepsRelativePose()
{
	PipelineFixture f;
	const float g0[3] = {0.f, 0.f, 0.f};
	f.pipeline->setGravity(g0);
	int boxShape = f.registerBox(0.5f, 0.2f, 0.2f);
	int a = f.addBody(1.f, 0.f, 3.f, 0.f, boxShape);
	int b = f.addBody(1.f, 1.f, 3.f, 0.f, boxShape);
	// B rotated 90 degrees about Z relative to A
	{
		const float s = 0.70710678f;
		b4_RigidBodyData& bb = f.np->getInternalData()->m_bodyBufferCPU->at(b);
		bb.m_quat = b4_Quaternion(0.f, 0.f, s, s);
	}
	// spin the pair as one rigid assembly about the world Y axis through A
	const float w = 3.f;
	f.np->getInternalData()->m_bodyBufferCPU->at(a).m_angVel = b4_MakeVector3(0.f, w, 0.f);
	f.np->getInternalData()->m_bodyBufferCPU->at(b).m_angVel = b4_MakeVector3(0.f, w, 0.f);
	f.np->getInternalData()->m_bodyBufferCPU->at(b).m_linVel = b4_MakeVector3(0.f, 0.f, -w * 1.f);
	f.upload();
	const b4_RigidBodyData a0 = f.getBody(a), b0 = f.getBody(b);
	const b4_Quaternion rel0 = a0.m_quat.inverse() * b0.m_quat;
	const float relT[4] = {0.f, 0.f, 0.f, 1.f};
	b4_Quaternion pub = a0.m_quat * b0.m_quat.inverse();  // public convention: qA * qB^-1 at the frozen pose
	const float relPub[4] = {pub.x, pub.y, pub.z, pub.w};
	(void)relT;
	const float pa[3] = {0.5f, 0.f, 0.f};
	const float pb[3] = {0.f, 0.5f, 0.f};  // B's local +Y points back toward A after the 90-degree turn
	f.pipeline->createFixedConstraint(a, b, pa, pb, relPub, 1e30f);
	for (int s = 0; s < 120; ++s)
		f.pipeline->stepSimulation(1.f / 60.f);
	const b4_RigidBodyData a1 = f.getBody(a), b1 = f.getBody(b);
	const b4_Quaternion rel1 = a1.m_quat.inverse() * b1.m_quat;
	const float dot = std::fabs(rel0.x * rel1.x + rel0.y * rel1.y + rel0.z * rel1.z + rel0.w * rel1.w);
	const float angleErr = 2.f * std::acos(std::min(1.f, dot));
	const float spun = std::fabs(a1.m_angVel.y);
	const bool ok = angleErr < 0.05f && spun > 0.5f * w;
	if (!ok)
		std::printf("  relative angle drift %.4f rad, spin %.3f\n", angleErr, spun);
	return check(ok, "rotating_weld_keeps_relative_pose");
}

// D6 joint friction / damping (setJointDissipation on a D6): a box spinning on a D6 ball joint (linear DOFs locked)
// slows down at the friction torque's rate and decays under damping; a D6 motor refuses it.
bool testD6JointDissipation()
{
	const float w0 = 5.f, hx = 0.5f, hy = 0.2f, hz = 0.2f;
	const float inertiaY = (hx * hx + hz * hz) / 3.f;  // a 1 kg box about Y: m (2hx^2 + 2hz^2) / 12
	float spin[3] = {};
	bool refused = true;
	for (int variant = 0; variant < 3; ++variant)  // none, friction, damping
	{
		PipelineFixture f;
		const float g0[3] = {0.f, 0.f, 0.f};
		f.pipeline->setGravity(g0);
		const int anchorShape = f.registerBox(0.1f, 0.1f, 0.1f);
		const int boxShape = f.registerBox(hx, hy, hz);
		const int anchor = f.addBody(0.f, 0.f, 5.f, 0.f, anchorShape);
		const int box = f.addBody(1.f, 0.f, 3.f, 0.f, boxShape);
		f.np->getInternalData()->m_bodyBufferCPU->at(box).m_angVel = b4_MakeVector3(0.f, w0, 0.f);
		f.upload();
		const float pa[3] = {0.f, -2.f, 0.f}, pb[3] = {0.f, 0.f, 0.f};
		const int uid = f.pipeline->createD6Constraint(anchor, box, pa, pb, nullptr, 0x07u, 1e30f);
		if (variant == 1)
			f.pipeline->setJointDissipation(uid, 0.f, 0.5f);  // 0.5 N m: stops 5 rad/s in ~1 s
		if (variant == 2)
			f.pipeline->setJointDissipation(uid, 0.2f, 0.f);  // damping 0.2 N m s: w0 exp(-t 0.2 / I)
		for (int s = 0; s < 30; ++s)
			f.pipeline->stepSimulation(1.f / 60.f);
		spin[variant] = f.getBody(box).m_angVel.y;
		if (variant == 0)
		{
			const float motorTorque = 10.f;
			const int motor = f.pipeline->createMotorConstraint(anchor, box, pa, pb, 0.f, 0.f, 0.f, 5.f, 1.f,
																 motorTorque, 1e30f);
			refused = !f.pipeline->setJointDissipation(motor, 0.f, 1.f);
		}
	}
	const float t = 0.5f;
	const float expectFriction = w0 - 0.5f / inertiaY * t;
	const float expectDamping = w0 * std::exp(-0.2f / inertiaY * t);
	const bool ok = std::fabs(spin[0] - w0) < 0.05f * w0 && std::fabs(spin[1] - expectFriction) < 0.15f * w0 &&
					std::fabs(spin[2] - expectDamping) < 0.15f * w0 && refused;
	std::printf("  spin after %.1f s: free %.3f, friction %.3f (expect %.3f), damping %.3f (expect %.3f)%s\n", t, spin[0],
				spin[1], expectFriction, spin[2], expectDamping, refused ? "" : ", motor not refused");
	return check(ok, "d6_joint_dissipation");
}

// Angular drive (createAngularDriveConstraint / setAngularDrive, Jolt's swing-twist motors): a box on a D6 ball joint
// spun to a twist velocity, turned to a swing target by a position drive, and held back by a torque limit.
bool testAngularDrive()
{
	const float dt = 1.f / 60.f;
	float twistVel = 0.f, swingErrDeg = 180.f, limitedVel = 0.f, otherAxes = 0.f;
	for (int variant = 0; variant < 3; ++variant)  // velocity, position, torque-limited velocity
	{
		PipelineFixture f;
		const float g0[3] = {0.f, 0.f, 0.f};
		f.pipeline->setGravity(g0);
		const int anchorShape = f.registerBox(0.1f, 0.1f, 0.1f);
		const int boxShape = f.registerBox(0.5f, 0.2f, 0.2f);
		const int anchor = f.addBody(0.f, 0.f, 5.f, 0.f, anchorShape);
		const int box = f.addBody(1.f, 0.f, 3.f, 0.f, boxShape);
		f.upload();
		const float pa[3] = {0.f, -2.f, 0.f}, pb[3] = {0.f, 0.f, 0.f};
		f.pipeline->createD6Constraint(anchor, box, pa, pb, nullptr, 0x07u, 1e30f);
		const int drive = f.pipeline->createAngularDriveConstraint(anchor, box, nullptr, nullptr, 1e30f);
		b4_GpuRigidBodyPipelineCUDA::b4_AngularDriveGroup twist, swing;
		const float vel[3] = {2.f, 0.f, 0.f};
		const float s30 = 0.5f, c30 = 0.86602540f;
		const float target[4] = {0.f, 0.f, s30, c30};  // 60 degrees about joint Z (a swing)
		if (variant == 0 || variant == 2)
		{
			twist.velocity = true;
			twist.maxTorque = variant == 2 ? 0.01f : 1e30f;
			f.pipeline->setAngularDrive(drive, nullptr, vel, twist, swing);
		}
		else
		{
			twist.position = swing.position = true;
			twist.hertz = swing.hertz = 4.f;
			twist.dampingRatio = swing.dampingRatio = 1.f;
			f.pipeline->setAngularDrive(drive, target, nullptr, twist, swing);
		}
		for (int s = 0; s < 120; ++s)
			f.pipeline->stepSimulation(dt);
		const b4_RigidBodyData bb = f.getBody(box);
		if (variant == 0)
		{
			twistVel = bb.m_angVel.x;
			otherAxes = std::fabs(bb.m_angVel.y) + std::fabs(bb.m_angVel.z);
		}
		else if (variant == 1)
		{
			const b4_Quaternion want(target[0], target[1], target[2], target[3]);
			const float dot = std::fabs(want.x * bb.m_quat.x + want.y * bb.m_quat.y + want.z * bb.m_quat.z +
										want.w * bb.m_quat.w);
			swingErrDeg = 2.f * std::acos(std::min(1.f, dot)) * 57.2957795f;
		}
		else
			limitedVel = bb.m_angVel.x;
	}
	// torque-limited: 0.01 N m on I_xx = (0.2^2 + 0.2^2) / 3 for 2 s
	const float limitedExpect = 0.01f / ((0.04f + 0.04f) / 3.f) * 2.f;
	const bool ok = std::fabs(twistVel - 2.f) < 0.05f && otherAxes < 0.05f && swingErrDeg < 2.f &&
					limitedVel > 0.f && limitedVel < 1.1f * limitedExpect;
	std::printf("  twist velocity %.3f (target 2), other axes %.4f, swing error %.2f deg, torque-limited %.3f (<= %.3f)\n",
				twistVel, otherAxes, swingErrDeg, limitedVel, limitedExpect);
	return check(ok, "angular_drive");
}

// b4_SpatialQueryBatch: queries inside a snapshot scope give the same answers as standalone ones.
bool testSpatialQueryBatchMatches()
{
	PipelineFixture f;
	int floorShape = f.registerBox(20.f, 0.5f, 20.f);
	int boxShape = f.registerBox(0.3f, 0.3f, 0.3f);
	f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape);
	for (int i = 0; i < 100; ++i)
		f.addBody(1.f, -5.f + 1.1f * (float)(i % 10), 0.35f, -5.f + 1.1f * (float)(i / 10), boxShape);
	f.upload();
	f.pipeline->stepSimulation(1.f / 60.f);
	const int queries = 64;
	int plain[queries], batched[queries];
	b4_Array<b4_OverlapContact> hits;
	const auto t0 = std::chrono::steady_clock::now();
	for (int q = 0; q < queries; ++q)
		plain[q] = b4_SpatialQuery::overlapSphere(*f.pipeline, b4_MakeVector3(-5.f + 0.17f * q, 0.4f, -5.f + 0.15f * q), 0.4f,
												  0xFFFFFFFFu, hits);
	const auto t1 = std::chrono::steady_clock::now();
	{
		b4_SpatialQueryBatch batch(*f.pipeline);
		for (int q = 0; q < queries; ++q)
			batched[q] = b4_SpatialQuery::overlapSphere(*f.pipeline, b4_MakeVector3(-5.f + 0.17f * q, 0.4f, -5.f + 0.15f * q),
														0.4f, 0xFFFFFFFFu, hits);
	}
	const auto t2 = std::chrono::steady_clock::now();
	bool same = true;
	int total = 0;
	for (int q = 0; q < queries; ++q)
	{
		same = same && plain[q] == batched[q];
		total += plain[q];
	}
	const double msPlain = std::chrono::duration<double, std::milli>(t1 - t0).count();
	const double msBatch = std::chrono::duration<double, std::milli>(t2 - t1).count();
	std::printf("  %d overlapSphere: %.3f ms standalone, %.3f ms in a b4_SpatialQueryBatch (%d hits)\n", queries, msPlain,
				msBatch, total);
	return check(same && total > 0, "spatial_query_batch_matches");
}


// b4_SpatialQueryBatch's BVH: every cast and overlap gives bit-identical answers with the tree and with the
// reference scan (B4_SQ_TREE_NEVER), on a random world of spheres, capsules, boxes, thin slabs, compounds, a mesh
// and a plane, with masks, an ignored body and a filter callback.
struct SqRng
{
	unsigned int s = 12345u;
	float next() { s = s * 1664525u + 1013904223u; return (float)(s >> 8) * (1.f / 16777216.f); }
	float range(float a, float b) { return a + (b - a) * next(); }
	b4_Quaternion quat()
	{
		b4_Quaternion q(range(-1.f, 1.f), range(-1.f, 1.f), range(-1.f, 1.f), range(-1.f, 1.f));
		const float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
		return l > 1e-3f ? b4_Quaternion(q.x / l, q.y / l, q.z / l, q.w / l) : b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	}
};

bool sqRejectEvery7th(int bodyIndex, void*) { return (bodyIndex % 7) != 3; }

struct SqAnswer
{
	int kind = 0;
	float dispLen = 0.f;
	b4_Vector3 dispDir = b4_MakeVector3(0.f, 0.f, 0.f);
	int count = 0;
	b4_ShapeCastHit hit;
	b4_Array<b4_OverlapContact> contacts;
	b4_Array<int> bodies;
};

//	(bitwise on x, y, z: b4_Vector3's fourth lane is padding)
bool sameVec(const b4_Vector3& a, const b4_Vector3& b)
{
	return memcmp(&a.x, &b.x, sizeof(float)) == 0 && memcmp(&a.y, &b.y, sizeof(float)) == 0 &&
		   memcmp(&a.z, &b.z, sizeof(float)) == 0;
}

bool sameAnswer(const SqAnswer& a, const SqAnswer& b)
{
	if (a.count != b.count || a.hit.m_bodyIndex != b.hit.m_bodyIndex || a.hit.m_triangleIndex != b.hit.m_triangleIndex ||
		memcmp(&a.hit.m_fraction, &b.hit.m_fraction, sizeof(float)) != 0 || !sameVec(a.hit.m_point, b.hit.m_point) ||
		!sameVec(a.hit.m_normal, b.hit.m_normal) || a.contacts.size() != b.contacts.size() ||
		a.bodies.size() != b.bodies.size())
		return false;
	for (size_t i = 0; i < a.contacts.size(); ++i)
	{
		const b4_OverlapContact& x = a.contacts[i];
		const b4_OverlapContact& y = b.contacts[i];
		if (x.m_bodyIndex != y.m_bodyIndex || x.m_triangleIndex != y.m_triangleIndex ||
			memcmp(&x.m_penetration, &y.m_penetration, sizeof(float)) != 0 || !sameVec(x.m_point, y.m_point) ||
			!sameVec(x.m_normal, y.m_normal))
			return false;
	}
	for (size_t i = 0; i < a.bodies.size(); ++i)
		if (a.bodies[i] != b.bodies[i])
			return false;
	return true;
}

void runSqQuery(b4_GpuRigidBodyPipelineCUDA& p, unsigned int seed, int numBodies, SqAnswer& out)
{
	SqRng r;
	r.s = seed;
	const int kind = (int)(r.next() * 9.f) % 9;
	const b4_Vector3 pos = b4_MakeVector3(r.range(-24.f, 24.f), r.range(-3.f, 10.f), r.range(-24.f, 24.f));
	const float len = r.next() < 0.1f ? 0.f : r.range(0.f, 30.f);
	b4_Vector3 dir = b4_MakeVector3(r.range(-1.f, 1.f), r.range(-1.f, 0.6f), r.range(-1.f, 1.f));
	if (r.next() < 0.15f)
		dir = b4_MakeVector3(0.f, -1.f, 0.f);  // axis-aligned casts (zero direction components)
	const float dl = sqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
	const b4_Vector3 disp = dir * (dl > 1e-4f ? len / dl : 0.f);
	const float radius = r.range(0.05f, 1.5f);
	const b4_Quaternion orn = r.quat();
	const b4_Vector3 he = b4_MakeVector3(r.range(0.05f, 1.2f), r.range(0.05f, 1.2f), r.range(0.05f, 1.2f));
	b4_Vector3 verts[8];
	for (int i = 0; i < 8; ++i)
		verts[i] = b4_MakeVector3(r.range(-0.8f, 0.8f), r.range(-0.8f, 0.8f), r.range(-0.8f, 0.8f));
	const b4_Vector3 p1 = pos + b4_MakeVector3(r.range(-1.f, 1.f), r.range(-1.f, 1.f), r.range(-1.f, 1.f));
	const unsigned int mask = r.next() < 0.2f ? 0x2u : 0xFFFFFFFFu;
	const int ignore = r.next() < 0.3f ? (int)(r.next() * (float)numBodies) : -1;
	const b4_QueryFilterFn filter = r.next() < 0.3f ? sqRejectEvery7th : nullptr;
	out = SqAnswer{};
	out.kind = kind;
	out.dispLen = sqrtf(disp.x * disp.x + disp.y * disp.y + disp.z * disp.z);
	out.dispDir = out.dispLen > 0.f ? disp * (1.f / out.dispLen) : b4_MakeVector3(0.f, 0.f, 0.f);
	switch (kind)
	{
		case 0: out.count = b4_SpatialQuery::castSphere(p, pos, disp, radius, mask, out.hit, ignore, filter); break;
		case 1: out.count = b4_SpatialQuery::castCapsule(p, pos, p1, disp, 0.5f * radius, mask, out.hit, ignore, filter); break;
		case 2: out.count = b4_SpatialQuery::castBox(p, pos, orn, he, disp, mask, out.hit, ignore, filter); break;
		case 3: out.count = b4_SpatialQuery::castConvex(p, verts, 8, pos, orn, disp, mask, out.hit, ignore, filter); break;
		case 4: out.count = b4_SpatialQuery::overlapSphere(p, pos, radius, mask, out.contacts, ignore, filter); break;
		case 5: out.count = b4_SpatialQuery::overlapCapsule(p, pos, p1, 0.5f * radius, mask, out.contacts, ignore, filter); break;
		case 6: out.count = b4_SpatialQuery::overlapBox(p, pos, orn, he, mask, out.contacts, ignore, filter); break;
		case 7: out.count = b4_SpatialQuery::overlapConvex(p, verts, 8, pos, orn, mask, out.contacts, ignore, filter); break;
		default: out.count = b4_SpatialQuery::overlapAabb(p, pos - he * 3.f, pos + he * 3.f, mask, out.bodies, ignore, filter); break;
	}
}

//	The spatial-query test world: a mesh (body 0), a plane (body 1) and numBodies - 2 spheres, capsules, boxes, thin
//	slabs, compounds and cubes, a third of them static, every fifth in collision group 2; stepped once.
bool buildSqWorld(PipelineFixture& f, int numBodies)
{
	SqRng r;
	const int sphere = f.np->registerSphereShape(0.3f);
	const int capsule = f.np->registerCapsuleShape(0.2f, 0.4f);
	const int box = f.registerBox(0.4f, 0.3f, 0.2f);
	const int slab = f.registerBox(1.5f, 0.02f, 0.8f);
	const int cube = f.registerBox(0.25f, 0.25f, 0.25f);
	b4_AlignedObjectArray<b4_GpuChildShape> children;
	for (int i = 0; i < 2; i++)
	{
		b4_GpuChildShape c;
		memset(&c, 0, sizeof(c));
		c.m_childPosition = b4_MakeFloat4(i ? 0.4f : -0.4f, i ? 0.2f : 0.f, 0.f, 0.f);
		c.m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
		c.m_shapeIndex = cube;
		c.m_shapeType = SHAPE_CONVEX_HULL;
		children.push_back(c);
	}
	const int compound = f.np->registerCompoundShape(&children);
	b4_AlignedObjectArray<b4_Vector3> meshVerts;
	b4_AlignedObjectArray<int> meshIdx;
	const int g = 8;
	for (int z = 0; z <= g; ++z)
		for (int x = 0; x <= g; ++x)
			meshVerts.push_back(b4_MakeVector3(-12.f + 3.f * x, 0.6f * sinf(0.9f * x) * cosf(0.7f * z), -12.f + 3.f * z));
	for (int z = 0; z < g; ++z)
		for (int x = 0; x < g; ++x)
		{
			const int a = z * (g + 1) + x, b = a + 1, c = a + (g + 1), d = c + 1;
			meshIdx.push_back(a); meshIdx.push_back(c); meshIdx.push_back(b);
			meshIdx.push_back(b); meshIdx.push_back(c); meshIdx.push_back(d);
		}
	const float one[4] = {1.f, 1.f, 1.f, 1.f};
	const int mesh = f.np->registerConcaveMesh(&meshVerts, &meshIdx, one);
	const int plane = f.np->registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 3.f);
	if (sphere < 0 || capsule < 0 || box < 0 || slab < 0 || compound < 0 || mesh < 0 || plane < 0)
		return false;

	f.addBody(0.f, 0.f, -1.f, 0.f, mesh);
	f.addBody(0.f, 0.f, 0.f, 0.f, plane);
	const int shapes[6] = {sphere, capsule, box, slab, compound, cube};
	for (int i = 2; i < numBodies; ++i)
	{
		const float pos[3] = {r.range(-24.f, 24.f), r.range(0.f, 9.f), r.range(-24.f, 24.f)};
		const b4_Quaternion q = r.quat();
		const float orn[4] = {q.x, q.y, q.z, q.w};
		const int shape = shapes[i % 6];
		const int idx = f.pipeline->registerPhysicsInstance(i % 3 == 0 ? 0.f : 1.f, pos, orn, shape, 0, false);
		if (idx < 0)
			return false;
		if (i % 5 == 0)
			f.pipeline->setBodyCollisionFilter(idx, 0x2u, 0xFFFFFFFFu);
	}
	f.upload();
	f.pipeline->stepSimulation(1.f / 60.f);
	return true;
}

bool testSpatialQueryTreeMatchesScan()
{
	PipelineFixture f(1024, 64, 256);
	const int numBodies = 800;
	if (!buildSqWorld(f, numBodies))
		return check(false, "spatial_query_tree_matches_scan (registration)");

	const int queries = 4000;
	b4_Array<SqAnswer> scan, tree;
	scan.resize((size_t)queries);
	tree.resize((size_t)queries);
	b4_SpatialQueryBatch batch(*f.pipeline);
	batch.m_treeMode = B4_SQ_TREE_NEVER;
	const auto t0 = std::chrono::steady_clock::now();
	for (int q = 0; q < queries; ++q)
		runSqQuery(*f.pipeline, 1000u + 7919u * (unsigned int)q, numBodies, scan[(size_t)q]);
	const auto t1 = std::chrono::steady_clock::now();
	const long long scanTests = batch.m_bodyTests;
	batch.m_treeMode = B4_SQ_TREE_ALWAYS;
	batch.m_bodyTests = 0;
	for (int q = 0; q < queries; ++q)
		runSqQuery(*f.pipeline, 1000u + 7919u * (unsigned int)q, numBodies, tree[(size_t)q]);
	const auto t2 = std::chrono::steady_clock::now();

	int mismatches = 0, hits = 0, firstBad = -1;
	for (int q = 0; q < queries; ++q)
	{
		hits += scan[(size_t)q].count > 0 ? 1 : 0;
		if (!sameAnswer(scan[(size_t)q], tree[(size_t)q]))
		{
			if (firstBad < 0)
				firstBad = q;
			++mismatches;
			const SqAnswer& a = scan[(size_t)q];
			const SqAnswer& b = tree[(size_t)q];
			std::printf("  mismatch %d: contacts %d/%d bodies %d/%d:", q, (int)a.contacts.size(), (int)b.contacts.size(),
						(int)a.bodies.size(), (int)b.bodies.size());
			for (size_t i = 0; i < a.contacts.size() || i < b.contacts.size(); ++i)
				std::printf(" [%d %d]", i < a.contacts.size() ? a.contacts[i].m_bodyIndex : -9,
							i < b.contacts.size() ? b.contacts[i].m_bodyIndex : -9);
			for (size_t i = 0; i < a.bodies.size() || i < b.bodies.size(); ++i)
				std::printf(" (%d %d)", i < a.bodies.size() ? a.bodies[i] : -9, i < b.bodies.size() ? b.bodies[i] : -9);
			std::printf("\n");
		}
	}
	if (firstBad >= 0)
	{
		const SqAnswer& a = scan[(size_t)firstBad];
		const SqAnswer& b = tree[(size_t)firstBad];
		std::printf("  first mismatch: query %d, scan count %d body %d t %.9g, tree count %d body %d t %.9g\n", firstBad,
					a.count, a.hit.m_bodyIndex, a.hit.m_fraction, b.count, b.hit.m_bodyIndex, b.hit.m_fraction);
	}
	std::printf("  %d mixed casts/overlaps on %d bodies: %d with hits, %d mismatches; scan %.2f ms (%lld GJK tests), "
				"tree %.2f ms (%lld GJK tests, %lld node visits)\n",
				queries, numBodies, hits, mismatches, std::chrono::duration<double, std::milli>(t1 - t0).count(), scanTests,
				std::chrono::duration<double, std::milli>(t2 - t1).count(), batch.m_bodyTests, batch.m_nodeVisits);
	//	The GJK ray cast against the legacy sweep (conservative advancement with GJK + EPA): hit or miss agree, the
	//	fractions within the sweep's 1e-3 m contact tolerance, the normals close.
	b4_Array<SqAnswer> legacy;
	legacy.resize((size_t)queries);
	batch.m_castMethod = B4_SQ_CAST_LEGACY;
	const auto t3 = std::chrono::steady_clock::now();
	for (int q = 0; q < queries; ++q)
		runSqQuery(*f.pipeline, 1000u + 7919u * (unsigned int)q, numBodies, legacy[(size_t)q]);
	const auto t4 = std::chrono::steady_clock::now();
	int casts = 0, castHits = 0, hitMismatch = 0, farFraction = 0, looseNormal = 0, otherBody = 0;
	float worstMeters = 0.f, worstDot = 1.f;
	for (int q = 0; q < queries; ++q)
	{
		const SqAnswer& g = tree[(size_t)q];
		const SqAnswer& l = legacy[(size_t)q];
		if (g.kind > 3)
			continue;
		++casts;
		if ((g.count > 0) != (l.count > 0))
		{
			++hitMismatch;
			std::printf("  gjk vs legacy hit mismatch: query %d kind %d gjk %d (body %d t %.6f) legacy %d (body %d t %.6f) len %.3f\n",
						q, g.kind, g.count, g.hit.m_bodyIndex, g.hit.m_fraction, l.count, l.hit.m_bodyIndex,
						l.hit.m_fraction, g.dispLen);
			continue;
		}
		if (g.count == 0)
			continue;
		++castHits;
		if (g.hit.m_bodyIndex != l.hit.m_bodyIndex)
			++otherBody;
		//	(the sweep's tolerance is a distance between the shapes: compare the fractions along the contact normal)
		const float alongNormal = g.dispLen > 0.f ? fabsf(l.hit.m_normal.x * g.dispDir.x + l.hit.m_normal.y * g.dispDir.y +
														  l.hit.m_normal.z * g.dispDir.z) : 0.f;
		const float meters = fabsf(g.hit.m_fraction - l.hit.m_fraction) * g.dispLen * alongNormal;
		worstMeters = fmaxf(worstMeters, meters);
		if (meters > 1.5e-3f)
		{
			++farFraction;
			std::printf("  gjk vs legacy fraction: query %d kind %d body %d/%d t %.6f/%.6f (%.4f m)\n", q, g.kind,
						g.hit.m_bodyIndex, l.hit.m_bodyIndex, g.hit.m_fraction, l.hit.m_fraction, meters);
		}
		const float d = g.hit.m_normal.x * l.hit.m_normal.x + g.hit.m_normal.y * l.hit.m_normal.y +
						g.hit.m_normal.z * l.hit.m_normal.z;
		if (g.hit.m_fraction > 0.f && g.hit.m_bodyIndex == l.hit.m_bodyIndex)
		{
			worstDot = fminf(worstDot, d);
			if (d < 0.95f)
			{
				++looseNormal;
				std::printf("  gjk vs legacy normal: query %d kind %d body %d (shape slot %d) t %.6f/%.6f n (%.3f %.3f %.3f) vs (%.3f %.3f %.3f)\n",
							q, g.kind, g.hit.m_bodyIndex, g.hit.m_bodyIndex % 6, g.hit.m_fraction, l.hit.m_fraction,
							g.hit.m_normal.x, g.hit.m_normal.y, g.hit.m_normal.z, l.hit.m_normal.x, l.hit.m_normal.y,
							l.hit.m_normal.z);
			}
		}
	}
	std::printf("  gjk ray cast vs legacy sweep: %d casts, %d hits, %d hit/miss mismatches, %d other first body, %d "
				"fractions > 1.5 mm apart along the normal (worst %.5f m), %d normals > 18 deg apart (worst dot %.4f); legacy %.2f ms, gjk "
				"%.2f ms\n",
				casts, castHits, hitMismatch, otherBody, farFraction, worstMeters, looseNormal, worstDot,
				std::chrono::duration<double, std::milli>(t4 - t3).count(),
				std::chrono::duration<double, std::milli>(t2 - t1).count());
	bool ok = check(mismatches == 0 && hits > queries / 4, "spatial_query_tree_matches_scan");
	ok &= check(hitMismatch == 0 && farFraction == 0 && looseNormal == 0, "spatial_query_gjk_cast_matches_legacy");
	return ok;
}

// Batched shape casts and overlaps (castShapes / overlapShapes, on the raycast PLBVH, a kernel on CUDA) give the host
// b4_SpatialQuery's answers on the same world: the same hits and first bodies, the same overlapping bodies, fractions
// and normals to float rounding. Masks and an ignored body per query; queried after a step, so the query AABBs must be
// refreshed first (refreshQueryAabbs).
bool testBatchedShapeQueriesMatchHost()
{
	PipelineFixture f(1024, 64, 256);
	SqRng hr;
	hr.s = 777u;
	float hullPts[12][4];
	for (int i = 0; i < 12; ++i)
	{
		hullPts[i][0] = hr.range(-0.7f, 0.7f);
		hullPts[i][1] = hr.range(-0.7f, 0.7f);
		hullPts[i][2] = hr.range(-0.7f, 0.7f);
		hullPts[i][3] = 0.f;
	}
	const float unit[4] = {1.f, 1.f, 1.f, 1.f};
	const int hull = f.np->registerConvexHullShape(hullPts[0], sizeof(hullPts[0]), 12, unit);
	const int numBodies = 800;
	if (hull < 0 || !buildSqWorld(f, numBodies))
		return check(false, "batched_shape_queries_match_host (registration)");
	f.pipeline->stepSimulation(1.f / 60.f);
	const b4_GpuNarrowPhaseInternalDataCUDA* npd = f.np->getInternalData();
	const b4_ConvexPolyhedronData& poly = npd->m_convexPolyhedra[f.np->getCollidablesCpu()[hull].m_shapeIndex];
	const b4_Vector3* hullVerts = &npd->m_convexVertices[poly.m_vertexOffset];
	const int numHullVerts = poly.m_numVertices;

	const int queries = 4000, maxHits = 64;
	b4_Array<b4_BatchShapeCast> casts;
	b4_Array<b4_BatchShape> shapes;
	b4_Array<b4_QueryFilter> castFilters, overlapFilters;
	b4_Array<float> castLen;
	b4_Array<int> castKind, overlapKind;
	b4_Array<b4_ShapeCastHit> hostHits;
	b4_Array<int> hostBodies, hostCounts;  //	maxHits per overlap
	b4_Array<b4_OverlapContact> contacts;
	double hostMs = 0.0;
	{
		b4_SpatialQueryBatch batch(*f.pipeline);
		batch.m_treeMode = B4_SQ_TREE_ALWAYS;
		const auto t0 = std::chrono::steady_clock::now();
		for (int q = 0; q < queries; ++q)
		{
			SqRng r;
			r.s = 5000u + 7919u * (unsigned int)q;
			const int kind = (int)(r.next() * 8.f) % 8;
			const b4_Vector3 pos = b4_MakeVector3(r.range(-24.f, 24.f), r.range(-3.f, 10.f), r.range(-24.f, 24.f));
			const float len = r.next() < 0.1f ? 0.f : r.range(0.f, 30.f);
			b4_Vector3 dir = b4_MakeVector3(r.range(-1.f, 1.f), r.range(-1.f, 0.6f), r.range(-1.f, 1.f));
			if (r.next() < 0.15f)
				dir = b4_MakeVector3(0.f, -1.f, 0.f);
			const float dl = sqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
			const b4_Vector3 disp = dir * (dl > 1e-4f ? len / dl : 0.f);
			const float radius = r.range(0.05f, 1.5f);
			const b4_Quaternion orn = r.quat();
			const b4_Vector3 he = b4_MakeVector3(r.range(0.05f, 1.2f), r.range(0.05f, 1.2f), r.range(0.05f, 1.2f));
			const float halfHeight = r.range(0.05f, 0.6f);
			const unsigned int mask = r.next() < 0.2f ? 0x2u : 0xFFFFFFFFu;
			const int ignore = r.next() < 0.3f ? (int)(r.next() * (float)numBodies) : -1;
			b4_BatchShape s;
			memset(&s, 0, sizeof(s));
			s.m_position[0] = pos.x;
			s.m_position[1] = pos.y;
			s.m_position[2] = pos.z;
			s.m_orientation[0] = orn.x;
			s.m_orientation[1] = orn.y;
			s.m_orientation[2] = orn.z;
			s.m_orientation[3] = orn.w;
			s.m_halfExtents[0] = he.x;
			s.m_halfExtents[1] = he.y;
			s.m_halfExtents[2] = he.z;
			s.m_type = kind % 4 == 0 ? B4_BATCH_SHAPE_SPHERE
					   : kind % 4 == 1 ? B4_BATCH_SHAPE_CAPSULE
					   : kind % 4 == 2 ? B4_BATCH_SHAPE_BOX
									   : B4_BATCH_SHAPE_CONVEX;
			s.m_radius = kind % 4 == 1 ? 0.5f * radius : radius;
			s.m_halfHeight = halfHeight;
			s.m_collidable = hull;
			b4_QueryFilter qf = b4_DefaultQueryFilter();
			qf.m_collisionMask = mask;
			qf.m_ignoreBody = ignore;
			//	the capsule's ends, as the batched capsule has them
			const b4_Vector3 ax = b4_QuatRotate(orn, b4_MakeVector3(0.f, 0.f, halfHeight));
			if (kind < 4)
			{
				b4_BatchShapeCast c;
				c.m_shape = s;
				c.m_translation[0] = disp.x;
				c.m_translation[1] = disp.y;
				c.m_translation[2] = disp.z;
				c.m_translation[3] = 0.f;
				casts.push_back(c);
				castFilters.push_back(qf);
				castLen.push_back(len);
				castKind.push_back(kind);
				b4_ShapeCastHit h;
				switch (kind)
				{
					case 0: b4_SpatialQuery::castSphere(*f.pipeline, pos, disp, radius, mask, h, ignore); break;
					case 1: b4_SpatialQuery::castCapsule(*f.pipeline, pos - ax, pos + ax, disp, 0.5f * radius, mask, h, ignore); break;
					case 2: b4_SpatialQuery::castBox(*f.pipeline, pos, orn, he, disp, mask, h, ignore); break;
					default: b4_SpatialQuery::castConvex(*f.pipeline, hullVerts, numHullVerts, pos, orn, disp, mask, h, ignore); break;
				}
				hostHits.push_back(h);
			}
			else
			{
				shapes.push_back(s);
				overlapFilters.push_back(qf);
				overlapKind.push_back(kind);
				int n = 0;
				switch (kind)
				{
					case 4: n = b4_SpatialQuery::overlapSphere(*f.pipeline, pos, radius, mask, contacts, ignore); break;
					case 5: n = b4_SpatialQuery::overlapCapsule(*f.pipeline, pos - ax, pos + ax, 0.5f * radius, mask, contacts, ignore); break;
					case 6: n = b4_SpatialQuery::overlapBox(*f.pipeline, pos, orn, he, mask, contacts, ignore); break;
					default: n = b4_SpatialQuery::overlapConvex(*f.pipeline, hullVerts, numHullVerts, pos, orn, mask, contacts, ignore); break;
				}
				hostCounts.push_back(n);
				for (int k = 0; k < maxHits; ++k)
					hostBodies.push_back(k < (int)contacts.size() ? contacts[(size_t)k].m_bodyIndex : -1);
			}
		}
		hostMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	}

	const int numCasts = (int)casts.size(), numOverlaps = (int)shapes.size();
	b4_Array<b4_BatchShapeCastHit> gpuHits;
	gpuHits.resize((size_t)numCasts);
	b4_Array<int> gpuBodies, gpuCounts;
	gpuBodies.resize((size_t)numOverlaps * maxHits);
	gpuCounts.resize((size_t)numOverlaps);
	b4_BatchShapeQueryOptions castOptions, overlapOptions;
	castOptions.m_filters = castFilters.data();
	overlapOptions.m_filters = overlapFilters.data();
	const auto g0 = std::chrono::steady_clock::now();
	f.pipeline->castShapes(casts.data(), numCasts, gpuHits.data(), castOptions);
	const auto g1 = std::chrono::steady_clock::now();
	f.pipeline->overlapShapes(shapes.data(), numOverlaps, maxHits, gpuBodies.data(), gpuCounts.data(), overlapOptions);
	const auto g2 = std::chrono::steady_clock::now();
	//	(a second time: the tree and packing are built by then, as in steady use)
	f.pipeline->castShapes(casts.data(), numCasts, gpuHits.data(), castOptions);
	const auto g3 = std::chrono::steady_clock::now();

	int hitMismatch = 0, otherBody = 0, farFraction = 0, looseNormal = 0, castHits = 0;
	float worstMeters = 0.f, worstDot = 1.f;
	for (int i = 0; i < numCasts; ++i)
	{
		const b4_ShapeCastHit& h = hostHits[(size_t)i];
		const b4_BatchShapeCastHit& g = gpuHits[(size_t)i];
		if ((h.m_bodyIndex >= 0) != (g.m_bodyIndex >= 0))
		{
			++hitMismatch;
			std::printf("  cast %d kind %d: host body %d t %.6f, batched body %d t %.6f\n", i, castKind[(size_t)i],
						h.m_bodyIndex, h.m_fraction, g.m_bodyIndex, g.m_fraction);
			continue;
		}
		if (h.m_bodyIndex < 0)
			continue;
		++castHits;
		//	(the cast stops within its 1e-4 m tolerance of contact, and host and device round differently: compare the
		//	fractions as distances along the contact normal, against twice the tolerance)
		const b4_BatchShapeCast& c = casts[(size_t)i];
		const float alongNormal = fabsf(h.m_normal.x * c.m_translation[0] + h.m_normal.y * c.m_translation[1] +
										h.m_normal.z * c.m_translation[2]);
		const float meters = fabsf(h.m_fraction - g.m_fraction) * alongNormal;
		//	(a mesh cast that meets a shared edge may report either triangle: the same body at the same fraction)
		if (h.m_bodyIndex != g.m_bodyIndex || (h.m_triangleIndex != g.m_triangleIndex && meters > 2e-4f))
		{
			++otherBody;
			std::printf("  cast %d kind %d: host body %d tri %d t %.7f, batched body %d tri %d t %.7f\n", i,
						castKind[(size_t)i], h.m_bodyIndex, h.m_triangleIndex, h.m_fraction, g.m_bodyIndex,
						g.m_triangleIndex, g.m_fraction);
		}
		worstMeters = fmaxf(worstMeters, meters);
		if (meters > 2e-4f)
		{
			++farFraction;
			std::printf("  cast %d kind %d body %d: t %.7f host, %.7f batched, %.6f m apart along the normal\n", i,
						castKind[(size_t)i], h.m_bodyIndex, h.m_fraction, g.m_fraction, meters);
		}
		const float dot = h.m_normal.x * g.m_normal[0] + h.m_normal.y * g.m_normal[1] + h.m_normal.z * g.m_normal[2];
		worstDot = fminf(worstDot, dot);
		if (dot < 0.999f)
			++looseNormal;
	}
	int overlapMismatch = 0, overlapBodies = 0;
	for (int i = 0; i < numOverlaps; ++i)
	{
		const int n = hostCounts[(size_t)i];
		overlapBodies += n;
		bool same = n == gpuCounts[(size_t)i];
		for (int k = 0; same && k < n && k < maxHits; ++k)
			same = hostBodies[(size_t)i * maxHits + k] == gpuBodies[(size_t)i * maxHits + k];
		if (!same)
		{
			++overlapMismatch;
			std::printf("  overlap %d kind %d: host %d bodies, batched %d:", i, overlapKind[(size_t)i], n, gpuCounts[(size_t)i]);
			for (int k = 0; k < maxHits && (k < n || k < gpuCounts[(size_t)i]); ++k)
				std::printf(" [%d %d]", k < n ? hostBodies[(size_t)i * maxHits + k] : -9,
							k < gpuCounts[(size_t)i] ? gpuBodies[(size_t)i * maxHits + k] : -9);
			std::printf("\n");
		}
	}
	std::printf("  %d casts (%d hits) and %d overlaps (%d bodies) on %d bodies: %d hit/miss mismatches, %d other first "
				"body, %d fractions > 0.2 mm apart along the normal (worst %.6f m), %d normals > 2.6 deg apart (worst dot %.6f), %d "
				"overlap lists differ; host %.2f ms, batched casts %.2f ms (again %.2f ms), overlaps %.2f ms\n",
				numCasts, castHits, numOverlaps, overlapBodies, numBodies, hitMismatch, otherBody, farFraction, worstMeters,
				looseNormal, worstDot, overlapMismatch, hostMs, std::chrono::duration<double, std::milli>(g1 - g0).count(),
				std::chrono::duration<double, std::milli>(g3 - g2).count(),
				std::chrono::duration<double, std::milli>(g2 - g1).count());
	return check(castHits > numCasts / 4 && overlapBodies > numOverlaps / 4 && hitMismatch == 0 && otherBody == 0 &&
					 farFraction == 0 && looseNormal == 0 && overlapMismatch == 0,
				 "batched_shape_queries_match_host");
}

// b4_shapeCast on its own: random pairs of spheres, capsules, boxes, hulls and triangles, against the time of impact
// found by sampling Bullet's GJK distance along the path (then bisection): hit or miss agree outside a 2 mm grazing
// band, fractions within 2 mm, normals within 10 degrees of the sampled closest-point axis. Plus PEEL's box sweeps
// onto a box floor (straight down from above its centre: a regression from the bridge's suite).
struct CastShapeSample
{
	float4 pts[8];
	int count;
	float radius;
	b4_gjk::Vec3 pos;
	b4_gjk::Quat rot;
};

void makeCastShape(SqRng& r, int kind, CastShapeSample& c)
{
	c.radius = 0.f;
	c.rot = b4_gjk::identityQuat();
	if (kind == 0)  // sphere
	{
		c.count = 1;
		c.pts[0] = make_float4(0.f, 0.f, 0.f, 0.f);
		c.radius = r.range(0.1f, 0.8f);
	}
	else if (kind == 1)  // capsule
	{
		const float h = r.range(0.1f, 0.6f);
		c.count = 2;
		c.pts[0] = make_float4(0.f, 0.f, -h, 0.f);
		c.pts[1] = make_float4(0.f, 0.f, h, 0.f);
		c.radius = r.range(0.05f, 0.4f);
	}
	else if (kind == 2)  // box
	{
		const float hx = r.range(0.05f, 1.f), hy = r.range(0.05f, 1.f), hz = r.range(0.05f, 1.f);
		c.count = 8;
		for (int i = 0; i < 8; ++i)
			c.pts[i] = make_float4((i & 1) ? hx : -hx, (i & 2) ? hy : -hy, (i & 4) ? hz : -hz, 0.f);
	}
	else if (kind == 3)  // hull: 8 random points
	{
		c.count = 8;
		for (int i = 0; i < 8; ++i)
			c.pts[i] = make_float4(r.range(-0.8f, 0.8f), r.range(-0.8f, 0.8f), r.range(-0.8f, 0.8f), 0.f);
	}
	else  // triangle
	{
		c.count = 3;
		for (int i = 0; i < 3; ++i)
			c.pts[i] = make_float4(r.range(-1.5f, 1.5f), r.range(-0.3f, 0.3f), r.range(-1.5f, 1.5f), 0.f);
	}
	if (kind >= 2)
	{
		const b4_Quaternion q = r.quat();
		c.rot = b4_gjk::makeQuat(q.x, q.y, q.z, q.w);
	}
}

float sampledDistance(const CastShapeSample& a, const CastShapeSample& b, b4_gjk::Vec3 offset)
{
	b4_gjk::Convex A, B;
	A.points = a.pts;
	A.count = a.count;
	A.position = a.pos + offset;
	A.orientation = a.rot;
	B.points = b.pts;
	B.count = b.count;
	B.position = b.pos;
	B.orientation = b.rot;
	const b4_gjk::Result res = b4_gjk::bullet::signedDistance<b4_gjk::bullet::Float32>(A, B);
	return res.distance - a.radius - b.radius;
}

b4_cast::b4_CastProxy castProxyOf(const CastShapeSample& c)
{
	b4_cast::b4_CastProxy p;
	p.points = &c.pts[0].x;
	p.stride = 4;
	p.count = c.count;
	p.radius = c.radius;
	p.position = c.pos;
	p.orientation = c.rot;
	return p;
}

bool testShapeCastPairs()
{
	SqRng r;
	r.s = 4242u;
	const int pairs = 1500, steps = 1000;
	const float tol = 1e-4f;
	int hits = 0, misses = 0, grazing = 0, hitMismatch = 0, farFraction = 0, looseNormal = 0, initial = 0;
	float worstMeters = 0.f, worstDot = 1.f;
	for (int k = 0; k < pairs; ++k)
	{
		CastShapeSample a, b;
		makeCastShape(r, (int)(r.next() * 4.f) % 4, a);
		makeCastShape(r, (int)(r.next() * 5.f) % 5, b);
		b.pos = b4_gjk::makeVec3(r.range(-0.5f, 0.5f), r.range(-0.5f, 0.5f), r.range(-0.5f, 0.5f));
		a.pos = b4_gjk::makeVec3(r.range(-4.f, 4.f), r.range(-4.f, 4.f), r.range(-4.f, 4.f));
		//	aim at B, with a sideways miss of up to ~1.5 m
		b4_gjk::Vec3 aim = (b.pos - a.pos) + b4_gjk::makeVec3(r.range(-1.5f, 1.5f), r.range(-1.5f, 1.5f), r.range(-1.5f, 1.5f));
		const float len = r.range(0.5f, 10.f);
		const b4_gjk::Vec3 trans = aim * (len / fmaxf(b4_gjk::length(aim), 1e-3f));
		if (sampledDistance(a, b, b4_gjk::zero3()) <= 2e-3f)
		{
			++initial;  // starts touching: the spatial query hands these to its GJK + EPA sweep
			continue;
		}
		//	reference: the first sampled distance <= tol, then bisection; and the closest approach
		float refT = -1.f, minD = 1e30f;
		float prevT = 0.f;
		for (int i = 1; i <= steps; ++i)
		{
			const float t = (float)i / (float)steps;
			const float d = sampledDistance(a, b, trans * t);
			minD = fminf(minD, d);
			if (d <= tol)
			{
				float lo = prevT, hi = t;
				for (int it = 0; it < 40; ++it)
				{
					const float m = 0.5f * (lo + hi);
					if (sampledDistance(a, b, trans * m) <= tol)
						hi = m;
					else
						lo = m;
				}
				refT = hi;
				break;
			}
			prevT = t;
		}
		b4_cast::b4_CastResult res;
		const bool hit = b4_cast::b4_shapeCast(castProxyOf(a), castProxyOf(b), trans, 1.f, res, tol);
		const bool refHit = refT >= 0.f;
		if (hit != refHit)
		{
			if (minD > -2e-3f && minD < 2e-3f)
			{
				++grazing;  // closest approach within 2 mm of touching: either answer is within tolerance
				continue;
			}
			++hitMismatch;
			std::printf("  shape cast pair %d: kinds %d/%d cast hit %d t %.6f, sampled hit %d t %.6f (closest %.5f m)\n", k,
						a.count, b.count, hit, res.fraction, refHit, refT, minD);
			continue;
		}
		if (!hit)
		{
			++misses;
			continue;
		}
		++hits;
		const float meters = fabsf(res.fraction - refT) * len;
		worstMeters = fmaxf(worstMeters, meters);
		if (meters > 2e-3f)
		{
			++farFraction;
			std::printf("  shape cast pair %d: kinds %d/%d t %.6f vs sampled %.6f (%.4f m)\n", k, a.count, b.count,
						res.fraction, refT, meters);
		}
		//	the sampled normal: B toward A at the reference time of impact
		b4_gjk::Convex A, B;
		A.points = a.pts;
		A.count = a.count;
		A.position = a.pos + trans * refT;
		A.orientation = a.rot;
		B.points = b.pts;
		B.count = b.count;
		B.position = b.pos;
		B.orientation = b.rot;
		const b4_gjk::Result g = b4_gjk::bullet::signedDistance<b4_gjk::bullet::Float32>(A, B);
		const b4_gjk::Vec3 nRef = -g.normal;  // (Result's normal points from A toward B)
		const float nl = b4_gjk::length(nRef);
		if (nl > 1e-6f)
		{
			const float dotN = b4_gjk::dot(res.normal, nRef) / nl;
			worstDot = fminf(worstDot, dotN);
			if (dotN < 0.985f)
			{
				++looseNormal;
				std::printf("  shape cast pair %d: kinds %d/%d normal (%.3f %.3f %.3f) vs sampled (%.3f %.3f %.3f)\n", k,
							a.count, b.count, res.normal.x, res.normal.y, res.normal.z, nRef.x / nl, nRef.y / nl,
							nRef.z / nl);
			}
		}
	}
	std::printf("  b4_shapeCast: %d pairs: %d hits, %d misses, %d grazing (either answer), %d start touching; %d hit/miss "
				"mismatches, %d fractions > 2 mm off (worst %.5f m), %d normals > 10 deg off (worst dot %.4f)\n",
				pairs, hits, misses, grazing, initial, hitMismatch, farFraction, worstMeters, looseNormal, worstDot);
	bool ok = check(hitMismatch == 0 && farFraction == 0 && looseNormal == 0 && hits > pairs / 5, "shape_cast_pairs");

	//	A support-function shape through b4_PosedSupport casts like the same shape as a proxy (a box, both ways)
	{
		struct LocalBox
		{
			b4_gjk::Vec3 he;
			b4_gjk::Vec3 GetSupport(b4_gjk::Vec3 d) const
			{
				return b4_gjk::makeVec3(d.x >= 0.f ? he.x : -he.x, d.y >= 0.f ? he.y : -he.y, d.z >= 0.f ? he.z : -he.z);
			}
		};
		SqRng rr;
		rr.s = 99u;
		bool same = true;
		int hitsBox = 0;
		for (int k = 0; k < 200; ++k)
		{
			LocalBox lb;
			lb.he = b4_gjk::makeVec3(rr.range(0.1f, 1.f), rr.range(0.1f, 1.f), rr.range(0.1f, 1.f));
			const b4_Quaternion q = rr.quat();
			b4_cast::b4_PosedSupport<LocalBox> posed;
			posed.shape = &lb;
			posed.position = b4_gjk::makeVec3(rr.range(-0.5f, 0.5f), rr.range(-0.5f, 0.5f), rr.range(-0.5f, 0.5f));
			posed.orientation = b4_gjk::makeQuat(q.x, q.y, q.z, q.w);
			b4_cast::b4_CastProxy proxy;
			proxy.box = true;
			proxy.halfExtents = lb.he;
			proxy.position = posed.position;
			proxy.orientation = posed.orientation;
			b4_cast::b4_CastProxy ball;
			ball.count = 1;
			ball.local[0] = b4_gjk::zero3();
			ball.radius = 0.3f;
			ball.position = b4_gjk::makeVec3(rr.range(-4.f, 4.f), rr.range(-4.f, 4.f), rr.range(-4.f, 4.f));
			const b4_gjk::Vec3 tr = (posed.position - ball.position) * 1.5f;
			b4_cast::b4_CastResult r1, r2;
			const bool h1 = b4_cast::b4_shapeCast(ball, ball.radius, posed, 0.f, tr, 1.f, r1);
			const bool h2 = b4_cast::b4_shapeCast(ball, ball.radius, proxy, 0.f, tr, 1.f, r2);
			same = same && h1 == h2 && (!h1 || r1.fraction == r2.fraction);
			hitsBox += h1 ? 1 : 0;
		}
		ok &= check(same && hitsBox > 100, "shape_cast_posed_support");
	}

	//	PEEL's box sweeps onto a 30 x 2 x 30 box floor whose top is at y = 0
	PipelineFixture f;
	const int floorShape = f.registerBox(15.f, 1.f, 15.f);
	const int boxShape = f.registerBox(0.5f, 0.5f, 0.5f);
	f.addBody(0.f, 0.f, -1.f, 0.f, floorShape);
	f.addBody(1.f, -5.f, 1.2f, 0.f, boxShape);
	f.upload();
	const float starts[8][3] = {{0.f, 4.f, 0.f},  {0.001f, 4.f, 0.f}, {0.1f, 4.f, 0.f}, {0.f, 8.f, 0.f},
								{1.f, 4.f, 0.f},  {0.f, 4.f, 1.f},    {10.f, 4.f, 0.f}, {-5.f, 4.f, 0.f}};
	const float expect[8] = {3.5f, 3.5f, 3.5f, 7.5f, 3.5f, 3.5f, 3.5f, 1.8f};
	bool peelOk = true;
	for (int i = 0; i < 8; ++i)
	{
		b4_ShapeCastHit hit;
		const bool h = b4_SpatialQuery::castBox(*f.pipeline, b4_MakeVector3(starts[i][0], starts[i][1], starts[i][2]),
												b4_Quaternion(0.f, 0.f, 0.f, 1.f), b4_MakeVector3(0.5f, 0.5f, 0.5f),
												b4_MakeVector3(0.f, -10.f, 0.f), 0xFFFFFFFFu, hit);
		const bool good = h && fabsf(10.f * hit.m_fraction - expect[i]) < 2e-3f && hit.m_normal.y > 0.999f;
		if (!good)
			std::printf("  box sweep from (%g %g %g): hit %d at %.4f (want %.1f), normal (%.3f %.3f %.3f)\n", starts[i][0],
						starts[i][1], starts[i][2], h, 10.f * hit.m_fraction, expect[i], hit.m_normal.x, hit.m_normal.y,
						hit.m_normal.z);
		peelOk = peelOk && good;
	}
	ok &= check(peelOk, "box_sweeps_onto_box_floor");
	return ok;
}

// b4_ShapePairQuery: manifolds from the pipeline's own narrowphase for two shapes alone, with Box3D's normal
// convention (from A to B), the shapes in either order and a mesh on either side.
static const float kUnitBox[8 * 3] = {-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.5f, -0.5f,
									  -0.5f, -0.5f, 0.5f,  0.5f, -0.5f, 0.5f,  0.5f, 0.5f, 0.5f,  -0.5f, 0.5f, 0.5f};

static b4_QueryShape makeQuerySphere(float r)
{
	b4_QueryShape s;
	s.type = B4_QUERY_SHAPE_SPHERE;
	s.radius = r;
	return s;
}

static b4_QueryShape makeQueryBox()
{
	b4_QueryShape s;
	s.type = B4_QUERY_SHAPE_HULL;
	s.vertices = kUnitBox;
	s.numVertices = 8;
	return s;
}

static b4_QueryPose makeQueryPose(float x, float y, float z, float yawDeg = 0.f)
{
	b4_QueryPose p;
	p.position[0] = x;
	p.position[1] = y;
	p.position[2] = z;
	const float h = 0.5f * yawDeg * 3.14159265f / 180.f;
	p.orientation[1] = std::sin(h);
	p.orientation[3] = std::cos(h);
	return p;
}

static void summarize(const b4_Array<b4_ShapeManifold>& ms, float& ny, float& minSep, int& points, float& minYOnA,
					  float& maxYOnB)
{
	ny = 0.f;
	minSep = 1e30f;
	points = 0;
	minYOnA = 1e30f;
	maxYOnB = -1e30f;
	for (const b4_ShapeManifold& m : ms)
	{
		ny = m.normal[1];
		for (int k = 0; k < m.numPoints; ++k)
		{
			minSep = std::fmin(minSep, m.points[k].separation);
			minYOnA = std::fmin(minYOnA, m.points[k].pointOnA[1]);
			maxYOnB = std::fmax(maxYOnB, m.points[k].pointOnB[1]);
			++points;
		}
	}
}

bool testShapePairQuery()
{
	bool ok = true;
	b4_Array<b4_ShapeManifold> ms;
	float ny, sep, minYA, maxYB;
	int pts;

	// Sphere (A) sinking 0.1 into a box (B) below it: normal A->B points down.
	b4_ShapePairQuery q;
	ok &= q.setShapes(makeQuerySphere(0.5f), makeQueryBox());
	q.collide(makeQueryPose(0.f, 0.9f, 0.f), makeQueryPose(0.f, 0.f, 0.f, 20.f), ms);
	summarize(ms, ny, sep, pts, minYA, maxYB);
	std::printf("  sphere/box: %d manifolds, %d points, normal.y %.3f, sep %.4f\n", (int)ms.size(), pts, ny, sep);
	ok &= ms.size() == 1 && pts == 1 && ny < -0.99f && std::fabs(sep + 0.1f) < 2e-3f;
	if (pts == 1)
		ok &= std::fabs(ms[0].points[0].pointOnA[1] - 0.4f) < 2e-3f && std::fabs(ms[0].points[0].pointOnB[1] - 0.5f) < 2e-3f;

	// The same pair swapped: normal up.
	ok &= q.setShapes(makeQueryBox(), makeQuerySphere(0.5f));
	q.collide(makeQueryPose(0.f, 0.f, 0.f, 20.f), makeQueryPose(0.f, 0.9f, 0.f), ms);
	summarize(ms, ny, sep, pts, minYA, maxYB);
	std::printf("  box/sphere: %d manifolds, %d points, normal.y %.3f, sep %.4f\n", (int)ms.size(), pts, ny, sep);
	ok &= ms.size() == 1 && pts == 1 && ny > 0.99f && std::fabs(sep + 0.1f) < 2e-3f;
	if (pts == 1)
		ok &= std::fabs(ms[0].points[0].pointOnA[1] - 0.5f) < 2e-3f && std::fabs(ms[0].points[0].pointOnB[1] - 0.4f) < 2e-3f;

	// Box on box, the top one turned 30 degrees and moved off the origin: a 4 point face manifold.
	ok &= q.setShapes(makeQueryBox(), makeQueryBox());
	q.collide(makeQueryPose(3.f, 1.95f, -2.f, 30.f), makeQueryPose(3.f, 1.f, -2.f), ms);
	summarize(ms, ny, sep, pts, minYA, maxYB);
	std::printf("  box/box: %d manifolds, %d points, normal.y %.3f, sep %.4f\n", (int)ms.size(), pts, ny, sep);
	ok &= ms.size() == 1 && pts == 4 && ny < -0.99f && std::fabs(sep + 0.05f) < 2e-3f;

	// A ground quad mesh (A) under a box (B), then the box (A) on the mesh (B).
	const float quad[4 * 3] = {-2.f, 0.f, -2.f, 2.f, 0.f, -2.f, 2.f, 0.f, 2.f, -2.f, 0.f, 2.f};
	const int tris[6] = {0, 2, 1, 0, 3, 2};  // counter-clockwise from +y
	b4_QueryShape mesh;
	mesh.type = B4_QUERY_SHAPE_MESH;
	mesh.vertices = quad;
	mesh.numVertices = 4;
	mesh.indices = tris;
	mesh.numTriangles = 2;
	ok &= q.setShapes(mesh, makeQueryBox());
	q.collide(makeQueryPose(0.f, 0.f, 0.f), makeQueryPose(0.3f, 0.45f, 0.2f, 10.f), ms);
	summarize(ms, ny, sep, pts, minYA, maxYB);
	int childA = ms.size() ? ms[0].childIndexA : -9, childB = ms.size() ? ms[0].childIndexB : -9;
	std::printf("  mesh/box: %d manifolds, %d points, normal.y %.3f, sep %.4f, child %d/%d\n", (int)ms.size(), pts, ny,
				sep, childA, childB);
	ok &= ms.size() >= 1 && pts >= 4 && ny > 0.99f && std::fabs(sep + 0.05f) < 2e-3f && childA >= 0 && childA < 2 &&
		  childB == -1;
	ok &= q.setShapes(makeQueryBox(), mesh);
	q.collide(makeQueryPose(0.3f, 0.45f, 0.2f, 10.f), makeQueryPose(0.f, 0.f, 0.f), ms);
	summarize(ms, ny, sep, pts, minYA, maxYB);
	childA = ms.size() ? ms[0].childIndexA : -9;
	childB = ms.size() ? ms[0].childIndexB : -9;
	std::printf("  box/mesh: %d manifolds, %d points, normal.y %.3f, sep %.4f, child %d/%d\n", (int)ms.size(), pts, ny,
				sep, childA, childB);
	ok &= ms.size() >= 1 && pts >= 4 && ny < -0.99f && std::fabs(sep + 0.05f) < 2e-3f && childA == -1 && childB >= 0 &&
		  childB < 2 && minYA < -0.04f && maxYB < 1e-3f;

	// Apart beyond the speculative distance: nothing.
	ok &= q.setShapes(makeQuerySphere(0.5f), makeQueryBox());
	q.collide(makeQueryPose(0.f, 2.f, 0.f), makeQueryPose(0.f, 0.f, 0.f), ms);
	ok &= ms.size() == 0;
	return check(ok, "shape_pair_query");
}

// b4_ShapeDistance: the GJK ports agree on separated hulls; EPA gives the depth of overlapping ones.
bool testShapeDistanceMethods()
{
	bool ok = true;
	const b4_QueryShape box = makeQueryBox();
	// A box turned 45 degrees about y next to an axis-aligned one: corner to face, gap 0.3.
	const float corner = 0.5f * std::sqrt(2.f);
	const b4_QueryPose pa = makeQueryPose(0.f, 0.f, 0.f), pb = makeQueryPose(0.5f + 0.3f + corner, 0.1f, 0.f, 45.f);
	for (int m = 0; m < B4_SHAPE_DISTANCE_NUM_METHODS; ++m)
	{
		b4_ShapeDistanceResult r;
		ok &= b4_ShapeDistance(m, box, pa, box, pb, r);
		std::printf("  method %d: distance %.5f normal (%.3f %.3f %.3f) iterations %d lower bound %.5f\n", m, r.distance,
					r.normal[0], r.normal[1], r.normal[2], r.iterations, r.lowerBound);
		ok &= std::fabs(r.distance - 0.3f) < 1e-3f && r.normal[0] > 0.99f && r.lowerBound <= r.distance + 1e-4f &&
			  r.lowerBound > 0.29f;
	}
	// Sphere and capsule: exact.
	b4_QueryShape cap;
	cap.type = B4_QUERY_SHAPE_CAPSULE;
	cap.radius = 0.2f;
	cap.halfHeight = 1.f;  // along z
	b4_ShapeDistanceResult r;
	ok &= b4_ShapeDistance(B4_SHAPE_DISTANCE_BULLET, makeQuerySphere(0.3f), makeQueryPose(0.f, 1.5f, 0.5f), cap,
						   makeQueryPose(0.f, 0.f, 0.f), r);
	ok &= std::fabs(r.distance - 1.0f) < 1e-4f && std::fabs(r.pointB[1] - 0.2f) < 1e-4f && r.normal[1] < -0.999f;
	// A one-point hull with a rounding radius is a sphere (Box3D's b3ShapeProxy).
	{
		const float origin[3] = {0.f, 0.f, 0.f};
		b4_QueryShape rounded;
		rounded.type = B4_QUERY_SHAPE_HULL;
		rounded.vertices = origin;
		rounded.numVertices = 1;
		rounded.radius = 0.3f;
		b4_ShapeDistanceResult rs, rr;
		ok &= b4_ShapeDistance(B4_SHAPE_DISTANCE_BULLET, makeQuerySphere(0.3f), makeQueryPose(0.f, 1.5f, 0.5f), cap,
							   makeQueryPose(0.f, 0.f, 0.f), rs);
		ok &= b4_ShapeDistance(B4_SHAPE_DISTANCE_BULLET, rounded, makeQueryPose(0.f, 1.5f, 0.5f), cap,
							   makeQueryPose(0.f, 0.f, 0.f), rr);
		ok &= std::fabs(rs.distance - rr.distance) < 1e-6f && std::fabs(rr.pointA[1] - 1.2f) < 1e-4f;
	}
	// Overlapping boxes: GJK says overlap (0), EPA says -0.1.
	const b4_QueryPose po = makeQueryPose(0.9f, 0.f, 0.f);
	ok &= b4_ShapeDistance(B4_SHAPE_DISTANCE_JOLT, box, pa, box, po, r);
	ok &= r.status == B4_SHAPE_DISTANCE_OVERLAP && r.distance == 0.f;
	ok &= b4_ShapeDistance(B4_SHAPE_DISTANCE_BULLET_EPA, box, pa, box, po, r);
	std::printf("  EPA: distance %.5f normal (%.3f %.3f %.3f)\n", r.distance, r.normal[0], r.normal[1], r.normal[2]);
	ok &= std::fabs(r.distance + 0.1f) < 1e-3f && r.normal[0] > 0.99f;
	// Meshes are not convex.
	b4_QueryShape mesh;
	mesh.type = B4_QUERY_SHAPE_MESH;
	ok &= !b4_ShapeDistance(B4_SHAPE_DISTANCE_BULLET, mesh, pa, box, pb, r);
	return check(ok, "shape_distance_methods");
}

// b4_ShapeCast / b4_TimeOfImpact: conservative advancement stops at the target distance and never tunnels.
bool testTimeOfImpact()
{
	bool ok = true;
	const b4_QueryShape box = makeQueryBox();
	b4_TimeOfImpactResult toi;
	b4_Array<b4_TimeOfImpactStep> trace;
	const float target = 0.005f;
	const float translation[3] = {6.f, 0.f, 0.f};
	ok &= b4_ShapeCast(makeQuerySphere(0.25f), makeQueryPose(-3.f, 0.f, 0.f), translation, box,
					   makeQueryPose(0.f, 0.f, 0.f, 15.f), target, toi, &trace);
	// The turned box's face is no nearer than 0.5: the sphere's centre stops past x = -0.755 - something small.
	std::printf("  cast: state %d t %.5f iterations %d distance %.5f\n", toi.state, toi.t, toi.iterations, toi.distance);
	ok &= toi.state == B4_TOI_HIT && std::fabs(toi.distance - target) < 0.25f * target && (int)trace.size() == toi.iterations &&
		  trace.size() >= 2 && toi.normal[0] > 0.9f;
	// Missing: moving away.
	const float away[3] = {-6.f, 0.f, 0.f};
	ok &= b4_ShapeCast(makeQuerySphere(0.25f), makeQueryPose(-3.f, 0.f, 0.f), away, box, makeQueryPose(0.f, 0.f, 0.f),
					   target, toi, nullptr);
	ok &= toi.state == B4_TOI_SEPARATED && toi.t == 1.f;
	// Overlapping at the start.
	ok &= b4_ShapeCast(makeQuerySphere(0.25f), makeQueryPose(0.6f, 0.f, 0.f), translation, box,
					   makeQueryPose(0.f, 0.f, 0.f), target, toi, nullptr);
	ok &= toi.state == B4_TOI_OVERLAPPED && toi.t == 0.f;

	// A capsule swinging 90 degrees about z while moving, against a box: the hit is at the target and no earlier
	// time along the sweep overlaps.
	b4_QueryShape cap;
	cap.type = B4_QUERY_SHAPE_CAPSULE;
	cap.radius = 0.1f;
	cap.halfHeight = 1.f;
	b4_QuerySweep sa, sb;
	const float s = std::sqrt(0.5f);
	sa.start.orientation[0] = 0.f;  // z axis turned onto x: 90 degrees about y
	sa.start.orientation[1] = s;
	sa.start.orientation[2] = 0.f;
	sa.start.orientation[3] = s;
	sa.end = sa.start;
	sa.end.position[0] = 0.3f;
	// then 90 degrees about world z on top: q = rz(90) * ry(90)
	const float rz[4] = {0.f, 0.f, s, s};
	const float* ry = sa.start.orientation;
	sa.end.orientation[0] = rz[3] * ry[0] + rz[0] * ry[3] + rz[1] * ry[2] - rz[2] * ry[1];
	sa.end.orientation[1] = rz[3] * ry[1] - rz[0] * ry[2] + rz[1] * ry[3] + rz[2] * ry[0];
	sa.end.orientation[2] = rz[3] * ry[2] + rz[0] * ry[1] - rz[1] * ry[0] + rz[2] * ry[3];
	sa.end.orientation[3] = rz[3] * ry[3] - rz[0] * ry[0] - rz[1] * ry[1] - rz[2] * ry[2];
	sb.start = makeQueryPose(0.2f, 1.f, 0.f);
	sb.end = sb.start;
	b4_QueryShape small = box;
	const float smallBox[8 * 3] = {-0.25f, -0.25f, -0.25f, 0.25f, -0.25f, -0.25f, 0.25f, 0.25f, -0.25f,
								   -0.25f, 0.25f, -0.25f,  -0.25f, -0.25f, 0.25f, 0.25f, -0.25f, 0.25f,
								   0.25f, 0.25f, 0.25f,    -0.25f, 0.25f, 0.25f};
	small.vertices = smallBox;
	ok &= b4_TimeOfImpact(cap, sa, small, sb, 1.f, target, toi, &trace);
	std::printf("  swing: state %d t %.5f iterations %d distance %.5f\n", toi.state, toi.t, toi.iterations, toi.distance);
	ok &= toi.state == B4_TOI_HIT && toi.t > 0.f && toi.t < 1.f;
	float minEarlier = 1e30f;
	for (int i = 0; i <= 200; ++i)
	{
		const float t = toi.t * (float)i / 200.f;
		// Pose at t: same interpolation as the query (linear position, slerp; here both quaternions are unit and
		// 90 degrees apart about z).
		b4_QueryPose p = sa.start;
		p.position[0] = 0.3f * t;
		const float ang = 0.5f * 1.57079633f * t;
		const float rzt[4] = {0.f, 0.f, std::sin(ang), std::cos(ang)};
		p.orientation[0] = rzt[3] * ry[0] + rzt[0] * ry[3] + rzt[1] * ry[2] - rzt[2] * ry[1];
		p.orientation[1] = rzt[3] * ry[1] - rzt[0] * ry[2] + rzt[1] * ry[3] + rzt[2] * ry[0];
		p.orientation[2] = rzt[3] * ry[2] + rzt[0] * ry[1] - rzt[1] * ry[0] + rzt[2] * ry[3];
		p.orientation[3] = rzt[3] * ry[3] - rzt[0] * ry[0] - rzt[1] * ry[1] - rzt[2] * ry[2];
		b4_ShapeDistanceResult r;
		b4_ShapeDistance(B4_SHAPE_DISTANCE_BULLET_EPA, cap, p, small, sb.start, r);
		minEarlier = std::fmin(minEarlier, r.distance);
	}
	std::printf("  swing: smallest distance before the hit %.5f\n", minEarlier);
	ok &= minEarlier > target - 0.25f * target - 1e-4f;
	return check(ok, "time_of_impact");
}

// b4_BuildHullReport: a cube cloud (with interior points) gives the cube, its faces merged, and its mass.
bool testHullReport()
{
	bool ok = true;
	float pts[(8 + 5) * 3];
	for (int i = 0; i < 24; ++i)
		pts[i] = kUnitBox[i];
	for (int i = 0; i < 5; ++i)
	{
		pts[24 + 3 * i + 0] = 0.1f * (float)i - 0.2f;
		pts[24 + 3 * i + 1] = 0.05f * (float)i;
		pts[24 + 3 * i + 2] = -0.07f * (float)i;
	}
	b4_HullReport h;
	ok &= b4_BuildHullReport(pts, 13, true, h);
	const int faces = (int)h.faceStart.size() - 1;
	std::printf("  cube: %d vertices, %d faces, %d edges, volume %.4f, inertia %.4f %.4f %.4f\n",
				(int)h.vertices.size() / 3, faces, (int)h.edges.size() / 2, h.volume, h.inertia[0], h.inertia[4],
				h.inertia[8]);
	ok &= h.vertices.size() == 24 && faces == 6 && h.edges.size() == 24 && std::fabs(h.volume - 1.f) < 1e-4f;
	ok &= std::fabs(h.centroid[0]) < 1e-5f && std::fabs(h.centroid[1]) < 1e-5f && std::fabs(h.centroid[2]) < 1e-5f;
	ok &= std::fabs(h.inertia[0] - 1.f / 6.f) < 1e-4f && std::fabs(h.inertia[4] - 1.f / 6.f) < 1e-4f &&
		  std::fabs(h.inertia[1]) < 1e-5f;
	// Planes face out: every vertex is on or behind every face plane.
	for (int f = 0; f < faces; ++f)
		for (int v = 0; v < 8; ++v)
		{
			const float* n = &h.facePlanes[4 * f];
			const float* p = &h.vertices[3 * v];
			ok &= n[0] * p[0] + n[1] * p[1] + n[2] * p[2] + n[3] <= 1e-5f;
		}
	b4_HullReport tri;
	ok &= b4_BuildHullReport(kUnitBox, 8, false, tri);
	std::printf("  cube unmerged: %d faces, %d edges\n", (int)tri.faceStart.size() - 1, (int)tri.edges.size() / 2);
	ok &= tri.faceStart.size() >= 7 && tri.edges.size() >= 24 && std::fabs(tri.volume - 1.f) < 1e-4f;
	std::printf("  cube: area %.4f inner radius %.4f\n", h.surfaceArea, h.innerRadius);
	ok &= std::fabs(h.surfaceArea - 6.f) < 1e-4f && std::fabs(h.innerRadius - 0.5f) < 1e-4f;
	// A vertex budget: 200 points on a unit sphere kept to 16 vertices, furthest first.
	{
		float sphere[200 * 3];
		unsigned int state = 7u;
		for (int i = 0; i < 200; ++i)
		{
			float x, y, z, l;
			do
			{
				state = state * 1664525u + 1013904223u;
				x = (float)(state >> 8) / 8388608.f - 1.f;
				state = state * 1664525u + 1013904223u;
				y = (float)(state >> 8) / 8388608.f - 1.f;
				state = state * 1664525u + 1013904223u;
				z = (float)(state >> 8) / 8388608.f - 1.f;
				l = std::sqrt(x * x + y * y + z * z);
			} while (l < 0.1f || l > 1.f);
			sphere[3 * i] = x / l;
			sphere[3 * i + 1] = y / l;
			sphere[3 * i + 2] = z / l;
		}
		b4_HullReport all, reduced;
		ok &= b4_BuildHullReport(sphere, 200, true, all);
		ok &= b4_BuildHullReport(sphere, 200, true, reduced, 16);
		std::printf("  sphere cloud: %d vertices, volume %.4f; budget 16: %d vertices, volume %.4f (ball %.4f)\n",
					(int)all.vertices.size() / 3, all.volume, (int)reduced.vertices.size() / 3, reduced.volume,
					4.f / 3.f * 3.14159265f);
		ok &= reduced.vertices.size() / 3 <= 16 && reduced.vertices.size() / 3 >= 12 && reduced.volume < all.volume &&
			  reduced.volume > 0.55f * all.volume;
	}
	// Mass properties: a capsule against its parts, a box hull against the closed form.
	{
		b4_QueryShape cap;
		cap.type = B4_QUERY_SHAPE_CAPSULE;
		cap.radius = 1.f;
		cap.halfHeight = 1.f;
		b4_MassProperties mc, mb;
		ok &= b4_ComputeMassProperties(cap, 1.f, mc);
		const float pi = 3.14159265f;
		ok &= std::fabs(mc.mass - (pi * 2.f + 4.f / 3.f * pi)) < 1e-4f;
		// Izz: cylinder r^2/2 plus sphere 2r^2/5 (unit radius)
		ok &= std::fabs(mc.inertia[8] - (0.5f * pi * 2.f + 0.4f * 4.f / 3.f * pi)) < 1e-4f;
		ok &= b4_ComputeMassProperties(makeQueryBox(), 2.f, mb);
		ok &= std::fabs(mb.mass - 2.f) < 1e-5f && std::fabs(mb.inertia[0] - 2.f / 6.f) < 1e-5f;
		std::printf("  capsule r1 h2: mass %.4f Ixx %.4f Izz %.4f\n", mc.mass, mc.inertia[0], mc.inertia[8]);
	}
	// A flat cloud spans no volume.
	const float flat[4 * 3] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f, 1.f};
	ok &= !b4_BuildHullReport(flat, 4, true, tri);
	return check(ok, "hull_report");
}


// b4_DebugDrawData: the builders turn query results into lines, points and labels.
bool testDebugDrawData()
{
	bool ok = true;
	b4_DebugDrawData dd;
	dd.addShape(makeQuerySphere(0.5f), makeQueryPose(0.f, 1.f, 0.f), b4_DebugColors::kShapeA, 16);
	ok &= dd.lines.size() == 48;
	dd.clear();
	dd.addShape(makeQueryBox(), makeQueryPose(0.f, 0.f, 0.f, 30.f), b4_DebugColors::kShapeB);
	ok &= dd.lines.size() == 12;
	// Every box edge is 1 long.
	for (const b4_DebugLine& l : dd.lines)
	{
		const float dx = l.to[0] - l.from[0], dy = l.to[1] - l.from[1], dz = l.to[2] - l.from[2];
		ok &= std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - 1.f) < 1e-4f;
	}
	dd.clear();
	b4_ShapePairQuery q;
	b4_Array<b4_ShapeManifold> ms;
	ok &= q.setShapes(makeQueryBox(), makeQueryBox());
	q.collide(makeQueryPose(0.f, 0.95f, 0.f, 30.f), makeQueryPose(0.f, 0.f, 0.f), ms);
	dd.addManifolds(ms, 0.2f, true);
	// Per point: a segment A-B; then the normal arrow (shaft + 4 head lines).
	std::printf("  debug draw manifold: %d lines, %d points, %d labels\n", (int)dd.lines.size(), (int)dd.points.size(),
				(int)dd.texts.size());
	ok &= ms.size() == 1 && dd.points.size() == 8 && dd.texts.size() == 4 && dd.lines.size() == 4 + 5;
	b4_TimeOfImpactResult toi;
	b4_Array<b4_TimeOfImpactStep> trace;
	const float translation[3] = {4.f, 0.f, 0.f};
	b4_ShapeCast(makeQuerySphere(0.25f), makeQueryPose(-2.f, 0.f, 0.f), translation, makeQueryBox(),
				 makeQueryPose(0.f, 0.f, 0.f), 0.005f, toi, &trace);
	b4_QuerySweep sa, sb;
	sa.start = makeQueryPose(-2.f, 0.f, 0.f);
	sa.end = makeQueryPose(2.f, 0.f, 0.f);
	sb.start = sb.end = makeQueryPose(0.f, 0.f, 0.f);
	dd.clear();
	dd.addTimeOfImpact(makeQuerySphere(0.25f), sa, makeQueryBox(), sb, toi, &trace, 16);
	const b4_QueryPose mid = b4_DebugDrawData::poseAt(sa, 0.25f);
	ok &= std::fabs(mid.position[0] + 1.f) < 1e-6f && dd.texts.size() == trace.size() &&
		  dd.lines.size() == 3 * 48 + 12 + trace.size() + 5;  // A at start, end and hit; B; the trace; the normal arrow
	std::printf("  debug draw: %d lines, %d points, %d labels for a %d-step cast\n", (int)dd.lines.size(),
				(int)dd.points.size(), (int)dd.texts.size(), (int)trace.size());
	return check(ok, "debug_draw_data");
}


// Exact mass properties (geometry/mass_properties.h) and the bodies that get them (B4_INERTIA_AUTO).
bool testExactMassProperties()
{
	bool ok = true;
	// The right tetrahedron (0, e1, e2, e3): volume 1/6, centroid 1/4, Ixx 1/80 and Ixy -(-1/480) about the centroid.
	{
		const float v[4 * 3] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
		const int faceStart[5] = {0, 3, 6, 9, 12};
		const int faces[12] = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};  // outward
		b4_MassProperties m;
		ok &= b4_ComputePolyhedronMass(v, 3, 4, faceStart, faces, 4, nullptr, 0, 1.f, m);
		std::printf("  tetrahedron: volume %.6f center %.4f Ixx %.6f Ixy %.6f\n", m.mass, m.center[0], m.inertia[0],
					m.inertia[1]);
		ok &= std::fabs(m.mass - 1.f / 6.f) < 1e-6f && std::fabs(m.center[0] - 0.25f) < 1e-6f &&
			  std::fabs(m.inertia[0] - 1.f / 80.f) < 1e-6f && std::fabs(m.inertia[1] - 1.f / 480.f) < 1e-6f;
		// The same with the faces wound inward throughout: the sign is fixed.
		const int inward[12] = {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2};
		b4_MassProperties w;
		ok &= b4_ComputePolyhedronMass(v, 3, 4, faceStart, inward, 4, nullptr, 0, 1.f, w);
		ok &= std::fabs(w.mass - m.mass) < 1e-7f && std::fabs(w.inertia[1] - m.inertia[1]) < 1e-7f;
		// Two of them side by side are one with twice the mass about the joint center.
		b4_MassProperties a, b, both;
		const float p0[3] = {-1.f, 0.f, 0.f}, p1[3] = {1.f, 0.f, 0.f}, q[4] = {0.f, 0.f, 0.f, 1.f};
		b4_TransformMass(m, p0, q, a);
		b4_TransformMass(m, p1, q, b);
		b4_AddMass(a, b, both);
		ok &= std::fabs(both.mass - 2.f * m.mass) < 1e-6f && std::fabs(both.center[0] - 0.25f) < 1e-6f &&
			  std::fabs(both.inertia[4] - (2.f * m.inertia[4] + 2.f * m.mass * 1.f)) < 1e-5f;
	}
	// Bodies: a unit cube turned 45 degrees about z (its AABB is wider), off-center box, two-box compound.
	PipelineFixture f;
	const float s = 0.5f * std::sqrt(2.f);
	const float turned[8][4] = {{0.f, -s, -0.5f, 0.f}, {s, 0.f, -0.5f, 0.f}, {0.f, s, -0.5f, 0.f}, {-s, 0.f, -0.5f, 0.f},
								{0.f, -s, 0.5f, 0.f},  {s, 0.f, 0.5f, 0.f},  {0.f, s, 0.5f, 0.f},  {-s, 0.f, 0.5f, 0.f}};
	const float unit[4] = {1.f, 1.f, 1.f, 1.f};
	const int turnedShape = f.np->registerConvexHullShape(turned[0], sizeof(turned[0]), 8, unit);
	float shifted[8][4];
	for (int i = 0; i < 8; i++)
	{
		shifted[i][0] = (i & 1 ? 0.5f : -0.5f) + 1.f;
		shifted[i][1] = i & 2 ? 0.5f : -0.5f;
		shifted[i][2] = i & 4 ? 0.5f : -0.5f;
		shifted[i][3] = 0.f;
	}
	const int shiftedShape = f.np->registerConvexHullShape(shifted[0], sizeof(shifted[0]), 8, unit);
	const int cube = f.registerBox(0.5f, 0.5f, 0.5f);
	b4_AlignedObjectArray<b4_GpuChildShape> children;
	for (int i = 0; i < 2; i++)
	{
		b4_GpuChildShape c;
		memset(&c, 0, sizeof(c));
		c.m_childPosition = b4_MakeFloat4(i ? 0.5f : -0.5f, 0.f, 0.f, 0.f);
		c.m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
		c.m_shapeIndex = cube;
		c.m_shapeType = SHAPE_CONVEX_HULL;
		children.push_back(c);
	}
	const int compound = f.np->registerCompoundShape(&children);
	const int bTurned = f.addBody(1.f, 0.f, 0.f, 0.f, turnedShape);
	const int bShifted = f.addBody(1.f, 5.f, 0.f, 0.f, shiftedShape);
	const int bCompound = f.addBody(2.f, 10.f, 0.f, 0.f, compound);
	f.pipeline->setInertiaModel(B4_INERTIA_AABB);
	const int bTurnedAabb = f.addBody(1.f, 15.f, 0.f, 0.f, turnedShape);
	f.pipeline->applyCenterOfMassOffsets();  // (done by the first step otherwise)
	auto invInertia = [&](int body, int k) {
		return f.np->getInternalData()->m_inertiaBufferCPU->at(body).m_initInvInertia[k / 3][k % 3];
	};
	std::printf("  turned cube: inv inertia %.4f %.4f %.4f (exact 6), AABB mode %.4f\n", invInertia(bTurned, 0),
				invInertia(bTurned, 4), invInertia(bTurned, 8), invInertia(bTurnedAabb, 0));
	ok &= std::fabs(invInertia(bTurned, 0) - 6.f) < 1e-3f && std::fabs(invInertia(bTurned, 4) - 6.f) < 1e-3f &&
		  std::fabs(invInertia(bTurned, 8) - 6.f) < 1e-3f && std::fabs(invInertia(bTurned, 1)) < 1e-4f;
	ok &= std::fabs(invInertia(bTurnedAabb, 0) - 6.f) > 0.5f;  // the old box of the wider AABB
	// off-center by 1 on x: simulated at its center of mass (center of mass offsets), so the cube's own inertia
	float shiftedCenter[3];
	f.pipeline->getBodyLocalCenter(bShifted, shiftedCenter);
	std::printf("  shifted cube: inv inertia %.4f %.4f %.4f, local center %.3f\n", invInertia(bShifted, 0),
				invInertia(bShifted, 4), invInertia(bShifted, 8), shiftedCenter[0]);
	ok &= std::fabs(invInertia(bShifted, 0) - 6.f) < 1e-3f && std::fabs(invInertia(bShifted, 4) - 6.f) < 1e-3f &&
		  std::fabs(shiftedCenter[0] - 1.f) < 1e-4f;
	// two unit cubes in a row, mass 2: a 2x1x1 box, Ixx = 2/12 (1+1), Iyy = Izz = 2/12 (4+1)
	b4_MassProperties mc;
	ok &= f.pipeline->computeCollidableMassProperties(compound, 1.f, mc);
	std::printf("  compound: volume %.4f inv inertia %.4f %.4f\n", mc.mass, invInertia(bCompound, 0), invInertia(bCompound, 4));
	ok &= std::fabs(mc.mass - 2.f) < 1e-4f && std::fabs(invInertia(bCompound, 0) - 3.f) < 1e-3f &&
		  std::fabs(invInertia(bCompound, 4) - 1.2f) < 1e-3f;
	// Inertia from a file: a full tensor with products of inertia, set on a dynamic body; refused for a static one.
	{
		const float I[9] = {2.f, 0.3f, 0.f, 0.3f, 1.f, 0.f, 0.f, 0.f, 1.5f};
		ok &= f.pipeline->setBodyMassProperties(bTurned, 3.f, I);  // before upload: the host copy
		f.upload();
		f.pipeline->writeAllInstancesToGpu();
		const float I2[9] = {2.f, 0.3f, 0.f, 0.3f, 1.f, 0.f, 0.f, 0.f, 1.5f};
		ok &= f.pipeline->setBodyMassProperties(bTurned, 3.f, I2);  // after: the device's
		f.np->readbackAllBodiesToCpu();
		const b4_Matrix3x3 inv = f.np->getInternalData()->m_inertiaBufferCPU->at(bTurned).m_initInvInertia;
		const b4_Matrix3x3 product = inv * b4_Matrix3x3(I[0], I[1], I[2], I[3], I[4], I[5], I[6], I[7], I[8]);
		float offIdentity = 0.f;
		for (int r = 0; r < 3; r++)
			for (int c = 0; c < 3; c++)
				offIdentity = std::fmax(offIdentity, std::fabs(product[r][c] - (r == c ? 1.f : 0.f)));
		ok &= offIdentity < 1e-5f && std::fabs(f.np->getBodiesCpu()[bTurned].m_invMass - 1.f / 3.f) < 1e-6f;
		const int ground = f.addBody(0.f, 0.f, -5.f, 0.f, cube);
		ok &= !f.pipeline->setBodyMassProperties(ground, 1.f, I);
		std::printf("  setBodyMassProperties: |inv(I) I - 1| %.2g\n", offIdentity);
	}
	return check(ok, "exact_mass_properties");
}


// Center of mass offsets: bodies posed in their body frame, simulated at their center of mass (PhysX, Jolt, Box3D,
// MuJoCo): an off-center hull falls like the same box built centered, joints pin body-frame points, a moved center
// keeps the body frame, and setCenterOfMassOffsets(false) restores origin = center of mass.
bool testCenterOfMassOffsets()
{
	bool ok = true;
	PipelineFixture f;
	const int ground = f.registerBox(20.f, 0.5f, 20.f);
	f.addBody(0.f, 0.f, -0.5f, 0.f, ground);
	// a unit box whose center is 1 m along x from its shape origin, and the same box centered
	float offset[8][4], centered[8][4];
	for (int i = 0; i < 8; i++)
	{
		const float x = i & 1 ? 0.5f : -0.5f, y = i & 2 ? 0.5f : -0.5f, z = i & 4 ? 0.5f : -0.5f;
		offset[i][0] = x + 1.f, offset[i][1] = y, offset[i][2] = z, offset[i][3] = 0.f;
		centered[i][0] = x, centered[i][1] = y, centered[i][2] = z, centered[i][3] = 0.f;
	}
	const float unit[4] = {1.f, 1.f, 1.f, 1.f};
	const int offShape = f.np->registerConvexHullShape(offset[0], sizeof(offset[0]), 8, unit);
	const int cenShape = f.np->registerConvexHullShape(centered[0], sizeof(centered[0]), 8, unit);
	const float q[4] = {0.f, 0.f, std::sin(0.3f), std::cos(0.3f)};  // turned 34 degrees about z
	const float pOff[3] = {0.f, 2.f, 0.f};
	const float s = std::sin(0.6f), c = std::cos(0.6f);
	const float pCen[3] = {pOff[0] + c * 1.f, pOff[1] + s * 1.f, 3.f};  // where its center is, 3 m aside
	const int a = f.pipeline->registerPhysicsInstance(1.f, pOff, q, offShape, 0, false);
	const int b = f.pipeline->registerPhysicsInstance(1.f, pCen, q, cenShape, 0, false);
	float center[3], pose[3], orn[4];
	f.pipeline->getBodyLocalCenter(a, center);
	ok &= center[0] == 0.f;  // noted, applied by the next step
	f.pipeline->applyCenterOfMassOffsets();
	f.pipeline->getBodyLocalCenter(a, center);
	f.pipeline->getBodyPose(a, pose, orn);
	const b4_RigidBodyData raw = f.np->getBodiesCpu()[a];
	std::printf("  off-center box: local center %.3f %.3f %.3f, pose %.3f %.3f, center of mass %.3f %.3f\n", center[0],
				center[1], center[2], pose[0], pose[1], raw.m_pos.x, raw.m_pos.y);
	ok &= std::fabs(center[0] - 1.f) < 1e-4f && std::fabs(pose[0] - pOff[0]) < 1e-5f && std::fabs(pose[1] - pOff[1]) < 1e-5f;
	ok &= std::fabs(raw.m_pos.x - pCen[0]) < 1e-4f && std::fabs(raw.m_pos.y - pCen[1]) < 1e-4f && std::fabs(raw.m_pos.z) < 1e-6f;
	// a pendulum: a static anchor and the off-center box pinned at its body origin (1 m from its center)
	const int anchorBody = f.addBody(0.f, 6.f, 5.f, 0.f, cenShape);
	const float qi[4] = {0.f, 0.f, 0.f, 1.f};
	const float pPend[3] = {6.f, 4.f, 0.f};
	const int pend = f.pipeline->registerPhysicsInstance(1.f, pPend, qi, offShape, 0, false);
	const float pivotA[3] = {0.f, -1.f, 0.f}, pivotB[3] = {0.f, 0.f, 0.f};
	f.pipeline->createPoint2PointConstraint(anchorBody, pend, pivotA, pivotB, 1e30f);
	f.upload();
	f.pipeline->writeAllInstancesToGpu();
	for (int i = 0; i < 90; i++)
		f.pipeline->stepSimulation(1.f / 60.f);
	f.np->readbackAllBodiesToCpu();
	const b4_RigidBodyData ra = f.np->getBodiesCpu()[a], rb = f.np->getBodiesCpu()[b];
	const float dCom = std::sqrt((ra.m_pos.x - rb.m_pos.x) * (ra.m_pos.x - rb.m_pos.x) +
								 (ra.m_pos.y - rb.m_pos.y) * (ra.m_pos.y - rb.m_pos.y) +
								 (ra.m_pos.z + 3.f - rb.m_pos.z) * (ra.m_pos.z + 3.f - rb.m_pos.z));
	std::printf("  after 1.5 s: centers of mass %.4f apart (fell to y %.3f)\n", dCom, ra.m_pos.y);
	ok &= dCom < 1e-3f && ra.m_pos.y < 1.f;
	f.pipeline->getBodyPose(pend, pose, orn);
	const float anchorErr = std::sqrt((pose[0] - 6.f) * (pose[0] - 6.f) + (pose[1] - 4.f) * (pose[1] - 4.f) + pose[2] * pose[2]);
	float pendCom[3];
	f.pipeline->getBodyWorldCenterOfMass(pend, pendCom);
	std::printf("  pendulum: body origin %.4f from the pivot, center of mass at %.3f %.3f\n", anchorErr, pendCom[0], pendCom[1]);
	ok &= anchorErr < 0.02f && pendCom[1] < 3.9f;  // it swung down around its body origin
	// moving a body's center of mass keeps its body frame
	float before[3], after[3], beforeOrn[4];
	f.pipeline->getBodyPose(b, before, beforeOrn);
	const float I[9] = {1.f / 6.f, 0.f, 0.f, 0.f, 1.f / 6.f, 0.f, 0.f, 0.f, 1.f / 6.f};
	const float newCenter[3] = {0.f, 0.4f, 0.f};
	ok &= f.pipeline->setBodyMassProperties(b, 1.f, I, newCenter);
	f.pipeline->getBodyPose(b, after, orn);
	float com[3];
	f.pipeline->getBodyWorldCenterOfMass(b, com);
	const float moved = std::sqrt((after[0] - before[0]) * (after[0] - before[0]) + (after[1] - before[1]) * (after[1] - before[1]) +
								  (after[2] - before[2]) * (after[2] - before[2]));
	const float comDist = std::sqrt((com[0] - after[0]) * (com[0] - after[0]) + (com[1] - after[1]) * (com[1] - after[1]) +
									(com[2] - after[2]) * (com[2] - after[2]));
	std::printf("  moved center: body frame moved %.2g, center of mass %.4f from it\n", moved, comDist);
	ok &= moved < 1e-5f && std::fabs(comDist - 0.4f) < 1e-4f;
	f.pipeline->stepSimulation(1.f / 60.f);  // the re-centered collidable steps
	// off: origin = center of mass
	PipelineFixture g;
	g.pipeline->setCenterOfMassOffsets(false);
	const int offShapeG = g.np->registerConvexHullShape(offset[0], sizeof(offset[0]), 8, unit);
	const int bodyG = g.pipeline->registerPhysicsInstance(1.f, pOff, q, offShapeG, 0, false);
	g.pipeline->getBodyLocalCenter(bodyG, center);
	ok &= center[0] == 0.f && g.np->getBodiesCpu()[bodyG].m_pos.x == pOff[0];
	return check(ok, "center_of_mass_offsets");
}

//	The separating axis cache (narrowphase/kernels/sat_cache.h): boxes and irregular 24-point hulls (Gauss-map edge
//	records) dropped on a box floor, and two-high stacks of them, settle the same with the cache on as off - it takes
//	last step's axis while that axis' separation moves less than its slop - with nothing sinking, nothing non-finite,
//	and no insert finding the table full.
bool testSatCache()
{
	float hullVerts[24][4];
	unsigned seed = 12345u;
	const auto rnd = [&seed]() {
		seed = seed * 1664525u + 1013904223u;
		return (float)((seed >> 8) & 0xffffu) / 65535.f * 2.f - 1.f;
	};
	for (int i = 0; i < 24; ++i)
	{
		const float x = rnd(), y = rnd(), z = rnd();
		const float len = std::sqrt(x * x + y * y + z * z) + 1e-3f;
		hullVerts[i][0] = 0.35f * x / len;
		hullVerts[i][1] = 0.35f * y / len;
		hullVerts[i][2] = 0.35f * z / len;
		hullVerts[i][3] = 0.f;
	}
	const int numBodies = 16;
	float rest[2][numBodies][3];
	bool finite = true, aboveFloor = true;
	long long overflows = 0;
	for (int run = 0; run < 2; ++run)
	{
		PipelineFixture f;
		f.np->setSatCache(run == 1);
		const int floorShape = f.registerBox(10.f, 0.5f, 10.f);
		const int boxShape = f.registerBox(0.3f, 0.3f, 0.3f);
		const float unit[4] = {1.f, 1.f, 1.f, 1.f};
		const int hullShape = f.np->registerConvexHullShape(hullVerts[0], sizeof(hullVerts[0]), 24, unit);
		f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape);
		int bodies[numBodies];
		for (int k = 0; k < numBodies; ++k)
		{
			//	eight columns of two: a box or a hull at the bottom, the other on top
			const int column = k / 2, level = k % 2;
			const bool hull = ((column + level) & 1) != 0;
			bodies[k] = f.addBody(1.f, 1.2f * (float)(column % 4) - 1.8f, 0.4f + 0.75f * (float)level,
								  1.2f * (float)(column / 4) - 0.6f, hull ? hullShape : boxShape);
		}
		f.upload();
		for (int s = 0; s < 240; ++s)
			f.pipeline->stepSimulation(1.f / 60.f);
		for (int k = 0; k < numBodies; ++k)
		{
			const b4_RigidBodyData b = f.getBody(bodies[k]);
			rest[run][k][0] = b.m_pos.x;
			rest[run][k][1] = b.m_pos.y;
			rest[run][k][2] = b.m_pos.z;
			finite = finite && std::isfinite(b.m_pos.x) && std::isfinite(b.m_pos.y) && std::isfinite(b.m_pos.z);
			aboveFloor = aboveFloor && b.m_pos.y > 0.15f;
		}
		if (run == 1)
			overflows = f.np->getSatCacheOverflows();
	}
	float maxDiff = 0.f;
	for (int k = 0; k < numBodies; ++k)
		for (int c = 0; c < 3; ++c)
			maxDiff = std::fmax(maxDiff, std::fabs(rest[0][k][c] - rest[1][k][c]));
	const bool ok = finite && aboveFloor && overflows == 0 && maxDiff < 0.02f;
	if (!ok)
		std::printf("  sat cache: finite %d above floor %d overflows %lld, largest rest difference %g m\n", finite,
					aboveFloor, overflows, maxDiff);
	return check(ok, "sat_cache");
}

//	Support shapes with GJK / EPA contacts (narrowphase/kernels/support_contacts_cuda.h): a 12-point hull sampling a
//	sphere (an icosahedron) rests on an edge or a face, its center 0.79 to 0.85 r above the floor; the same points given
//	the sphere itself (setCollidableSupportShape) rest on its round surface, r above it - which also needs the
//	collidable's bounds to take in the sphere's. And a box with every hull pair on GJK / EPA (setHullContactMethod)
//	rests on its face as with the separating axis test.
bool testSupportShapes()
{
	const float r = 0.5f, phi = 1.6180340f, n = r / std::sqrt(1.f + phi * phi);
	const float ico[12][4] = {
		{0.f, n, n * phi, 0.f},  {0.f, n, -n * phi, 0.f},  {0.f, -n, n * phi, 0.f},  {0.f, -n, -n * phi, 0.f},
		{n, n * phi, 0.f, 0.f},  {n, -n * phi, 0.f, 0.f},  {-n, n * phi, 0.f, 0.f},  {-n, -n * phi, 0.f, 0.f},
		{n * phi, 0.f, n, 0.f},  {n * phi, 0.f, -n, 0.f},  {-n * phi, 0.f, n, 0.f},  {-n * phi, 0.f, -n, 0.f},
	};
	PipelineFixture f;
	const float unit[4] = {1.f, 1.f, 1.f, 1.f};
	const int floorShape = f.registerBox(10.f, 0.5f, 10.f);
	const int faceted = f.np->registerConvexHullShape(ico[0], sizeof(ico[0]), 12, unit);
	const int round = f.np->registerConvexHullShape(ico[0], sizeof(ico[0]), 12, unit);
	b4_SupportShapeDesc sphere = {};
	sphere.type = B4_SUPPORT_SHAPE_SPHERE;
	sphere.radius = r;
	sphere.localOrientation[3] = 1.f;
	const bool attached = f.np->setCollidableSupportShape(round, sphere);
	f.addBody(0.f, 0.f, -0.5f, 0.f, floorShape);
	const int a = f.addBody(1.f, -2.f, 0.6f, 0.f, faceted, 1.f);
	const int b = f.addBody(1.f, 2.f, 0.6f, 0.f, round, 1.f);
	f.upload();
	for (int s = 0; s < 180; ++s)
		f.pipeline->stepSimulation(1.f / 60.f);
	const float ya = f.getBody(a).m_pos.y, yb = f.getBody(b).m_pos.y;
	//	(the icosahedron's inradius and midradius)
	const float lowest = r * 0.79465f, highest = r * 0.85065f;
	bool ok = attached && ya > lowest - 0.01f && ya < highest + 0.01f && std::fabs(yb - r) < 0.01f;

	PipelineFixture g;
	g.np->setHullContactMethod(B4_HULL_CONTACT_GJK);
	const int floor2 = g.registerBox(10.f, 0.5f, 10.f);
	const int box = g.registerBox(0.3f, 0.3f, 0.3f);
	g.addBody(0.f, 0.f, -0.5f, 0.f, floor2);
	const int c = g.addBody(1.f, 0.f, 0.5f, 0.f, box);
	g.upload();
	for (int s = 0; s < 180; ++s)
		g.pipeline->stepSimulation(1.f / 60.f);
	const b4_RigidBodyData boxBody = g.getBody(c);
	ok = ok && g.np->getHullContactMethod() == B4_HULL_CONTACT_GJK && std::fabs(boxBody.m_pos.y - 0.3f) < 0.02f &&
		 std::fabs(boxBody.m_pos.x) < 0.01f;
	if (!ok)
		std::printf("  support shapes: attached %d, faceted %g (expected %g..%g), round %g (expected %g), GJK box %g (0.3)\n",
					attached, ya, lowest, highest, yb, r, boxBody.m_pos.y);
	return check(ok, "support_shapes");
}

}  // namespace

int main()
{
	bool allOk = true;
	allOk &= testKinematicVelocityTransfer();
	allOk &= testConveyorTangentVelocity();
	allOk &= testRollingResistance();
	allOk &= testAnisotropicFriction();
	allOk &= testFilteringSensorsDisabledEvents();
	allOk &= testTgsSplitPushStack();
	allOk &= testNewJointsAndLimits();
	allOk &= testSpatialQueriesAndExtras();
	allOk &= testJobSystemHook();
	allOk &= testSymmetricGjkOverlaps();
	allOk &= testSphericalLimitsStayBounded();
	allOk &= testRotatingWeldKeepsRelativePose();
	allOk &= testSpatialQueryBatchMatches();
	allOk &= testSpatialQueryTreeMatchesScan();
	allOk &= testBatchedShapeQueriesMatchHost();
	allOk &= testShapeCastPairs();
	allOk &= testD6JointDissipation();
	allOk &= testAngularDrive();
	allOk &= testShapePairQuery();
	allOk &= testShapeDistanceMethods();
	allOk &= testTimeOfImpact();
	allOk &= testHullReport();
	allOk &= testDebugDrawData();
	allOk &= testExactMassProperties();
	allOk &= testCenterOfMassOffsets();
	allOk &= testSatCache();
	allOk &= testSupportShapes();
	return allOk ? 0 : 1;
}
