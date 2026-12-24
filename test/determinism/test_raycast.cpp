// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Batched ray cast rules, on the backend this builds for (CPU or CUDA), for both methods (the fused BVH walk and Bullet
3's pair pipeline), which must agree exactly:
	* sensors are hit by default and skipped with B4_QUERY_FLAG_SKIP_SENSORS;
	* disabled bodies are never hit;
	* the collision mask against a body's group, the environment of a ray against a body's (-1 shared), the ignored
	  body (the filter's and each hit's m_hitResult2), per ray and for the batch;
	* an any-hit ray reports a hit when the closest-hit ray does;
	* after a step, a body that moved further than its AABB's margin is hit where it is now (refreshQueryAabbs: a step
	  computes the AABBs before it moves the bodies).
Rays go straight down from z = 10 onto a floor (top at z = 0) through one body each.
*/
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/raycast_info.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace
{
int g_failures = 0;

void check(bool ok, const char* what, int method, double got, double want)
{
	if (!ok)
	{
		++g_failures;
		std::printf("FAIL [%s] %s: got %.4f, want %.4f\n", method == B4_RAYCAST_METHOD_FUSED ? "fused" : "legacy",
					what, got, want);
	}
}

struct World
{
	cudaStream_t stream = nullptr;
	b4_GpuSapBroadphaseCUDA* bp = nullptr;
	b4_GpuNarrowPhaseCUDA* np = nullptr;
	b4_GpuRigidBodyPipelineCUDA* pipeline = nullptr;
	~World()
	{
		delete pipeline;
		delete np;
		delete bp;
		if (stream)
			cudaStreamDestroy(stream);
	}
};

const float kXs[6] = {0.f, 2.f, 4.f, 6.f, 8.f, 10.f};  //	the rays' columns

//	The top (z) a ray at column x should report under the expectations, given as body heights below.
struct Ray
{
	float x;
	b4_QueryFilter filter;
	float wantZ;  //	the hit's height (0: the floor)
	const char* what;
};
}  // namespace

int main()
{
	World w;
	b4_Config cfg;
	cfg.m_maxConvexBodies = 64;
	cfg.m_maxConvexShapes = 64;
	cudaStreamCreate(&w.stream);
	w.bp = new b4_GpuSapBroadphaseCUDA(w.stream);
	w.np = new b4_GpuNarrowPhaseCUDA(cfg, w.stream);
	w.pipeline = new b4_GpuRigidBodyPipelineCUDA(w.np, w.bp, cfg, w.stream);

	const float cube[8][4] = {{-1, -1, -1, 0}, {1, -1, -1, 0}, {1, 1, -1, 0}, {-1, 1, -1, 0},
							  {-1, -1, 1, 0},  {1, -1, 1, 0},  {1, 1, 1, 0},  {-1, 1, 1, 0}};
	const float floorScale[4] = {50.f, 50.f, 0.5f, 1.f}, boxScale[4] = {0.4f, 0.4f, 0.5f, 1.f};
	const int floorShape = w.np->registerConvexHullShape(&cube[0][0], sizeof(cube[0]), 8, floorScale);
	const int boxShape = w.np->registerConvexHullShape(&cube[0][0], sizeof(cube[0]), 8, boxScale);
	const int ballShape = w.np->registerSphereShape(0.5f);
	const float identity[4] = {0.f, 0.f, 0.f, 1.f};
	auto add = [&](float mass, float x, float z, int shape) {
		const float p[4] = {x, 0.f, z, 0.f};
		return w.pipeline->registerPhysicsInstance(mass, p, identity, shape, 0, false);
	};
	const int floor = add(0.f, 0.f, -0.5f, floorShape);   //	top at z = 0
	const int sensor = add(1.f, kXs[0], 5.f, ballShape);  //	top at 5.5, over
	const int box = add(1.f, kXs[0], 3.f, boxShape);      //	a box (top at 3.5)
	const int disabled = add(1.f, kXs[1], 3.f, boxShape);
	const int group2 = add(1.f, kXs[2], 3.f, boxShape);
	const int env1 = add(1.f, kXs[3], 3.f, boxShape);
	const int env2 = add(1.f, kXs[4], 3.f, boxShape);
	const int plain = add(1.f, kXs[5], 3.f, boxShape);
	const int mover = add(1.f, 20.f, 3.f, boxShape);  //	60 m/s along x: 1 m in a step
	w.np->getInternalData()->m_bodyBufferCPU->at(mover).m_linVel = b4_MakeVector3(60.f, 0.f, 0.f);
	const float noGravity[3] = {0.f, 0.f, 0.f};
	w.pipeline->setGravity(noGravity);
	w.np->writeAllBodiesToGpu();
	w.bp->writeAabbsToGpu();
	w.pipeline->setBodySensor(sensor, true);
	w.pipeline->setBodyEnabled(disabled, false);
	w.pipeline->setBodyCollisionFilter(group2, 2u, 0xFFFFFFFFu);
	w.pipeline->setBodyEnvironment(env1, 1);
	w.pipeline->setBodyEnvironment(env2, 2);
	(void)floor;
	(void)box;
	(void)plain;

	b4_QueryFilter all = b4_DefaultQueryFilter();
	b4_QueryFilter noSensors = all;
	noSensors.m_flags = B4_QUERY_FLAG_SKIP_SENSORS;
	b4_QueryFilter mask1 = all;
	mask1.m_collisionMask = 1u;
	b4_QueryFilter inEnv1 = all;
	inEnv1.m_envId = 1;
	b4_QueryFilter ignorePlain = all;
	ignorePlain.m_ignoreBody = plain;
	const Ray rays[] = {
		{kXs[0], all, 5.5f, "a sensor is hit by default"},
		{kXs[0], noSensors, 3.5f, "SKIP_SENSORS goes through the sensor"},
		{kXs[1], all, 0.f, "a disabled body is not hit"},
		{kXs[2], all, 3.5f, "a body in group 2, mask all"},
		{kXs[2], mask1, 0.f, "a body in group 2, mask 1"},
		{kXs[3], all, 3.5f, "env 1's body, from any env"},
		{kXs[3], inEnv1, 3.5f, "env 1's body, from env 1"},
		{kXs[4], inEnv1, 0.f, "env 2's body, from env 1"},
		{kXs[5], ignorePlain, 0.f, "the filter's ignored body"},
		{kXs[5], all, 3.5f, "a plain body"},
	};
	const int n = (int)(sizeof(rays) / sizeof(rays[0]));
	b4_QueryFilter filters[n];
	b4_AlignedObjectArray<b4_RayInfo> infos;
	b4_AlignedObjectArray<b4_RayHit> hits;
	infos.resize(n);
	hits.resize(n);
	for (int i = 0; i < n; ++i)
	{
		infos[i].m_from = b4_MakeVector3(rays[i].x, 0.f, 10.f);
		infos[i].m_to = b4_MakeVector3(rays[i].x, 0.f, -1.f);
		filters[i] = rays[i].filter;
	}

	b4_RayHit first[n];
	for (int method : {(int)B4_RAYCAST_METHOD_FUSED, (int)B4_RAYCAST_METHOD_LEGACY})
	{
		for (int anyHit = 0; anyHit <= 1; ++anyHit)
		{
			for (int i = 0; i < n; ++i)
			{
				std::memset(&hits[i], 0, sizeof(b4_RayHit));
				hits[i].m_hitFraction = 1.f;
				hits[i].m_hitBody = -1;
				hits[i].m_hitResult1 = -1;
				hits[i].m_hitResult2 = -1;
			}
			b4_RayCastOptions o;
			o.m_filters = filters;
			o.m_method = method;
			o.m_anyHit = anyHit;
			w.pipeline->castRays(infos, hits, o);
			for (int i = 0; i < n; ++i)
			{
				const b4_RayHit& h = hits[i];
				const float z = 10.f - 11.f * h.m_hitFraction;
				if (anyHit)
				{
					check(h.m_hitBody >= 0, rays[i].what, method, h.m_hitBody, 0);
					continue;
				}
				check(h.m_hitBody >= 0 && std::fabs(z - rays[i].wantZ) < 1e-3f, rays[i].what, method, z, rays[i].wantZ);
				if (method == B4_RAYCAST_METHOD_FUSED)
					first[i] = h;
				else
					check(h.m_hitBody == first[i].m_hitBody && h.m_hitFraction == first[i].m_hitFraction,
						  "fused and legacy agree", method, h.m_hitFraction, first[i].m_hitFraction);
			}
		}
	}

	//	the hit's own skip body (m_hitResult2), with the batch's filter: the sensor column, skipping the sensor
	for (int i = 0; i < n; ++i)
	{
		std::memset(&hits[i], 0, sizeof(b4_RayHit));
		hits[i].m_hitFraction = 1.f;
		hits[i].m_hitBody = -1;
		hits[i].m_hitResult2 = i == 0 ? sensor : -1;
	}
	w.pipeline->castRays(infos, hits);
	check(std::fabs(10.f - 11.f * hits[0].m_hitFraction - 3.5f) < 1e-3f, "m_hitResult2 skips the sensor",
		  B4_RAYCAST_METHOD_FUSED, 10.f - 11.f * hits[0].m_hitFraction, 3.5f);

	//	a step, then rays at the mover's old and new places
	w.pipeline->stepSimulation(1.f / 60.f);
	cudaStreamSynchronize(w.stream);
	b4_AlignedObjectArray<b4_RayInfo> moved;
	b4_AlignedObjectArray<b4_RayHit> movedHits;
	moved.resize(2);
	movedHits.resize(2);
	for (int i = 0; i < 2; ++i)
	{
		const float x = i == 0 ? 20.f : 21.f;
		moved[i].m_from = b4_MakeVector3(x, 0.f, 10.f);
		moved[i].m_to = b4_MakeVector3(x, 0.f, -1.f);
		std::memset(&movedHits[i], 0, sizeof(b4_RayHit));
		movedHits[i].m_hitFraction = 1.f;
		movedHits[i].m_hitBody = -1;
		movedHits[i].m_hitResult2 = -1;
	}
	w.pipeline->castRays(moved, movedHits);
	const float zOld = 10.f - 11.f * movedHits[0].m_hitFraction, zNew = 10.f - 11.f * movedHits[1].m_hitFraction;
	check(std::fabs(zOld) < 1e-3f, "the mover's old place, after a step: the floor", B4_RAYCAST_METHOD_FUSED, zOld, 0.f);
	check(movedHits[1].m_hitBody == mover && std::fabs(zNew - 3.5f) < 2e-2f, "the mover where it is after a step",
		  B4_RAYCAST_METHOD_FUSED, zNew, 3.5f);

	if (g_failures)
	{
		std::printf("test_raycast: %d failures\n", g_failures);
		return 1;
	}
	std::printf("test_raycast: all %d rays as expected (fused and legacy, closest and any hit)\n", n);
	return 0;
}
