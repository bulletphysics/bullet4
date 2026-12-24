// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Pipeline-level broadphase parity & integration test (zero STL, zero RTTI, zero exceptions).

Verifies that SAP, LBVH, and (on B4_CPU) DBVH produce consistent physics inside b4_GpuRigidBodyPipelineCUDA:
  1. 3x4x3 dynamic box stack settling on a static floor: finite poses, no tunneling, contact & pose parity
  2. Mid-simulation dynamic body spawn (dropping a heavy sphere onto the settled stack)
  3. Raycast picking (startPick / dragPick / stopPick) working through the broadphase AABB buffers
  4. CPU bitwise repeatability across independent DBVH runs
*/

#ifdef B4_CPU
#include "bullet4/broadphase/dynamic_bvh_broadphase.h"
#endif
#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/common/array.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace
{
int g_failures = 0;

void check(bool cond, const char* msg)
{
	if (!cond)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_broadphase_pipeline: %s\n", msg);
	}
}

struct SimResult
{
	b4_Array<float> pos;  // 3 * numBodies
	int numBodies = 0;
	int numContacts = 0;
	float sphereY = 0.f;
	float pickDist = -1.f;
};

b4_GpuBroadphaseInterfaceCUDA* createBp(int kind, cudaStream_t stream)
{
	if (kind == 0) return new b4_GpuSapBroadphaseCUDA(stream);
	if (kind == 1) return new b4_GpuParallelLinearBvhBroadphaseCUDA(stream);
#ifdef B4_CPU
	if (kind == 2) return new b4_DynamicBvhBroadphase(stream);
#endif
	return nullptr;
}

SimResult runStackScenario(int bpKind, bool testPickAndSpawn)
{
	SimResult res;
	cudaStream_t stream = nullptr;
	cudaStreamCreate(&stream);

	b4_Config cfg;
	cfg.m_maxConvexBodies = 128;
	cfg.m_maxConvexShapes = 32;
	cfg.m_maxBroadphasePairs = 4096;
	cfg.m_maxContactCapacity = 4096;

	b4_GpuBroadphaseInterfaceCUDA* bp = createBp(bpKind, stream);
	b4_GpuNarrowPhaseCUDA* np = new b4_GpuNarrowPhaseCUDA(cfg, stream);
	b4_GpuRigidBodyPipelineCUDA* pipeline = new b4_GpuRigidBodyPipelineCUDA(np, bp, cfg, stream);
	pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
	const float gravity[3] = {0.f, -9.81f, 0.f};
	pipeline->setGravity(gravity);
	{
		auto o = pipeline->getPgsContactSolver()->getOptions();
		o.substeps = 4;
		o.pushIterations = 1;
		o.relaxIterations = 1;
		pipeline->getPgsContactSolver()->setOptions(o);
	}

	auto regBox = [&](float hx, float hy, float hz) {
		const float verts[8 * 4] = {
			-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
			-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0,
		};
		const float sc[4] = {1, 1, 1, 1};
		return np->registerConvexHullShape(verts, 4 * sizeof(float), 8, sc);
	};

	const int floorShape = regBox(25.f, 1.f, 25.f);
	const int boxShape = regBox(0.5f, 0.5f, 0.5f);
	const int sphereShape = np->registerSphereShape(0.8f);
	const float idQ[4] = {0, 0, 0, 1};

	const float floorP[4] = {0.f, -1.f, 0.f, 0.f};
	const int groundBody = pipeline->registerPhysicsInstance(0.f, floorP, idQ, floorShape, 0, false);

	const int nx = 3, ny = 4, nz = 3;
	for (int y = 0; y < ny; ++y)
	{
		for (int x = 0; x < nx; ++x)
		{
			for (int z = 0; z < nz; ++z)
			{
				const float p[4] = {(float(x) - 1.f) * 1.1f, 0.5f + float(y) * 1.02f, (float(z) - 1.f) * 1.1f, 0.f};
				pipeline->registerPhysicsInstance(1.f, p, idQ, boxShape, 0, false);
			}
		}
	}
	np->writeAllBodiesToGpu();
	bp->writeAabbsToGpu();
	pipeline->writeAllInstancesToGpu();

	for (int s = 0; s < 60; ++s) pipeline->stepSimulation(1.f / 60.f);

	cudaStreamSynchronize(stream);
	np->readbackAllBodiesToCpu();
	res.numBodies = 1 + nx * ny * nz;
	res.numContacts = np->getNumContactsGpu();
	res.pos.resizeNoInit(size_t(3 * res.numBodies));
	const b4_RigidBodyData* bodies = np->getBodiesCpu();
	for (int i = 0; i < res.numBodies; ++i)
	{
		res.pos[size_t(3 * i + 0)] = bodies[i].m_pos.x;
		res.pos[size_t(3 * i + 1)] = bodies[i].m_pos.y;
		res.pos[size_t(3 * i + 2)] = bodies[i].m_pos.z;
		check(std::isfinite(bodies[i].m_pos.x) && std::isfinite(bodies[i].m_pos.y) && std::isfinite(bodies[i].m_pos.z),
			  "body position finite");
		if (i > 0) check(bodies[i].m_pos.y > 0.35f, "box did not tunnel through floor");
	}
	check(res.numContacts >= 20, "box stack has resting contacts");

	if (testPickAndSpawn)
	{
		// Raycast pick straight down onto center column of the stack
		const float ro[3] = {0.f, 12.f, 0.f};
		const float rd[3] = {0.f, -1.f, 0.f};
		res.pickDist = pipeline->startPick(ro, rd, 100.f, groundBody);
		check(res.pickDist > 0.f && res.pickDist < 12.f, "startPick hit dynamic box stack");
		const float dragRo[3] = {0.5f, 12.f, 0.f};
		pipeline->dragPick(dragRo, rd, res.pickDist);
		pipeline->stepSimulation(1.f / 60.f);
		pipeline->stopPick();

		// Mid-simulation dynamic body spawn (drop heavy sphere onto stack)
		cudaStreamSynchronize(stream);
		np->readbackAllBodiesToCpu();
		const float sp[4] = {0.f, 6.5f, 0.f, 0.f};
		const int sphereBody = pipeline->registerPhysicsInstance(15.f, sp, idQ, sphereShape, 0, false);
		np->writeAllBodiesToGpu();
		bp->writeAabbsToGpu();
		pipeline->writeAllInstancesToGpu();

		for (int s = 0; s < 45; ++s) pipeline->stepSimulation(1.f / 60.f);
		cudaStreamSynchronize(stream);
		np->readbackAllBodiesToCpu();
		const auto& sb = np->getBodiesCpu()[sphereBody];
		res.sphereY = sb.m_pos.y;
		check(std::isfinite(res.sphereY) && res.sphereY < 5.5f && res.sphereY > 0.5f,
			  "mid-sim spawned sphere fell and collided with stack");
	}

	delete pipeline;
	delete np;
	delete bp;
	cudaStreamDestroy(stream);
	return res;
}

}  // namespace

int main()
{
	const SimResult sap = runStackScenario(0, true);
	const SimResult lbvh = runStackScenario(1, true);

	auto comparePose = [](const SimResult& a, const SimResult& b, const char* label) {
		check(a.numBodies == b.numBodies, "body count match");
		double sumDist = 0.0;
		for (int i = 0; i < a.numBodies; ++i)
		{
			const double dx = a.pos[size_t(3 * i + 0)] - b.pos[size_t(3 * i + 0)];
			const double dy = a.pos[size_t(3 * i + 1)] - b.pos[size_t(3 * i + 1)];
			const double dz = a.pos[size_t(3 * i + 2)] - b.pos[size_t(3 * i + 2)];
			sumDist += std::sqrt(dx * dx + dy * dy + dz * dz);
		}
		const double meanDist = sumDist / double(a.numBodies);
		if (meanDist > 0.05)
		{
			++g_failures;
			std::fprintf(stderr, "FAIL test_broadphase_pipeline [%s]: mean pose drift %.4f m (> 0.05 m)\n", label,
						 meanDist);
		}
	};

	comparePose(sap, lbvh, "SAP vs LBVH");

#ifdef B4_CPU
	const SimResult dbvh1 = runStackScenario(2, true);
	const SimResult dbvh2 = runStackScenario(2, true);
	comparePose(sap, dbvh1, "SAP vs DBVH");

	// Bitwise repeatability across two independent DBVH pipeline runs.
	check(dbvh1.numContacts == dbvh2.numContacts, "DBVH pipeline repeatable contact count");
	bool bitEqual = (dbvh1.pos.size() == dbvh2.pos.size());
	for (size_t i = 0; bitEqual && i < dbvh1.pos.size(); ++i)
	{
		uint32_t u1 = 0, u2 = 0;
		std::memcpy(&u1, &dbvh1.pos[i], sizeof(uint32_t));
		std::memcpy(&u2, &dbvh2.pos[i], sizeof(uint32_t));
		if (u1 != u2) bitEqual = false;
	}
	check(bitEqual, "DBVH pipeline bitwise repeatability");
#endif

	if (g_failures > 0)
	{
		std::fprintf(stderr, "test_broadphase_pipeline FAILED (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("ALL BROADPHASE PIPELINE TESTS PASSED\n");
	return 0;
}
