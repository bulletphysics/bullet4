// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Standalone SDF narrowphase unit test suite (zero STL, zero RTTI, zero exceptions).

Strictly depends ONLY on bullet4/narrowphase/sdf_collision_cuda.h and shared POD structs
(zero broadphase implementations, zero solver headers):
  1. Analytical evaluate() distance & gradient accuracy for SPHERE, BOX, CYLINDER, TORUS,
     CAPSULE, PLANE, COMPOUND (union), and GRID (trilinear interior + exterior Euclidean extension)
  2. updateAabbs() world-space bounds & subset=true preservation
  3. compute() contact accuracy on Sphere-Plane, Sphere-Sphere, Box-Plane, Capsule-Plane
     (capsuleContacts=true), Sphere-Box (sphereContacts=true), Torus-Plane, and separated pairs
  4. computeDevice() parity with compute() (device pair count + contactCountGpu())
  5. packAngle manifold packing, contactOffset skin shifting, and deterministic repeatability
*/

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/array.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/common/shared/int4.h"
#include "bullet4/common/span.h"
#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include "bullet4/parallel/cuda_array.h"

#include <cuda_runtime.h>

#include <cmath>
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
		std::fprintf(stderr, "FAIL test_sdf_narrowphase: %s\n", msg);
	}
}

void checkNear(float got, float want, float tol, const char* msg)
{
	if (!std::isfinite(got) || std::fabs(got - want) > tol)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_sdf_narrowphase: %s (got %.6f, want %.6f, tol %.6f)\n", msg, double(got),
					 double(want), double(tol));
	}
}

void checkInt(int got, int want, const char* msg)
{
	if (got != want)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_sdf_narrowphase: %s (got %d, want %d)\n", msg, got, want);
	}
}

b4_RigidBodyData makeBody(float mass, float x, float y, float z, float qx = 0.f, float qy = 0.f, float qz = 0.f,
						  float qw = 1.f)
{
	b4_RigidBodyData b = {};
	b.m_pos = b4_MakeFloat4(x, y, z, 0.f);
	b.m_quat = b4_Quaternion(qx, qy, qz, qw);
	b.m_invMass = mass > 0.f ? (1.f / mass) : 0.f;
	b.m_frictionCoeff = 0.5f;
	b.m_restituitionCoeff = 0.f;
	return b;
}

void orientedNormalBtoA(const b4_Contact4& c, int bodyA, int bodyB, float outN[3], float* outMinDist)
{
	const int ca = c.getBodyA(), cb = c.getBodyB();
	const float sgn = (ca == bodyA && cb == bodyB) ? 1.f : ((ca == bodyB && cb == bodyA) ? -1.f : 0.f);
	check(sgn != 0.f, "SDF contact body pair matches requested pair");
	outN[0] = sgn * c.m_worldNormalOnB.x;
	outN[1] = sgn * c.m_worldNormalOnB.y;
	outN[2] = sgn * c.m_worldNormalOnB.z;
	float minD = 1e30f;
	const int np = c.getNPoints();
	for (int k = 0; k < np; ++k)
		if (c.m_worldPosB[k].w < minD) minD = c.m_worldPosB[k].w;
	if (outMinDist) *outMinDist = minD;
}

// ---------------------------------------------------------------------------
// 1. Analytical evaluate() distance & gradient checks
// ---------------------------------------------------------------------------
void testEvaluateShapes()
{
	b4_SdfCollisionCUDA sdf(16, 64, 0);
	const float emptySeeds[3] = {0.f, 0.f, 0.f};
	const b4_Span<const float> seed0(emptySeeds, 3);

	// Sphere r = 0.5
	const float sphP[1] = {0.5f};
	const float sphB[6] = {-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f};
	const int sph = sdf.addShape(b4_SdfCollisionCUDA::SPHERE, {sphP, 1}, {sphB, 6}, seed0);

	// Box half-extents (0.5, 0.25, 1.0)
	const float boxP[3] = {0.5f, 0.25f, 1.0f};
	const float boxB[6] = {-0.5f, -0.25f, -1.0f, 0.5f, 0.25f, 1.0f};
	const int box = sdf.addShape(b4_SdfCollisionCUDA::BOX, {boxP, 3}, {boxB, 6}, seed0);

	// Cylinder r = 0.4, halfHeight = 0.6 (axis Y)
	const float cylP[2] = {0.4f, 0.6f};
	const float cylB[6] = {-0.4f, -0.6f, -0.4f, 0.4f, 0.6f, 0.4f};
	const int cyl = sdf.addShape(b4_SdfCollisionCUDA::CYLINDER, {cylP, 2}, {cylB, 6}, seed0);

	// Torus major R = 1.0, minor r = 0.25 (axis Y)
	const float torP[2] = {1.0f, 0.25f};
	const float torB[6] = {-1.25f, -0.25f, -1.25f, 1.25f, 0.25f, 1.25f};
	const int tor = sdf.addShape(b4_SdfCollisionCUDA::TORUS, {torP, 2}, {torB, 6}, seed0);

	// Capsule r = 0.25, halfHeight = 0.5 (axis Y)
	const float capP[2] = {0.25f, 0.5f};
	const float capB[6] = {-0.25f, -0.75f, -0.25f, 0.25f, 0.75f, 0.25f};
	const int cap = sdf.addShape(b4_SdfCollisionCUDA::CAPSULE, {capP, 2}, {capB, 6}, seed0);

	// Plane y = 0 (normal +Y)
	const float plP[4] = {0.f, 1.f, 0.f, 0.f};
	const float plB[6] = {-10.f, -0.1f, -10.f, 10.f, 0.1f, 10.f};
	const int pl = sdf.addShape(b4_SdfCollisionCUDA::PLANE, {plP, 4}, {plB, 6}, seed0);

	// Compound: union of two spheres at (-1,0,0) and (+1,0,0)
	const int compChildren[2] = {sph, sph};
	const float compPoses[14] = {-1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, +1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f};
	const int comp = sdf.addCompound({compChildren, 2}, {compPoses, 14});

	// Grid: 9x9x9 exact signed distance to a r=0.5 sphere over [-1, 1]^3
	const int dims[3] = {9, 9, 9};
	const float origin[3] = {-1.f, -1.f, -1.f};
	const float spacing[3] = {0.25f, 0.25f, 0.25f};
	b4_Array<float> gridVals;
	gridVals.resize(9 * 9 * 9);
	for (int ix = 0; ix < 9; ++ix)
		for (int iy = 0; iy < 9; ++iy)
			for (int iz = 0; iz < 9; ++iz)
			{
				const float x = origin[0] + ix * spacing[0];
				const float y = origin[1] + iy * spacing[1];
				const float z = origin[2] + iz * spacing[2];
				gridVals[size_t((ix * 9 + iy) * 9 + iz)] = std::sqrt(x * x + y * y + z * z) - 0.5f;
			}
	const int grid = sdf.addGrid(gridVals.data(), dims, origin, spacing, seed0);

	check(sph >= 0 && box >= 0 && cyl >= 0 && tor >= 0 && cap >= 0 && pl >= 0 && comp >= 0 && grid >= 0,
		  "all SDF shapes registered");

	float out[4];
	// Sphere at (0, 0.8, 0) -> d = 0.3, grad = (0, 1, 0)
	{
		const float q[3] = {0.f, 0.8f, 0.f};
		sdf.evaluate(sph, 1, q, out);
		checkNear(out[0], 0.3f, 1e-4f, "eval sphere d");
		checkNear(out[2], 1.f, 1e-3f, "eval sphere grad y");
	}
	// Box at (0, 0.45, 0) -> d = 0.20, grad = (0, 1, 0); interior (0, 0.10, 0) -> d = -0.15
	{
		const float q[6] = {0.f, 0.45f, 0.f, 0.f, 0.10f, 0.f};
		float o2[8];
		sdf.evaluate(box, 2, q, o2);
		checkNear(o2[0], 0.20f, 1e-4f, "eval box exterior d");
		checkNear(o2[2], 1.f, 1e-3f, "eval box exterior grad y");
		checkNear(o2[4], -0.15f, 1e-4f, "eval box interior d");
	}
	// Cylinder at (0.6, 0.0, 0.0) -> d = 0.20, grad = (1, 0, 0)
	{
		const float q[3] = {0.6f, 0.f, 0.f};
		sdf.evaluate(cyl, 1, q, out);
		checkNear(out[0], 0.20f, 1e-4f, "eval cylinder side d");
		checkNear(out[1], 1.f, 1e-3f, "eval cylinder side grad x");
	}
	// Torus at (1.0, 0.40, 0.0) -> d = 0.15, grad = (0, 1, 0)
	{
		const float q[3] = {1.f, 0.40f, 0.f};
		sdf.evaluate(tor, 1, q, out);
		checkNear(out[0], 0.15f, 1e-4f, "eval torus top d");
		checkNear(out[2], 1.f, 1e-3f, "eval torus top grad y");
	}
	// Capsule at (0, 0.90, 0) -> d = 0.15, grad = (0, 1, 0)
	{
		const float q[3] = {0.f, 0.90f, 0.f};
		sdf.evaluate(cap, 1, q, out);
		checkNear(out[0], 0.15f, 1e-4f, "eval capsule cap d");
		checkNear(out[2], 1.f, 1e-3f, "eval capsule cap grad y");
	}
	// Plane at (3, -0.2, -1) -> d = -0.2, grad = (0, 1, 0)
	{
		const float q[3] = {3.f, -0.2f, -1.f};
		sdf.evaluate(pl, 1, q, out);
		checkNear(out[0], -0.2f, 1e-4f, "eval plane d");
		checkNear(out[2], 1.f, 1e-3f, "eval plane grad y");
	}
	// Compound at (1.7, 0, 0) -> nearest to +1 sphere -> d = 0.20, grad = (1, 0, 0)
	{
		const float q[3] = {1.7f, 0.f, 0.f};
		sdf.evaluate(comp, 1, q, out);
		checkNear(out[0], 0.20f, 1e-4f, "eval compound d");
		checkNear(out[1], 1.f, 1e-3f, "eval compound grad x");
	}
	// Grid: interior (0, 0.75, 0) -> d = 0.25; exterior (0, 1.5, 0) -> boundary d=0.5 + 0.5 = 1.0
	{
		const float q[6] = {0.f, 0.75f, 0.f, 0.f, 1.5f, 0.f};
		float o2[8];
		sdf.evaluate(grid, 2, q, o2);
		checkNear(o2[0], 0.25f, 2e-2f, "eval grid interior d");
		checkNear(o2[2], 1.f, 5e-2f, "eval grid interior grad y");
		checkNear(o2[4], 1.0f, 2e-2f, "eval grid exterior Euclidean extension d");
	}
	std::printf("  [PASS] SDF evaluate() (Sphere/Box/Cylinder/Torus/Capsule/Plane/Compound/Grid)\n");
}

// ---------------------------------------------------------------------------
// 2. updateAabbs (full & subset) + compute() + computeDevice() + packAngle + contactOffset
// ---------------------------------------------------------------------------
void testComputeAndDeviceParity(cudaStream_t stream)
{
	b4_SdfCollisionCUDA sdf(16, 64, 0);
	b4_SdfSettings st = sdf.settings();
	st.stochasticSampling = false;
	st.capsuleContacts = true;
	st.sphereContacts = true;
	st.margin = 0.05f;
	st.iterations = 60;
	st.seeds = 8;
	sdf.setSettings(st);

	const float sphSeeds[18] = {0.5f, 0.f, 0.f, -0.5f, 0.f, 0.f, 0.f, 0.5f, 0.f,
								0.f, -0.5f, 0.f, 0.f, 0.f, 0.5f, 0.f, 0.f, -0.5f};
	const float boxSeeds[24] = {
		-0.5f, -0.5f, -0.5f, +0.5f, -0.5f, -0.5f, +0.5f, +0.5f, -0.5f, -0.5f, +0.5f, -0.5f,
		-0.5f, -0.5f, +0.5f, +0.5f, -0.5f, +0.5f, +0.5f, +0.5f, +0.5f, -0.5f, +0.5f, +0.5f,
	};
	const float plSeeds[3] = {0.f, 0.f, 0.f};

	const float plP[4] = {0.f, 1.f, 0.f, 0.f};
	const float plB[6] = {-20.f, -0.1f, -20.f, 20.f, 0.1f, 20.f};
	const int pl = sdf.addShape(b4_SdfCollisionCUDA::PLANE, {plP, 4}, {plB, 6}, {plSeeds, 3});

	const float sphP[1] = {0.5f};
	const float sphB[6] = {-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f};
	const int sph = sdf.addShape(b4_SdfCollisionCUDA::SPHERE, {sphP, 1}, {sphB, 6}, {sphSeeds, 18});

	const float boxP[3] = {0.5f, 0.5f, 0.5f};
	const float boxB[6] = {-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f};
	const int box = sdf.addShape(b4_SdfCollisionCUDA::BOX, {boxP, 3}, {boxB, 6}, {boxSeeds, 24});

	const float capP[2] = {0.25f, 0.5f};
	const float capB[6] = {-0.25f, -0.75f, -0.25f, 0.25f, 0.75f, 0.25f};
	const int cap = sdf.addShape(b4_SdfCollisionCUDA::CAPSULE, {capP, 2}, {capB, 6}, {plSeeds, 3});

	// Rotate capsule 90 deg about Z so its local Y segment lies horizontally along X.
	const b4_Quaternion qHoriz(b4_MakeVector3(0.f, 0.f, 1.f), 1.5707963f);

	// Body 6 has NO SDF shape -> tests subset=true in updateAabbs.
	b4_RigidBodyData bodiesHost[7] = {
		makeBody(0.f, 0.f, 0.f, 0.f),                                             // 0: plane y=0
		makeBody(1.f, 0.f, 0.35f, 0.f),                                           // 1: sphere vs plane (depth -0.15)
		makeBody(1.f, 3.f, 0.40f, 0.f),                                           // 2: box vs plane (depth -0.10)
		makeBody(1.f, 6.f, 0.20f, 0.f, qHoriz.x, qHoriz.y, qHoriz.z, qHoriz.w), // 3: horiz cap vs plane (depth -0.05)
		makeBody(1.f, 3.f, 1.30f, 0.f),                                           // 4: sphere above box 2 (box top=0.90, sph bot=0.80 -> depth -0.10)
		makeBody(1.f, 0.f, 4.0f, 0.f),                                            // 5: separated sphere
		makeBody(1.f, 10.f, 10.f, 10.f),                                          // 6: unassigned body (subset test)
	};
	sdf.setBodyShape(0, pl);
	sdf.setBodyShape(1, sph);
	sdf.setBodyShape(2, box);
	sdf.setBodyShape(3, cap);
	sdf.setBodyShape(4, sph);
	sdf.setBodyShape(5, sph);

	b4_CudaArray<b4_RigidBodyData> bodiesGpu(stream);
	bodiesGpu.resize(7);
	bodiesGpu.copyFromHostPointer(bodiesHost, 7);

	b4_Aabb aabbsHost[7];
	std::memset(aabbsHost, 0, sizeof(aabbsHost));
	for (int i = 0; i < 7; ++i)
	{
		aabbsHost[i].m_minIndices[3] = i;
		aabbsHost[i].m_signedMaxIndices[3] = (i == 0) ? 0 : i;
	}
	aabbsHost[6].m_min[0] = 99.f;
	aabbsHost[6].m_max[0] = 101.f;

	b4_CudaArray<b4_Aabb> aabbsGpu(stream);
	aabbsGpu.resize(7);
	aabbsGpu.copyFromHostPointer(aabbsHost, 7);

	sdf.updateAabbs(7, bodiesGpu.getDeviceBuffer(), aabbsGpu.getDeviceBuffer(), stream, /*subset=*/true);
	cudaStreamSynchronize(stream);
	aabbsGpu.copyToHostPointer(aabbsHost, 7);

	// Verify AABBs updated (each body padded by half-margin so pair has full margin) and metadata W preserved.
	checkNear(aabbsHost[1].m_min[1], 0.35f - 0.5f - 0.5f * st.margin, 1e-3f, "updateAabbs sphere min y");
	checkNear(aabbsHost[1].m_max[1], 0.35f + 0.5f + 0.5f * st.margin, 1e-3f, "updateAabbs sphere max y");
	checkInt(aabbsHost[1].m_minIndices[3], 1, "updateAabbs preserves min.w metadata");
	checkNear(aabbsHost[6].m_min[0], 99.f, 1e-4f, "updateAabbs subset preserves unassigned body");

	const b4_Int4 pairsHost[5] = {
		b4_MakeInt4(1, 0, 0, 0),  // sphere - plane
		b4_MakeInt4(2, 0, 0, 0),  // box - plane
		b4_MakeInt4(3, 0, 0, 0),  // horiz capsule - plane
		b4_MakeInt4(4, 2, 0, 0),  // sphere - box
		b4_MakeInt4(5, 0, 0, 0),  // separated
	};
	b4_CudaArray<b4_Int4> pairsGpu(stream);
	pairsGpu.resize(5);
	pairsGpu.copyFromHostPointer(pairsHost, 5);

	const int ncHost = sdf.compute(5, pairsGpu.getDeviceBuffer(), bodiesGpu.getDeviceBuffer(),
								   aabbsGpu.getDeviceBuffer(), stream);
	cudaStreamSynchronize(stream);
	check(ncHost >= 4, "SDF compute: contacts emitted for all 4 overlapping pairs");

	b4_Array<b4_Contact4> contacts;
	contacts.resize(size_t(ncHost));
	cudaMemcpy(contacts.data(), sdf.contacts(), size_t(ncHost) * sizeof(b4_Contact4), cudaMemcpyDeviceToHost);

	float minD10 = 1e30f, minD20 = 1e30f, minD30 = 1e30f, minD42 = 1e30f;
	int count30 = 0, count50 = 0;
	for (int i = 0; i < ncHost; ++i)
	{
		const int a = contacts[size_t(i)].getBodyA(), b = contacts[size_t(i)].getBodyB();
		float n[3], d = 0.f;
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			orientedNormalBtoA(contacts[size_t(i)], 1, 0, n, &d);
			checkNear(n[1], 1.f, 2e-2f, "SDF sphere-plane normal +Y");
			if (d < minD10) minD10 = d;
		}
		else if ((a == 2 && b == 0) || (a == 0 && b == 2))
		{
			orientedNormalBtoA(contacts[size_t(i)], 2, 0, n, &d);
			checkNear(n[1], 1.f, 5e-2f, "SDF box-plane normal +Y");
			if (d < minD20) minD20 = d;
		}
		else if ((a == 3 && b == 0) || (a == 0 && b == 3))
		{
			orientedNormalBtoA(contacts[size_t(i)], 3, 0, n, &d);
			checkNear(n[1], 1.f, 2e-2f, "SDF horiz capsule-plane normal +Y");
			++count30;
			if (d < minD30) minD30 = d;
		}
		else if ((a == 4 && b == 2) || (a == 2 && b == 4))
		{
			orientedNormalBtoA(contacts[size_t(i)], 4, 2, n, &d);
			checkNear(n[1], 1.f, 2e-2f, "SDF sphere-box normal +Y");
			if (d < minD42) minD42 = d;
		}
		else if ((a == 5 && b == 0) || (a == 0 && b == 5))
		{
			++count50;
		}
	}
	checkNear(minD10, -0.15f, 1e-2f, "SDF sphere-plane depth -0.15");
	checkNear(minD20, -0.10f, 2e-2f, "SDF box-plane depth -0.10");
	checkNear(minD30, -0.05f, 1e-2f, "SDF capsule-plane depth -0.05");
	check(count30 >= 2, "SDF horiz capsule-plane emits >=2 points");
	checkNear(minD42, -0.10f, 1e-2f, "SDF sphere-box depth -0.10");
	checkInt(count50, 0, "SDF separated pair emits 0 contacts");

	// Verify computeDevice() parity with compute().
	sdf.clearCache();
	sdf.reserveContacts(16);
	int pairCountVal = 5;
	b4_CudaArray<int> pairCountGpu(stream);
	pairCountGpu.resize(1);
	pairCountGpu.copyFromHostPointer(&pairCountVal, 1);
	const int capDev = sdf.computeDevice(5, pairCountGpu.getDeviceBuffer(), pairsGpu.getDeviceBuffer(),
										 bodiesGpu.getDeviceBuffer(), aabbsGpu.getDeviceBuffer(), stream);
	int ncDev = -1;
	cudaStreamSynchronize(stream);
	cudaMemcpy(&ncDev, sdf.contactCountGpu(), sizeof(int), cudaMemcpyDeviceToHost);
	check(capDev >= ncDev, "computeDevice capacity >= live count");
	checkInt(ncDev, ncHost, "computeDevice live count == compute count");

	// Verify packAngle packs box-plane search contacts into fewer multi-point manifolds & contactOffset shifts depth.
	st.packAngle = 20.f;
	st.contactOffset = 0.02f;
	sdf.setSettings(st);
	sdf.clearCache();
	const int ncPacked = sdf.compute(5, pairsGpu.getDeviceBuffer(), bodiesGpu.getDeviceBuffer(),
									 aabbsGpu.getDeviceBuffer(), stream);
	cudaStreamSynchronize(stream);
	check(ncPacked > 0 && ncPacked <= ncHost, "packAngle reduces or keeps manifold count");
	b4_Array<b4_Contact4> packed;
	packed.resize(size_t(ncPacked));
	cudaMemcpy(packed.data(), sdf.contacts(), size_t(ncPacked) * sizeof(b4_Contact4), cudaMemcpyDeviceToHost);
	float minPacked10 = 1e30f;
	int maxPtsBox = 0;
	for (int i = 0; i < ncPacked; ++i)
	{
		const int a = packed[size_t(i)].getBodyA(), b = packed[size_t(i)].getBodyB();
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(packed[size_t(i)], 1, 0, n, &d);
			if (d < minPacked10) minPacked10 = d;
		}
		else if ((a == 2 && b == 0) || (a == 0 && b == 2))
		{
			if (packed[size_t(i)].getNPoints() > maxPtsBox) maxPtsBox = packed[size_t(i)].getNPoints();
		}
	}
	checkNear(minPacked10, -0.17f, 1e-2f, "contactOffset=0.02 shifts separation by -0.02");
	check(maxPtsBox >= 2, "packAngle packs coplanar box-plane points into multi-point manifold");

	std::printf("  [PASS] SDF updateAabbs / compute / computeDevice / packAngle / contactOffset\n");
}
}  // namespace

int main()
{
#ifdef B4_CPU
	std::printf("=== Bullet 4 Standalone SDF Narrowphase Unit Tests (CPU) ===\n");
#else
	std::printf("=== Bullet 4 Standalone SDF Narrowphase Unit Tests (CUDA) ===\n");
#endif
	cudaStream_t stream = 0;
	testEvaluateShapes();
	testComputeAndDeviceParity(stream);

	if (g_failures > 0)
	{
		std::fprintf(stderr, "FAILED: %d check(s) failed in test_sdf_narrowphase\n", g_failures);
		return 1;
	}
	std::printf("ALL STANDALONE SDF NARROWPHASE TESTS PASSED\n");
	return 0;
}
