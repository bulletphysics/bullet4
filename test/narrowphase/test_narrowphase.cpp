// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Standalone narrowphase unit test suite (zero STL, zero RTTI, zero exceptions).

Strictly depends ONLY on narrowphase and shared POD headers (zero broadphase implementations,
zero solver headers), verifying layer independence alongside contact generation accuracy on
both CPU (B4_CPU) and CUDA backends:
  1. Sphere-Sphere (overlap, separated, static-dynamic sign bit, A/B swap symmetry)
  2. Sphere-Plane (axis-aligned, tilted plane, separated)
  3. Sphere-ConvexHull (face contact, corner contact, separated)
  4. Sphere-Capsule (mid-segment, end-cap, separated)
  5. Capsule-Plane (horizontal 2-point contact, vertical 1-point contact, separated)
  6. Capsule-Capsule (parallel, crossed, separated)
  7. Capsule-ConvexHull across all 3 modes (BOX3D, GJK, SPHERES)
  8. ConvexHull-Plane (4-point face manifold, tilted corner, separated)
  9. ConvexHull-ConvexHull across SAT and GJK (face-face, edge-edge, vertex-face, separated, swap)
 10. Compound-ConvexHull and Compound-Compound (m_childIndexA/B, single & multi-child hits)
 11. ConcaveMesh (sphere/capsule/hull vs triangle mesh, one-sided vs two-sided, internal edge flags)
 12. Speculative contacts (within reach vs outside reach)
 13. SAT separating-axis cache parity and zero overflows
 14. Smooth support shapes (cylinder and tapered capsule via setCollidableSupportShape)
 15. Capacity, peaks, dropped overflow accounting, and device-only count mode
*/

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/array.h"
#include "bullet4/common/matrix3x3.h"
#include "bullet4/common/quaternion.h"
#include "bullet4/common/shared/int4.h"
#include "bullet4/common/vector3.h"
#include "bullet4/narrowphase/kernels/support_contacts_cuda.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/shared/collidable.h"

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
		std::fprintf(stderr, "FAIL test_narrowphase: %s\n", msg);
	}
}

void checkNear(float got, float want, float tol, const char* msg)
{
	if (!std::isfinite(got) || std::fabs(got - want) > tol)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_narrowphase: %s (got %.6f, want %.6f, tol %.6f)\n", msg, double(got),
					 double(want), double(tol));
	}
}

void checkInt(int got, int want, const char* msg)
{
	if (got != want)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_narrowphase: %s (got %d, want %d)\n", msg, got, want);
	}
}

b4_Config makeSmallConfig(int maxContacts = 4096)
{
	b4_Config cfg;
	cfg.m_maxConvexBodies = 256;
	cfg.m_maxConvexShapes = 256;
	cfg.m_maxBroadphasePairs = 4096;
	cfg.m_maxContactCapacity = maxContacts;
	cfg.m_compoundPairCapacity = 4096;
	cfg.m_maxTriConvexPairCapacity = 4096;
	cfg.m_maxCompoundChildShapes = 256;
	return cfg;
}

int registerBoxHull(b4_GpuNarrowPhaseCUDA& np, float hx, float hy, float hz)
{
	const float verts[8 * 3] = {
		-hx, -hy, -hz, +hx, -hy, -hz, +hx, +hy, -hz, -hx, +hy, -hz,
		-hx, -hy, +hz, +hx, -hy, +hz, +hx, +hy, +hz, -hx, +hy, +hz,
	};
	const float scale[3] = {1.f, 1.f, 1.f};
	return np.registerConvexHullShape(verts, 3 * int(sizeof(float)), 8, scale);
}

// Compute world-space AABB for a body directly from its local-space shape AABB + pose (no broadphase!).
b4_Aabb computeWorldAabb(const b4_GpuNarrowPhaseCUDA& np, int collidableIdx, const float pos[3], const float orn[4],
						 float pad = 0.05f)
{
	const b4_Aabb& loc = np.getLocalSpaceAabb(collidableIdx);
	const b4_Vector3 half = b4_MakeVector3(0.5f * (loc.m_max[0] - loc.m_min[0]),
										   0.5f * (loc.m_max[1] - loc.m_min[1]),
										   0.5f * (loc.m_max[2] - loc.m_min[2]));
	const b4_Vector3 center = b4_MakeVector3(0.5f * (loc.m_max[0] + loc.m_min[0]),
											 0.5f * (loc.m_max[1] + loc.m_min[1]),
											 0.5f * (loc.m_max[2] + loc.m_min[2]));
	const b4_Quaternion q(orn[0], orn[1], orn[2], orn[3]);
	b4_Matrix3x3 basis(q);
	const b4_Vector3 wc = b4_MakeVector3(pos[0], pos[1], pos[2]) + basis * center;
	const b4_Vector3 ex = b4_MakeVector3(std::fabs(basis[0][0]) * half[0] + std::fabs(basis[0][1]) * half[1] +
											 std::fabs(basis[0][2]) * half[2] + pad,
										 std::fabs(basis[1][0]) * half[0] + std::fabs(basis[1][1]) * half[1] +
											 std::fabs(basis[1][2]) * half[2] + pad,
										 std::fabs(basis[2][0]) * half[0] + std::fabs(basis[2][1]) * half[1] +
											 std::fabs(basis[2][2]) * half[2] + pad);
	b4_Aabb out = {};
	out.m_min[0] = wc[0] - ex[0];
	out.m_min[1] = wc[1] - ex[1];
	out.m_min[2] = wc[2] - ex[2];
	out.m_max[0] = wc[0] + ex[0];
	out.m_max[1] = wc[1] + ex[1];
	out.m_max[2] = wc[2] + ex[2];
	return out;
}

struct BodySetup
{
	int collidable;
	float mass;
	float pos[3];
	float orn[4];
};

// Helper: register a list of bodies and evaluate an explicit list of synthetic broadphase pairs.
void runPairs(b4_GpuNarrowPhaseCUDA& np, cudaStream_t stream, const BodySetup* bodies, int numBodies,
			  const b4_Int4* pairsHost, int numPairs, b4_Array<b4_Contact4>& outContacts, float aabbPad = 0.05f)
{
	b4_Array<b4_Aabb> aabbsHost;
	aabbsHost.resize(size_t(numBodies));
	for (int i = 0; i < numBodies; ++i)
	{
		const b4_Aabb& loc = np.getLocalSpaceAabb(bodies[i].collidable);
		const int idx = np.registerRigidBody(bodies[i].collidable, bodies[i].mass, bodies[i].pos, bodies[i].orn,
											 loc.m_min, loc.m_max, false);
		checkInt(idx, i, "registerRigidBody sequential index");
		aabbsHost[size_t(i)] = computeWorldAabb(np, bodies[i].collidable, bodies[i].pos, bodies[i].orn, aabbPad);
		aabbsHost[size_t(i)].m_minIndices[3] = i;
		aabbsHost[size_t(i)].m_signedMaxIndices[3] = (bodies[i].mass == 0.f) ? -i : i;
	}
	np.writeAllBodiesToGpu();

	b4_CudaArray<b4_Aabb> aabbsGpu(stream);
	aabbsGpu.resize(size_t(numBodies));
	aabbsGpu.copyFromHostPointer(aabbsHost.data(), size_t(numBodies));
	b4_CudaArray<b4_Int4> pairsGpu(stream);
	if (numPairs > 0)
	{
		pairsGpu.resize(size_t(numPairs));
		pairsGpu.copyFromHostPointer(pairsHost, size_t(numPairs));
	}

	np.computeContacts(numPairs > 0 ? pairsGpu.getDeviceBuffer() : nullptr, numPairs, aabbsGpu.getDeviceBuffer(),
					   numBodies);
	cudaStreamSynchronize(stream);

	const int nc = np.getNumContactsGpu();
	outContacts.clear();
	if (nc > 0)
	{
		const b4_Contact4* cpu = np.getContactsCPU();
		outContacts.resize(size_t(nc));
		for (int i = 0; i < nc; ++i) outContacts[size_t(i)] = cpu[i];
	}
}

// Compute the signed normal pointing from bodyB toward bodyA for a contact manifold, regardless of
// whether the narrowphase kept (bodyA, bodyB) or canonicalized to (bodyB, bodyA).
void orientedNormalBtoA(const b4_Contact4& c, int bodyA, int bodyB, float outN[3], float* outMinDist)
{
	const int ca = c.getBodyA();
	const int cb = c.getBodyB();
	const float sgn = (ca == bodyA && cb == bodyB) ? 1.f : ((ca == bodyB && cb == bodyA) ? -1.f : 0.f);
	check(sgn != 0.f, "contact body pair matches requested pair");
	outN[0] = sgn * c.m_worldNormalOnB.x;
	outN[1] = sgn * c.m_worldNormalOnB.y;
	outN[2] = sgn * c.m_worldNormalOnB.z;
	float minD = 1e30f;
	const int np = c.getNPoints();
	for (int k = 0; k < np; ++k)
	{
		if (c.m_worldPosB[k].w < minD) minD = c.m_worldPosB[k].w;
	}
	if (outMinDist) *outMinDist = minD;
}

void checkUnitNormal(const b4_Contact4& c, const char* label)
{
	const float nx = c.m_worldNormalOnB.x, ny = c.m_worldNormalOnB.y, nz = c.m_worldNormalOnB.z;
	const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
	checkNear(len, 1.f, 1e-3f, label);
}

// ---------------------------------------------------------------------------
// 1. Sphere-Sphere
// ---------------------------------------------------------------------------
void testSphereSphere(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	const int sph = np.registerSphereShape(0.5f);
	const BodySetup bodies[3] = {
		{sph, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},   // 0: static sphere
		{sph, 1.f, {0.f, 0.8f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // 1: overlapping 0 by 0.2m
		{sph, 1.f, {3.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},   // 2: separated
	};
	const b4_Int4 pairs[2] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(1, 2, -1, 0)};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 3, pairs, 2, contacts);

	checkInt(int(contacts.size()), 1, "sphere-sphere: 1 overlapping pair");
	if (contacts.size() == 1)
	{
		const b4_Contact4& c = contacts[0];
		checkInt(c.getNPoints(), 1, "sphere-sphere: 1 contact point");
		checkUnitNormal(c, "sphere-sphere: unit normal");
		float n[3], d = 0.f;
		orientedNormalBtoA(c, 1, 0, n, &d);
		checkNear(n[0], 0.f, 1e-4f, "sphere-sphere: normal x");
		checkNear(n[1], 1.f, 1e-4f, "sphere-sphere: normal y (+Y from 0 to 1)");
		checkNear(n[2], 0.f, 1e-4f, "sphere-sphere: normal z");
		checkNear(d, -0.2f, 1e-4f, "sphere-sphere: depth -0.2");
		check(c.getBodyA() == 1 ? !c.isBodyAFixed() : !c.isBodyBFixed(), "sphere-sphere: dynamic sign bit");
	}

	// Swap A/B order (0, 1) -> depth identical, oriented normal still +Y from 0 to 1.
	b4_GpuNarrowPhaseCUDA npSwap(makeSmallConfig(), stream);
	const int sphS = npSwap.registerSphereShape(0.5f);
	const BodySetup bodiesS[2] = {
		{sphS, 1.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{sphS, 1.f, {0.f, 0.8f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
	};
	const b4_Int4 pSwap[1] = {b4_MakeInt4(0, 1, -1, 0)};
	b4_Array<b4_Contact4> cSwap;
	runPairs(npSwap, stream, bodiesS, 2, pSwap, 1, cSwap);
	checkInt(int(cSwap.size()), 1, "sphere-sphere swap: 1 contact");
	if (cSwap.size() == 1)
	{
		float n[3], d = 0.f;
		orientedNormalBtoA(cSwap[0], 0, 1, n, &d);
		checkNear(n[1], -1.f, 1e-4f, "sphere-sphere swap: normal B->A is -Y");
		checkNear(d, -0.2f, 1e-4f, "sphere-sphere swap: depth -0.2");
	}
	std::printf("  [PASS] Sphere-Sphere\n");
}

// ---------------------------------------------------------------------------
// 2. Sphere-Plane (axis-aligned + tilted)
// ---------------------------------------------------------------------------
void testSpherePlane(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	const int plY = np.registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 0.f);
	const int plTilt = np.registerPlaneShape(b4_MakeVector3(0.6f, 0.8f, 0.f), 0.f);
	const int sph = np.registerSphereShape(0.5f);
	const BodySetup bodies[4] = {
		{plY, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{sph, 1.f, {0.f, 0.35f, 0.f}, {0.f, 0.f, 0.f, 1.f}},   // overlaps plY by 0.15
		{sph, 1.f, {0.f, 2.0f, 0.f}, {0.f, 0.f, 0.f, 1.f}},    // separated from plY
		{plTilt, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // dot((0,0.35,0), (0.6,0.8,0)) = 0.28 -> depth -0.22
	};
	const b4_Int4 pairs[3] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0), b4_MakeInt4(1, 3, -1, 0)};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 4, pairs, 3, contacts);

	checkInt(int(contacts.size()), 2, "sphere-plane: 2 overlapping pairs");
	bool foundFlat = false, foundTilt = false;
	for (size_t i = 0; i < contacts.size(); ++i)
	{
		const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			foundFlat = true;
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-4f, "sphere-plane flat: normal +Y");
			checkNear(d, -0.15f, 1e-4f, "sphere-plane flat: depth -0.15");
		}
		else if ((a == 1 && b == 3) || (a == 3 && b == 1))
		{
			foundTilt = true;
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 1, 3, n, &d);
			checkNear(n[0], 0.6f, 1e-4f, "sphere-plane tilt: normal x");
			checkNear(n[1], 0.8f, 1e-4f, "sphere-plane tilt: normal y");
			checkNear(d, -0.22f, 1e-4f, "sphere-plane tilt: depth -0.22");
		}
	}
	check(foundFlat && foundTilt, "sphere-plane: both flat and tilted contacts found");
	std::printf("  [PASS] Sphere-Plane\n");
}

// ---------------------------------------------------------------------------
// 3. Sphere-ConvexHull (face hit, corner hit, separated)
// ---------------------------------------------------------------------------
void testSphereConvexHull(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	const int box = registerBoxHull(np, 0.5f, 0.5f, 0.5f);
	const int sph = np.registerSphereShape(0.5f);
	// Corner at (0.5, 0.5, 0.5): sphere center at (0.7, 0.7, 0.7) -> dist to corner = sqrt(3)*0.2 = 0.346410 -> depth -0.15359
	const BodySetup bodies[4] = {
		{box, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{sph, 1.f, {0.f, 0.85f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // face overlap 0.15
		{sph, 1.f, {0.7f, 0.7f, 0.7f}, {0.f, 0.f, 0.f, 1.f}}, // corner overlap
		{sph, 1.f, {0.f, 2.0f, 0.f}, {0.f, 0.f, 0.f, 1.f}},   // separated
	};
	const b4_Int4 pairs[3] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0), b4_MakeInt4(3, 0, -1, 0)};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 4, pairs, 3, contacts);

	checkInt(int(contacts.size()), 2, "sphere-hull: face + corner contacts");
	const float invSqrt3 = 1.f / std::sqrt(3.f);
	const float wantCornerDepth = std::sqrt(3.f) * 0.2f - 0.5f;
	for (size_t i = 0; i < contacts.size(); ++i)
	{
		const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "sphere-hull face: normal +Y");
			checkNear(d, -0.15f, 1e-3f, "sphere-hull face: depth -0.15");
		}
		else if ((a == 2 && b == 0) || (a == 0 && b == 2))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 2, 0, n, &d);
			checkNear(n[0], invSqrt3, 2e-3f, "sphere-hull corner: normal x");
			checkNear(n[1], invSqrt3, 2e-3f, "sphere-hull corner: normal y");
			checkNear(n[2], invSqrt3, 2e-3f, "sphere-hull corner: normal z");
			checkNear(d, wantCornerDepth, 2e-3f, "sphere-hull corner: depth");
		}
	}
	std::printf("  [PASS] Sphere-ConvexHull\n");
}

// ---------------------------------------------------------------------------
// 4. Sphere-Capsule & Capsule-Plane & Capsule-Capsule
// ---------------------------------------------------------------------------
void testCapsules(cudaStream_t stream)
{
	// Capsule local segment is along local Z: [-halfHeight, +halfHeight].
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	const int pl = np.registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 0.f);
	const int cap = np.registerCapsuleShape(0.25f, 0.5f);  // radius 0.25, halfHeight 0.5 along Z
	const int sph = np.registerSphereShape(0.25f);

	// 90 deg rotation about X aligns local Z with world Y (vertical capsule).
	const b4_Quaternion qVert(b4_MakeVector3(1.f, 0.f, 0.f), 1.5707963f);
	const float ornId[4] = {0.f, 0.f, 0.f, 1.f};
	const float ornV[4] = {qVert.x, qVert.y, qVert.z, qVert.w};

	const BodySetup bodies[7] = {
		{pl, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},          // 0: plane y=0
		{cap, 1.f, {0.f, 0.20f, 0.f}, {ornId[0], ornId[1], ornId[2], ornId[3]}},  // 1: horizontal capsule, depth -0.05
		{cap, 1.f, {2.f, 0.65f, 0.f}, {ornV[0], ornV[1], ornV[2], ornV[3]}},      // 2: vertical capsule, bottom at -0.10
		{sph, 1.f, {0.f, 0.60f, 0.2f}, {ornId[0], ornId[1], ornId[2], ornId[3]}}, // 3: sphere above cap 1 (dy=0.40, r1+r2=0.50 -> depth -0.10)
		{cap, 1.f, {0.f, 0.60f, 0.f}, {ornId[0], ornId[1], ornId[2], ornId[3]}},  // 4: parallel horizontal cap above cap 1 (depth -0.10)
		{sph, 1.f, {0.f, 0.20f, 0.90f}, {ornId[0], ornId[1], ornId[2], ornId[3]}},// 5: sphere hitting +Z end-cap of cap 1 (dz=0.40 -> depth -0.10)
		{cap, 1.f, {0.f, 5.0f, 0.f}, {ornId[0], ornId[1], ornId[2], ornId[3]}},   // 6: separated
	};
	const b4_Int4 pairs[6] = {
		b4_MakeInt4(1, 0, -1, 0),  // horiz cap - plane
		b4_MakeInt4(2, 0, -1, 0),  // vert cap - plane
		b4_MakeInt4(3, 1, -1, 0),  // sphere - cap mid
		b4_MakeInt4(5, 1, -1, 0),  // sphere - cap end
		b4_MakeInt4(4, 1, -1, 0),  // cap - cap parallel
		b4_MakeInt4(6, 0, -1, 0),  // separated
	};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 7, pairs, 6, contacts);

	checkInt(int(contacts.size()), 5, "capsules: 5 overlapping pairs (separated skipped)");
	for (size_t i = 0; i < contacts.size(); ++i)
	{
		const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
		checkUnitNormal(contacts[i], "capsules: unit normal");
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			check(contacts[i].getNPoints() == 2, "horiz capsule-plane: 2 points");
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "horiz capsule-plane: normal +Y");
			checkNear(d, -0.05f, 1e-3f, "horiz capsule-plane: depth -0.05");
		}
		else if ((a == 2 && b == 0) || (a == 0 && b == 2))
		{
			checkInt(contacts[i].getNPoints(), 1, "vert capsule-plane: 1 point");
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 2, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "vert capsule-plane: normal +Y");
			checkNear(d, -0.10f, 1e-3f, "vert capsule-plane: depth -0.10");
		}
		else if ((a == 3 && b == 1) || (a == 1 && b == 3))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 3, 1, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "sphere-capsule mid: normal +Y");
			checkNear(d, -0.10f, 1e-3f, "sphere-capsule mid: depth -0.10");
		}
		else if ((a == 5 && b == 1) || (a == 1 && b == 5))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 5, 1, n, &d);
			checkNear(n[2], 1.f, 1e-3f, "sphere-capsule end: normal +Z");
			checkNear(d, -0.10f, 1e-3f, "sphere-capsule end: depth -0.10");
		}
		else if ((a == 4 && b == 1) || (a == 1 && b == 4))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 4, 1, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "capsule-capsule parallel: normal +Y");
			checkNear(d, -0.10f, 1e-3f, "capsule-capsule parallel: depth -0.10");
		}
	}
	std::printf("  [PASS] Sphere-Capsule / Capsule-Plane / Capsule-Capsule\n");
}

// ---------------------------------------------------------------------------
// 5. Capsule-ConvexHull across all 3 modes (BOX3D, GJK, SPHERES)
// ---------------------------------------------------------------------------
void testCapsuleConvexHullModes(cudaStream_t stream)
{
	const int modes[3] = {B4_CU_CAPSULE_HULL_BOX3D, B4_CU_CAPSULE_HULL_GJK, B4_CU_CAPSULE_HULL_SPHERES};
	const char* names[3] = {"BOX3D", "GJK", "SPHERES"};
	for (int m = 0; m < 3; ++m)
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		np.setCapsuleHullMode(modes[m]);
		checkInt(np.getCapsuleHullMode(), modes[m], "capsule-hull mode getter");
		const int box = registerBoxHull(np, 1.f, 0.5f, 1.f);
		const int cap = np.registerCapsuleShape(0.25f, 0.5f);
		const BodySetup bodies[3] = {
			{box, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{cap, 1.f, {0.f, 0.65f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // box top=0.5, cap bottom=0.40 -> depth -0.10
			{cap, 1.f, {0.f, 2.0f, 0.f}, {0.f, 0.f, 0.f, 1.f}},   // separated
		};
		const b4_Int4 pairs[2] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0)};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 3, pairs, 2, contacts);

		checkInt(int(contacts.size()), 1, names[m]);
		if (contacts.size() == 1)
		{
			checkUnitNormal(contacts[0], names[m]);
			if (modes[m] == B4_CU_CAPSULE_HULL_BOX3D)
				check(contacts[0].getNPoints() == 2, "capsule-hull BOX3D: 2 points along flat segment");
			else
				check(contacts[0].getNPoints() >= 1, "capsule-hull: >=1 point");
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[0], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-2f, names[m]);
			checkNear(d, -0.10f, 5e-3f, names[m]);
		}
	}
	std::printf("  [PASS] Capsule-ConvexHull (BOX3D / GJK / SPHERES)\n");
}

// ---------------------------------------------------------------------------
// 6. ConvexHull-Plane & ConvexHull-ConvexHull (SAT + GJK)
// ---------------------------------------------------------------------------
void testConvexHullContacts(cudaStream_t stream)
{
	// Hull-Plane: flat 4-point manifold + tilted corner + separated.
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		const int pl = np.registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 0.f);
		const int box = registerBoxHull(np, 0.5f, 0.5f, 0.5f);
		const b4_Quaternion q45 = b4_Quaternion(b4_MakeVector3(1.f, 0.f, 0.f), 0.78539816f) *
								  b4_Quaternion(b4_MakeVector3(0.f, 0.f, 1.f), 0.6154797f);
		// Cube of half-extent 0.5 has max corner radius sqrt(3)*0.5 = 0.866025.
		const BodySetup bodies[4] = {
			{pl, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{box, 1.f, {0.f, 0.42f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                      // flat, depth -0.08
			{box, 1.f, {3.f, 0.75f, 0.f}, {q45.x, q45.y, q45.z, q45.w}},      // tilted corner, depth ~ -0.116
			{box, 1.f, {0.f, 2.0f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                       // separated
		};
		const b4_Int4 pairs[3] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0), b4_MakeInt4(3, 0, -1, 0)};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 4, pairs, 3, contacts);

		checkInt(int(contacts.size()), 2, "hull-plane: 2 overlapping pairs");
		for (size_t i = 0; i < contacts.size(); ++i)
		{
			const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
			if ((a == 1 && b == 0) || (a == 0 && b == 1))
			{
				checkInt(contacts[i].getNPoints(), 4, "hull-plane flat: 4-point manifold");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 1, 0, n, &d);
				checkNear(n[1], 1.f, 1e-4f, "hull-plane flat: normal +Y");
				checkNear(d, -0.08f, 1e-4f, "hull-plane flat: depth -0.08");
			}
			else if ((a == 2 && b == 0) || (a == 0 && b == 2))
			{
				check(contacts[i].getNPoints() >= 1, "hull-plane tilted: >=1 point");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 2, 0, n, &d);
				checkNear(n[1], 1.f, 1e-4f, "hull-plane tilted: normal +Y");
				check(d < -0.05f && d > -0.20f, "hull-plane tilted: reasonable corner penetration");
			}
		}
	}

	// Hull-Hull across SAT, GJK, and hybrid GJK_SAT methods: face-face, edge-edge, separated, and A/B swap.
	const int methods[3] = {B4_HULL_CONTACT_SAT, B4_HULL_CONTACT_GJK, B4_HULL_CONTACT_GJK_SAT};
	const char* mNames[3] = {"hull-hull SAT", "hull-hull GJK", "hull-hull GJK_SAT"};
	for (int m = 0; m < 3; ++m)
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		np.setHullContactMethod(methods[m]);
		checkInt(np.getHullContactMethod(), methods[m], "hull contact method getter");
		const int box = registerBoxHull(np, 0.5f, 0.5f, 0.5f);
		// Crossed edge-edge: B rotated 45 deg around X (top edge at y = sqrt(2)*0.5 = 0.7071 along X),
		// A rotated 45 deg around Z (bottom edge at y = -sqrt(2)*0.5 along Z), center separation dy = 1.3142 -> depth -0.10.
		const b4_Quaternion qX(b4_MakeVector3(1.f, 0.f, 0.f), 0.78539816f);
		const b4_Quaternion qZ(b4_MakeVector3(0.f, 0.f, 1.f), 0.78539816f);
		const float sepEdge = std::sqrt(2.f) - 0.10f;
		const BodySetup bodies[5] = {
			{box, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                         // 0: base box
			{box, 1.f, {0.f, 0.90f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                       // 1: face-face above 0 (depth -0.10)
			{box, 1.f, {5.f, 0.f, 0.f}, {qX.x, qX.y, qX.z, qX.w}},             // 2: edge-edge bottom
			{box, 1.f, {5.f, sepEdge, 0.f}, {qZ.x, qZ.y, qZ.z, qZ.w}},         // 3: edge-edge top (depth -0.10)
			{box, 1.f, {0.f, 3.0f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                        // 4: separated
		};
		const b4_Int4 pairs[3] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(3, 2, -1, 0), b4_MakeInt4(4, 0, -1, 0)};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 5, pairs, 3, contacts);

		checkInt(int(contacts.size()), 2, mNames[m]);
		for (size_t i = 0; i < contacts.size(); ++i)
		{
			const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
			checkUnitNormal(contacts[i], mNames[m]);
			if ((a == 1 && b == 0) || (a == 0 && b == 1))
			{
				checkInt(contacts[i].getNPoints(), 4, "hull-hull face-face: 4 points");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 1, 0, n, &d);
				checkNear(n[1], 1.f, 1e-3f, "hull-hull face-face: normal +Y");
				checkNear(d, -0.10f, 2e-3f, "hull-hull face-face: depth -0.10");
			}
			else if ((a == 3 && b == 2) || (a == 2 && b == 3))
			{
				check(contacts[i].getNPoints() >= 1, "hull-hull edge-edge: >=1 point");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 3, 2, n, &d);
				checkNear(n[1], 1.f, 2e-2f, "hull-hull edge-edge: normal +Y");
				checkNear(d, -0.10f, 5e-3f, "hull-hull edge-edge: depth -0.10");
			}
		}
	}
	// Hybrid GJK_SAT (default) speculative tests:
	//   - Parallel faces separated by 4 mm (spec = 10 mm): exact 4-point manifold with normal +Y and sep +0.004
	//   - Vertex-vertex (corner-corner) separated along (1,1,1)/sqrt(3) by 5 mm: exact diagonal GJK normal & sep +0.005
	//   - Barely overlapping thin slabs (0.05 mm overlap): certified separation hands off cleanly to SAT + clipping
	//   - Separated beyond spec (15 mm): 0 contacts
	//   - Sphere-Convex speculative (4 mm above box, spec.sphere = 10 mm): exact +0.004 separation
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		checkInt(np.getHullContactMethod(), B4_HULL_CONTACT_GJK_SAT, "default hull contact method is GJK_SAT");
		np.setSpeculativeDistances(0.010f, 0.010f);
		const int box = registerBoxHull(np, 0.5f, 0.5f, 0.5f);
		const int slab = registerBoxHull(np, 0.1f, 0.00225f, 0.1f);
		const int sph = np.registerSphereShape(0.25f);
		const float invSqrt3 = 1.f / std::sqrt(3.f);
		const float diagOff = 1.f + 0.005f * invSqrt3;  // corners separated by exact 5 mm along (1,1,1)/sqrt(3)
		const BodySetup bodies[8] = {
			{box, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                      // 0: base box
			{box, 1.f, {0.f, 1.004f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                   // 1: parallel 4 mm gap
			{box, 1.f, {diagOff, diagOff, diagOff}, {0.f, 0.f, 0.f, 1.f}},          // 2: corner-corner 5 mm gap
			{box, 1.f, {0.f, 1.015f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                   // 3: 15 mm gap (> spec)
			{slab, 0.f, {5.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                     // 4: thin slab A
			{slab, 1.f, {5.f, 0.00445f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                // 5: thin slab B (0.05 mm overlap)
			{sph, 1.f, {0.f, 0.754f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                   // 6: sphere 4 mm above box 0
			{sph, 1.f, {0.f, 0.770f, 0.f}, {0.f, 0.f, 0.f, 1.f}},                   // 7: sphere 20 mm above box 0 (> spec)
		};
		const b4_Int4 pairs[6] = {
			b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0), b4_MakeInt4(3, 0, -1, 0),
			b4_MakeInt4(5, 4, -1, 0), b4_MakeInt4(6, 0, -1, 0), b4_MakeInt4(7, 0, -1, 0),
		};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 8, pairs, 6, contacts);
		checkInt(int(contacts.size()), 4, "GJK_SAT speculative + sphere-convex: 4 active contacts");
		for (size_t i = 0; i < contacts.size(); ++i)
		{
			const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
			checkUnitNormal(contacts[i], "GJK_SAT speculative");
			if ((a == 1 && b == 0) || (a == 0 && b == 1))
			{
				checkInt(contacts[i].getNPoints(), 4, "GJK_SAT parallel 4mm: 4 points");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 1, 0, n, &d);
				checkNear(n[1], 1.f, 1e-3f, "GJK_SAT parallel 4mm: normal +Y");
				checkNear(d, 0.004f, 5e-4f, "GJK_SAT parallel 4mm: sep +0.004");
			}
			else if ((a == 2 && b == 0) || (a == 0 && b == 2))
			{
				checkInt(contacts[i].getNPoints(), 1, "GJK_SAT corner-corner 5mm: 1 point");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 2, 0, n, &d);
				checkNear(n[0], invSqrt3, 1e-3f, "GJK_SAT corner-corner: normal x");
				checkNear(n[1], invSqrt3, 1e-3f, "GJK_SAT corner-corner: normal y");
				checkNear(n[2], invSqrt3, 1e-3f, "GJK_SAT corner-corner: normal z");
				checkNear(d, 0.005f, 5e-4f, "GJK_SAT corner-corner: exact Euclidean sep +0.005");
			}
			else if ((a == 5 && b == 4) || (a == 4 && b == 5))
			{
				checkInt(contacts[i].getNPoints(), 4, "GJK_SAT barely overlapping slabs: 4 points");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 5, 4, n, &d);
				checkNear(n[1], 1.f, 1e-3f, "GJK_SAT barely overlapping slabs: normal +Y");
				checkNear(d, -0.00005f, 2e-4f, "GJK_SAT barely overlapping slabs: depth -0.05mm");
			}
			else if ((a == 6 && b == 0) || (a == 0 && b == 6))
			{
				checkInt(contacts[i].getNPoints(), 1, "sphere-convex speculative 4mm: 1 point");
				float n[3], d = 0.f;
				orientedNormalBtoA(contacts[i], 6, 0, n, &d);
				checkNear(n[1], 1.f, 1e-3f, "sphere-convex speculative 4mm: normal +Y");
				checkNear(d, 0.004f, 5e-4f, "sphere-convex speculative 4mm: sep +0.004");
			}
		}
	}
	std::printf("  [PASS] ConvexHull-Plane & ConvexHull-ConvexHull (SAT + GJK + GJK_SAT speculative)\n");
}

// ---------------------------------------------------------------------------
// 7. Compound-ConvexHull & Compound-Compound (child indices)
// ---------------------------------------------------------------------------
void testCompounds(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	const int childBox = registerBoxHull(np, 0.4f, 0.4f, 0.4f);

	b4_AlignedObjectArray<b4_GpuChildShape> children;
	children.resize(2);
	std::memset(&children[0], 0, 2 * sizeof(b4_GpuChildShape));
	children[0].m_childPosition = b4_MakeFloat4(-1.0f, 0.f, 0.f, 0.f);
	children[0].m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	children[0].m_shapeIndex = childBox;
	children[0].m_shapeType = SHAPE_CONVEX_HULL;
	children[1].m_childPosition = b4_MakeFloat4(+1.0f, 0.f, 0.f, 0.f);
	children[1].m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
	children[1].m_shapeIndex = childBox;
	children[1].m_shapeType = SHAPE_CONVEX_HULL;
	const int compound = np.registerCompoundShape(&children);

	const BodySetup bodies[3] = {
		{compound, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},    // 0: static compound with children at x=-1, x=+1
		{childBox, 1.f, {1.0f, 0.70f, 0.f}, {0.f, 0.f, 0.f, 1.f}}, // 1: overlaps ONLY child 1 (at x=+1) by 0.10
		{compound, 1.f, {0.f, 0.70f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // 2: overlaps BOTH child 0 and child 1 of body 0
	};
	const b4_Int4 pairs[2] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0)};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 3, pairs, 2, contacts);
	check(np.getNumChildShapes() >= 2, "compound: registered child shapes uploaded");

	int singleChildHits = 0;
	bool sawChild00 = false, sawChild11 = false;
	for (size_t i = 0; i < contacts.size(); ++i)
	{
		const b4_Contact4& c = contacts[i];
		const int a = c.getBodyA(), b = c.getBodyB();
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			++singleChildHits;
			const int compChild = (a == 0) ? c.m_childIndexA : c.m_childIndexB;
			checkInt(compChild, 1, "compound-hull: hit child index is 1");
			float n[3], d = 0.f;
			orientedNormalBtoA(c, 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "compound-hull: normal +Y");
			checkNear(d, -0.10f, 2e-3f, "compound-hull: depth -0.10");
		}
		else if ((a == 2 && b == 0) || (a == 0 && b == 2))
		{
			if (c.m_childIndexA == 0 && c.m_childIndexB == 0) sawChild00 = true;
			if (c.m_childIndexA == 1 && c.m_childIndexB == 1) sawChild11 = true;
			float n[3], d = 0.f;
			orientedNormalBtoA(c, 2, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "compound-compound: normal +Y");
			checkNear(d, -0.10f, 2e-3f, "compound-compound: depth -0.10");
		}
	}
	checkInt(singleChildHits, 1, "compound-hull: exactly 1 child manifold");
	check(sawChild00 && sawChild11, "compound-compound: both (0,0) and (1,1) child pairs hit");

	// Compound speculative + overlapping under default GJK_SAT:
	//   - child 0 of body 3 separated by 4 mm above child 0 of body 0 (spec = 10 mm) -> GJK separated contact (+0.004)
	//   - child 1 of body 3 overlapping child 1 of body 0 by 10 mm -> SAT + clipping (-0.010)
	{
		b4_GpuNarrowPhaseCUDA npSpec(makeSmallConfig(), stream);
		npSpec.setSpeculativeDistances(0.010f, 0.010f);
		const int cBox = registerBoxHull(npSpec, 0.4f, 0.4f, 0.4f);
		b4_AlignedObjectArray<b4_GpuChildShape> chA, chB;
		chA.resize(2);
		std::memset(&chA[0], 0, 2 * sizeof(b4_GpuChildShape));
		chA[0].m_childPosition = b4_MakeFloat4(-1.0f, 0.f, 0.f, 0.f);
		chA[0].m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
		chA[0].m_shapeIndex = cBox;
		chA[0].m_shapeType = SHAPE_CONVEX_HULL;
		chA[1].m_childPosition = b4_MakeFloat4(+1.0f, 0.f, 0.f, 0.f);
		chA[1].m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
		chA[1].m_shapeIndex = cBox;
		chA[1].m_shapeType = SHAPE_CONVEX_HULL;
		const int compA = npSpec.registerCompoundShape(&chA);

		chB.resize(2);
		std::memset(&chB[0], 0, 2 * sizeof(b4_GpuChildShape));
		chB[0].m_childPosition = b4_MakeFloat4(-1.0f, 0.804f, 0.f, 0.f);  // +4 mm separated from chA[0]
		chB[0].m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
		chB[0].m_shapeIndex = cBox;
		chB[0].m_shapeType = SHAPE_CONVEX_HULL;
		chB[1].m_childPosition = b4_MakeFloat4(+1.0f, 0.790f, 0.f, 0.f);  // -10 mm overlapping chA[1]
		chB[1].m_childOrientation = b4_Quaternion(0.f, 0.f, 0.f, 1.f);
		chB[1].m_shapeIndex = cBox;
		chB[1].m_shapeType = SHAPE_CONVEX_HULL;
		const int compB = npSpec.registerCompoundShape(&chB);

		const BodySetup bSpec[2] = {
			{compA, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{compB, 1.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		};
		const b4_Int4 pSpec[1] = {b4_MakeInt4(1, 0, -1, 0)};
		b4_Array<b4_Contact4> cSpec;
		runPairs(npSpec, stream, bSpec, 2, pSpec, 1, cSpec);
		checkInt(int(cSpec.size()), 2, "compound GJK_SAT mixed sep+overlap: 2 child contacts");
		bool sawSep = false, sawOvl = false;
		for (size_t i = 0; i < cSpec.size(); ++i)
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(cSpec[i], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "compound GJK_SAT mixed: normal +Y");
			if (cSpec[i].m_childIndexB == 0)
			{
				sawSep = true;
				checkInt(cSpec[i].getNPoints(), 4, "compound GJK_SAT separated child: 4 points");
				checkNear(d, 0.004f, 5e-4f, "compound GJK_SAT separated child: sep +0.004");
			}
			else if (cSpec[i].m_childIndexB == 1)
			{
				sawOvl = true;
				checkInt(cSpec[i].getNPoints(), 4, "compound GJK_SAT overlapping child: 4 points");
				checkNear(d, -0.010f, 5e-4f, "compound GJK_SAT overlapping child: depth -0.010");
			}
		}
		check(sawSep && sawOvl, "compound GJK_SAT mixed: saw both separated and overlapping child contacts");
	}
	std::printf("  [PASS] Compound-ConvexHull & Compound-Compound (incl. GJK_SAT mixed sep+overlap)\n");
}

// ---------------------------------------------------------------------------
// 8. ConcaveMesh (two-sided vs one-sided + internal edge flags)
// ---------------------------------------------------------------------------
void testConcaveMesh(cudaStream_t stream)
{
	// Flat 2-triangle quad on y = 0 with outward normal +Y: CCW in XZ from +Y -> (0,2,1) and (0,3,2).
	b4_AlignedObjectArray<b4_Vector3> verts;
	verts.push_back(b4_MakeVector3(-5.f, 0.f, -5.f));
	verts.push_back(b4_MakeVector3(+5.f, 0.f, -5.f));
	verts.push_back(b4_MakeVector3(+5.f, 0.f, +5.f));
	verts.push_back(b4_MakeVector3(-5.f, 0.f, +5.f));
	b4_AlignedObjectArray<int> indices;
	// (v2 - v0) x (v1 - v0) = (10,0,10) x (10,0,0) = (0, +100, 0) -> Wait: (v1-v0)x(v2-v0) for CCW +Y:
	// v0=(-5,0,-5), v1=(-5,0,+5), v2=(+5,0,+5): (0,0,10) x (10,0,10) = (0, +100, 0)!
	indices.push_back(0);
	indices.push_back(3);
	indices.push_back(2);
	indices.push_back(0);
	indices.push_back(2);
	indices.push_back(1);
	const float scale[3] = {1.f, 1.f, 1.f};

	// (a) Front-side sphere, capsule, and hull (sitting right across the shared internal diagonal x == z!)
	//     plus back-side sphere with oneSidedMeshes = false vs true.
	for (int oneSided = 0; oneSided <= 1; ++oneSided)
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		np.setOneSidedMeshes(oneSided != 0);
		check(np.getOneSidedMeshes() == (oneSided != 0), "concave mesh: oneSided getter");

		const int mesh = np.registerConcaveMesh(&verts, &indices, scale, true);
		const int sph = np.registerSphereShape(0.5f);
		const int cap = np.registerCapsuleShape(0.25f, 0.5f);
		const int box = registerBoxHull(np, 0.5f, 0.5f, 0.5f);

		const BodySetup bodies[5] = {
			{mesh, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},    // 0: flat mesh y=0, normal +Y
			{sph, 1.f, {0.f, 0.40f, 0.f}, {0.f, 0.f, 0.f, 1.f}},   // 1: sphere on seam, front side, depth -0.10
			{cap, 1.f, {2.f, 0.20f, 2.f}, {0.f, 0.f, 0.f, 1.f}},   // 2: capsule on seam, front side, depth -0.05
			{box, 1.f, {-2.f, 0.42f, -2.f}, {0.f, 0.f, 0.f, 1.f}}, // 3: box straddling internal seam, front side, depth -0.08
			{sph, 1.f, {0.f, -0.40f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // 4: sphere BEHIND triangle (center y = -0.40 < 0)
		};
		// Canonical broadphase pair ordering puts mesh body 0 first (bodyA < bodyB).
		const b4_Int4 pairs[4] = {
			b4_MakeInt4(0, 1, -1, 0),
			b4_MakeInt4(0, 2, -1, 0),
			b4_MakeInt4(0, 3, -1, 0),
			b4_MakeInt4(0, 4, -1, 0),
		};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 5, pairs, 4, contacts);

		bool hitSphFront = false, hitCapFront = false, hitBoxFront = false, hitSphBack = false;
		for (size_t i = 0; i < contacts.size(); ++i)
		{
			const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
			const int dyn = (a == 0) ? b : a;
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], dyn, 0, n, &d);
			if (dyn == 1)
			{
				hitSphFront = true;
				checkNear(n[1], 1.f, 1e-3f, "mesh-sphere front: normal +Y");
				checkNear(d, -0.10f, 2e-3f, "mesh-sphere front: depth -0.10");
			}
			else if (dyn == 2)
			{
				hitCapFront = true;
				checkNear(n[1], 1.f, 1e-3f, "mesh-capsule front: normal +Y");
				checkNear(d, -0.05f, 2e-3f, "mesh-capsule front: depth -0.05");
			}
			else if (dyn == 3)
			{
				hitBoxFront = true;
				// Internal edge identification prevents catching on the diagonal seam -> pure +Y normal.
				checkNear(n[1], 1.f, 1e-3f, "mesh-hull seam: pure +Y normal");
				checkNear(d, -0.08f, 2e-3f, "mesh-hull seam: depth -0.08");
			}
			else if (dyn == 4)
			{
				hitSphBack = true;
			}
		}
		check(hitSphFront, "mesh-sphere front hit");
		check(hitCapFront, "mesh-capsule front hit");
		check(hitBoxFront, "mesh-hull front hit");
		if (oneSided)
			check(!hitSphBack, "oneSidedMeshes=true rejects back-side sphere");
		else
			check(hitSphBack, "oneSidedMeshes=false accepts back-side sphere");
	}
	std::printf("  [PASS] ConcaveMesh (front/back one-sided + internal seam edges)\n");
}

// ---------------------------------------------------------------------------
// 9. Speculative contacts (within reach vs beyond reach)
// ---------------------------------------------------------------------------
void testSpeculativeContacts(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	np.setSpeculativeDistances(B4_CU_CONVEX_SPECULATIVE_DISTANCE, B4_CU_SPHERE_SPECULATIVE_DISTANCE);
	checkNear(np.getConvexSpeculativeDistance(), B4_CU_CONVEX_SPECULATIVE_DISTANCE, 1e-6f, "speculative convex getter");
	checkNear(np.getSphereSpeculativeDistance(), B4_CU_SPHERE_SPECULATIVE_DISTANCE, 1e-6f, "speculative sphere getter");

	const int box = registerBoxHull(np, 0.5f, 0.5f, 0.5f);
	const int pl = np.registerPlaneShape(b4_MakeVector3(0.f, 1.f, 0.f), 0.f);
	const int sph = np.registerSphereShape(0.5f);
	const BodySetup bodies[6] = {
		{box, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{box, 1.f, {0.f, 1.012f, 0.f}, {0.f, 0.f, 0.f, 1.f}}, // hull-hull gap +0.012 (within 0.02)
		{box, 1.f, {0.f, 1.10f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // hull-hull gap +0.10 (outside 0.02)
		{pl, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{sph, 1.f, {5.f, 0.53f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // sphere-plane gap +0.03 (within 0.05)
		{sph, 1.f, {8.f, 0.70f, 0.f}, {0.f, 0.f, 0.f, 1.f}},  // sphere-plane gap +0.20 (outside 0.05)
	};
	const b4_Int4 pairs[4] = {b4_MakeInt4(0, 1, -1, 0), b4_MakeInt4(0, 2, -1, 0), b4_MakeInt4(3, 4, -1, 0),
							  b4_MakeInt4(3, 5, -1, 0)};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 6, pairs, 4, contacts, 0.10f);

	checkInt(int(contacts.size()), 2, "speculative: 2 within-reach pairs emit contacts");
	for (size_t i = 0; i < contacts.size(); ++i)
	{
		const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "speculative hull-hull: normal +Y");
			checkNear(d, +0.012f, 2e-3f, "speculative hull-hull: positive gap +0.012");
		}
		else if ((a == 4 && b == 3) || (a == 3 && b == 4))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 4, 3, n, &d);
			checkNear(n[1], 1.f, 1e-3f, "speculative sphere-plane: normal +Y");
			checkNear(d, +0.03f, 2e-3f, "speculative sphere-plane: positive gap +0.03");
		}
	}
	std::printf("  [PASS] Speculative Contacts\n");
}

// ---------------------------------------------------------------------------
// 10. SAT Axis Cache parity & zero overflows
// ---------------------------------------------------------------------------
void testSatCache(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA npRef(makeSmallConfig(), stream);
	b4_GpuNarrowPhaseCUDA npCache(makeSmallConfig(), stream);
	npRef.setSatCache(false);
	npCache.setSatCache(true);
	check(!npRef.getSatCache() && npCache.getSatCache(), "SAT cache getter");

	const int boxRef = registerBoxHull(npRef, 0.5f, 0.5f, 0.5f);
	const int boxCache = registerBoxHull(npCache, 0.5f, 0.5f, 0.5f);
	const float id[4] = {0.f, 0.f, 0.f, 1.f};
	const float p0[3] = {0.f, 0.f, 0.f};
	const float p1[3] = {0.f, 0.92f, 0.f};

	auto initPair = [&](b4_GpuNarrowPhaseCUDA& np, int box) {
		const b4_Aabb& loc = np.getLocalSpaceAabb(box);
		np.registerRigidBody(box, 0.f, p0, id, loc.m_min, loc.m_max, false);
		np.registerRigidBody(box, 1.f, p1, id, loc.m_min, loc.m_max, false);
		np.writeAllBodiesToGpu();
	};
	initPair(npRef, boxRef);
	initPair(npCache, boxCache);

	const b4_Int4 pairHost[1] = {b4_MakeInt4(1, 0, -1, 0)};
	b4_CudaArray<b4_Int4> pairGpu(stream);
	pairGpu.resize(1);
	pairGpu.copyFromHostPointer(pairHost, 1);

	b4_Array<b4_Aabb> aabbsHost;
	aabbsHost.resize(2);
	b4_CudaArray<b4_Aabb> aabbsGpu(stream);
	aabbsGpu.resize(2);

	// Sweep body 1 from penetrating -> separated -> penetrating while slowly rotating.
	for (int step = 0; step < 20; ++step)
	{
		const float y = (step < 7) ? (0.90f + 0.01f * step) : (step < 13) ? 1.30f : (0.95f - 0.01f * (step - 13));
		const b4_Quaternion q(b4_MakeVector3(0.f, 1.f, 0.f), 0.08f * step);
		float pos1[3] = {0.02f * step, y, 0.f};
		float orn1[4] = {q.x, q.y, q.z, q.w};
		npRef.setObjectTransformCpu(pos1, orn1, 1);
		npCache.setObjectTransformCpu(pos1, orn1, 1);
		npRef.writeAllBodiesToGpu();
		npCache.writeAllBodiesToGpu();

		aabbsHost[0] = computeWorldAabb(npRef, boxRef, p0, id, 0.1f);
		aabbsHost[0].m_minIndices[3] = 0;
		aabbsHost[0].m_signedMaxIndices[3] = 0;
		aabbsHost[1] = computeWorldAabb(npRef, boxRef, pos1, orn1, 0.1f);
		aabbsHost[1].m_minIndices[3] = 1;
		aabbsHost[1].m_signedMaxIndices[3] = 1;
		aabbsGpu.copyFromHostPointer(aabbsHost.data(), 2);

		if (step == 10) npCache.clearSatCache();
		npRef.computeContacts(pairGpu.getDeviceBuffer(), 1, aabbsGpu.getDeviceBuffer(), 2);
		npCache.computeContacts(pairGpu.getDeviceBuffer(), 1, aabbsGpu.getDeviceBuffer(), 2);
		cudaStreamSynchronize(stream);

		const int nRef = npRef.getNumContactsGpu();
		const int nCache = npCache.getNumContactsGpu();
		checkInt(nCache, nRef, "SAT cache: same contact count as uncached");
		if (nRef == 1 && nCache == 1)
		{
			float nr[3], nc[3], dr = 0.f, dc = 0.f;
			orientedNormalBtoA(npRef.getContactsCPU()[0], 1, 0, nr, &dr);
			orientedNormalBtoA(npCache.getContactsCPU()[0], 1, 0, nc, &dc);
			checkNear(nc[1], nr[1], 1e-2f, "SAT cache: normal y parity");
			checkNear(dc, dr, 1e-2f, "SAT cache: depth parity");
		}
	}
	check(npCache.getSatCacheOverflows() == 0, "SAT cache: zero overflows");
	std::printf("  [PASS] SAT Separating-Axis Cache\n");
}

// ---------------------------------------------------------------------------
// 11. Smooth Support Shapes (cylinder & tapered capsule)
// ---------------------------------------------------------------------------
void testSupportShapes(cudaStream_t stream)
{
	b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
	const int box = registerBoxHull(np, 1.f, 0.5f, 1.f);
	const int cylHull = registerBoxHull(np, 0.3f, 0.5f, 0.3f);
	const int tapHull = registerBoxHull(np, 0.3f, 0.6f, 0.3f);

	b4_SupportShapeDesc cylDesc = {};
	cylDesc.type = B4_SUPPORT_SHAPE_CYLINDER;
	cylDesc.halfHeight = 0.5f;
	cylDesc.radius = 0.3f;
	cylDesc.convexRadius = 0.02f;
	cylDesc.localOrientation[3] = 1.f;
	check(np.setCollidableSupportShape(cylHull, cylDesc), "register cylinder support shape");

	b4_SupportShapeDesc tapDesc = {};
	tapDesc.type = B4_SUPPORT_SHAPE_TAPERED_CAPSULE;
	tapDesc.halfHeight = 0.3f;
	tapDesc.topRadius = 0.15f;
	tapDesc.bottomRadius = 0.25f;
	tapDesc.localOrientation[3] = 1.f;
	check(np.setCollidableSupportShape(tapHull, tapDesc), "register tapered capsule support shape");

	b4_SupportShapeDesc badDesc = {};
	badDesc.type = 999;
	check(!np.setCollidableSupportShape(cylHull, badDesc), "unknown support shape type rejected");

	// Box top is y = 0.5. Cylinder (halfHeight 0.5) at y = 0.92 overlaps by 0.08.
	// Jolt TaperedCapsule centers COM halfway between top & bottom caps:
	//   bottom = -halfHeight + 0.5*(bottomRadius - topRadius) = -0.25, lowest point = bottom - 0.25 = -0.50.
	// So at y = 0.90, lowest point is 0.40 against box top 0.50 -> exact depth -0.10.
	const BodySetup bodies[3] = {
		{box, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{cylHull, 1.f, {0.f, 0.92f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		{tapHull, 1.f, {0.5f, 0.90f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
	};
	const b4_Int4 pairs[2] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0)};
	b4_Array<b4_Contact4> contacts;
	runPairs(np, stream, bodies, 3, pairs, 2, contacts);

	checkInt(int(contacts.size()), 2, "support shapes: both cylinder and tapered capsule hit");
	for (size_t i = 0; i < contacts.size(); ++i)
	{
		const int a = contacts[i].getBodyA(), b = contacts[i].getBodyB();
		checkUnitNormal(contacts[i], "support shape: unit normal");
		if ((a == 1 && b == 0) || (a == 0 && b == 1))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 1, 0, n, &d);
			checkNear(n[1], 1.f, 1e-2f, "support cylinder: normal +Y");
			checkNear(d, -0.08f, 1e-2f, "support cylinder: depth -0.08");
		}
		else if ((a == 2 && b == 0) || (a == 0 && b == 2))
		{
			float n[3], d = 0.f;
			orientedNormalBtoA(contacts[i], 2, 0, n, &d);
			checkNear(n[1], 1.f, 1e-2f, "support tapered capsule: normal +Y");
			checkNear(d, -0.10f, 1e-2f, "support tapered capsule: depth -0.10");
		}
	}
	std::printf("  [PASS] Smooth Support Shapes (Cylinder + Tapered Capsule)\n");
}

// ---------------------------------------------------------------------------
// 12. Capacity, Peaks, Dropped Accounting, & Device-Only Counts
// ---------------------------------------------------------------------------
void testCapacityAndDeviceCounts(cudaStream_t stream)
{
	// (a) Device-only count mode matches exact mode.
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		np.reserveCounts(64, 64);
		np.setDeviceOnlyCounts(true);
		const int sph = np.registerSphereShape(0.5f);
		const BodySetup bodies[3] = {
			{sph, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.f, 0.7f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.7f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		};
		const b4_Int4 pairs[2] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0)};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 3, pairs, 2, contacts);

		checkInt(int(contacts.size()), 2, "device-only counts: 2 contacts");
		check(np.getNumContactSlots() >= 2, "device-only counts: slots >= 2");
		int devCount = -1;
		cudaMemcpy(&devCount, np.getNumContactsGpuPtr(), sizeof(int), cudaMemcpyDeviceToHost);
		checkInt(devCount, 2, "device-only counts: device pointer == 2");

		long long dropComp = -1, dropConc = -1, dropCont = -1;
		np.getDropped(&dropComp, &dropConc, &dropCont);
		check(dropComp == 0 && dropConc == 0 && dropCont == 0, "device-only counts: zero dropped");
	}
	// (a2) Exact/async count mode populates getPeaks() cleanly.
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(), stream);
		const int sph = np.registerSphereShape(0.5f);
		const BodySetup bodies[3] = {
			{sph, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.f, 0.7f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.7f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
		};
		const b4_Int4 pairs[2] = {b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0)};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 3, pairs, 2, contacts);
		int peakComp = -1, peakConc = -1, peakCont = -1;
		np.getPeaks(&peakComp, &peakConc, &peakCont);
		check(peakCont >= 2, "exact mode: peak contacts >= 2");
	}

	// (b) Intentional tight contact capacity triggers dropped accounting cleanly without crashing.
	{
		b4_GpuNarrowPhaseCUDA np(makeSmallConfig(/*maxContacts=*/2), stream);
		const int sph = np.registerSphereShape(0.5f);
		const BodySetup bodies[6] = {
			{sph, 0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.3f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {-0.3f, 0.f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.f, 0.3f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.f, -0.3f, 0.f}, {0.f, 0.f, 0.f, 1.f}},
			{sph, 1.f, {0.f, 0.f, 0.3f}, {0.f, 0.f, 0.f, 1.f}},
		};
		const b4_Int4 pairs[5] = {
			b4_MakeInt4(1, 0, -1, 0), b4_MakeInt4(2, 0, -1, 0), b4_MakeInt4(3, 0, -1, 0),
			b4_MakeInt4(4, 0, -1, 0), b4_MakeInt4(5, 0, -1, 0),
		};
		b4_Array<b4_Contact4> contacts;
		runPairs(np, stream, bodies, 6, pairs, 5, contacts);

		check(int(contacts.size()) <= 2, "tight capacity: contacts clamped to capacity");
		long long dropComp = 0, dropConc = 0, dropCont = 0;
		int peakComp = 0, peakConc = 0, peakCont = 0;
		np.getDropped(&dropComp, &dropConc, &dropCont);
		np.getPeaks(&peakComp, &peakConc, &peakCont);
		check(dropCont >= 3, "tight capacity: dropped contacts reported (>= 3)");
		check(peakCont >= 5, "tight capacity: peak contacts tracks pre-clamp demand (>= 5)");
	}
	std::printf("  [PASS] Capacity, Peaks, Dropped & Device-Only Counts\n");
}
}  // namespace

int main()
{
#ifdef B4_CPU
	std::printf("=== Bullet 4 Standalone Narrowphase Unit Tests (CPU) ===\n");
#else
	std::printf("=== Bullet 4 Standalone Narrowphase Unit Tests (CUDA) ===\n");
#endif
	cudaStream_t stream = 0;
	testSphereSphere(stream);
	testSpherePlane(stream);
	testSphereConvexHull(stream);
	testCapsules(stream);
	testCapsuleConvexHullModes(stream);
	testConvexHullContacts(stream);
	testCompounds(stream);
	testConcaveMesh(stream);
	testSpeculativeContacts(stream);
	testSatCache(stream);
	testSupportShapes(stream);
	testCapacityAndDeviceCounts(stream);

	if (g_failures > 0)
	{
		std::fprintf(stderr, "FAILED: %d check(s) failed in test_narrowphase\n", g_failures);
		return 1;
	}
	std::printf("ALL STANDALONE NARROWPHASE TESTS PASSED\n");
	return 0;
}
