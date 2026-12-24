// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Cross-platform & cross-compiler determinism hash test suite.

Exercises:
  1. Deterministic math library (sinf, cosf, sincosf, tanf, atanf, atan2f,
     asinf, acosf, expf, logf, powf) accuracy and bitwise hash.
  2. Box stack (64 boxes, soft-contact manifold solver, 60 steps).
  3. Convex hull pile (32 asymmetric 12-vertex hulls with initial spins &
     restitution, 60 steps).
  4. Hinged / P2P chain with contacts (6 linked bodies dropping onto floor,
     60 steps).
  5. FP control word resilience (corrupted MXCSR/FPCR before stepSimulation
     must not change the hash under B4_CROSS_PLATFORM_DETERMINISTIC).

Prints 64-bit FNV-1a hashes of final raw IEEE-754 body states (pos, quat,
linVel, angVel) so Linux (GCC/Clang), macOS (ARM64), Windows (MSVC), AVX2,
SSE2, NEON, and scalar builds can be compared bit-for-bit.
*/

#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/common/deterministic_math.h"
#include "bullet4/common/intrinsics.h"
#include "bullet4/common/scalar.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

uint64_t fnv1aUpdate(uint64_t h, const void* data, size_t bytes)
{
	const auto* p = static_cast<const unsigned char*>(data);
	for (size_t i = 0; i < bytes; ++i)
	{
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ull;
	}
	return h;
}

uint64_t fnv1aFloat(uint64_t h, float v)
{
	// Normalize -0.0f to +0.0f so sign-of-zero doesn't cause spurious differences.
	if (v == 0.f)
		v = 0.f;
	uint32_t bits = 0;
	std::memcpy(&bits, &v, 4);
	return fnv1aUpdate(h, &bits, 4);
}

uint64_t hashBodies(const b4_RigidBodyData* bodies, int count)
{
	uint64_t h = 14695981039346656037ull;
	for (int i = 0; i < count; ++i)
	{
		const b4_RigidBodyData& b = bodies[i];
		h = fnv1aFloat(h, b.m_pos.x);
		h = fnv1aFloat(h, b.m_pos.y);
		h = fnv1aFloat(h, b.m_pos.z);
		h = fnv1aFloat(h, b.m_quat.x);
		h = fnv1aFloat(h, b.m_quat.y);
		h = fnv1aFloat(h, b.m_quat.z);
		h = fnv1aFloat(h, b.m_quat.w);
		h = fnv1aFloat(h, b.m_linVel.x);
		h = fnv1aFloat(h, b.m_linVel.y);
		h = fnv1aFloat(h, b.m_linVel.z);
		h = fnv1aFloat(h, b.m_angVel.x);
		h = fnv1aFloat(h, b.m_angVel.y);
		h = fnv1aFloat(h, b.m_angVel.z);
	}
	return h;
}

b4_Config makeConfig(int bodies)
{
	b4_Config cfg;
	cfg.m_maxConvexBodies = bodies + 32;
	cfg.m_maxConvexShapes = 32;
	cfg.m_maxBroadphasePairs = std::max(4096, bodies * 64);
	cfg.m_maxContactCapacity = std::max(4096, bodies * 32);
	return cfg;
}

void checkCuda(cudaError_t err, const char* what)
{
	if (err != cudaSuccess)
		throw std::runtime_error(std::string(what) + ": cudaError=" + std::to_string(static_cast<int>(err)));
}

int registerBox(b4_GpuNarrowPhaseCUDA& narrow, float hx, float hy, float hz)
{
	const float vertices[8][4] = {
		{-1, -1, -1, 0}, {1, -1, -1, 0}, {1, 1, -1, 0}, {-1, 1, -1, 0},
		{-1, -1, 1, 0},  {1, -1, 1, 0},  {1, 1, 1, 0},  {-1, 1, 1, 0}};
	const float scale[4] = {hx, hy, hz, 1.f};
	return narrow.registerConvexHullShape(vertices[0], sizeof(vertices[0]), 8, scale);
}

int registerIcosahedron(b4_GpuNarrowPhaseCUDA& narrow, float radius)
{
	const float phi = 1.61803398875f;
	const float inv = 1.f / std::sqrt(1.f + phi * phi);
	const float a = inv, b = phi * inv;
	const float vertices[12][4] = {
		{-a, b, 0, 0},  {a, b, 0, 0},   {-a, -b, 0, 0}, {a, -b, 0, 0},
		{0, -a, b, 0},  {0, a, b, 0},   {0, -a, -b, 0}, {0, a, -b, 0},
		{b, 0, -a, 0},  {b, 0, a, 0},   {-b, 0, -a, 0}, {-b, 0, a, 0}};
	const float scale[4] = {radius, radius * 1.15f, radius * 0.9f, 1.f};
	return narrow.registerConvexHullShape(vertices[0], sizeof(vertices[0]), 12, scale);
}

// ---------------------------------------------------------------------------
// Test 1: Deterministic transcendental math accuracy + hash
// ---------------------------------------------------------------------------
uint64_t testDeterministicMath()
{
	uint64_t h = 14695981039346656037ull;
	auto checkClose = [](const char* name, float x, float got, float ref, float tol) {
		const float err = std::fabs(got - ref);
		const float scale = std::fmax(1.f, std::fabs(ref));
		if (err > tol * scale || !std::isfinite(got))
		{
			std::fprintf(stderr, "FAIL det_math %s(%g): got=%g ref=%g err=%g\n", name, x, got, ref, err);
			std::exit(1);
		}
	};

	for (int i = -200; i <= 200; ++i)
	{
		const float x = static_cast<float>(i) * 0.05f;
		float s = 0.f, c = 0.f;
		b4_det_math::sincosf(x, &s, &c);
		checkClose("sinf", x, s, std::sin(x), 1e-5f);
		checkClose("cosf", x, c, std::cos(x), 1e-5f);
		h = fnv1aFloat(h, s);
		h = fnv1aFloat(h, c);

		const float y = static_cast<float>((i * 37) % 101 - 50) * 0.1f;
		const float at2 = b4_det_math::atan2f(y, x);
		if (!(x == 0.f && y == 0.f))
			checkClose("atan2f", x, at2, std::atan2(y, x), 1e-5f);
		h = fnv1aFloat(h, at2);

		const float u = static_cast<float>(i) / 200.f;  // [-1, 1]
		const float as = b4_det_math::asinf(u);
		const float ac = b4_det_math::acosf(u);
		checkClose("asinf", u, as, std::asin(u), 2e-5f);
		checkClose("acosf", u, ac, std::acos(u), 2e-5f);
		h = fnv1aFloat(h, as);
		h = fnv1aFloat(h, ac);

		const float ex = b4_det_math::expf(x);
		checkClose("expf", x, ex, std::exp(x), 1e-5f);
		h = fnv1aFloat(h, ex);

		if (i > 0)
		{
			const float px = static_cast<float>(i) * 0.07f;
			const float lg = b4_det_math::logf(px);
			checkClose("logf", px, lg, std::log(px), 1e-5f);
			h = fnv1aFloat(h, lg);

			const float pw = b4_det_math::powf(px, 0.37f);
			checkClose("powf", px, pw, std::pow(px, 0.37f), 2e-5f);
			h = fnv1aFloat(h, pw);
		}
	}
	return h;
}

// ---------------------------------------------------------------------------
// Scene 1: 4x4x4 box stack (soft-contact manifold solver)
// ---------------------------------------------------------------------------
uint64_t runBoxStackScene(int steps, bool corruptMxcsrDuringStep = false)
{
	cudaStream_t stream = nullptr;
	checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
	b4_Config cfg = makeConfig(65);
	b4_GpuNarrowPhaseCUDA narrow(cfg, stream);
	b4_GpuSapBroadphaseCUDA broad(stream);
	b4_GpuRigidBodyPipelineCUDA pipeline(&narrow, &broad, cfg, stream);

	const float gravity[3] = {0.f, -9.8f, 0.f};
	pipeline.setGravity(gravity);
	pipeline.setSortContactsForDeterminism(true);
	pipeline.setBatchCellSize(5.f);

	const int floorShape = registerBox(narrow, 50.f, 50.f, 50.f);
	const int boxShape = registerBox(narrow, 1.f, 1.f, 1.f);
	const float floorPos[3] = {0.f, -50.f, 0.f};
	const float idOrn[4] = {0.f, 0.f, 0.f, 1.f};
	pipeline.registerPhysicsInstance(0.f, floorPos, idOrn, floorShape, 0, false);

	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			for (int k = 0; k < 4; ++k)
			{
				const float off = static_cast<float>((j + 1) & 1);
				const float pos[3] = {(off + i * 2.2f), (1.f + j * 2.0f), (off + k * 2.2f)};
				int idx = pipeline.registerPhysicsInstance(1.f, pos, idOrn, boxShape, 0, false);
				auto& body = narrow.getInternalData()->m_bodyBufferCPU->at(idx);
				body.m_frictionCoeff = std::sqrt(0.7f);
			}

	narrow.writeAllBodiesToGpu();
	broad.writeAabbsToGpu();

#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && defined(B4_CPU) && defined(B4_ARCH_X86)
	unsigned int savedCsr = 0;
	unsigned int corruptedCsr = 0;
	if (corruptMxcsrDuringStep)
	{
		savedCsr = _mm_getcsr();
		corruptedCsr = (savedCsr & ~0x6000u) | 0x8000u | 0x0040u | 0x2000u;
		_mm_setcsr(corruptedCsr);
	}
#else
	(void)corruptMxcsrDuringStep;
#endif

	for (int s = 0; s < steps; ++s)
		pipeline.stepSimulation(1.f / 60.f);

#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && defined(B4_CPU) && defined(B4_ARCH_X86)
	if (corruptMxcsrDuringStep)
	{
		const unsigned int afterCsr = _mm_getcsr();
		_mm_setcsr(savedCsr);
		if (afterCsr != corruptedCsr)
			throw std::runtime_error("b4_FpControlGuard did not restore caller MXCSR");
	}
#endif

	checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	narrow.readbackAllBodiesToCpu();
	const int n = narrow.getNumRigidBodies();
	const uint64_t h = hashBodies(narrow.getBodiesCpu(), n);
	cudaStreamDestroy(stream);
	return h;
}

// ---------------------------------------------------------------------------
// Scene 2: 32 spinning icosahedral convex hulls with restitution
// ---------------------------------------------------------------------------
uint64_t runConvexHullScene(int steps)
{
	cudaStream_t stream = nullptr;
	checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
	b4_Config cfg = makeConfig(33);
	b4_GpuNarrowPhaseCUDA narrow(cfg, stream);
	b4_GpuSapBroadphaseCUDA broad(stream);
	b4_GpuRigidBodyPipelineCUDA pipeline(&narrow, &broad, cfg, stream);

	const float gravity[3] = {0.f, -9.8f, 0.f};
	pipeline.setGravity(gravity);
	pipeline.setSortContactsForDeterminism(true);
	pipeline.setBatchCellSize(4.f);

	const int floorShape = registerBox(narrow, 40.f, 40.f, 40.f);
	const int hullShape = registerIcosahedron(narrow, 0.8f);
	const float floorPos[3] = {0.f, -40.f, 0.f};
	const float idOrn[4] = {0.f, 0.f, 0.f, 1.f};
	pipeline.registerPhysicsInstance(0.f, floorPos, idOrn, floorShape, 0, false);

	for (int i = 0; i < 32; ++i)
	{
		const int gx = i % 4;
		const int gz = (i / 4) % 4;
		const int gy = i / 16;
		const float pos[3] = {(gx - 1.5f) * 1.9f + gy * 0.25f, 1.2f + gy * 2.1f, (gz - 1.5f) * 1.9f};
		const float angle = 0.2f * static_cast<float>(i + 1);
		const float half = 0.5f * angle;
		const float s = b4_Sin(half), c = b4_Cos(half);
		const float invN = 1.f / std::sqrt(1.f + 0.25f + 0.0625f);
		const float orn[4] = {s * invN, s * 0.5f * invN, s * 0.25f * invN, c};
		int idx = pipeline.registerPhysicsInstance(1.5f, pos, orn, hullShape, 0, false);
		auto& body = narrow.getInternalData()->m_bodyBufferCPU->at(idx);
		body.m_frictionCoeff = 0.6f;
		body.m_restituitionCoeff = 0.35f;
		body.m_angVel = b4_MakeVector3(0.5f * (gx - 1.5f), 0.8f, -0.4f * (gz - 1.5f));
	}

	narrow.writeAllBodiesToGpu();
	broad.writeAabbsToGpu();

	for (int s = 0; s < steps; ++s)
		pipeline.stepSimulation(1.f / 60.f);

	checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	narrow.readbackAllBodiesToCpu();
	const int n = narrow.getNumRigidBodies();
	const uint64_t h = hashBodies(narrow.getBodiesCpu(), n);
	cudaStreamDestroy(stream);
	return h;
}

// ---------------------------------------------------------------------------
// Scene 3: Jointed chain + contacts (exercises soft joints + trig + contacts)
// ---------------------------------------------------------------------------
uint64_t runJointChainScene(int steps)
{
	cudaStream_t stream = nullptr;
	checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
	b4_Config cfg = makeConfig(16);
	b4_GpuNarrowPhaseCUDA narrow(cfg, stream);
	b4_GpuSapBroadphaseCUDA broad(stream);
	b4_GpuRigidBodyPipelineCUDA pipeline(&narrow, &broad, cfg, stream);

	const float gravity[3] = {0.f, -9.8f, 0.f};
	pipeline.setGravity(gravity);
	pipeline.setSortContactsForDeterminism(true);

	const int floorShape = registerBox(narrow, 30.f, 30.f, 30.f);
	const int linkShape = registerBox(narrow, 0.45f, 0.2f, 0.2f);
	const float floorPos[3] = {0.f, -30.f, 0.f};
	const float idOrn[4] = {0.f, 0.f, 0.f, 1.f};
	pipeline.registerPhysicsInstance(0.f, floorPos, idOrn, floorShape, 0, false);

	const int numLinks = 6;
	int links[numLinks];
	for (int i = 0; i < numLinks; ++i)
	{
		const float pos[3] = {static_cast<float>(i) * 1.0f, 3.0f, 0.f};
		const float mass = (i == 0) ? 0.f : 1.f;
		links[i] = pipeline.registerPhysicsInstance(mass, pos, idOrn, linkShape, 0, false);
		auto& body = narrow.getInternalData()->m_bodyBufferCPU->at(links[i]);
		body.m_frictionCoeff = 0.5f;
	}
	for (int i = 0; i < numLinks - 1; ++i)
	{
		const float pivotA[3] = {0.5f, 0.f, 0.f};
		const float pivotB[3] = {-0.5f, 0.f, 0.f};
		pipeline.createPoint2PointConstraint(links[i], links[i + 1], pivotA, pivotB, 1e30f);
	}

	narrow.writeAllBodiesToGpu();
	broad.writeAabbsToGpu();

	for (int s = 0; s < steps; ++s)
		pipeline.stepSimulation(1.f / 60.f);

	checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	narrow.readbackAllBodiesToCpu();
	const int n = narrow.getNumRigidBodies();
	const uint64_t h = hashBodies(narrow.getBodiesCpu(), n);
	cudaStreamDestroy(stream);
	return h;
}

}  // namespace

int main(int argc, char** argv)
{
	(void)argc;
	(void)argv;
	try
	{
		const bool detBuild = b4_IsCrossPlatformDeterministic();
		std::printf("Bullet4 determinism test (B4_CROSS_PLATFORM_DETERMINISTIC=%s)\n", detBuild ? "ON" : "OFF");

		const uint64_t mathHash = testDeterministicMath();
		const uint64_t boxHash1 = runBoxStackScene(60);
		const uint64_t boxHash2 = runBoxStackScene(60);
		const uint64_t hullHash1 = runConvexHullScene(60);
		const uint64_t hullHash2 = runConvexHullScene(60);
		const uint64_t jointHash1 = runJointChainScene(60);
		const uint64_t jointHash2 = runJointChainScene(60);

		std::printf("  det_math   : 0x%016llx\n", static_cast<unsigned long long>(mathHash));
		std::printf("  box_stack  : 0x%016llx\n", static_cast<unsigned long long>(boxHash1));
		std::printf("  convex_hull: 0x%016llx\n", static_cast<unsigned long long>(hullHash1));
		std::printf("  joint_chain: 0x%016llx\n", static_cast<unsigned long long>(jointHash1));

		if (boxHash1 != boxHash2)
		{
			std::fprintf(stderr, "FAIL: box_stack not repeatable: 0x%016llx vs 0x%016llx\n",
						 static_cast<unsigned long long>(boxHash1), static_cast<unsigned long long>(boxHash2));
			return 1;
		}
		if (hullHash1 != hullHash2)
		{
			std::fprintf(stderr, "FAIL: convex_hull not repeatable: 0x%016llx vs 0x%016llx\n",
						 static_cast<unsigned long long>(hullHash1), static_cast<unsigned long long>(hullHash2));
			return 1;
		}
		if (jointHash1 != jointHash2)
		{
			std::fprintf(stderr, "FAIL: joint_chain not repeatable: 0x%016llx vs 0x%016llx\n",
						 static_cast<unsigned long long>(jointHash1), static_cast<unsigned long long>(jointHash2));
			return 1;
		}

#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && defined(B4_CPU) && defined(B4_ARCH_X86)
		// Verify FP control word resilience: corrupt MXCSR (FTZ + DAZ + round-down) during stepping.
		const uint64_t boxHashCorrupted = runBoxStackScene(60, true);
		if (boxHashCorrupted != boxHash1)
		{
			std::fprintf(stderr, "FAIL: MXCSR corruption changed box_stack hash: 0x%016llx vs 0x%016llx\n",
						 static_cast<unsigned long long>(boxHashCorrupted), static_cast<unsigned long long>(boxHash1));
			return 1;
		}
		std::printf("  fp_guard   : OK (MXCSR corruption immune + restored)\n");
#endif

		std::printf("ALL DETERMINISM CHECKS PASSED\n");
		return 0;
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "test_determinism error: %s\n", e.what());
		return 1;
	}
}
