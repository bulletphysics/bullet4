// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Standalone broadphase unit & parity test suite (zero STL, zero RTTI, zero exceptions).

Strictly depends ONLY on bullet4/broadphase, bullet4/common, bullet4/parallel, and bullet4/shared
(zero narrowphase or solver includes), verifying layer independence alongside correctness:
  1. Edge cases (0, 1, 1+1, 1+4, touching, disjoint, static-only) across SAP, LBVH, and CPU DBVH
  2. Multi-step moving 3D + static ground/obstacle pair-set parity vs O(N^2) brute-force oracle
  3. Static-frame pair-cache safety under in-place downstream pair buffer mutation
  4. Mid-simulation dynamic proxy insertion (createProxy after stepping)
  5. SapPairFilter world isolation and group/mask filtering (SAP + CPU DBVH)
  6. b4_GpuRobotBroadphaseCUDA aggregate & self-candidate pair parity (wrapping SAP, LBVH, CPU DBVH)
  7. Deep b4_DynamicAabbTree unit tests (B4_CPU): incremental create/update/destroy + validate(),
     queryAabb(), rayCast() (axis-aligned, inside-box, early-out, miss), movedOnly self-pairs,
     1-static-leaf vs 2000-dynamic-leaf cross-pairs, SAH needsRebuild() gating, and 1T vs 4T
     bit-identical pair-order determinism.
*/

#ifdef B4_CPU
#include "bullet4/broadphase/dynamic_aabb_tree.h"
#include "bullet4/broadphase/dynamic_bvh_broadphase.h"
#endif
#include "bullet4/broadphase/gpu_broadphase_interface_cuda.h"
#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_robot_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/common/array.h"
#include "bullet4/common/sort.h"
#include "bullet4/common/vector3.h"
#include "bullet4/parallel/cuda_array.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace
{
int g_failures = 0;

void check(bool cond, const char* msg)
{
	if (!cond)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_broadphase: %s\n", msg);
	}
}

void checkInt(int got, int want, const char* msg)
{
	if (got != want)
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_broadphase: %s (got %d, want %d)\n", msg, got, want);
	}
}

// Deterministic 24-bit LCG (portable across platforms; avoids 15-bit MSVC RAND_MAX).
struct Rng
{
	uint32_t s = 0x12345678u;
	float uniform01()
	{
		s = s * 1664525u + 1013904223u;
		return float(s >> 8) * (1.0f / 16777216.0f);
	}
	float range(float lo, float hi) { return lo + (hi - lo) * uniform01(); }
};

struct BoxSpec
{
	float mn[3];
	float mx[3];
	int id;
	bool isLarge;
};

inline bool overlapBoxes(const float aMin[3], const float aMax[3], const float bMin[3], const float bMax[3])
{
	return !(aMin[0] > bMax[0] || aMax[0] < bMin[0] || aMin[1] > bMax[1] || aMax[1] < bMin[1] || aMin[2] > bMax[2] ||
			 aMax[2] < bMin[2]);
}

inline uint64_t packPairKey(int a, int b)
{
	const uint32_t lo = uint32_t(a < b ? a : b);
	const uint32_t hi = uint32_t(a < b ? b : a);
	return (uint64_t(lo) << 32) | uint64_t(hi);
}

void bruteForcePairs(const b4_Array<BoxSpec>& boxes, b4_Array<uint64_t>& outKeys,
					 b4_cuda::SapPairFilter filter = {})
{
	outKeys.clear();
	const int n = int(boxes.size());
	for (int i = 0; i < n; ++i)
	{
		for (int j = i + 1; j < n; ++j)
		{
			if (boxes[size_t(i)].isLarge && boxes[size_t(j)].isLarge) continue;
			if (!overlapBoxes(boxes[size_t(i)].mn, boxes[size_t(i)].mx, boxes[size_t(j)].mn, boxes[size_t(j)].mx))
				continue;
			if (filter.active() && !filter.allows(boxes[size_t(i)].id, boxes[size_t(j)].id)) continue;
			outKeys.push_back(packPairKey(boxes[size_t(i)].id, boxes[size_t(j)].id));
		}
	}
	b4_Sort(outKeys.begin(), outKeys.end());
}

void readPairsSortedKeys(b4_GpuBroadphaseInterfaceCUDA* bp, cudaStream_t stream, b4_Array<uint64_t>& outKeys,
						 b4_Array<b4_cuInt4>* rawOut = nullptr)
{
	cudaStreamSynchronize(stream);
	const int n = bp->getNumOverlap();
	outKeys.clear();
	if (rawOut) rawOut->clear();
	if (n <= 0) return;

	b4_Array<b4_cuInt4> raw;
	raw.resizeNoInit(size_t(n));
	cudaMemcpy(raw.data(), bp->getOverlappingPairBuffer(), size_t(n) * sizeof(b4_cuInt4), cudaMemcpyDeviceToHost);

	outKeys.resizeNoInit(size_t(n));
	for (int i = 0; i < n; ++i)
	{
		check(raw[size_t(i)].x != raw[size_t(i)].y, "self-pair emitted");
		outKeys[size_t(i)] = packPairKey(raw[size_t(i)].x, raw[size_t(i)].y);
	}
	b4_Sort(outKeys.begin(), outKeys.end());

	// Verify zero duplicate pairs.
	for (int i = 1; i < n; ++i)
	{
		if (outKeys[size_t(i)] == outKeys[size_t(i - 1)])
		{
			++g_failures;
			std::fprintf(stderr, "FAIL test_broadphase: duplicate pair emitted (%u, %u)\n",
						 unsigned(outKeys[size_t(i)] >> 32), unsigned(outKeys[size_t(i)] & 0xffffffffu));
			break;
		}
	}
	if (rawOut)
	{
		rawOut->resizeNoInit(size_t(n));
		for (int i = 0; i < n; ++i) (*rawOut)[size_t(i)] = raw[size_t(i)];
	}
}

void compareKeySets(const b4_Array<uint64_t>& got, const b4_Array<uint64_t>& want, const char* label)
{
	if (got.size() != want.size())
	{
		++g_failures;
		std::fprintf(stderr, "FAIL test_broadphase [%s]: pair count mismatch (got %zu, want %zu)\n", label,
					 got.size(), want.size());
		return;
	}
	for (size_t i = 0; i < got.size(); ++i)
	{
		if (got[i] != want[i])
		{
			++g_failures;
			std::fprintf(stderr, "FAIL test_broadphase [%s]: pair[%zu] mismatch (got (%u,%u), want (%u,%u))\n", label,
						 i, unsigned(got[i] >> 32), unsigned(got[i] & 0xffffffffu), unsigned(want[i] >> 32),
						 unsigned(want[i] & 0xffffffffu));
			return;
		}
	}
}

void uploadUpdatedAabbs(b4_GpuBroadphaseInterfaceCUDA* bp, const b4_Array<BoxSpec>& boxes, cudaStream_t stream)
{
	const auto& cpuAabbs = bp->getAllAabbsCPU();
	const int n = int(boxes.size());
	b4_Array<b4_SapAabbCUDA> host;
	host.resizeNoInit(size_t(n));
	for (int i = 0; i < n; ++i)
	{
		b4_SapAabbCUDA a = cpuAabbs[i];
		for (int k = 0; k < 3; ++k)
		{
			a.m_min[k] = boxes[size_t(i)].mn[k];
			a.m_max[k] = boxes[size_t(i)].mx[k];
		}
		host[size_t(i)] = a;
	}
	if (n > 0)
	{
		cudaMemcpyAsync(bp->getAabbBufferWS(), host.data(), size_t(n) * sizeof(b4_SapAabbCUDA), cudaMemcpyHostToDevice,
						stream);
	}
}

b4_GpuBroadphaseInterfaceCUDA* makeBroadphase(int kind, cudaStream_t stream)
{
	if (kind == 0) return new b4_GpuSapBroadphaseCUDA(stream);
	if (kind == 1) return new b4_GpuParallelLinearBvhBroadphaseCUDA(stream);
#ifdef B4_CPU
	if (kind == 2) return new b4_DynamicBvhBroadphase(stream);
#endif
	return nullptr;
}

const char* broadphaseLabel(int kind)
{
	if (kind == 0) return "SAP";
	if (kind == 1) return "LBVH";
	return "DBVH";
}

// ============================================================================================================
// Suite A: Edge cases, multi-step motion parity, static pair-cache mutation safety, mid-sim proxy spawn
// ============================================================================================================
void runEdgeCase(int bpKind, const char* caseName, const b4_Array<BoxSpec>& boxes, cudaStream_t stream)
{
	b4_GpuBroadphaseInterfaceCUDA* bp = makeBroadphase(bpKind, stream);
	for (size_t i = 0; i < boxes.size(); ++i)
	{
		const BoxSpec& b = boxes[i];
		const b4_Vector3 lo = b4_MakeVector3(b.mn[0], b.mn[1], b.mn[2]);
		const b4_Vector3 hi = b4_MakeVector3(b.mx[0], b.mx[1], b.mx[2]);
		if (b.isLarge)
			bp->createLargeProxy(lo, hi, b.id, 1, 1);
		else
			bp->createProxy(lo, hi, b.id, 1, 1);
	}
	bp->writeAabbsToGpu();
	bp->calculateOverlappingPairs(4096);

	b4_Array<uint64_t> got, want;
	readPairsSortedKeys(bp, stream, got);
	bruteForcePairs(boxes, want);

	char label[128];
	std::snprintf(label, sizeof(label), "%s/%s", broadphaseLabel(bpKind), caseName);
	compareKeySets(got, want, label);
	delete bp;
}

void testBroadphaseInterfaces(cudaStream_t stream)
{
#ifdef B4_CPU
	const int numKinds = 3;
#else
	const int numKinds = 2;
#endif

	for (int kind = 0; kind < numKinds; ++kind)
	{
		// 1. Empty scene
		{
			b4_Array<BoxSpec> boxes;
			runEdgeCase(kind, "empty", boxes, stream);
		}
		// 2. Single dynamic box
		{
			b4_Array<BoxSpec> boxes;
			boxes.push_back(BoxSpec{{0, 0, 0}, {1, 1, 1}, 0, false});
			runEdgeCase(kind, "single_dyn", boxes, stream);
		}
		// 3. Single dynamic + single static ground (overlapping)
		{
			b4_Array<BoxSpec> boxes;
			boxes.push_back(BoxSpec{{-50, -1, -50}, {50, 0, 50}, 0, true});
			boxes.push_back(BoxSpec{{-0.5f, -0.1f, -0.5f}, {0.5f, 0.9f, 0.5f}, 1, false});
			runEdgeCase(kind, "single_dyn_on_ground", boxes, stream);
		}
		// 4. Touching boundary vs strictly disjoint
		{
			b4_Array<BoxSpec> boxes;
			boxes.push_back(BoxSpec{{0, 0, 0}, {1, 1, 1}, 0, false});
			boxes.push_back(BoxSpec{{1, 0, 0}, {2, 1, 1}, 1, false});       // touches box 0 at x=1
			boxes.push_back(BoxSpec{{2.01f, 0, 0}, {3, 1, 1}, 2, false});   // strictly disjoint
			runEdgeCase(kind, "touching_and_disjoint", boxes, stream);
		}
		// 5. Static-only scene (must emit ZERO pairs)
		{
			b4_Array<BoxSpec> boxes;
			for (int i = 0; i < 8; ++i) boxes.push_back(BoxSpec{{-2, -2, -2}, {2, 2, 2}, i, true});
			runEdgeCase(kind, "static_only_zero_pairs", boxes, stream);
		}
		// 6. Multi-step moving 3D bodies + static ground + static obstacles + static-frame cache mutation safety
		{
			Rng rng{0xC0FFEE11u + uint32_t(kind)};
			const int nStatic = 17;  // 1 ground + 16 obstacles
			const int nDyn = 256;
			b4_Array<BoxSpec> boxes;
			boxes.reserve(size_t(nStatic + nDyn));
			boxes.push_back(BoxSpec{{-30, -1, -30}, {30, 0, 30}, 0, true});
			for (int i = 1; i < nStatic; ++i)
			{
				const float cx = rng.range(-12, 12), cy = rng.range(0, 6), cz = rng.range(-12, 12);
				const float r = rng.range(0.5f, 1.5f);
				boxes.push_back(BoxSpec{{cx - r, cy - r, cz - r}, {cx + r, cy + r, cz + r}, i, true});
			}
			b4_Array<float> vel;
			vel.resizeNoInit(size_t(nDyn * 3));
			for (int i = 0; i < nDyn; ++i)
			{
				const float cx = rng.range(-10, 10), cy = rng.range(-0.2f, 8), cz = rng.range(-10, 10);
				const float r = rng.range(0.3f, 0.9f);
				boxes.push_back(BoxSpec{{cx - r, cy - r, cz - r}, {cx + r, cy + r, cz + r}, nStatic + i, false});
				vel[size_t(3 * i + 0)] = rng.range(-1.5f, 1.5f);
				vel[size_t(3 * i + 1)] = rng.range(-1.5f, 1.5f);
				vel[size_t(3 * i + 2)] = rng.range(-1.5f, 1.5f);
			}

			b4_GpuBroadphaseInterfaceCUDA* bp = makeBroadphase(kind, stream);
			for (size_t i = 0; i < boxes.size(); ++i)
			{
				const BoxSpec& b = boxes[i];
				const b4_Vector3 lo = b4_MakeVector3(b.mn[0], b.mn[1], b.mn[2]);
				const b4_Vector3 hi = b4_MakeVector3(b.mx[0], b.mx[1], b.mx[2]);
				if (b.isLarge)
					bp->createLargeProxy(lo, hi, b.id, 1, 1);
				else
					bp->createProxy(lo, hi, b.id, 1, 1);
			}
			bp->writeAabbsToGpu();

			const int maxPairs = 32768;
			b4_Array<uint64_t> got, want;
			for (int step = 0; step < 12; ++step)
			{
				// Steps 4 & 5: intentionally static (zero AABB movement) after mutating pair buffer in place!
				if (step != 4 && step != 5)
				{
					for (int i = 0; i < nDyn; ++i)
					{
						BoxSpec& b = boxes[size_t(nStatic + i)];
						for (int k = 0; k < 3; ++k)
						{
							const float d = vel[size_t(3 * i + k)];
							b.mn[k] += d;
							b.mx[k] += d;
							if (b.mn[k] < -12.f || b.mx[k] > 12.f) vel[size_t(3 * i + k)] = -d;
						}
					}
				}
				uploadUpdatedAabbs(bp, boxes, stream);
				bp->calculateOverlappingPairs(maxPairs);

				b4_Array<b4_cuInt4> raw;
				readPairsSortedKeys(bp, stream, got, &raw);
				bruteForcePairs(boxes, want);

				char label[128];
				std::snprintf(label, sizeof(label), "%s/moving_step_%d", broadphaseLabel(kind), step);
				compareKeySets(got, want, label);

				// Simulate downstream pipeline mutating m_overlappingPairs in place before next static step!
				if (step == 3 && !raw.empty())
				{
					for (size_t p = 0; p < raw.size(); ++p)
					{
						raw[p].x = -999;
						raw[p].y = -999;
						raw[p].z = 12345;
						raw[p].w = 54321;
					}
					cudaMemcpy(bp->getOverlappingPairBuffer(), raw.data(), raw.size() * sizeof(b4_cuInt4),
							   cudaMemcpyHostToDevice);
				}
			}

			// 7. Mid-simulation dynamic proxy insertion (e.g. Drop Heavy Sphere / Shoot Ball)
			const int newId = nStatic + nDyn;
			BoxSpec spawned{{-1.5f, -0.5f, -1.5f}, {1.5f, 3.5f, 1.5f}, newId, false};
			boxes.push_back(spawned);
			// Sync CPU AABBs with latest positions before adding proxy + writeAabbsToGpu (matches pipeline spawn).
			for (size_t i = 0; i + 1 < boxes.size(); ++i)
			{
				b4_SapAabbCUDA& dst = bp->getAllAabbsCPU()[int(i)];
				for (int k = 0; k < 3; ++k)
				{
					dst.m_min[k] = boxes[i].mn[k];
					dst.m_max[k] = boxes[i].mx[k];
				}
			}
			bp->createProxy(b4_MakeVector3(spawned.mn[0], spawned.mn[1], spawned.mn[2]),
							b4_MakeVector3(spawned.mx[0], spawned.mx[1], spawned.mx[2]), newId, 1, 1);
			bp->writeAabbsToGpu();
			bp->calculateOverlappingPairs(maxPairs);
			readPairsSortedKeys(bp, stream, got);
			bruteForcePairs(boxes, want);
			char spawnLabel[128];
			std::snprintf(spawnLabel, sizeof(spawnLabel), "%s/mid_sim_spawn", broadphaseLabel(kind));
			compareKeySets(got, want, spawnLabel);

			delete bp;
		}
	}
}

// ============================================================================================================
// Suite B: SapPairFilter (world isolation + group/mask + disabled bodies) on SAP & CPU DBVH
// ============================================================================================================
void testPairFilters(cudaStream_t stream)
{
	const int n = 48;
	b4_Array<BoxSpec> boxes;
	b4_Array<int> worlds;
	b4_Array<b4_cuInt2> masks;
	boxes.reserve(size_t(n));
	worlds.resizeNoInit(size_t(n));
	masks.resizeNoInit(size_t(n));

	// Place all boxes in a dense cluster so nearly every pair overlaps geometrically; filter must do the work.
	Rng rng{0x99887766u};
	for (int i = 0; i < n; ++i)
	{
		const bool large = (i < 4);
		const float cx = rng.range(-1.0f, 1.0f), cy = rng.range(-1.0f, 1.0f), cz = rng.range(-1.0f, 1.0f);
		boxes.push_back(BoxSpec{{cx - 1.2f, cy - 1.2f, cz - 1.2f}, {cx + 1.2f, cy + 1.2f, cz + 1.2f}, i, large});
		worlds[size_t(i)] = (i == 0) ? -1 : (i % 3);  // body 0 shared across all worlds; others split into 3 worlds
		if (i % 7 == 0)
			masks[size_t(i)] = b4_cuMakeInt2(0, 0);  // disabled
		else if (i % 2 == 0)
			masks[size_t(i)] = b4_cuMakeInt2(1, 3);  // group 1, collides with 1|2
		else
			masks[size_t(i)] = b4_cuMakeInt2(2, 1);  // group 2, collides only with 1
	}

	b4_CudaArray<int> dWorlds(stream);
	b4_CudaArray<b4_cuInt2> dMasks(stream);
	dWorlds.resize(size_t(n));
	dMasks.resize(size_t(n));
	dWorlds.copyFromHostPointer(worlds.data(), size_t(n));
	dMasks.copyFromHostPointer(masks.data(), size_t(n));

	b4_cuda::SapPairFilter hostFilter{worlds.data(), masks.data(), n};
	b4_cuda::SapPairFilter devFilter{dWorlds.getDeviceBuffer(), dMasks.getDeviceBuffer(), n};

	b4_Array<uint64_t> want;
	bruteForcePairs(boxes, want, hostFilter);
	check(!want.empty(), "filter test must produce non-empty valid pairs");

	auto runWithFilter = [&](b4_GpuBroadphaseInterfaceCUDA* bp, const char* name) {
		for (int i = 0; i < n; ++i)
		{
			const b4_Vector3 lo = b4_MakeVector3(boxes[size_t(i)].mn[0], boxes[size_t(i)].mn[1], boxes[size_t(i)].mn[2]);
			const b4_Vector3 hi = b4_MakeVector3(boxes[size_t(i)].mx[0], boxes[size_t(i)].mx[1], boxes[size_t(i)].mx[2]);
			if (boxes[size_t(i)].isLarge)
				bp->createLargeProxy(lo, hi, i, 1, 1);
			else
				bp->createProxy(lo, hi, i, 1, 1);
		}
		bp->writeAabbsToGpu();
		bp->calculateOverlappingPairs(8192);
		b4_Array<uint64_t> got;
		readPairsSortedKeys(bp, stream, got);
		compareKeySets(got, want, name);
	};

	{
		b4_GpuSapBroadphaseCUDA sap(stream);
		sap.setPairFilter(devFilter);
		runWithFilter(&sap, "SAP/pair_filter");
	}
	{
		b4_GpuParallelLinearBvhBroadphaseCUDA lbvh(stream);
		lbvh.setPairFilter(devFilter);
		runWithFilter(&lbvh, "LBVH/pair_filter");
	}
#ifdef B4_CPU
	{
		b4_DynamicBvhBroadphase dbvh(stream);
		dbvh.setPairFilter(devFilter);
		runWithFilter(&dbvh, "DBVH/pair_filter");
	}
#endif
}

// ============================================================================================================
// Suite C: b4_GpuRobotBroadphaseCUDA wrapping SAP, LBVH, and (on CPU) DBVH
// ============================================================================================================
void testRobotBroadphase(cudaStream_t stream)
{
	// 1 static ground + 8 robots * 4 links + 2 free dynamic bodies = 35 bodies
	const int numRobots = 8;
	const int linksPerRobot = 4;
	const int totalBodies = 1 + numRobots * linksPerRobot + 2;

	b4_Array<BoxSpec> boxes;
	b4_Array<int> bodyRobot;
	b4_Array<b4_cuInt2> selfCandidates;
	boxes.reserve(size_t(totalBodies));
	bodyRobot.resizeNoInit(size_t(totalBodies));

	boxes.push_back(BoxSpec{{-20, -1, -20}, {20, 0, 20}, 0, true});
	bodyRobot[0] = -1;

	for (int r = 0; r < numRobots; ++r)
	{
		// Place adjacent robots close enough so some robots overlap each other and some don't.
		const float rx = (r % 4) * 1.4f - 2.1f;
		const float rz = (r / 4) * 1.8f - 0.9f;
		const int base = 1 + r * linksPerRobot;
		for (int l = 0; l < linksPerRobot; ++l)
		{
			const float cx = rx + float(l) * 0.35f;
			const float cy = 0.25f * float(l) - 0.05f;  // link 0 touches ground
			boxes.push_back(BoxSpec{{cx - 0.3f, cy - 0.3f, rz - 0.3f}, {cx + 0.3f, cy + 0.3f, rz + 0.3f}, base + l, false});
			bodyRobot[size_t(base + l)] = r;
		}
		// Only non-adjacent self-collision candidate pairs (0,2), (0,3), (1,3).
		selfCandidates.push_back(b4_cuMakeInt2(base + 0, base + 2));
		selfCandidates.push_back(b4_cuMakeInt2(base + 0, base + 3));
		selfCandidates.push_back(b4_cuMakeInt2(base + 1, base + 3));
	}
	// Two free dynamic bodies overlapping robots and ground
	boxes.push_back(BoxSpec{{-1.0f, -0.2f, -0.5f}, {1.0f, 1.0f, 0.5f}, totalBodies - 2, false});
	bodyRobot[size_t(totalBodies - 2)] = -1;
	boxes.push_back(BoxSpec{{0.5f, 0.2f, -0.5f}, {2.0f, 1.2f, 0.8f}, totalBodies - 1, false});
	bodyRobot[size_t(totalBodies - 1)] = -1;

	// Build exact oracle: inter-robot / free-body / ground overlaps + overlapping selfCandidates.
	b4_Array<uint64_t> want;
	for (int i = 0; i < totalBodies; ++i)
	{
		for (int j = i + 1; j < totalBodies; ++j)
		{
			if (boxes[size_t(i)].isLarge && boxes[size_t(j)].isLarge) continue;
			if (bodyRobot[size_t(i)] >= 0 && bodyRobot[size_t(i)] == bodyRobot[size_t(j)]) continue;
			if (overlapBoxes(boxes[size_t(i)].mn, boxes[size_t(i)].mx, boxes[size_t(j)].mn, boxes[size_t(j)].mx))
				want.push_back(packPairKey(i, j));
		}
	}
	for (size_t c = 0; c < selfCandidates.size(); ++c)
	{
		const int a = selfCandidates[c].x, b = selfCandidates[c].y;
		if (overlapBoxes(boxes[size_t(a)].mn, boxes[size_t(a)].mx, boxes[size_t(b)].mn, boxes[size_t(b)].mx))
			want.push_back(packPairKey(a, b));
	}
	b4_Sort(want.begin(), want.end());

	auto runRobot = [&](b4_GpuRobotBroadphaseCUDA::Factory factory, const char* name) {
		b4_GpuRobotBroadphaseCUDA bp(stream, factory);
		for (int i = 0; i < totalBodies; ++i)
		{
			const b4_Vector3 lo = b4_MakeVector3(boxes[size_t(i)].mn[0], boxes[size_t(i)].mn[1], boxes[size_t(i)].mn[2]);
			const b4_Vector3 hi = b4_MakeVector3(boxes[size_t(i)].mx[0], boxes[size_t(i)].mx[1], boxes[size_t(i)].mx[2]);
			if (boxes[size_t(i)].isLarge)
				bp.createLargeProxy(lo, hi, i, 1, 1);
			else
				bp.createProxy(lo, hi, i, 1, 1);
		}
		bp.writeAabbsToGpu();
		bp.setAggregates(bodyRobot.span(), selfCandidates.span(), 1u);
		bp.calculateOverlappingPairs(4096);

		b4_Array<uint64_t> got;
		readPairsSortedKeys(&bp, stream, got);
		compareKeySets(got, want, name);
	};

	runRobot([](cudaStream_t s) -> b4_GpuBroadphaseInterfaceCUDA* { return new b4_GpuSapBroadphaseCUDA(s); },
			 "Robot/SAP");
	runRobot(
		[](cudaStream_t s) -> b4_GpuBroadphaseInterfaceCUDA* { return new b4_GpuParallelLinearBvhBroadphaseCUDA(s); },
		"Robot/LBVH");
#ifdef B4_CPU
	runRobot([](cudaStream_t s) -> b4_GpuBroadphaseInterfaceCUDA* { return new b4_DynamicBvhBroadphase(s); },
			 "Robot/DBVH");
#endif
}

// ============================================================================================================
// Suite D: Deep b4_DynamicAabbTree unit tests (B4_CPU only)
// ============================================================================================================
#ifdef B4_CPU
bool rayBoxIntersect(const float o[3], const float d[3], float maxT, const float mn[3], const float mx[3], float& outT)
{
	float tmin = 0.0f;
	float tmax = maxT;
	for (int a = 0; a < 3; ++a)
	{
		if (std::fabs(d[a]) < 1e-12f)
		{
			if (o[a] < mn[a] || o[a] > mx[a]) return false;
		}
		else
		{
			const float inv = 1.0f / d[a];
			float t0 = (mn[a] - o[a]) * inv;
			float t1 = (mx[a] - o[a]) * inv;
			if (t0 > t1)
			{
				const float tmp = t0;
				t0 = t1;
				t1 = tmp;
			}
			if (t0 > tmin) tmin = t0;
			if (t1 < tmax) tmax = t1;
			if (tmin > tmax) return false;
		}
	}
	outT = tmin;
	return true;
}

void testDynamicAabbTreeUnit()
{
	// 1. Incremental create, update, destroy, refit, rebuild + validate() at every step
	{
		b4_DynamicAabbTree tree;
		check(tree.validate(), "empty tree validate");
		Rng rng{0x42424242u};
		const int n = 300;
		b4_Array<int> pids;
		b4_Array<BoxSpec> boxes;
		b4_Array<bool> alive;
		pids.resizeNoInit(size_t(n));
		boxes.resizeNoInit(size_t(n));
		alive.resizeNoInit(size_t(n));

		for (int i = 0; i < n; ++i)
		{
			const float cx = rng.range(-10, 10), cy = rng.range(-10, 10), cz = rng.range(-10, 10);
			const float r = rng.range(0.2f, 1.0f);
			boxes[size_t(i)] = BoxSpec{{cx - r, cy - r, cz - r}, {cx + r, cy + r, cz + r}, i, false};
			pids[size_t(i)] = tree.createProxy(boxes[size_t(i)].mn, boxes[size_t(i)].mx, i);
			alive[size_t(i)] = true;
		}
		checkInt(tree.getProxyCount(), n, "tree proxy count after insert");
		check(tree.validate(), "tree validate after incremental inserts");

		tree.rebuild(true);
		check(tree.isDfsOrdered() && tree.validate(), "tree validate after full rebuild");

		// Destroy every 3rd proxy
		int aliveCount = n;
		for (int i = 0; i < n; i += 3)
		{
			tree.destroyProxy(pids[size_t(i)]);
			alive[size_t(i)] = false;
			--aliveCount;
		}
		checkInt(tree.getProxyCount(), aliveCount, "tree proxy count after destroys");
		check(tree.validate(), "tree validate after destroys");
		tree.rebuild(true);
		check(tree.validate(), "tree validate after post-destroy rebuild");

		// Move 30% of surviving proxies, test movedOnly=true self-pairs vs oracle!
		b4_Array<bool> moved(size_t(n), false);
		for (int i = 0; i < n; ++i)
		{
			if (!alive[size_t(i)] || (i % 5 != 1)) continue;
			for (int a = 0; a < 3; ++a)
			{
				const float d = rng.range(-1.0f, 1.0f);
				boxes[size_t(i)].mn[a] += d;
				boxes[size_t(i)].mx[a] += d;
			}
			check(tree.updateProxy(pids[size_t(i)], boxes[size_t(i)].mn, boxes[size_t(i)].mx), "updateProxy moved");
			moved[size_t(i)] = true;
		}
		tree.refit();
		check(tree.validate(), "tree validate after refit");

		b4_Array<b4_cuInt4> movedPairs;
		movedPairs.resizeNoInit(16384);
		const int gotCount = tree.findSelfPairs(movedPairs.data(), 16384, /*movedOnly=*/true);
		b4_Array<uint64_t> gotKeys, wantKeys;
		for (int i = 0; i < gotCount; ++i) gotKeys.push_back(packPairKey(movedPairs[size_t(i)].x, movedPairs[size_t(i)].y));
		b4_Sort(gotKeys.begin(), gotKeys.end());
		for (int i = 0; i < n; ++i)
		{
			if (!alive[size_t(i)]) continue;
			for (int j = i + 1; j < n; ++j)
			{
				if (!alive[size_t(j)]) continue;
				if (!moved[size_t(i)] && !moved[size_t(j)]) continue;
				if (overlapBoxes(boxes[size_t(i)].mn, boxes[size_t(i)].mx, boxes[size_t(j)].mn, boxes[size_t(j)].mx))
					wantKeys.push_back(packPairKey(i, j));
			}
		}
		b4_Sort(wantKeys.begin(), wantKeys.end());
		compareKeySets(gotKeys, wantKeys, "DynamicAabbTree/movedOnly_self_pairs");

		// Partial rebuild(false)
		tree.rebuild(false);
		check(tree.validate() && !tree.hasMoved(), "tree validate after partial rebuild");

		// 2. queryAabb parity vs brute force
		for (int q = 0; q < 20; ++q)
		{
			const float cx = rng.range(-11, 11), cy = rng.range(-11, 11), cz = rng.range(-11, 11);
			const float r = rng.range(0.5f, 4.0f);
			const float qMin[3] = {cx - r, cy - r, cz - r};
			const float qMax[3] = {cx + r, cy + r, cz + r};
			b4_Array<int> gotIds, wantIds;
			tree.queryAabb(
				qMin, qMax,
				[](int /*pid*/, int userData, void* ctx) -> bool {
					static_cast<b4_Array<int>*>(ctx)->push_back(userData);
					return true;
				},
				&gotIds);
			for (int i = 0; i < n; ++i)
				if (alive[size_t(i)] && overlapBoxes(qMin, qMax, boxes[size_t(i)].mn, boxes[size_t(i)].mx))
					wantIds.push_back(i);
			b4_Sort(gotIds.begin(), gotIds.end());
			b4_Sort(wantIds.begin(), wantIds.end());
			checkInt(int(gotIds.size()), int(wantIds.size()), "queryAabb count");
			for (size_t k = 0; k < gotIds.size() && k < wantIds.size(); ++k)
				checkInt(gotIds[k], wantIds[k], "queryAabb id");
		}

		// 3. rayCast closest-hit parity vs brute force (diagonal, axis-aligned, inside-box, miss)
		struct RayCtx
		{
			const BoxSpec* boxes;
			float o[3];
			float d[3];
			int bestId;
			float bestT;
		};
		for (int r = 0; r < 50; ++r)
		{
			float o[3] = {rng.range(-14, 14), rng.range(-14, 14), rng.range(-14, 14)};
			float d[3] = {rng.range(-1, 1), rng.range(-1, 1), rng.range(-1, 1)};
			if (r < 6)
			{
				// Pure axis-aligned rays (two zero components: tests zero-dir slab handling!)
				d[0] = d[1] = d[2] = 0.0f;
				d[r % 3] = (r < 3) ? 1.0f : -1.0f;
			}
			else if (r == 6)
			{
				// Ray starting strictly inside a living box
				for (int i = 0; i < n; ++i)
				{
					if (!alive[size_t(i)]) continue;
					for (int a = 0; a < 3; ++a) o[a] = 0.5f * (boxes[size_t(i)].mn[a] + boxes[size_t(i)].mx[a]);
					break;
				}
			}
			else if (r == 7)
			{
				// Guaranteed miss ray far outside all boxes
				o[0] = 100.f;
				o[1] = 100.f;
				o[2] = 100.f;
				d[0] = 1.f;
				d[1] = 0.f;
				d[2] = 0.f;
			}
			const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
			if (len > 1e-6f)
			{
				d[0] /= len;
				d[1] /= len;
				d[2] /= len;
			}
			const float maxT = 40.0f;

			RayCtx rctx{boxes.data(), {o[0], o[1], o[2]}, {d[0], d[1], d[2]}, -1, maxT};
			tree.rayCast(
				o, d, maxT,
				[](int /*pid*/, int userData, void* raw) -> float {
					RayCtx& c = *static_cast<RayCtx*>(raw);
					float t = c.bestT;
					if (rayBoxIntersect(c.o, c.d, c.bestT, c.boxes[userData].mn, c.boxes[userData].mx, t))
					{
						if (t < c.bestT || (t == c.bestT && (c.bestId < 0 || userData < c.bestId)))
						{
							c.bestT = t;
							c.bestId = userData;
						}
					}
					return c.bestT;
				},
				&rctx);

			int wantId = -1;
			float wantT = maxT;
			for (int i = 0; i < n; ++i)
			{
				if (!alive[size_t(i)]) continue;
				float t = wantT;
				if (rayBoxIntersect(o, d, wantT, boxes[size_t(i)].mn, boxes[size_t(i)].mx, t))
				{
					if (t < wantT || (t == wantT && (wantId < 0 || i < wantId)))
					{
						wantT = t;
						wantId = i;
					}
				}
			}
			check(std::fabs(rctx.bestT - wantT) <= 1e-4f, "rayCast closest-hit t parity");
			if (wantId < 0)
				checkInt(rctx.bestId, -1, "rayCast miss parity");
			else
				check(rctx.bestId >= 0, "rayCast hit parity");
		}
	}

	// 4. SAH needsRebuild() gating: uniform rigid translation should NOT trigger rebuild; chaotic crossing SHOULD!
	{
		b4_DynamicAabbTree tree;
		Rng rng{0x13572468u};
		const int n = 256;
		b4_Array<int> pids;
		b4_Array<BoxSpec> boxes;
		pids.resizeNoInit(size_t(n));
		boxes.resizeNoInit(size_t(n));
		for (int i = 0; i < n; ++i)
		{
			const float cx = rng.range(-10, 10), cy = rng.range(-10, 10), cz = rng.range(-10, 10);
			boxes[size_t(i)] = BoxSpec{{cx - 0.5f, cy - 0.5f, cz - 0.5f}, {cx + 0.5f, cy + 0.5f, cz + 0.5f}, i, false};
			pids[size_t(i)] = tree.createProxy(boxes[size_t(i)].mn, boxes[size_t(i)].mx, i);
		}
		tree.rebuild(true);

		// Uniform translation (e.g. falling block stack): internal surface area unchanged -> needsRebuild() == false!
		for (int i = 0; i < n; ++i)
		{
			boxes[size_t(i)].mn[1] -= 0.05f;
			boxes[size_t(i)].mx[1] -= 0.05f;
			tree.updateProxy(pids[size_t(i)], boxes[size_t(i)].mn, boxes[size_t(i)].mx);
		}
		tree.refit();
		check(!tree.needsRebuild(), "uniform rigid translation should not trigger SAH rebuild");
		tree.clearMoved();

		// Chaotic scrambling: every box jumps to a random location -> internal surface area explodes -> needsRebuild() == true!
		for (int i = 0; i < n; ++i)
		{
			const float cx = rng.range(-10, 10), cy = rng.range(-10, 10), cz = rng.range(-10, 10);
			boxes[size_t(i)].mn[0] = cx - 0.5f;
			boxes[size_t(i)].mn[1] = cy - 0.5f;
			boxes[size_t(i)].mn[2] = cz - 0.5f;
			boxes[size_t(i)].mx[0] = cx + 0.5f;
			boxes[size_t(i)].mx[1] = cy + 0.5f;
			boxes[size_t(i)].mx[2] = cz + 0.5f;
			tree.updateProxy(pids[size_t(i)], boxes[size_t(i)].mn, boxes[size_t(i)].mx);
		}
		tree.refit();
		check(tree.needsRebuild(), "chaotic scrambling must trigger SAH rebuild");
	}

	// 5. Parallel 1-leaf static ground vs 2,500 dynamic boxes + 1T vs 4T bit-identical pair order determinism!
	{
		Rng rng{0xBEEFCAFEu};
		const int nDyn = 2500;
		b4_Array<BoxSpec> boxes;
		boxes.reserve(size_t(nDyn + 1));
		boxes.push_back(BoxSpec{{-40, -1, -40}, {40, 0, 40}, 0, true});
		for (int i = 0; i < nDyn; ++i)
		{
			const float cx = rng.range(-18, 18), cy = rng.range(-0.3f, 8), cz = rng.range(-18, 18);
			boxes.push_back(BoxSpec{{cx - 0.5f, cy - 0.5f, cz - 0.5f}, {cx + 0.5f, cy + 0.5f, cz + 0.5f}, i + 1, false});
		}

		auto runWithThreads = [&](int threads, b4_Array<b4_cuInt4>& outPairs) {
			mmp_cpu::setThreads(threads);
			cudaStream_t s = 0;
			b4_DynamicBvhBroadphase bp(s);
			for (size_t i = 0; i < boxes.size(); ++i)
			{
				const BoxSpec& b = boxes[i];
				const b4_Vector3 lo = b4_MakeVector3(b.mn[0], b.mn[1], b.mn[2]);
				const b4_Vector3 hi = b4_MakeVector3(b.mx[0], b.mx[1], b.mx[2]);
				if (b.isLarge)
					bp.createLargeProxy(lo, hi, b.id, 1, 1);
				else
					bp.createProxy(lo, hi, b.id, 1, 1);
			}
			bp.writeAabbsToGpu();
			bp.calculateOverlappingPairs(131072);
			const int cnt = bp.getNumOverlap();
			outPairs.resizeNoInit(size_t(cnt));
			for (int i = 0; i < cnt; ++i) outPairs[size_t(i)] = bp.getOverlappingPairBuffer()[i];
		};

		const int origThreads = mmp_cpu::hardwareThreads();
		b4_Array<b4_cuInt4> pairs1T, pairs4T;
		runWithThreads(1, pairs1T);
		runWithThreads(4, pairs4T);
		mmp_cpu::setThreads(origThreads);

		checkInt(int(pairs1T.size()), int(pairs4T.size()), "DBVH 1T vs 4T pair count");
		bool exactOrderMatch = (pairs1T.size() == pairs4T.size());
		for (size_t i = 0; exactOrderMatch && i < pairs1T.size(); ++i)
		{
			if (pairs1T[i].x != pairs4T[i].x || pairs1T[i].y != pairs4T[i].y) exactOrderMatch = false;
		}
		check(exactOrderMatch, "DBVH 1T vs 4T bit-identical pair order");

		// Also verify against brute force!
		b4_Array<uint64_t> got, want;
		got.resizeNoInit(pairs4T.size());
		for (size_t i = 0; i < pairs4T.size(); ++i) got[i] = packPairKey(pairs4T[i].x, pairs4T[i].y);
		b4_Sort(got.begin(), got.end());
		bruteForcePairs(boxes, want);
		compareKeySets(got, want, "DBVH/parallel_1leaf_ground_2500_dyn");
	}
}
#endif  // B4_CPU

}  // namespace

int main()
{
	cudaStream_t stream = nullptr;
	cudaStreamCreate(&stream);

	testBroadphaseInterfaces(stream);
	testPairFilters(stream);
	testRobotBroadphase(stream);
#ifdef B4_CPU
	testDynamicAabbTreeUnit();
#endif

	cudaStreamDestroy(stream);

	if (g_failures > 0)
	{
		std::fprintf(stderr, "test_broadphase FAILED (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("ALL BROADPHASE UNIT TESTS PASSED\n");
	return 0;
}
