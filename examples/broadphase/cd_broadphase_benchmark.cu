// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Broadphase benchmarks extracted from Bullet 2's Extras/CDTestFramework
// (CompleteBoxPruning, BipartiteBoxPruning, BulletSAPCompleteBoxPruningTest,
// OpcodeArraySAPTest, and the static/dynamic matrix in CDTestFramework.cpp).
//
// Benchmarks Bullet 4's SAP (b4_GpuSapBroadphaseCUDA) and LBVH (b4_GpuParallelLinearBvhCUDA)
// from a single file on both CUDA (-DB4_CPU=OFF) and multi-threaded CPU (-DB4_CPU=ON).
// On GPU, boxes update in place via updateBoxesKernel, pair counts stay on device, and
// each step replays through a CUDA graph (zero per-step PCIe copies or host syncs).

#ifdef B4_CPU
#include "bullet4/broadphase/dynamic_bvh_broadphase.h"
#endif
#include "bullet4/broadphase/gpu_parallel_linear_bvh_cuda.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/broadphase/kernels/parallel_linear_bvh_cuda.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include "bullet4/shared/launch.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace
{
// Deterministic 24-bit LCG (avoids MSVC's 15-bit RAND_MAX=32767 pileup at large N).
struct CdRng
{
	unsigned s = 1;
	float unit()
	{
		s = s * 1664525u + 1013904223u;
		return float(s >> 8) * (1.f / 16777216.f);
	}
};

// Exact CDTestFramework Lissajous box update (amplitude = 100), in-place on GPU or CPU threads.
// Preserves m_minIndices[3] / m_signedMaxIndices[3] proxy metadata.
__global__ void updateBoxesKernel(b4_SapAabbCUDA* aabbs, const b4_cuFloat4* extents, float* times, int numUpdated,
								  float speed, float amp)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numUpdated) return;
	const float t = (times[i] += speed);
	const float cx = cosf(t * 2.17f) * amp + sinf(t) * (amp * 0.5f);
	const float cy = cosf(t * 1.38f) * amp + sinf(t * amp);
	const float cz = sinf(t * 0.777f) * amp;
	const b4_cuFloat4 e = extents[i];
	aabbs[i].m_min[0] = cx - e.x;
	aabbs[i].m_max[0] = cx + e.x;
	aabbs[i].m_min[1] = cy - e.y;
	aabbs[i].m_max[1] = cy + e.y;
	aabbs[i].m_min[2] = cz - e.z;
	aabbs[i].m_max[2] = cz + e.z;
}

// Holds initial CDTestFramework boxes and device-side motion state (extents + phase).
struct CdScene
{
	b4_AlignedObjectArray<b4_SapAabbCUDA> hAabbs;
	b4_CudaArray<b4_cuFloat4> dExtents;
	b4_CudaArray<float> dTimes;

	CdScene(int n, cudaStream_t stream) : dExtents(stream), dTimes(stream)
	{
		CdRng rng;
		b4_AlignedObjectArray<b4_cuFloat4> hExtents;
		b4_AlignedObjectArray<float> hTimes;
		hAabbs.resize(n);
		hExtents.resize(n);
		hTimes.resize(n);
		for (int i = 0; i < n; ++i)
		{
			const float cx = (rng.unit() - 0.5f) * 100.f;
			const float cy = (rng.unit() - 0.5f) * 10.f;
			const float cz = (rng.unit() - 0.5f) * 100.f;
			const float ex = 2.f + rng.unit() * 2.f;
			const float ey = 2.f + rng.unit() * 2.f;
			const float ez = 2.f + rng.unit() * 2.f;
			b4_SapAabbCUDA& b = hAabbs[i];
			b.m_min[0] = cx - ex;
			b.m_min[1] = cy - ey;
			b.m_min[2] = cz - ez;
			b.m_minIndices[3] = i;
			b.m_max[0] = cx + ex;
			b.m_max[1] = cy + ey;
			b.m_max[2] = cz + ez;
			b.m_signedMaxIndices[3] = i;
			hExtents[i] = b4_cuMakeFloat4(ex, ey, ez, 0.f);
			hTimes[i] = 2000.f * rng.unit();
		}
		dExtents.copyFromHost(hExtents);
		dTimes.copyFromHost(hTimes);
	}

	void update(b4_SapAabbCUDA* aabbs, int count, float speed, float amp, cudaStream_t stream)
	{
		if (count > 0)
			B4_LAUNCH(updateBoxesKernel, (count + 255) / 256, 256, 0, stream)
		(aabbs, dExtents.getDeviceBuffer(), dTimes.getDeviceBuffer(), count, speed, amp);
	}
};

// Reference O(N^2) overlap counter used to validate N <= 1024 cases.
int countPairsBruteForce(const b4_AlignedObjectArray<b4_SapAabbCUDA>& a, bool bipartite)
{
	const int n = a.size(), half = n / 2;
	int count = 0;
	for (int i = 0; i < (bipartite ? half : n); ++i)
		for (int j = bipartite ? half : i + 1; j < n; ++j)
			if (!(a[i].m_min[0] > a[j].m_max[0] || a[i].m_max[0] < a[j].m_min[0] ||
				  a[i].m_min[1] > a[j].m_max[1] || a[i].m_max[1] < a[j].m_min[1] ||
				  a[i].m_min[2] > a[j].m_max[2] || a[i].m_max[2] < a[j].m_min[2]))
				++count;
	return count;
}

struct BenchCase
{
	const char* name;
	int numBoxes, percentUpdate;
	float speed, amp;
	bool bipartite;
};

struct BenchResult
{
	double avgUs;
	int pairs;
};

// Runs Frame 0 eagerly (CDTestFramework's m_firstTime: all boxes move + buffers allocate),
// captures one steady-state step into a CUDA graph (pass-through on CPU), and averages `steps`.
template <class StepFn>
double runTimed(CdScene& scene, b4_SapAabbCUDA* aabbs, const BenchCase& c, int steps, cudaStream_t stream,
				StepFn&& broadphase)
{
	scene.update(aabbs, c.numBoxes, c.speed, c.amp, stream);
	broadphase();

	const int numUpdated = (c.numBoxes * c.percentUpdate) / 100;
	auto step = [&]() {
		scene.update(aabbs, numUpdated, c.speed, c.amp, stream);
		broadphase();
	};
	b4_CudaGraphRegionCUDA graph;
	graph.runCached(stream, true, 1, step);  // warmup + graph capture on GPU
	B4_CUDA_CHECK(cudaStreamSynchronize(stream));

	const auto t0 = std::chrono::steady_clock::now();
	for (int s = 0; s < steps; ++s) graph.runCached(stream, true, 1, step);
	B4_CUDA_CHECK(cudaStreamSynchronize(stream));
	return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / steps;
}

BenchResult runSap(const BenchCase& c, int steps, int maxPairs, cudaStream_t stream,
				   b4_AlignedObjectArray<b4_SapAabbCUDA>* finalAabbs)
{
	CdScene scene(c.numBoxes, stream);
	b4_GpuSapBroadphaseCUDA bp(stream);
	for (int i = 0; i < c.numBoxes; ++i)
	{
		const b4_SapAabbCUDA& b = scene.hAabbs[i];
		bp.createProxy(b4_MakeVector3(b.m_min[0], b.m_min[1], b.m_min[2]),
					   b4_MakeVector3(b.m_max[0], b.m_max[1], b.m_max[2]), i, 1, 1);
	}
	bp.writeAabbsToGpu();
	bp.setDeviceOnlyPairs(true, maxPairs);

	// Bipartite: group A = [0, N/2) collides only with group B = [N/2, N).
	b4_CudaArray<b4_cuInt2> dMasks(stream);
	if (c.bipartite)
	{
		b4_AlignedObjectArray<b4_cuInt2> hMasks;
		hMasks.resize(c.numBoxes);
		const int half = c.numBoxes / 2;
		for (int i = 0; i < c.numBoxes; ++i) hMasks[i] = (i < half) ? b4_cuMakeInt2(1, 2) : b4_cuMakeInt2(2, 1);
		dMasks.copyFromHost(hMasks);
		bp.setPairFilter({nullptr, dMasks.getDeviceBuffer(), c.numBoxes});
	}

	const double avgUs =
		runTimed(scene, bp.getAabbBufferWS(), c, steps, stream, [&]() { bp.calculateOverlappingPairs(maxPairs); });
	if (finalAabbs) bp.getAllAabbsGPU().copyToHost(*finalAabbs);
	return {avgUs, bp.readNumOverlap()};
}

BenchResult runLbvh(const BenchCase& c, int steps, int maxPairs, cudaStream_t stream)
{
	CdScene scene(c.numBoxes, stream);
	b4_CudaArray<b4_SapAabbCUDA> dAabbs(stream);
	dAabbs.copyFromHost(scene.hAabbs);

	// Complete builds over all N boxes; bipartite builds over group B [N/2, N) and queries group A [0, N/2).
	const int half = c.numBoxes / 2;
	const int treeStart = c.bipartite ? half : 0, treeCount = c.numBoxes - treeStart;
	b4_AlignedObjectArray<int> hIdx;
	hIdx.resize(treeCount);
	for (int i = 0; i < treeCount; ++i) hIdx[i] = treeStart + i;
	b4_CudaArray<int> dIdx(stream), dTreeCount(stream);
	dIdx.copyFromHost(hIdx);
	dTreeCount.resize(1);
	dTreeCount.copyFromHostPointer(&treeCount, 1);

	b4_GpuParallelLinearBvhCUDA bvh(stream);
	b4_CudaArray<b4_cuInt4> dPairs(stream);
	dPairs.resize(maxPairs);
	auto asAabb = [](const b4_SapAabbCUDA* p) { return reinterpret_cast<const b4_cuda::plbvh::b4_AabbCL*>(p); };

	const double avgUs = runTimed(scene, dAabbs.getDeviceBuffer(), c, steps, stream, [&]() {
		bvh.buildCounted(dAabbs, dIdx.getDeviceBuffer(), dTreeCount.getDeviceBuffer(), treeCount, nullptr, nullptr, 0);
		if (!c.bipartite)
		{
			bvh.calculateOverlappingPairs(dPairs, /*deviceOnly=*/true);
		}
		else
		{
			B4_CUDA_CHECK(cudaMemsetAsync(bvh.getNumPairsGpu(), 0, sizeof(int), stream));
			b4_cuda::plbvhQueryExternalBvh(
				(half + 63) / 64, 64, asAabb(dAabbs.getDeviceBuffer()), asAabb(bvh.getLeafNodeAabbsGpu()),
				bvh.getRootNodeIndexGpu(), bvh.getInternalNodeChildNodesGpu(), asAabb(bvh.getInternalNodeAabbsGpu()),
				reinterpret_cast<const b4_cuda::plbvh::SortDataCL*>(bvh.getLeavesGpu()), bvh.getNumPairsGpu(),
				dPairs.getDeviceBuffer(), maxPairs, half, stream);
		}
	});
	return {avgUs, bvh.readNumPairs()};
}

#ifdef B4_CPU
BenchResult runDbvh(const BenchCase& c, int steps, int maxPairs, cudaStream_t stream, bool* treeValid)
{
	CdScene scene(c.numBoxes, stream);
	b4_DynamicBvhBroadphase bp(stream);
	for (int i = 0; i < c.numBoxes; ++i)
	{
		const b4_SapAabbCUDA& b = scene.hAabbs[i];
		bp.createProxy(b4_MakeVector3(b.m_min[0], b.m_min[1], b.m_min[2]),
					   b4_MakeVector3(b.m_max[0], b.m_max[1], b.m_max[2]), i, 1, 1);
	}
	bp.writeAabbsToGpu();
	bp.setDeviceOnlyPairs(true, maxPairs);

	b4_CudaArray<b4_cuInt2> dMasks(stream);
	if (c.bipartite)
	{
		b4_AlignedObjectArray<b4_cuInt2> hMasks;
		hMasks.resize(c.numBoxes);
		const int half = c.numBoxes / 2;
		for (int i = 0; i < c.numBoxes; ++i) hMasks[i] = (i < half) ? b4_cuMakeInt2(1, 2) : b4_cuMakeInt2(2, 1);
		dMasks.copyFromHost(hMasks);
		bp.setPairFilter({nullptr, dMasks.getDeviceBuffer(), c.numBoxes});
	}

	const double avgUs =
		runTimed(scene, bp.getAabbBufferWS(), c, steps, stream, [&]() { bp.calculateOverlappingPairs(maxPairs); });
	if (treeValid) *treeValid = bp.dynamicTree().validate();
	return {avgUs, bp.readNumOverlap()};
}
#endif
}  // namespace

int main(int argc, char* argv[])
{
	const int steps = (argc > 1) ? std::atoi(argv[1]) : 100;
	if (steps <= 0)
	{
		std::fprintf(stderr, "Usage: %s [steps=100]\n", argv[0]);
		return 1;
	}

	// Non-default stream enables CUDA graph capture on GPU (no-op on B4_CPU).
	cudaStream_t stream = 0;
	B4_CUDA_CHECK(cudaStreamCreate(&stream));

	// All broadphase benchmarks from bullet2/Extras/CDTestFramework (amp = 100), plus
	// large constant-density GPU-scale cases (amp = 100 * cbrt(N / 8192)):
	//   - Static 10% (no swaps) & Dynamic 10% (speed 0.01) across 1024 / 8192 / 16384 (CDTestFramework.cpp)
	//   - Dynamic 100% (speed 0.01, default CompleteBoxPruning / BulletSAP / OpcodeArraySAP)
	//   - Bipartite half-vs-half (BipartiteBoxPruning.cpp static 1024 + dynamic 1024 / 8192)
	//   - Large-scale complete (64K / 256K / 1M) & bipartite (64K / 256K) to saturate modern GPUs
	const BenchCase cases[] = {
		{"complete_static_10pct", 1024, 10, 0.00f, 100.0f, false},
		{"complete_static_10pct", 8192, 10, 0.00f, 100.0f, false},
		{"complete_static_10pct", 16384, 10, 0.00f, 100.0f, false},
		{"complete_dyn10_fast", 1024, 10, 0.01f, 100.0f, false},
		{"complete_dyn10_fast", 8192, 10, 0.01f, 100.0f, false},
		{"complete_dyn10_fast", 16384, 10, 0.01f, 100.0f, false},
		{"complete_dyn100_fast", 1024, 100, 0.01f, 100.0f, false},
		{"complete_dyn100_fast", 8192, 100, 0.01f, 100.0f, false},
		{"complete_dyn100_fast", 16384, 100, 0.01f, 100.0f, false},
		{"bipartite_static", 1024, 100, 0.00f, 100.0f, true},
		{"bipartite_dyn100", 1024, 100, 0.01f, 100.0f, true},
		{"bipartite_dyn100", 8192, 100, 0.01f, 100.0f, true},
		{"large_complete_dyn100", 65536, 100, 0.01f, 200.0f, false},
		{"large_complete_dyn100", 262144, 100, 0.01f, 317.5f, false},
		{"large_complete_dyn100", 1048576, 100, 0.01f, 504.0f, false},
		{"large_bipartite_dyn", 65536, 100, 0.01f, 200.0f, true},
		{"large_bipartite_dyn", 262144, 100, 0.01f, 317.5f, true},
	};

#ifdef B4_CPU
	const char* backend = "CPU";
	std::printf("CDTestFramework Broadphase Benchmarks [%s, %d steps/case]\n", backend, steps);
	std::printf("%-22s %7s %5s %6s | %9s %9s %9s | %8s %s\n", "benchmark", "boxes", "upd%", "speed", "SAP(us)",
				"LBVH(us)", "DBVH(us)", "pairs", "check");
	std::printf("--------------------------------------------------------------------------------------------\n");
#else
	const char* backend = "CUDA";
	std::printf("CDTestFramework Broadphase Benchmarks [%s, %d steps/case]\n", backend, steps);
	std::printf("%-22s %7s %5s %6s | %9s %9s | %8s %s\n", "benchmark", "boxes", "upd%", "speed", "SAP(us)",
				"LBVH(us)", "pairs", "check");
	std::printf("----------------------------------------------------------------------------------\n");
#endif

	int failures = 0;
	for (const BenchCase& c : cases)
	{
		const int maxPairs = (c.numBoxes * 12 > 65536) ? c.numBoxes * 12 : 65536;
		// Cap step count on huge cases so default runs finish in a few seconds on both CPU and GPU.
#ifdef B4_CPU
		const int stepCap = (c.numBoxes >= 1048576) ? 2 : (c.numBoxes >= 262144) ? 5 : (c.numBoxes >= 65536) ? 10 : steps;
#else
		const int stepCap = (c.numBoxes >= 1048576) ? 10 : (c.numBoxes >= 262144) ? 20 : steps;
#endif
		const int caseSteps = (steps < stepCap) ? steps : stepCap;
		b4_AlignedObjectArray<b4_SapAabbCUDA> finalAabbs;
		const BenchResult sap = runSap(c, caseSteps, maxPairs, stream, (c.numBoxes <= 1024) ? &finalAabbs : nullptr);
		const BenchResult lbvh = runLbvh(c, caseSteps, maxPairs, stream);

		bool ok = (sap.pairs == lbvh.pairs) && (sap.pairs < maxPairs);
		if (c.numBoxes <= 1024) ok = ok && (sap.pairs == countPairsBruteForce(finalAabbs, c.bipartite));
#ifdef B4_CPU
		bool treeOk = true;
		const BenchResult dbvh = runDbvh(c, caseSteps, maxPairs, stream, (c.numBoxes <= 16384) ? &treeOk : nullptr);
		ok = ok && treeOk && (dbvh.pairs == sap.pairs);
		if (!ok) ++failures;
		std::printf("%-22s %7d %4d%% %6.2f | %9.1f %9.1f %9.1f | %8d %s\n", c.name, c.numBoxes, c.percentUpdate,
					c.speed, sap.avgUs, lbvh.avgUs, dbvh.avgUs, sap.pairs, ok ? "OK" : "FAIL");
		if (!ok)
			std::fprintf(stderr, "  MISMATCH %s N=%d: sap=%d lbvh=%d dbvh=%d treeOk=%d maxPairs=%d\n", c.name,
						 c.numBoxes, sap.pairs, lbvh.pairs, dbvh.pairs, int(treeOk), maxPairs);
#else
		if (!ok) ++failures;
		std::printf("%-22s %7d %4d%% %6.2f | %9.1f %9.1f | %8d %s\n", c.name, c.numBoxes, c.percentUpdate, c.speed,
					sap.avgUs, lbvh.avgUs, sap.pairs, ok ? "OK" : "FAIL");
		if (!ok)
			std::fprintf(stderr, "  MISMATCH %s N=%d: sap=%d lbvh=%d maxPairs=%d\n", c.name, c.numBoxes, sap.pairs,
						 lbvh.pairs, maxPairs);
#endif
	}

	B4_CUDA_CHECK(cudaStreamDestroy(stream));
	return failures ? 1 : 0;
}
