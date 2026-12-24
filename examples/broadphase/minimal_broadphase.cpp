// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"

#include <cstdio>
#include <random>

int main(int argc, char* argv[])
{
	(void)argc;
	(void)argv;
	constexpr int N = 1024;
	std::mt19937 rng(42);
	std::uniform_real_distribution<float> pos(-50.f, 50.f), size(0.5f, 2.f);

	b4_GpuSapBroadphaseCUDA bp;  // works on CUDA or multi-threaded CPU (-DB4_CPU=ON)
	for (int i = 0; i < N; ++i)
	{
		b4_Vector3 c = b4_MakeVector3(pos(rng), pos(rng), pos(rng));
		b4_Vector3 h = b4_MakeVector3(0.5f * size(rng), 0.5f * size(rng), 0.5f * size(rng));
		bp.createProxy(c - h, c + h, i, 1, 1);
	}
	bp.writeAabbsToGpu();
	bp.calculateOverlappingPairs(N * 32);

	b4_AlignedObjectArray<b4_cuInt4> pairs;
	bp.getOverlappingPairsGPU().copyToHost(pairs);
	std::printf("Overlapping pairs: %d\n", pairs.size());
	for (int i = 0; i < pairs.size(); ++i) std::printf("  (%d, %d)\n", pairs[i].x, pairs[i].y);
	return 0;
}
