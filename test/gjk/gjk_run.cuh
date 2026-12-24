// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Runs the GJK ports over scenarios, on the CPU (the same __host__ __device__ code) or on the GPU.
*/
#ifndef B4_GJK_RUN_CUH
#define B4_GJK_RUN_CUH

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bullet4/narrowphase/gjk/gjk_distance.h"
#include "gjk_scenarios.h"

#define GJK_CUDA_CHECK(call)                                                                              \
	do                                                                                                    \
	{                                                                                                     \
		cudaError_t e_ = (call);                                                                          \
		if (e_ != cudaSuccess)                                                                            \
		{                                                                                                 \
			std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); \
			std::exit(2);                                                                                 \
		}                                                                                                 \
	} while (0)

namespace gjk_test
{
inline std::vector<b4_gjk::Result> runHost(int method, const std::vector<Scenario>& scenarios)
{
	std::vector<b4_gjk::Result> out;
	for (const Scenario& s : scenarios) out.push_back(b4_gjk::distance(method, convexOf(s.a), convexOf(s.b)));
	return out;
}

__global__ void runKernel(int method, int n, const b4_gjk::Convex* a, const b4_gjk::Convex* b, b4_gjk::Result* out)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = b4_gjk::distance(method, a[i], b[i]);
}

//	All the scenarios' pairs in one launch (repeated `repeat` times when timing: kernelMs is the mean of a launch).
inline std::vector<b4_gjk::Result> runGpu(int method, const std::vector<Scenario>& scenarios, float* kernelMs = nullptr,
										   int repeat = 1)
{
	int n = (int)scenarios.size();
	std::vector<float4> points;
	std::vector<b4_gjk::Convex> a(n), b(n);
	std::vector<size_t> offsetA(n), offsetB(n);
	for (int i = 0; i < n; i++)
	{
		offsetA[i] = points.size();
		points.insert(points.end(), scenarios[i].a.points.begin(), scenarios[i].a.points.end());
		offsetB[i] = points.size();
		points.insert(points.end(), scenarios[i].b.points.begin(), scenarios[i].b.points.end());
	}
	float4* dPoints = nullptr;
	b4_gjk::Convex *dA = nullptr, *dB = nullptr;
	b4_gjk::Result* dOut = nullptr;
	GJK_CUDA_CHECK(cudaMalloc(&dPoints, sizeof(float4) * std::max<size_t>(1, points.size())));
	GJK_CUDA_CHECK(cudaMemcpy(dPoints, points.data(), sizeof(float4) * points.size(), cudaMemcpyHostToDevice));
	for (int i = 0; i < n; i++)
	{
		a[i] = convexOf(scenarios[i].a);
		a[i].points = dPoints + offsetA[i];
		b[i] = convexOf(scenarios[i].b);
		b[i].points = dPoints + offsetB[i];
	}
	GJK_CUDA_CHECK(cudaMalloc(&dA, sizeof(b4_gjk::Convex) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dB, sizeof(b4_gjk::Convex) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dOut, sizeof(b4_gjk::Result) * n));
	GJK_CUDA_CHECK(cudaMemcpy(dA, a.data(), sizeof(b4_gjk::Convex) * n, cudaMemcpyHostToDevice));
	GJK_CUDA_CHECK(cudaMemcpy(dB, b.data(), sizeof(b4_gjk::Convex) * n, cudaMemcpyHostToDevice));
	int block = 128, grid = (n + block - 1) / block;
	runKernel<<<grid, block>>>(method, n, dA, dB, dOut);  //	(warm-up)
	GJK_CUDA_CHECK(cudaGetLastError());
	if (kernelMs)
	{
		cudaEvent_t start, stop;
		cudaEventCreate(&start);
		cudaEventCreate(&stop);
		cudaEventRecord(start);
		for (int r = 0; r < repeat; r++) runKernel<<<grid, block>>>(method, n, dA, dB, dOut);
		cudaEventRecord(stop);
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(kernelMs, start, stop);
		*kernelMs /= repeat;
		cudaEventDestroy(start);
		cudaEventDestroy(stop);
	}
	GJK_CUDA_CHECK(cudaDeviceSynchronize());
	std::vector<b4_gjk::Result> out(n);
	GJK_CUDA_CHECK(cudaMemcpy(out.data(), dOut, sizeof(b4_gjk::Result) * n, cudaMemcpyDeviceToHost));
	cudaFree(dPoints);
	cudaFree(dA);
	cudaFree(dB);
	cudaFree(dOut);
	return out;
}
}  // namespace gjk_test

#endif  //B4_GJK_RUN_CUH
