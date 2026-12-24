// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The port of Jolt's convex contacts (bullet4/narrowphase/gjk/convex_contact_jolt.h) on the GPU, one pair per thread, for
test_convex_contact_jolt.cu. Included by test_convex_contact_jolt.cu (built with --fmad=false, as Bullet 4 builds the
GJK ports) and by test_convex_contact_jolt_fmad.cu (built with nvcc's default --fmad=true), each defining its own
runner around runContactsGpuImpl.
*/
#ifndef B4_CONVEX_CONTACT_GPU_CUH
#define B4_CONVEX_CONTACT_GPU_CUH

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bullet4/narrowphase/gjk/convex_contact_jolt.h"

//	A pair: the shapes (a hull's arrays in host memory, copied to the device) and their center of mass poses
struct ContactGpuPair
{
	b4_gjk::SupportShape a, b;
	float comA[7], comB[7];
};

//	inWorkspaceThreads 0: collideConvexVsConvex with its workspace on the stack, one thread per pair; else that many
//	threads, each with a ContactWorkspace in global memory, striding over the pairs
std::vector<b4_gjk::ContactManifold> runContactsGpu(const std::vector<ContactGpuPair>& inPairs, float* outKernelMs, int inWorkspaceThreads);
std::vector<b4_gjk::ContactManifold> runContactsGpuFmad(const std::vector<ContactGpuPair>& inPairs, float* outKernelMs);

#ifdef __CUDACC__
	#define CONTACT_CUDA_CHECK(call)                                                                          \
		do                                                                                                    \
		{                                                                                                     \
			cudaError_t e_ = (call);                                                                          \
			if (e_ != cudaSuccess)                                                                            \
			{                                                                                                 \
				std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); \
				std::exit(2);                                                                                 \
			}                                                                                                 \
		} while (0)

namespace
{
__global__ void contactKernel(int n, const b4_gjk::SupportShape* a, const b4_gjk::SupportShape* b, const float* comA, const float* comB,
							  b4_gjk::ContactSettings settings, b4_gjk::ContactManifold* out)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const float* ca = comA + 7 * i;
	const float* cb = comB + 7 * i;
	b4_gjk::collideConvexVsConvex(a[i], b4_gjk::makeVec3(ca[0], ca[1], ca[2]), b4_gjk::makeQuat(ca[3], ca[4], ca[5], ca[6]), b[i],
								  b4_gjk::makeVec3(cb[0], cb[1], cb[2]), b4_gjk::makeQuat(cb[3], cb[4], cb[5], cb[6]), settings, out[i]);
}

//	A fixed number of threads, each with its ContactWorkspace in global memory, striding over the pairs
__global__ void contactWorkspaceKernel(int n, const b4_gjk::SupportShape* a, const b4_gjk::SupportShape* b, const float* comA,
									   const float* comB, b4_gjk::ContactSettings settings, b4_gjk::ContactManifold* out,
									   b4_gjk::ContactWorkspace* workspaces)
{
	int thread = blockIdx.x * blockDim.x + threadIdx.x;
	b4_gjk::ContactWorkspace& workspace = workspaces[thread];
	for (int i = thread; i < n; i += gridDim.x * blockDim.x)
	{
		const float* ca = comA + 7 * i;
		const float* cb = comB + 7 * i;
		b4_gjk::collideConvexVsConvex(a[i], b4_gjk::makeVec3(ca[0], ca[1], ca[2]), b4_gjk::makeQuat(ca[3], ca[4], ca[5], ca[6]), b[i],
									  b4_gjk::makeVec3(cb[0], cb[1], cb[2]), b4_gjk::makeQuat(cb[3], cb[4], cb[5], cb[6]), settings, out[i],
									  workspace);
	}
}

template <typename T>
T* upload(const std::vector<T>& v)
{
	T* d = nullptr;
	CONTACT_CUDA_CHECK(cudaMalloc(&d, sizeof(T) * std::max<size_t>(1, v.size())));
	if (!v.empty()) CONTACT_CUDA_CHECK(cudaMemcpy(d, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
	return d;
}

//	Every pair on the GPU: the hulls' arrays gathered into device arrays, the shapes' pointers moved to them
std::vector<b4_gjk::ContactManifold> runContactsGpuImpl(const std::vector<ContactGpuPair>& inPairs, float* outKernelMs,
														int inWorkspaceThreads = 0)
{
	using namespace b4_gjk;
	int n = int(inPairs.size());
	std::vector<float4> points;
	std::vector<HullFace> faces;
	std::vector<int> indices;
	std::vector<SupportShape> shapes[2];
	std::vector<float> com[2];
	struct Offsets
	{
		size_t points, core, faces, indices;
	};
	std::vector<Offsets> offsets[2];
	for (const ContactGpuPair& p : inPairs)
		for (int k = 0; k < 2; k++)
		{
			const SupportShape& s = k == 0 ? p.a : p.b;
			Offsets o = {points.size(), 0, faces.size(), indices.size()};
			if (s.type == SHAPE_POINT_CLOUD)
			{
				points.insert(points.end(), s.points, s.points + s.count);
				o.core = points.size();
				if (s.corePoints) points.insert(points.end(), s.corePoints, s.corePoints + s.count);
				int num_indices = 0;
				for (int f = 0; f < s.numFaces; f++) num_indices = std::max(num_indices, s.faces[f].m_indexOffset + s.faces[f].m_numIndices);
				if (s.faces) faces.insert(faces.end(), s.faces, s.faces + s.numFaces);
				if (s.indices) indices.insert(indices.end(), s.indices, s.indices + num_indices);
			}
			offsets[k].push_back(o);
			shapes[k].push_back(s);
			com[k].insert(com[k].end(), k == 0 ? p.comA : p.comB, (k == 0 ? p.comA : p.comB) + 7);
		}
	float4* dPoints = upload(points);
	HullFace* dFaces = upload(faces);
	int* dIndices = upload(indices);
	for (int k = 0; k < 2; k++)
		for (int i = 0; i < n; i++)
		{
			SupportShape& s = shapes[k][i];
			if (s.type != SHAPE_POINT_CLOUD) continue;
			s.points = dPoints + offsets[k][i].points;
			if (s.corePoints) s.corePoints = dPoints + offsets[k][i].core;
			if (s.faces) s.faces = dFaces + offsets[k][i].faces;
			if (s.indices) s.indices = dIndices + offsets[k][i].indices;
		}
	SupportShape* dA = upload(shapes[0]);
	SupportShape* dB = upload(shapes[1]);
	float* dComA = upload(com[0]);
	float* dComB = upload(com[1]);
	ContactManifold* dOut = nullptr;
	CONTACT_CUDA_CHECK(cudaMalloc(&dOut, sizeof(ContactManifold) * std::max(1, n)));

	int block = 64, grid = (n + block - 1) / block;
	ContactWorkspace* dWorkspaces = nullptr;
	if (inWorkspaceThreads > 0)
	{
		grid = (inWorkspaceThreads + block - 1) / block;
		CONTACT_CUDA_CHECK(cudaMalloc(&dWorkspaces, sizeof(ContactWorkspace) * size_t(grid) * block));
	}
	auto launch = [&]() {
		if (dWorkspaces)
			contactWorkspaceKernel<<<grid, block>>>(n, dA, dB, dComA, dComB, defaultContactSettings(), dOut, dWorkspaces);
		else
			contactKernel<<<grid, block>>>(n, dA, dB, dComA, dComB, defaultContactSettings(), dOut);
	};
	if (n > 0)
	{
		launch();  //	(warm-up)
		CONTACT_CUDA_CHECK(cudaGetLastError());
		CONTACT_CUDA_CHECK(cudaDeviceSynchronize());
		cudaEvent_t start, stop;
		cudaEventCreate(&start);
		cudaEventCreate(&stop);
		cudaEventRecord(start);
		launch();
		cudaEventRecord(stop);
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(outKernelMs, start, stop);
		cudaEventDestroy(start);
		cudaEventDestroy(stop);
		CONTACT_CUDA_CHECK(cudaGetLastError());
	}

	std::vector<ContactManifold> out(n);
	if (n > 0) CONTACT_CUDA_CHECK(cudaMemcpy(out.data(), dOut, sizeof(ContactManifold) * n, cudaMemcpyDeviceToHost));
	cudaFree(dPoints);
	cudaFree(dFaces);
	cudaFree(dIndices);
	cudaFree(dA);
	cudaFree(dB);
	cudaFree(dComA);
	cudaFree(dComB);
	cudaFree(dOut);
	cudaFree(dWorkspaces);
	return out;
}
}  // namespace
#endif

#endif  //B4_CONVEX_CONTACT_GPU_CUH
