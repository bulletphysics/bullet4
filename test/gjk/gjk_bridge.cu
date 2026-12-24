// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A C interface over the GJK ports and the test scenarios, for tests in Python (MuJoCo Warp's original is Python):
ctypes loads libmmp_gjk_bridge.so.
*/
#include <cstring>

#include "gjk_run.cuh"

extern "C"
{
	//	The scenarios (seed, randomCount, maxPoints: gjk_scenarios.h makeScenarios), flattened; returns their number and
	//	sets *numPoints. Pass null buffers to get the sizes first.
	//		points		float4 per point: each scenario's a points, then its b points
	//		shapes		4 ints per scenario: offset and count of a's points, offset and count of b's
	//		poses		14 floats per scenario: a's position (3) and orientation (x, y, z, w), b's alike
	//		reference	4 doubles per scenario: distance, overlap (0/1), certified (0/1), lower bound
	//		categories	32 chars per scenario, NUL-terminated
	int mmp_gjk_scenarios(unsigned seed, int randomCount, int maxPoints, int* numPoints, float* points, int* shapes,
						  float* poses, double* reference, char* categories)
	{
		std::vector<gjk_test::Scenario> s = gjk_test::makeScenarios(seed, randomCount, maxPoints);
		int p = 0;
		for (int i = 0; i < (int)s.size(); i++)
		{
			const gjk_test::Shape* shape[2] = {&s[i].a, &s[i].b};
			for (int k = 0; k < 2; k++)
			{
				int count = (int)shape[k]->points.size();
				if (points) std::memcpy(points + 4 * p, shape[k]->points.data(), sizeof(float4) * count);
				if (shapes) shapes[4 * i + 2 * k] = p, shapes[4 * i + 2 * k + 1] = count;
				if (poses)
				{
					float* q = poses + 14 * i + 7 * k;
					q[0] = shape[k]->position.x, q[1] = shape[k]->position.y, q[2] = shape[k]->position.z;
					q[3] = shape[k]->orientation.x, q[4] = shape[k]->orientation.y, q[5] = shape[k]->orientation.z;
					q[6] = shape[k]->orientation.w;
				}
				p += count;
			}
			if (reference)
			{
				const gjk_test::Reference& r = s[i].reference;
				double* d = reference + 4 * i;
				d[0] = r.distance, d[1] = r.overlap, d[2] = r.certified, d[3] = r.lower;
			}
			if (categories) std::strncpy(categories + 32 * i, s[i].category.c_str(), 31), categories[32 * i + 31] = 0;
		}
		if (numPoints) *numPoints = p;
		return (int)s.size();
	}

	//	The certified double-precision reference (gjk_scenarios.h referenceDistance) for n pairs laid out as
	//	mmp_gjk_scenarios'. reference: 4 doubles per pair as there. Returns 0.
	int mmp_gjk_reference(int n, const float* points, const int* shapes, const float* poses, double* reference)
	{
		for (int i = 0; i < n; i++)
		{
			gjk_test::Shape shape[2];
			for (int k = 0; k < 2; k++)
			{
				const float4* first = reinterpret_cast<const float4*>(points) + shapes[4 * i + 2 * k];
				shape[k].points.assign(first, first + shapes[4 * i + 2 * k + 1]);
				const float* q = poses + 14 * i + 7 * k;
				shape[k].position = b4_gjk::makeVec3(q[0], q[1], q[2]);
				shape[k].orientation = b4_gjk::makeQuat(q[3], q[4], q[5], q[6]);
			}
			gjk_test::Reference r = gjk_test::referenceDistance(shape[0], shape[1]);
			double* d = reference + 4 * i;
			d[0] = r.distance, d[1] = r.overlap, d[2] = r.certified, d[3] = r.lower;
		}
		return 0;
	}

	//	Runs a GJK (b4_gjk::Method: 0 Jolt, 1 MuJoCo, 2 Bullet) on n pairs laid out as mmp_gjk_scenarios', on the GPU
	//	(gpu != 0) or the CPU. out: 12 floats per pair: distance, point on a (3), point on b (3), normal (3), iterations,
	//	status. Returns 0.
	int mmp_gjk_run(int method, int gpu, int n, const float* points, const int* shapes, const float* poses, float* out)
	{
		std::vector<gjk_test::Scenario> s(n);
		for (int i = 0; i < n; i++)
		{
			gjk_test::Shape* shape[2] = {&s[i].a, &s[i].b};
			for (int k = 0; k < 2; k++)
			{
				const float4* first = reinterpret_cast<const float4*>(points) + shapes[4 * i + 2 * k];
				shape[k]->points.assign(first, first + shapes[4 * i + 2 * k + 1]);
				const float* q = poses + 14 * i + 7 * k;
				shape[k]->position = b4_gjk::makeVec3(q[0], q[1], q[2]);
				shape[k]->orientation = b4_gjk::makeQuat(q[3], q[4], q[5], q[6]);
			}
		}
		std::vector<b4_gjk::Result> r = gpu ? gjk_test::runGpu(method, s) : gjk_test::runHost(method, s);
		for (int i = 0; i < n; i++)
		{
			float* o = out + 12 * i;
			o[0] = r[i].distance;
			o[1] = r[i].pointA.x, o[2] = r[i].pointA.y, o[3] = r[i].pointA.z;
			o[4] = r[i].pointB.x, o[5] = r[i].pointB.y, o[6] = r[i].pointB.z;
			o[7] = r[i].normal.x, o[8] = r[i].normal.y, o[9] = r[i].normal.z;
			o[10] = (float)r[i].iterations, o[11] = (float)r[i].status;
		}
		return 0;
	}
}
