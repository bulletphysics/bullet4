// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_gjk::within (src/Metamorphysics/NarrowphaseCollision/gjk/b4_GjkWithin.h), MMP's GJK as a yes/no question with
an early exit, against bullet::distance (b4_GjkEpaBullet.h) on random hulls and triangles at random poses: the same
answer (within the limit or not) wherever the distance is not within rounding of the limit, GJK's distance where
within, and a lower bound on it where not. On the CPU (the header is __host__ __device__, as the kernels use it).
*/
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "bullet4/narrowphase/gjk/gjk_within.h"

using namespace b4_gjk;

namespace
{
std::mt19937 rng(12345);
float uniform(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

std::vector<float4> cloud(int n, float scale)
{
	std::vector<float4> p;
	const float sx = uniform(0.3f, 1.f) * scale, sy = uniform(0.3f, 1.f) * scale, sz = uniform(0.3f, 1.f) * scale;
	for (int i = 0; i < n; i++) p.push_back(make_float4(uniform(-sx, sx), uniform(-sy, sy), uniform(-sz, sz), 0.f));
	return p;
}

Quat randomQuat()
{
	float x = uniform(-1, 1), y = uniform(-1, 1), z = uniform(-1, 1), w = uniform(-1, 1);
	const float l = std::sqrt(x * x + y * y + z * z + w * w);
	return makeQuat(x / l, y / l, z / l, w / l);
}
}  // namespace

int main()
{
	int failures = 0, cases = 0, withinCount = 0, earlyExits = 0;
	const float limits[] = {0.f, 0.002f, 0.01f};
	for (int trial = 0; trial < 20000; trial++)
	{
		//	A: a hull at the origin; B: a hull or a triangle somewhere near it
		const std::vector<float4> a = cloud(4 + trial % 40, 0.02f);
		const std::vector<float4> b = trial % 2 ? cloud(3, 0.02f) : cloud(4 + trial % 17, 0.015f);
		Convex ca = {a.data(), (int)a.size(), zero3(), identityQuat()};
		Convex cb = {b.data(), (int)b.size(), makeVec3(uniform(-0.04f, 0.04f), uniform(-0.04f, 0.04f), uniform(-0.04f, 0.04f)),
					 randomQuat()};
		const Result ref = bullet::distance(ca, cb);
		//	B's frame in A's, as the mesh queries pass it
		const Mat3 m = matrixFromQuat(cb.orientation);
		for (float limit : limits)
		{
			cases++;
			const WithinResult w = within(a.data(), (int)a.size(), b.data(), (int)b.size(), m, cb.position, limit);
			const bool refWithin = ref.status == OVERLAP || ref.status == MAX_ITERATIONS || ref.distance <= limit;
			withinCount += w.within;
			if (std::fabs(ref.distance - limit) < 1e-6f && ref.status == SEPARATED) continue;  //	(rounding decides)
			bool ok = w.within == refWithin;
			if (ok && w.within && ref.status == SEPARATED) ok = std::fabs(w.distance - ref.distance) <= 1e-6f;
			if (ok && !w.within)
			{
				ok = w.distance <= ref.distance + 1e-6f && w.distance > limit;	//	a lower bound past the limit
				earlyExits += w.distance < ref.distance - 1e-6f;
			}
			if (!ok && failures++ < 10)
				printf("trial %d limit %g: within %d distance %g, GJK status %d distance %g\n", trial, limit, w.within,
					   w.distance, ref.status, ref.distance);
		}
	}
	printf("%d cases, %d within, %d ended early on a support plane, %d failures\n", cases, withinCount, earlyExits,
		   failures);
	return failures ? 1 : 0;
}
