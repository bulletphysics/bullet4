// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The distance between two convex point clouds by Bullet's GJK, the base, or one of the Jolt and MuJoCo Warp ports
(gjk_common.h), and a certified lower bound on it.
*/
#ifndef B4_GJK_DISTANCE_H
#define B4_GJK_DISTANCE_H

#include "gjk_epa_bullet.h"
#include "gjk_jolt.h"
#include "gjk_mujoco.h"

namespace b4_gjk
{
B4_GJK_HD Result distance(int method, const Convex& a, const Convex& b)
{
	switch (method)
	{
		case JOLT:
			return jolt::distance(a, b);
		case MUJOCO:
			return mujoco::distance(a, b);
		case BULLET:
			return bullet::distance(a, b);
	}
	return emptyResult(NOT_IMPLEMENTED);
}

//	The gap between a's and b's projections on a unit axis, positive when b lies beyond a along it. No point of a is
//	nearer to one of b than that (projecting never lengthens a segment), so it bounds the distance from below whatever
//	the axis, and on the GJK normal it is the distance, up to rounding and the method's tolerance. Computed relative to
//	the positions, so it keeps its precision far from the origin.
B4_GJK_HD float separation(const Convex& a, const Convex& b, Vec3 axis)
{
	Vec3 localA = invRotate(a.orientation, axis);
	Vec3 localB = invRotate(b.orientation, -axis);
	float reachA = dot(localPoint(a, supportIndex(a, localA)), localA);
	float reachB = dot(localPoint(b, supportIndex(b, localB)), localB);
	return dot(b.position - a.position, axis) - reachA - reachB;
}

//	The three points of c furthest along a direction in its own frame (fewer when it has fewer), furthest first.
B4_GJK_HD int topSupport(const Convex& c, Vec3 localDirection, Vec3 out[3])
{
	float best[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
	int n = 0;
	for (int i = 0; i < c.count; i++)
	{
		Vec3 p = localPoint(c, i);
		float d = dot(p, localDirection);
		int k = n < 3 ? n++ : 3;
		for (; k > 0 && best[k - 1] < d; k--)
			if (k < 3) best[k] = best[k - 1], out[k] = out[k - 1];
		if (k < 3) best[k] = d, out[k] = p;
	}
	return n;
}

//	The best of the separations on a few axes, so a certified lower bound on the distance like each of them, but a
//	tight one where the GJK normal alone is not: a small tilt of it costs its tilt times the size of a large flat
//	feature (a 4 m table loses a millimetre to a normal off by 0.5 mrad). The axes: the normal, the normals of the
//	triangles of each hull's three most supporting points (a face's own normal, exact for a face contact), the cross
//	product of their leading edges (an edge-edge contact) and the direction between their most supporting points.
B4_GJK_HD float certifiedSeparation(const Convex& a, const Convex& b, Vec3 normal)
{
	Vec3 pa[3], pb[3];
	int na = topSupport(a, invRotate(a.orientation, normal), pa);
	int nb = topSupport(b, invRotate(b.orientation, -normal), pb);
	Vec3 axes[4];
	int count = 0;
	if (na == 3) axes[count++] = rotate(a.orientation, cross(pa[1] - pa[0], pa[2] - pa[0]));
	if (nb == 3) axes[count++] = rotate(b.orientation, cross(pb[1] - pb[0], pb[2] - pb[0]));
	if (na >= 2 && nb >= 2)
		axes[count++] = cross(rotate(a.orientation, pa[1] - pa[0]), rotate(b.orientation, pb[1] - pb[0]));
	axes[count++] = (b.position - a.position) + rotate(b.orientation, pb[0]) - rotate(a.orientation, pa[0]);
	float best = separation(a, b, normal);
	for (int i = 0; i < count; i++)
	{
		float len = length(axes[i]);
		if (!(len > 1e-20f)) continue;
		Vec3 axis = axes[i] / len;
		if (dot(axis, normal) < 0.f) axis = -axis;
		float s = separation(a, b, axis);
		if (s > best) best = s;
	}
	return best;
}
}  // namespace b4_gjk

#endif  //B4_GJK_DISTANCE_H
