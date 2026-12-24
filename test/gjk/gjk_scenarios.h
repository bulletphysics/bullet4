// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Scenarios for the GJK ports' tests (src/Metamorphysics/NarrowphaseCollision/gjk), each with a certified reference
distance computed in double precision from the exact float inputs.

The reference is a plain GJK in double (Johnson's subalgorithm by brute force over the faces of the simplex) that
proves its own answer: the witness points are convex combinations of the inputs (an upper bound) and every support
point gives a lower bound (the gap of the projections on the search direction); an answer counts only when the two
agree to REFERENCE_TOLERANCE. Overlap is proven by a tetrahedron of the Minkowski difference holding the origin, or a
point of it at the origin.
*/
#ifndef B4_GJK_SCENARIOS_H
#define B4_GJK_SCENARIOS_H

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "bullet4/narrowphase/gjk/gjk_common.h"

namespace gjk_test
{
const double REFERENCE_TOLERANCE = 1e-10;	//	m: upper and lower bounds of a certified reference agree this well

struct D3
{
	double x, y, z;
};
inline D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline D3 operator-(D3 a) { return {-a.x, -a.y, -a.z}; }
inline D3 operator*(double s, D3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline D3 cross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double norm(D3 a) { return std::sqrt(dot(a, a)); }

struct Shape
{
	std::vector<float4> points;	 //	in its own frame
	b4_gjk::Vec3 position;
	b4_gjk::Quat orientation;	 //	(x, y, z, w), unit in float
};

inline b4_gjk::Convex convexOf(const Shape& s)
{
	b4_gjk::Convex c;
	c.points = s.points.data();
	c.count = (int)s.points.size();
	c.position = s.position;
	c.orientation = s.orientation;
	return c;
}

//	The shape's points in the world, in double from the float inputs.
inline std::vector<D3> worldPoints(const Shape& s)
{
	double qx = s.orientation.x, qy = s.orientation.y, qz = s.orientation.z, qw = s.orientation.w;
	double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
	qx /= n, qy /= n, qz /= n, qw /= n;
	D3 u = {qx, qy, qz}, p = {s.position.x, s.position.y, s.position.z};
	std::vector<D3> out;
	for (const float4& f : s.points)
	{
		D3 v = {f.x, f.y, f.z};
		D3 t = 2. * cross(u, v);
		out.push_back(v + qw * t + cross(u, t) + p);
	}
	return out;
}

struct Reference
{
	double distance;  //	0 when overlapping or touching
	bool overlap;	  //	proven to share a point (or within REFERENCE_TOLERANCE of it)
	bool certified;	  //	upper and lower bounds agree to REFERENCE_TOLERANCE (or overlap is proven)
	D3 pointA, pointB;
	double lower, upper;
};

namespace detail
{
inline int support(const std::vector<D3>& P, D3 d)
{
	int best = 0;
	double bestDot = dot(P[0], d);
	for (int i = 1; i < (int)P.size(); i++)
		if (dot(P[i], d) > bestDot) bestDot = dot(P[i], d), best = i;
	return best;
}

//	Solves the m x m system G x = r (m <= 3) by elimination with partial pivoting; false when singular.
inline bool solve(int m, double G[3][3], double r[3], double x[3])
{
	double scale = 0.;
	for (int i = 0; i < m; i++) scale = std::max(scale, std::fabs(G[i][i]));
	for (int c = 0; c < m; c++)
	{
		int p = c;
		for (int i = c + 1; i < m; i++)
			if (std::fabs(G[i][c]) > std::fabs(G[p][c])) p = i;
		if (!(std::fabs(G[p][c]) > 1e-13 * scale)) return false;
		for (int j = 0; j < m; j++) std::swap(G[c][j], G[p][j]);
		std::swap(r[c], r[p]);
		for (int i = c + 1; i < m; i++)
		{
			double f = G[i][c] / G[c][c];
			for (int j = c; j < m; j++) G[i][j] -= f * G[c][j];
			r[i] -= f * r[c];
		}
	}
	for (int i = m - 1; i >= 0; i--)
	{
		double s = r[i];
		for (int j = i + 1; j < m; j++) s -= G[i][j] * x[j];
		x[i] = s / G[i][i];
	}
	return true;
}
}  // namespace detail

inline Reference referenceDistance(const std::vector<D3>& A, const std::vector<D3>& B)
{
	struct Vertex
	{
		D3 w, a, b;
	};
	Vertex S[4];
	int count = 0;
	double lambda[4] = {1., 0., 0., 0.};
	double scale = 1.;
	for (const D3& p : A) scale = std::max(scale, std::max(std::fabs(p.x), std::max(std::fabs(p.y), std::fabs(p.z))));
	for (const D3& p : B) scale = std::max(scale, std::max(std::fabs(p.x), std::max(std::fabs(p.y), std::fabs(p.z))));
	Reference out = {0., false, false, A[0], B[0], -INFINITY, INFINITY};
	D3 v = A[0] - B[0];
	S[0] = {v, A[0], B[0]};
	count = 1;
	bool tetrahedron = false;
	for (int iteration = 0; iteration < 1000; iteration++)
	{
		double vn = norm(v);
		if (vn <= 1e-15 * scale) break;
		int ia = detail::support(A, -v), ib = detail::support(B, v);
		Vertex w = {A[ia] - B[ib], A[ia], B[ib]};
		//	(every point z of A - B has dot(z, v) >= dot(w, v): the projection gap)
		out.lower = std::max(out.lower, dot(v, w.w) / vn);
		if (vn - out.lower <= 1e-3 * REFERENCE_TOLERANCE) break;
		//	the new point first, then the simplex's
		for (int i = count; i > 0; i--) S[i] = S[i - 1];
		S[0] = w;
		count++;
		//	the nearest point to the origin over the faces of the simplex that hold the new point
		double bestNorm = INFINITY;
		int bestMask = 1;
		double bestLambda[4] = {1., 0., 0., 0.};
		for (int mask = 0; mask < (1 << (count - 1)); mask++)
		{
			int idx[4] = {0}, m = 0;
			for (int i = 1; i < count; i++)
				if (mask & (1 << (i - 1))) idx[++m] = i;
			double G[3][3], r[3], mu[3] = {0., 0., 0.};
			D3 E[3];
			for (int i = 0; i < m; i++) E[i] = S[idx[i + 1]].w - S[0].w;
			for (int i = 0; i < m; i++)
			{
				for (int j = 0; j < m; j++) G[i][j] = dot(E[i], E[j]);
				r[i] = -dot(E[i], S[0].w);
			}
			if (m > 0 && !detail::solve(m, G, r, mu)) continue;
			double l0 = 1.;
			bool valid = true;
			for (int i = 0; i < m; i++) l0 -= mu[i], valid &= mu[i] >= -1e-14;
			if (!valid || l0 < -1e-14) continue;
			D3 p = S[0].w;
			for (int i = 0; i < m; i++) p = p + mu[i] * E[i];
			double pn = norm(p);
			if (pn < bestNorm)
			{
				bestNorm = pn;
				bestMask = (mask << 1) | 1;
				for (int i = 0; i < 4; i++) bestLambda[i] = 0.;
				bestLambda[0] = l0;
				for (int i = 0; i < m; i++) bestLambda[idx[i + 1]] = mu[i];
			}
		}
		Vertex kept[4];
		int k = 0;
		for (int i = 0; i < count; i++)
			if (bestMask & (1 << i)) kept[k] = S[i], lambda[k] = bestLambda[i], k++;
		for (int i = 0; i < k; i++) S[i] = kept[i];
		count = k;
		D3 next = {0., 0., 0.};
		for (int i = 0; i < count; i++) next = next + lambda[i] * S[i].w;
		if (count == 4)
		{
			tetrahedron = true;	 //	the origin inside a tetrahedron of A - B
			v = next;
			break;
		}
		if (norm(next) >= vn) break;  //	no progress: rounding
		v = next;
	}
	D3 pa = {0., 0., 0.}, pb = {0., 0., 0.};
	for (int i = 0; i < count; i++) pa = pa + lambda[i] * S[i].a, pb = pb + lambda[i] * S[i].b;
	out.pointA = pa;
	out.pointB = pb;
	out.upper = norm(pa - pb);
	if (tetrahedron || out.upper <= REFERENCE_TOLERANCE)
	{
		out.overlap = true;
		out.certified = true;
		out.distance = 0.;
		return out;
	}
	out.certified = out.upper - out.lower <= REFERENCE_TOLERANCE;
	out.distance = out.upper;
	return out;
}

inline Reference referenceDistance(const Shape& a, const Shape& b) { return referenceDistance(worldPoints(a), worldPoints(b)); }

struct Scenario
{
	std::string category;
	Shape a, b;
	Reference reference;
};

//	-- shapes ----------------------------------------------------------------------------------------------------------------
inline float4 f4(double x, double y, double z) { return make_float4((float)x, (float)y, (float)z, 0.f); }

inline b4_gjk::Quat randomRotation(std::mt19937& rng)
{
	std::uniform_real_distribution<double> u(0., 1.);
	double u1 = u(rng), u2 = u(rng), u3 = u(rng);
	double a = std::sqrt(1. - u1), b = std::sqrt(u1);
	return b4_gjk::makeQuat((float)(a * std::sin(2. * M_PI * u2)), (float)(a * std::cos(2. * M_PI * u2)),
							 (float)(b * std::sin(2. * M_PI * u3)), (float)(b * std::cos(2. * M_PI * u3)));
}

inline b4_gjk::Quat axisAngle(D3 axis, double angle)
{
	double n = norm(axis), s = std::sin(angle / 2.) / n;
	return b4_gjk::makeQuat((float)(axis.x * s), (float)(axis.y * s), (float)(axis.z * s), (float)std::cos(angle / 2.));
}

inline D3 randomDirection(std::mt19937& rng)
{
	std::normal_distribution<double> g(0., 1.);
	D3 d = {g(rng), g(rng), g(rng)};
	return (1. / norm(d)) * d;
}

//	The points moved so that their mean is the origin: then the frame's origin lies inside their hull.
inline std::vector<float4> centered(std::vector<float4> p)
{
	D3 c = {0., 0., 0.};
	for (const float4& f : p) c = c + D3{f.x, f.y, f.z};
	c = (1. / p.size()) * c;
	for (float4& f : p) f = f4(f.x - c.x, f.y - c.y, f.z - c.z);
	return p;
}

//	n points on (and, with interior > 0, that fraction inside) an ellipsoid of these semi-axes, centered.
inline std::vector<float4> cloud(std::mt19937& rng, int n, D3 semi, double interior = 0.)
{
	std::uniform_real_distribution<double> u(0., 1.);
	std::vector<float4> p;
	for (int i = 0; i < n; i++)
	{
		D3 d = randomDirection(rng);
		double r = u(rng) < interior ? std::cbrt(u(rng)) : 1.;
		p.push_back(f4(r * semi.x * d.x, r * semi.y * d.y, r * semi.z * d.z));
	}
	return centered(p);
}

inline std::vector<float4> box(double hx, double hy, double hz)
{
	std::vector<float4> p;
	for (int i = 0; i < 8; i++) p.push_back(f4(i & 1 ? hx : -hx, i & 2 ? hy : -hy, i & 4 ? hz : -hz));
	return p;
}

//	A prism of `sides` around the z axis.
inline std::vector<float4> prism(double radius, double halfLength, int sides)
{
	std::vector<float4> p;
	for (int i = 0; i < sides; i++)
	{
		double t = 2. * M_PI * i / sides;
		p.push_back(f4(radius * std::cos(t), radius * std::sin(t), -halfLength));
		p.push_back(f4(radius * std::cos(t), radius * std::sin(t), halfLength));
	}
	return p;
}

inline Shape shape(std::vector<float4> points, D3 position, b4_gjk::Quat orientation)
{
	Shape s;
	s.points = std::move(points);
	s.position = b4_gjk::makeVec3((float)position.x, (float)position.y, (float)position.z);
	s.orientation = orientation;
	return s;
}

//	b moved from `origin` along `direction` until it is `gap` from a (gap <= 0: overlapping by that fraction of the
//	overlap interval instead, 0 touching). The distance is convex in the offset, so bisection finds it. b at `origin`
//	must overlap a (both frames inside their hulls, at the same place).
inline Shape placeAtGap(const Shape& a, Shape b, D3 origin, D3 direction, double gap)
{
	auto at = [&](double s) {
		Shape t = b;
		D3 p = origin + s * direction;
		t.position = b4_gjk::makeVec3((float)p.x, (float)p.y, (float)p.z);
		return t;
	};
	auto distanceAt = [&](double s) { return referenceDistance(a, at(s)).distance; };
	double hi = 1e-3;
	while (distanceAt(hi) <= std::max(gap, 0.)) hi *= 2.;
	double lo = 0.;
	if (gap > 0.)
	{
		for (int i = 0; i < 80; i++)
		{
			double mid = 0.5 * (lo + hi);
			(distanceAt(mid) > gap ? hi : lo) = mid;
		}
		return at(hi);
	}
	//	the edge of the overlap interval along the direction, then into it
	for (int i = 0; i < 80; i++)
	{
		double mid = 0.5 * (lo + hi);
		(distanceAt(mid) > 0. ? hi : lo) = mid;
	}
	return at(lo * (1. + gap));
}

inline void add(std::vector<Scenario>& out, const std::string& category, const Shape& a, const Shape& b)
{
	out.push_back({category, a, b, referenceDistance(a, b)});
}

//	-- the scenarios -----------------------------------------------------------------------------------------------------------
//	randomCount random cloud pairs, plus the hand-made cases; maxPoints caps the clouds (64: the cases the ports were first checked on).
inline std::vector<Scenario> makeScenarios(unsigned seed = 1, int randomCount = 400, int maxPoints = 64)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<double> u(0., 1.);
	std::vector<Scenario> out;
	const double gaps[] = {-0.5, -0.01, 0., 1e-6, 1e-5, 1e-4, 1e-3, 4e-3, 1e-2, 0.1, 1.};
	const int sizes[] = {4, 8, 16, 32, 64, 256, 1024};
	const D3 O = {0., 0., 0.};

	for (int i = 0; i < randomCount; i++)
	{
		int n = sizes[i % 7];
		if (n > maxPoints) n = sizes[i % 5];
		auto semi = [&]() { return D3{0.02 + 0.18 * u(rng), 0.02 + 0.18 * u(rng), 0.02 + 0.18 * u(rng)}; };
		Shape a = shape(cloud(rng, n, semi(), 0.2), O, randomRotation(rng));
		Shape b = shape(cloud(rng, std::max(4, n / (1 + (int)(u(rng) * 3))), semi(), 0.2), O, randomRotation(rng));
		double gap = gaps[i % 11];
		add(out, "random_cloud", a, placeAtGap(a, b, O, randomDirection(rng), gap));
	}

	//	boxes: face to face (coplanar faces: a degenerate support), with small tilts
	const double tilts[] = {0., 1e-6, 1e-4, 1e-2};
	for (double tilt : tilts)
		for (double gap : {0., 1e-6, 1e-4, 4e-3, 0.1})
		{
			Shape a = shape(box(0.05, 0.05, 0.05), O, b4_gjk::identityQuat());
			Shape b = shape(box(0.04, 0.06, 0.03), O, tilt > 0. ? axisAngle(randomDirection(rng), tilt) : b4_gjk::identityQuat());
			add(out, tilt > 0. ? "box_face_tilted" : "box_face", a, placeAtGap(a, b, {0., 0.01, 0.}, {1., 0., 0.}, gap));
		}
	//	edge to edge (crossed and parallel), corner to corner
	for (double gap : {0., 1e-5, 4e-3, 0.1})
	{
		Shape a = shape(box(0.05, 0.05, 0.05), O, axisAngle({0., 0., 1.}, M_PI / 4.));
		Shape crossed = shape(box(0.05, 0.05, 0.05), O, axisAngle({1., 0., 0.}, M_PI / 4.));
		add(out, "box_edge_crossed", a, placeAtGap(a, crossed, O, {1., 0., 0.}, gap));
		Shape parallel = shape(box(0.05, 0.05, 0.05), O, axisAngle({0., 0., 1.}, M_PI / 4.));
		add(out, "box_edge_parallel", a, placeAtGap(a, parallel, {0., 0., 0.02}, {1., 0., 0.}, gap));
		Shape corner = shape(box(0.05, 0.05, 0.05), O, b4_gjk::identityQuat());
		Shape a2 = shape(box(0.05, 0.05, 0.05), O, b4_gjk::identityQuat());
		add(out, "box_corner", a2, placeAtGap(a2, corner, O, {1. / std::sqrt(3.), 1. / std::sqrt(3.), 1. / std::sqrt(3.)}, gap));
	}
	//	nested: a small hull deep inside a large one, and identical coincident hulls
	for (int i = 0; i < 4; i++)
	{
		Shape a = shape(cloud(rng, 32, {0.2, 0.2, 0.2}), O, randomRotation(rng));
		Shape b = shape(cloud(rng, 16, {0.02, 0.03, 0.01}), {0.01 * u(rng), 0.01 * u(rng), 0.}, randomRotation(rng));
		add(out, "nested", a, b);
		add(out, "coincident", a, a);
	}
	//	far apart
	for (double far : {10., 100.})
	{
		Shape a = shape(cloud(rng, 16, {0.1, 0.05, 0.08}), O, randomRotation(rng));
		Shape b = shape(cloud(rng, 16, {0.1, 0.05, 0.08}), O, randomRotation(rng));
		add(out, "far", a, placeAtGap(a, b, O, randomDirection(rng), far));
	}
	//	far from the origin: a 1 mm gap at 10, 100 and 1000 m
	for (double offset : {10., 100., 1000.})
		for (int i = 0; i < 4; i++)
		{
			D3 at = offset * randomDirection(rng);
			Shape a = shape(cloud(rng, 16, {0.1, 0.05, 0.08}), at, randomRotation(rng));
			Shape b = shape(cloud(rng, 16, {0.1, 0.05, 0.08}), at, randomRotation(rng));
			add(out, "offset_" + std::to_string((int)offset) + "m", a, placeAtGap(a, b, at, randomDirection(rng), 1e-3));
		}
	//	degenerate: a point, a segment, a triangle, a flat quad, against a box and each other; duplicated points
	{
		std::vector<std::vector<float4>> flat = {{f4(0., 0., 0.)},
												 {f4(-0.05, 0., 0.), f4(0.05, 0., 0.)},
												 {f4(0., 0., 0.), f4(0.08, 0., 0.), f4(0., 0.06, 0.)},
												 {f4(-0.04, -0.04, 0.), f4(0.04, -0.04, 0.), f4(0.04, 0.04, 0.), f4(-0.04, 0.04, 0.)}};
		for (int i = 0; i < (int)flat.size(); i++)
			for (double gap : {0., 1e-4, 0.01})
			{
				Shape a = shape(box(0.05, 0.05, 0.05), O, randomRotation(rng));
				Shape b = shape(flat[i], O, randomRotation(rng));
				add(out, "degenerate", a, placeAtGap(a, b, O, randomDirection(rng), gap));
				//	(and the next flat shape against it, moved off from where it overlaps it)
				Shape placed = out.back().b;
				Shape c = shape(flat[(i + 1) % flat.size()], O, randomRotation(rng));
				D3 at = {placed.position.x, placed.position.y, placed.position.z};
				if (i > 0) add(out, "degenerate", placed, placeAtGap(placed, c, at, randomDirection(rng), gap));
			}
		std::vector<float4> repeated(12, f4(0.03, -0.02, 0.01));
		repeated.push_back(f4(-0.03, 0.02, 0.01));
		repeated.push_back(f4(0.0, 0.02, -0.04));
		Shape a = shape(box(0.05, 0.05, 0.05), O, randomRotation(rng));
		add(out, "degenerate", a, placeAtGap(a, shape(centered(repeated), O, randomRotation(rng)), O, randomDirection(rng), 1e-3));
	}
	//	slivers: long thin rods, crossed and parallel, and thin plates face to face
	for (double gap : {0., 1e-5, 1e-3, 0.05})
	{
		Shape rodA = shape(prism(0.002, 0.25, 8), O, axisAngle({0., 1., 0.}, M_PI / 2.));
		Shape rodB = shape(prism(0.002, 0.25, 8), O, axisAngle({1., 0., 0.}, M_PI / 2.));
		add(out, "sliver_rods_crossed", rodA, placeAtGap(rodA, rodB, O, {0., 0., 1.}, gap));
		Shape rodC = shape(prism(0.002, 0.25, 8), O, axisAngle({0., 1., 0.}, M_PI / 2. + 1e-3));
		add(out, "sliver_rods_parallel", rodA, placeAtGap(rodA, rodC, {0.01, 0., 0.}, {0., 0., 1.}, gap));
		Shape plate = shape(box(0.2, 0.15, 0.0005), O, b4_gjk::identityQuat());
		Shape plate2 = shape(box(0.1, 0.25, 0.0005), O, axisAngle({0., 0., 1.}, 0.3));
		add(out, "sliver_plates", plate, placeAtGap(plate, plate2, {0.02, 0., 0.}, {0., 0., 1.}, gap));
	}
	//	frames outside the hulls, both at the origin: as world-space meshes placed at the identity (the board's)
	for (double gap : {-0.01, 1e-4, 4e-3, 0.05})
		for (int i = 0; i < 3; i++)
		{
			D3 d = randomDirection(rng), at = 0.3 * d;
			std::vector<float4> pa = cloud(rng, 16, {0.05, 0.08, 0.04});
			for (float4& f : pa) f = f4(f.x + at.x, f.y + at.y, f.z + at.z);
			Shape a = shape(pa, O, b4_gjk::identityQuat());
			Shape placed = placeAtGap(a, shape(cloud(rng, 16, {0.06, 0.03, 0.05}), O, randomRotation(rng)), at, randomDirection(rng), gap);
			std::vector<float4> pb;
			for (const D3& w : worldPoints(placed)) pb.push_back(f4(w.x, w.y, w.z));
			add(out, "frames_outside", a, shape(pb, O, b4_gjk::identityQuat()));
		}
	//	dense clouds (beyond 64 points)
	if (maxPoints > 64)
		for (int n : {256, 1024})
			for (double gap : {-0.01, 1e-4, 4e-3, 0.05})
			{
				Shape a = shape(cloud(rng, n, {0.15, 0.1, 0.12}), O, randomRotation(rng));
				Shape b = shape(cloud(rng, n, {0.08, 0.12, 0.05}), O, randomRotation(rng));
				add(out, "dense", a, placeAtGap(a, b, O, randomDirection(rng), gap));
			}
	return out;
}

}  // namespace gjk_test

#endif  //B4_GJK_SCENARIOS_H
