// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Penetration scenarios for EPA (src/Metamorphysics/NarrowphaseCollision/gjk/b4_GjkEpaBullet.h), each with a certified
reference depth computed in double precision from the exact float inputs, as gjk_scenarios.h's distances are.

The depth of the origin in D = A - B (w = a - b) is the distance from the origin to D's boundary, the least of D's
support heights h(u) = max over D of w . u over unit directions u; the normal is the minimizing u (B moved by depth u
just touches A). The reference runs EPA on D in double: a double GJK finds a simplex of D's points that holds the
origin, support points along the axes and normals grow it into a tetrahedron (as Presson's EncloseOrigin does), and
EPA expands that polytope toward D's boundary nearest the origin. The polytope lies inside D and holds the origin, so
its faces' least plane distance is a lower bound on the depth, and every support height is an upper bound; the
reference is certified when the two agree to PENETRATION_TOLERANCE (times the shapes' size). D with no volume around
the origin (flat shapes, or ones that only touch) has depth 0.
*/
#ifndef B4_GJK_PENETRATION_H
#define B4_GJK_PENETRATION_H

#include "gjk_scenarios.h"

namespace gjk_test
{
const double PENETRATION_TOLERANCE = 1e-9;	//	relative to the shapes' size: the bounds of a certified depth agree this well

struct PenetrationReference
{
	double depth;  //	0 when the shapes are apart, touch or are flat
	D3 normal;	   //	the direction B moves by the depth to just touch A (zero when the depth is 0)
	bool certified;
	bool flat;	   //	no volume of D around the origin (or apart)
	double lower, upper;
};

namespace penetration_detail
{
struct Point
{
	D3 w;
	int a, b;
};

inline Point support(const std::vector<D3>& A, const std::vector<D3>& B, D3 d)
{
	int ia = detail::support(A, d), ib = detail::support(B, -d);
	return {A[ia] - B[ib], ia, ib};
}

//	The point of the simplex S (count points) nearest the origin, over its faces by brute force; the simplex reduced to
//	the face it lies on. (As gjk_scenarios.h's reference GJK, without the order of the new point first.)
inline D3 nearest(Point S[4], int& count)
{
	double bestNorm = INFINITY;
	int bestMask = 1;
	double bestLambda[4] = {1., 0., 0., 0.};
	for (int mask = 1; mask < (1 << count); mask++)
	{
		int idx[4], m = 0;
		for (int i = 0; i < count; i++)
			if (mask & (1 << i)) idx[m++] = i;
		double G[3][3], r[3], mu[3] = {0., 0., 0.};
		D3 E[3];
		for (int i = 0; i + 1 < m; i++) E[i] = S[idx[i + 1]].w - S[idx[0]].w;
		for (int i = 0; i + 1 < m; i++)
		{
			for (int j = 0; j + 1 < m; j++) G[i][j] = dot(E[i], E[j]);
			r[i] = -dot(E[i], S[idx[0]].w);
		}
		if (m > 1 && !detail::solve(m - 1, G, r, mu)) continue;
		double l0 = 1.;
		bool valid = true;
		for (int i = 0; i + 1 < m; i++) l0 -= mu[i], valid &= mu[i] >= -1e-14;
		if (!valid || l0 < -1e-14) continue;
		D3 p = S[idx[0]].w;
		for (int i = 0; i + 1 < m; i++) p = p + mu[i] * E[i];
		if (norm(p) < bestNorm)
		{
			bestNorm = norm(p);
			bestMask = mask;
			for (int i = 0; i < 4; i++) bestLambda[i] = 0.;
			bestLambda[idx[0]] = l0;
			for (int i = 0; i + 1 < m; i++) bestLambda[idx[i + 1]] = mu[i];
		}
	}
	Point kept[4];
	int k = 0;
	D3 v = {0., 0., 0.};
	for (int i = 0; i < count; i++)
		if (bestMask & (1 << i)) v = v + bestLambda[i] * S[i].w, kept[k++] = S[i];
	for (int i = 0; i < k; i++) S[i] = kept[i];
	count = k;
	return v;
}

inline double volume(const Point S[4]) { return dot(S[1].w - S[0].w, cross(S[2].w - S[0].w, S[3].w - S[0].w)); }
}  // namespace penetration_detail

inline PenetrationReference referencePenetration(const std::vector<D3>& A, const std::vector<D3>& B)
{
	using namespace penetration_detail;
	PenetrationReference out = {0., {0., 0., 0.}, false, true, 0., 0.};
	double scale = 0.;
	for (const std::vector<D3>* P : {&A, &B})
	{
		D3 lo = (*P)[0], hi = (*P)[0];
		for (const D3& p : *P)
			lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)},
			hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
		scale = std::max(scale, norm(hi - lo));
	}
	const double tiny = 1e-14 * scale;

	//	GJK until the simplex holds the origin
	Point S[4];
	int count = 1;
	S[0] = support(A, B, {1., 0., 0.});
	D3 v = S[0].w;
	bool inside = false;
	for (int iteration = 0; iteration < 1000; iteration++)
	{
		if (norm(v) <= tiny)
		{
			inside = true;
			break;
		}
		Point w = support(A, B, -v);
		if (dot(w.w, v) > 0.)
		{
			//	a separating direction: apart
			out.certified = true;
			return out;
		}
		bool known = false;
		for (int i = 0; i < count; i++) known |= S[i].a == w.a && S[i].b == w.b;
		if (known) break;  //	(rounding: the origin on the simplex's boundary, to double's precision)
		S[count++] = w;
		D3 next = nearest(S, count);
		if (count == 4)
		{
			inside = true;
			break;
		}
		if (norm(next) >= norm(v)) break;
		v = next;
	}
	if (!inside && norm(v) > 1e3 * tiny)
	{
		out.certified = false;	//	GJK did not settle
		return out;
	}

	//	grown into a tetrahedron (EncloseOrigin): support points off the simplex's span
	auto offSpan = [&](const Point& p) {
		if (count == 1) return norm(p.w - S[0].w) > 1e3 * tiny;
		if (count == 2)
		{
			D3 e = S[1].w - S[0].w;
			return norm(cross(e, p.w - S[0].w)) > 1e3 * tiny * norm(e);
		}
		D3 n = cross(S[1].w - S[0].w, S[2].w - S[0].w);
		return std::fabs(dot(n, p.w - S[0].w)) > 1e3 * tiny * norm(n);
	};
	while (count < 4)
	{
		std::vector<D3> directions;
		D3 axes[3] = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
		if (count == 1)
			for (D3 a : axes) directions.push_back(a), directions.push_back(-a);
		else if (count == 2)
			for (D3 a : axes)
			{
				D3 q = cross(S[1].w - S[0].w, a);
				if (norm(q) > 0.) directions.push_back(q), directions.push_back(-q);
			}
		else
		{
			D3 n = cross(S[1].w - S[0].w, S[2].w - S[0].w);
			directions.push_back(n);
			directions.push_back(-n);
		}
		bool grown = false;
		for (D3 d : directions)
		{
			Point p = support(A, B, d);
			if (offSpan(p))
			{
				S[count++] = p;
				grown = true;
				break;
			}
		}
		if (!grown)
		{
			//	D has no volume around the origin: depth 0
			out.certified = true;
			return out;
		}
	}
	out.flat = false;

	//	EPA
	struct Face
	{
		int v[3];
		D3 n;
		double d;
	};
	std::vector<Point> V(S, S + 4);
	if (volume(S) < 0.) std::swap(V[0], V[1]);
	std::vector<Face> faces;
	auto addFace = [&](int a, int b, int c) {
		D3 n = cross(V[b].w - V[a].w, V[c].w - V[a].w);
		n = (1. / norm(n)) * n;
		faces.push_back({{a, b, c}, n, dot(n, V[a].w)});
	};
	addFace(0, 2, 1);
	addFace(0, 1, 3);
	addFace(1, 2, 3);
	addFace(0, 3, 2);
	out.upper = INFINITY;
	for (int iteration = 0; iteration < 4000; iteration++)
	{
		size_t best = 0;
		for (size_t f = 1; f < faces.size(); f++)
			if (faces[f].d < faces[best].d) best = f;
		Face F = faces[best];
		out.lower = F.d;
		out.normal = F.n;
		Point s = support(A, B, F.n);
		double h = dot(s.w, F.n);
		out.upper = std::min(out.upper, h);
		if (out.upper - out.lower <= PENETRATION_TOLERANCE * scale) break;
		bool known = false;
		for (const Point& p : V) known |= p.a == s.a && p.b == s.b;
		if (known) break;
		int iw = (int)V.size();
		V.push_back(s);
		//	the faces s sees go; the edges of theirs that no other seen face shares are the horizon
		std::vector<std::pair<int, int>> edges;
		std::vector<Face> kept;
		for (const Face& f : faces)
		{
			if (dot(f.n, s.w - V[f.v[0]].w) > tiny)
				for (int e = 0; e < 3; e++) edges.push_back({f.v[e], f.v[(e + 1) % 3]});
			else
				kept.push_back(f);
		}
		faces = kept;
		for (const auto& e : edges)
		{
			bool shared = false;
			for (const auto& g : edges) shared |= g.first == e.second && g.second == e.first;
			if (!shared) addFace(e.first, e.second, iw);
		}
	}
	out.depth = out.lower;
	out.certified = out.upper - out.lower <= PENETRATION_TOLERANCE * scale;
	return out;
}

inline PenetrationReference referencePenetration(const Shape& a, const Shape& b)
{
	return referencePenetration(worldPoints(a), worldPoints(b));
}

struct PenetrationScenario
{
	std::string category;
	Shape a, b;
	PenetrationReference reference;
	double size;  //	the larger shape's extent, the scale of its tolerances
};

inline double extent(const Shape& s)
{
	D3 lo = {INFINITY, INFINITY, INFINITY}, hi = {-INFINITY, -INFINITY, -INFINITY};
	for (const float4& p : s.points)
		lo = {std::min(lo.x, (double)p.x), std::min(lo.y, (double)p.y), std::min(lo.z, (double)p.z)},
		hi = {std::max(hi.x, (double)p.x), std::max(hi.y, (double)p.y), std::max(hi.z, (double)p.z)};
	return norm(hi - lo);
}

inline Shape scaled(const Shape& s, double factor)
{
	Shape t = s;
	for (float4& p : t.points) p = f4(factor * p.x, factor * p.y, factor * p.z);
	t.position = b4_gjk::makeVec3((float)(factor * s.position.x), (float)(factor * s.position.y), (float)(factor * s.position.z));
	return t;
}

inline void addPenetration(std::vector<PenetrationScenario>& out, const std::string& category, const Shape& a, const Shape& b)
{
	out.push_back({category, a, b, referencePenetration(a, b), std::max(extent(a), extent(b))});
}

//	The overlapping cases of makeScenarios, boxes pushed into each other by known depths (axis aligned: the depth is
//	exact; tilted), deep ones, far from the origin, and all of those again at a hundredth of the size (millimetre
//	shapes, where absolute tolerances tuned for metres fail).
inline std::vector<PenetrationScenario> makePenetrationScenarios(unsigned seed = 1, int randomCount = 400)
{
	std::vector<PenetrationScenario> out;
	for (const Scenario& s : makeScenarios(seed, randomCount, 1024))
		if (s.reference.certified && s.reference.overlap) addPenetration(out, s.category, s.a, s.b);

	std::mt19937 rng(seed + 1);
	const D3 O = {0., 0., 0.};
	for (double depth : {1e-6, 1e-4, 1e-3, 1e-2, 3e-2})
		for (double tilt : {0., 1e-3, 0.1})
		{
			Shape a = shape(box(0.05, 0.05, 0.05), O, b4_gjk::identityQuat());
			Shape b = shape(box(0.04, 0.06, 0.03), {0.09 - depth, 0.01, -0.005},
							tilt > 0. ? axisAngle(randomDirection(rng), tilt) : b4_gjk::identityQuat());
			addPenetration(out, tilt > 0. ? "box_pushed_tilted" : "box_pushed", a, b);
		}
	for (int i = 0; i < 8; i++)
	{
		Shape a = shape(cloud(rng, 64, {0.1, 0.08, 0.06}), O, randomRotation(rng));
		Shape b = shape(cloud(rng, 64, {0.05, 0.07, 0.04}), {0.02 * (i % 3), 0.01, 0.}, randomRotation(rng));
		addPenetration(out, "deep", a, b);
	}
	for (double offset : {10., 100., 1000.})
		for (int i = 0; i < 3; i++)
		{
			D3 at = offset * randomDirection(rng);
			Shape a = shape(box(0.05, 0.05, 0.05), at, randomRotation(rng));
			Shape b = shape(box(0.04, 0.06, 0.03), at, randomRotation(rng));
			Shape placed = placeAtGap(a, b, at, randomDirection(rng), -0.2);
			addPenetration(out, "offset_" + std::to_string((int)offset) + "m", a, placed);
		}
	size_t n = out.size();
	for (size_t i = 0; i < n; i++)
	{
		if (out[i].category.rfind("offset_", 0) == 0) continue;
		addPenetration(out, "small_" + out[i].category, scaled(out[i].a, 0.01), scaled(out[i].b, 0.01));
	}
	return out;
}

}  // namespace gjk_test

#endif  //B4_GJK_PENETRATION_H
