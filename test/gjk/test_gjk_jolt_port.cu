// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Jolt's GJKClosestPoint::GetClosestPoints, the original (jolt_reference.cpp, compiled from Jolt's headers), against its
port (src/Metamorphysics/NarrowphaseCollision/gjk/b4_GjkJolt.h) on the CPU and on the GPU, over the GJK scenarios:
distance, witness points, normal, status and iterations.

	test_gjk_jolt_port [--random N] [--seed S] [--verbose]

The CPU port runs the original's float operations in the original's order, so it agrees bit for bit (counted as
"exact"). On the GPU nvcc fuses a * b + c into FMAs (-fmad=true), which changes last bits; where such a bit decides a
branch (the feature of the simplex closest to the origin, the convergence test) the path changes too, so iterations
may differ while the answer agrees to float noise.

What counts as float noise, per scenario, with tol = NOISE + 4 float ulps of the largest coordinate (the witness points
are world coordinates) and d the distance:
	- distance within tol;
	- the status: equal, or "borderline": one says overlap and the other is apart by no more than Jolt's collision
	  tolerance (1e-4 m) + tol, i.e. float noise decided which side of GetClosestPoints' |v| <= inTolerance test it fell;
	- when both are apart (Jolt: "If the return value is 0 the points are invalid"), the normal within tol / d + DIRECTION
	  and the witness points within tol + d DIRECTION. GJK stops when |v|^2 decreases by no more than FLT_EPSILON
	  relative, which fixes v only to |v|^2 (1 + FLT_EPSILON): its direction to about sqrt(FLT_EPSILON), and a different
	  float path stops elsewhere within that;
	- or, witness points further apart than that, where the closest points are not unique, or not determined to float
	  precision (nearly parallel faces or edges): "alternative", when the port's pair is a closest pair in its own
	  right, to tol: it realizes its distance along its normal and lies on both hulls' supporting planes along it.
	  (Points of a GJK pair are convex combinations of support points, so they lie in the hulls; on the supporting planes
	  d apart, they are closest points.)
The run fails on anything else ("bad"), or on a failed Jolt assert in the original.
*/
#include <algorithm>
#include <cstring>
#include <map>

#include "gjk_run.cuh"

using namespace gjk_test;

extern "C"
{
	float mmp_jolt_reference_distance(const float* inPointsA, int inCountA, const float* inPoseA, const float* inPointsB, int inCountB,
									  const float* inPoseB, float* outResult, int* outIterations, int* outStatus);
	int mmp_jolt_reference_assert_failures();
}

static const double NOISE = 1e-5;  //	m
static const double DIRECTION = 2. * std::sqrt((double)FLT_EPSILON);  //	rad: GJK's own direction precision (2 sqrt(FLT_EPSILON))

static b4_gjk::Result runOriginal(const Scenario& s)
{
	const Shape* shape[2] = {&s.a, &s.b};
	float pose[2][7];
	for (int k = 0; k < 2; k++)
	{
		pose[k][0] = shape[k]->position.x, pose[k][1] = shape[k]->position.y, pose[k][2] = shape[k]->position.z;
		pose[k][3] = shape[k]->orientation.x, pose[k][4] = shape[k]->orientation.y, pose[k][5] = shape[k]->orientation.z;
		pose[k][6] = shape[k]->orientation.w;
	}
	float out[10];
	b4_gjk::Result r;
	mmp_jolt_reference_distance(reinterpret_cast<const float*>(s.a.points.data()), (int)s.a.points.size(), pose[0],
								reinterpret_cast<const float*>(s.b.points.data()), (int)s.b.points.size(), pose[1], out, &r.iterations,
								&r.status);
	r.distance = out[0];
	r.pointA = b4_gjk::makeVec3(out[1], out[2], out[3]);
	r.pointB = b4_gjk::makeVec3(out[4], out[5], out[6]);
	r.normal = b4_gjk::makeVec3(out[7], out[8], out[9]);
	return r;
}

static double tolerance(const Scenario& s)
{
	double scale = 0.;
	for (const b4_gjk::Vec3& p : {s.a.position, s.b.position})
		scale = std::max(scale, (double)std::max(std::fabs(p.x), std::max(std::fabs(p.y), std::fabs(p.z))));
	return NOISE + 4. * FLT_EPSILON * scale;
}

static bool same(const b4_gjk::Vec3& a, const b4_gjk::Vec3& b) { return !std::memcmp(&a, &b, sizeof(a)); }
static double diff(const b4_gjk::Vec3& a, const b4_gjk::Vec3& b) { return b4_gjk::length(a - b); }

static bool bitExact(const b4_gjk::Result& a, const b4_gjk::Result& b)
{
	return !std::memcmp(&a.distance, &b.distance, sizeof(float)) && same(a.pointA, b.pointA) && same(a.pointB, b.pointB) &&
		   same(a.normal, b.normal) && a.iterations == b.iterations && a.status == b.status;
}

//	A witness pair, normal and distance that are a closest pair to tol (see the top): in double, from the float inputs.
static bool closestPair(const Scenario& s, const b4_gjk::Result& r, double tol)
{
	D3 pa = {r.pointA.x, r.pointA.y, r.pointA.z}, pb = {r.pointB.x, r.pointB.y, r.pointB.z}, n = {r.normal.x, r.normal.y, r.normal.z};
	if (norm(pb - pa - (double)r.distance * n) > tol) return false;
	double maxA = -INFINITY, minB = INFINITY;
	for (const D3& x : worldPoints(s.a)) maxA = std::max(maxA, dot(x, n));
	for (const D3& y : worldPoints(s.b)) minB = std::min(minB, dot(y, n));
	return std::fabs(maxA - dot(pa, n)) <= tol && std::fabs(dot(pb, n) - minB) <= tol;
}

//	One port result against the original's.
struct Comparison
{
	bool exact, statusDiffers, borderline, alternative, bad;
	double distance, points, normal;  //	differences (points and normal: when both are apart, else 0)
	double overlapPoints;			  //	witness point difference when both overlap (not judged)
	double ratio;					  //	worst judged difference / its bound
};

static Comparison compare(const Scenario& s, const b4_gjk::Result& o, const b4_gjk::Result& p)
{
	Comparison c = {};
	double tol = tolerance(s);
	c.exact = bitExact(o, p);
	c.distance = std::fabs((double)o.distance - p.distance);
	bool apart = o.status == b4_gjk::SEPARATED && p.status == b4_gjk::SEPARATED;
	double points = std::max(diff(o.pointA, p.pointA), diff(o.pointB, p.pointB));
	if (apart)
	{
		c.points = points;
		c.normal = diff(o.normal, p.normal);
	}
	else if (o.status == p.status)
		c.overlapPoints = points;
	c.statusDiffers = o.status != p.status;
	if (c.statusDiffers)
	{
		float apartDistance = o.status == b4_gjk::SEPARATED ? o.distance : p.distance;
		c.borderline = apartDistance <= b4_gjk::jolt::cDefaultCollisionTolerance + tol;
		c.bad = !c.borderline;
		return c;
	}
	c.ratio = c.distance / tol;
	if (apart)
	{
		double points = c.points / (tol + o.distance * DIRECTION);
		if (points > 1. && closestPair(s, p, tol))
		{
			c.alternative = true;
			points = 0.;
		}
		c.ratio = std::max(c.ratio, std::max(points, c.normal / (tol / o.distance + DIRECTION)));
	}
	c.bad = c.ratio > 1.;
	return c;
}

struct Stats
{
	int count = 0, exact = 0, statusDiffers = 0, borderline = 0, alternative = 0, iterationsDiffer = 0, bad = 0, maxIterationGap = 0;
	double distance = 0., points = 0., normal = 0., overlapPoints = 0.;

	void add(const Comparison& c, const b4_gjk::Result& o, const b4_gjk::Result& p)
	{
		count++;
		exact += c.exact;
		statusDiffers += c.statusDiffers;
		borderline += c.borderline;
		alternative += c.alternative;
		bad += c.bad;
		iterationsDiffer += o.iterations != p.iterations;
		maxIterationGap = std::max(maxIterationGap, std::abs(o.iterations - p.iterations));
		if (!c.statusDiffers) distance = std::max(distance, c.distance);
		points = std::max(points, c.points);
		normal = std::max(normal, c.normal);
		overlapPoints = std::max(overlapPoints, c.overlapPoints);
	}
};

static void printCase(size_t i, const Scenario& s, const Comparison& c, const b4_gjk::Result& o, const b4_gjk::Result& p)
{
	std::printf("  #%-4zu %-20s original d %.9g st %d it %2d | port d %.9g st %d it %2d | diff d %.2g pts %.2g n %.2g (tol %.2g)%s\n", i,
				s.category.c_str(), o.distance, o.status, o.iterations, p.distance, p.status, p.iterations, c.distance, c.points, c.normal,
				tolerance(s), c.bad ? "  BAD" : (c.borderline ? "  borderline" : (c.alternative ? "  alternative" : "")));
}

int main(int argc, char** argv)
{
	int randomCount = 400;
	unsigned seed = 1;
	bool verbose = false;
	for (int i = 1; i < argc; i++)
	{
		if (!std::strcmp(argv[i], "--random") && i + 1 < argc) randomCount = std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--verbose")) verbose = true;
	}
	std::vector<Scenario> scenarios = makeScenarios(seed, randomCount, 1024);
	std::printf("Jolt GJKClosestPoint::GetClosestPoints, original vs port: %zu scenarios\n", scenarios.size());

	std::vector<b4_gjk::Result> original;
	for (const Scenario& s : scenarios) original.push_back(runOriginal(s));
	std::vector<b4_gjk::Result> port[2] = {runHost(b4_gjk::JOLT, scenarios), runGpu(b4_gjk::JOLT, scenarios)};
	const char* NAMES[2] = {"CPU", "GPU"};

	std::vector<std::string> categories;
	for (const Scenario& s : scenarios)
		if (std::find(categories.begin(), categories.end(), s.category) == categories.end()) categories.push_back(s.category);
	categories.push_back("all");

	std::map<std::string, Stats> stats[2];
	std::vector<Comparison> comparisons[2];
	int overlaps = 0;
	long iterations = 0;
	for (size_t i = 0; i < scenarios.size(); i++)
	{
		const Scenario& s = scenarios[i];
		for (int k = 0; k < 2; k++)
		{
			comparisons[k].push_back(compare(s, original[i], port[k][i]));
			for (const std::string& c : {s.category, std::string("all")}) stats[k][c].add(comparisons[k][i], original[i], port[k][i]);
		}
		overlaps += original[i].status == b4_gjk::OVERLAP;
		iterations += original[i].iterations;
	}
	std::printf("original: %d overlaps, %.2f iterations on average\n\n", overlaps, (double)iterations / scenarios.size());

	std::printf("%-22s %5s | %-59s | %-59s\n", "", "", "CPU port", "GPU port");
	std::printf("%-22s %5s |", "category", "cases");
	for (int k = 0; k < 2; k++) std::printf(" %5s %8s %8s %8s %8s %3s %3s %3s %3s %3s |", "exact", "distance", "points", "normal", "ovl pts", "st", "bl", "alt", "it", "bad");
	std::printf("\n");
	for (const std::string& c : categories)
	{
		std::printf("%-22s %5d |", c.c_str(), stats[0][c].count);
		for (int k = 0; k < 2; k++)
		{
			const Stats& st = stats[k][c];
			std::printf(" %5d %8.1e %8.1e %8.1e %8.1e %3d %3d %3d %3d %3d |", st.exact, st.distance, st.points, st.normal, st.overlapPoints,
						st.statusDiffers, st.borderline, st.alternative, st.iterationsDiffer, st.bad);
		}
		std::printf("\n");
	}
	std::printf("\nexact: bit-identical (distance, points, normal, status, iterations). Max differences to the original: distance\n"
				"(same status), points and normal (both apart), ovl pts (witness points when both overlap: invalid in Jolt, not\n"
				"judged). st: status differs, bl: of which borderline (apart by at most Jolt's 1e-4 m tolerance + noise); alt:\n"
				"different witness points, the port's a closest pair too; it: iterations differ; bad: beyond float noise (see the\n"
				"top of test_gjk_jolt_port.cu).\n");

	for (int k = 0; k < 2; k++)
	{
		const Stats& all = stats[k]["all"];
		std::vector<size_t> order, flips;
		for (size_t i = 0; i < scenarios.size(); i++)
			if (comparisons[k][i].statusDiffers) flips.push_back(i);
			else if (!comparisons[k][i].exact) order.push_back(i);
		std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return comparisons[k][a].ratio > comparisons[k][b].ratio; });
		std::printf("\n%s port: %d of %d bit-identical, %d status differences (%d borderline), %d alternative witness pairs, %d iteration\n"
					"differences (at most %d), %d bad\n",
					NAMES[k], all.exact, all.count, all.statusDiffers, all.borderline, all.alternative, all.iterationsDiffer, all.maxIterationGap,
					all.bad);
		size_t shown = verbose ? order.size() : std::min<size_t>(order.size(), 6);
		if (shown) std::printf("%s worst cases with the same status (by judged difference / its bound):\n", NAMES[k]);
		for (size_t j = 0; j < shown; j++) printCase(order[j], scenarios[order[j]], comparisons[k][order[j]], original[order[j]], port[k][order[j]]);
		if (!flips.empty()) std::printf("%s status differences:\n", NAMES[k]);
		for (size_t i : flips) printCase(i, scenarios[i], comparisons[k][i], original[i], port[k][i]);
	}

	int asserts = mmp_jolt_reference_assert_failures();
	std::printf("\nJolt asserts failed in the original: %d\n", asserts);

	bool failed = stats[0]["all"].bad || stats[1]["all"].bad || asserts;
	std::printf("\n%s\n", failed ? "FAILED" : "passed");
	return failed ? 1 : 0;
}
