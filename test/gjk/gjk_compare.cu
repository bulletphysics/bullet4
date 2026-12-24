// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The GJKs (Jolt's, MuJoCo Warp's and MMP's own, Bullet's) against the certified double-precision reference, per scenario
category, on the GPU (and the CPU: the same code, which must agree), and their GPU throughput.

	gjk_compare [--random N] [--seed S] [--bench PAIRS] [--verbose]

A port fails the run on a gross error: a certified separated case off by more than 1 mm (10 mm for the cases 100 m
and more from the origin, where float positions themselves are that coarse), a gap over 1 mm reported as overlap, an
overlap reported 1 mm apart, a certified lower bound (certifiedSeparation on the port's normal) above the reference, or CPU and GPU
disagreeing by as much (they may differ in rounding: nvcc fuses multiply-adds, and a gap at a method's own tolerance
can come out as overlap on one and apart on the other). Smaller errors are reported, not judged.
*/
#include <cstring>
#include <map>

#include "gjk_run.cuh"

using namespace gjk_test;

static const char* NAMES[b4_gjk::NUM_METHODS] = {"Jolt", "MuJoCo", "Bullet"};

struct Stats
{
	int count = 0, certified = 0, separatedCases = 0;
	double maxError = 0., sumError = 0.;
	int falseOverlap = 0, missedOverlap = 0, overBound = 0, maxIterationsHit = 0, notImplemented = 0;
	double boundSlack = 0.;  //	how far the certified lower bound falls below the reference, at most
	long iterations = 0;
	int maxIterations = 0;
	double hostGpuDiff = 0.;
	int gross = 0;
};

static double tolerance(const Scenario& s)
{
	double far = std::max(std::fabs(s.a.position.x), std::max(std::fabs(s.a.position.y), std::fabs(s.a.position.z)));
	return far >= 100. ? 0.01 : 0.001;
}

int main(int argc, char** argv)
{
	int randomCount = 400, bench = 1 << 16;
	unsigned seed = 1;
	bool verbose = false;
	for (int i = 1; i < argc; i++)
	{
		if (!std::strcmp(argv[i], "--random") && i + 1 < argc) randomCount = std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--verbose")) verbose = true;
	}
	std::vector<Scenario> scenarios = makeScenarios(seed, randomCount, 1024);
	int certified = 0;
	for (const Scenario& s : scenarios) certified += s.reference.certified;
	std::printf("%zu scenarios, %d with a certified reference\n\n", scenarios.size(), certified);

	bool failed = false;
	std::vector<std::string> categories;
	for (const Scenario& s : scenarios)
		if (std::find(categories.begin(), categories.end(), s.category) == categories.end()) categories.push_back(s.category);

	std::map<std::string, Stats> stats[b4_gjk::NUM_METHODS];
	for (int m = 0; m < b4_gjk::NUM_METHODS; m++)
	{
		std::vector<b4_gjk::Result> gpu = runGpu(m, scenarios), host = runHost(m, scenarios);
		for (size_t i = 0; i < scenarios.size(); i++)
		{
			const Scenario& s = scenarios[i];
			const b4_gjk::Result& r = gpu[i];
			Stats& st = stats[m][s.category];
			Stats& all = stats[m]["all"];
			for (Stats* t : {&st, &all})
			{
				t->count++;
				if (r.status == b4_gjk::NOT_IMPLEMENTED)
				{
					t->notImplemented++;
					continue;
				}
				t->iterations += r.iterations;
				t->maxIterations = std::max(t->maxIterations, r.iterations);
				t->maxIterationsHit += r.status == b4_gjk::MAX_ITERATIONS;
				t->hostGpuDiff = std::max(t->hostGpuDiff, (double)std::fabs(r.distance - host[i].distance));
			}
			if (r.status == b4_gjk::NOT_IMPLEMENTED || !s.reference.certified) continue;
			double tol = tolerance(s), ref = s.reference.distance;
			bool saysOverlap = r.status == b4_gjk::OVERLAP || r.distance <= 0.f;
			bool gross = std::fabs(r.distance - host[i].distance) > tol;
			for (Stats* t : {&st, &all})
			{
				t->certified++;
				if (!s.reference.overlap)
				{
					double error = std::fabs(r.distance - ref);
					t->separatedCases++;
					t->maxError = std::max(t->maxError, error);
					t->sumError += error;
					if (saysOverlap && ref > tol) t->falseOverlap++;
				}
				else if (!saysOverlap && r.distance > tol)
					t->missedOverlap++;
				//	a lower bound must not exceed the true distance (beyond float rounding of the positions)
				if (!saysOverlap && b4_gjk::length(r.normal) > 0.5f)
				{
					float lower = b4_gjk::certifiedSeparation(convexOf(s.a), convexOf(s.b), r.normal);
					if (!s.reference.overlap) t->boundSlack = std::max(t->boundSlack, ref - lower);
					//	(computed in float: a few float steps of the distance, 7.6e-6 m each at 100 m)
					if (lower > ref + 1e-6 + 4. * FLT_EPSILON * ref) t->overBound++;
				}
			}
			if (!s.reference.overlap && std::fabs(r.distance - ref) > tol) gross = true;
			if (!s.reference.overlap && saysOverlap && ref > tol) gross = true;
			if (s.reference.overlap && !saysOverlap && r.distance > tol) gross = true;
			if (gross)
			{
				st.gross++;
				stats[m]["all"].gross++;
				if (verbose)
					std::printf("  %s %s #%zu: reference %.9g (overlap %d), got %.9g status %d iterations %d (cpu %.9g)\n", NAMES[m],
								s.category.c_str(), i, ref, (int)s.reference.overlap, r.distance, r.status, r.iterations, host[i].distance);
			}
		}
	}

	categories.push_back("all");
	std::printf("%-22s %5s |", "category", "cases");
	for (int m = 0; m < b4_gjk::NUM_METHODS; m++) std::printf(" %-46s|", NAMES[m]);
	std::printf("\n%-22s %5s |", "", "");
	for (int m = 0; m < b4_gjk::NUM_METHODS; m++) std::printf(" %9s %9s %5s %4s %3s %3s %3s %3s|", "max err", "mean err", "iter", "max", "fo", "mo", "lb", "it");
	std::printf("\n");
	for (const std::string& c : categories)
	{
		std::printf("%-22s %5d |", c.c_str(), stats[0][c].count);
		for (int m = 0; m < b4_gjk::NUM_METHODS; m++)
		{
			const Stats& st = stats[m][c];
			if (st.notImplemented == st.count)
			{
				std::printf(" %-46s|", "(not implemented)");
				continue;
			}
			int ran = st.count - st.notImplemented;
			std::printf(" %9.2e %9.2e %5.1f %4d %3d %3d %3d %3d|", st.maxError, st.separatedCases ? st.sumError / st.separatedCases : 0.,
						ran ? (double)st.iterations / ran : 0., st.maxIterations, st.falseOverlap, st.missedOverlap, st.overBound,
						st.maxIterationsHit);
		}
		std::printf("\n");
	}
	std::printf("\nmax err/mean err: |distance - reference| [m] over certified separated cases; iter: mean GJK iterations, max;\n"
				"fo: false overlaps (reported overlap, apart by more than the tolerance); mo: missed overlaps;\n"
				"lb: certified lower bounds (b4_gjk::certifiedSeparation on the port's normal) above the reference; it: stopped at the iteration limit.\n\n");

	for (int m = 0; m < b4_gjk::NUM_METHODS; m++)
	{
		const Stats& all = stats[m]["all"];
		if (all.notImplemented == all.count) continue;
		std::printf("%-7s CPU/GPU max difference %.3g m, gross errors %d, lower bounds over the reference %d, below it by %.3g m at most\n",
					NAMES[m], all.hostGpuDiff, all.gross, all.overBound, all.boundSlack);
		if (all.gross || all.overBound) failed = true;
	}

	//	throughput: random clouds of 32 points at 1 mm .. 10 cm gaps, many pairs in one launch
	if (bench > 0)
	{
		std::vector<Scenario> pool;
		for (const Scenario& s : scenarios)
			if (s.category == "random_cloud" && s.a.points.size() == 32) pool.push_back(s);
		std::vector<Scenario> many;
		for (int i = 0; i < bench && !pool.empty(); i++) many.push_back(pool[i % pool.size()]);
		std::printf("\nGPU throughput, %d pairs of 32-point clouds:\n", (int)many.size());
		for (int m = 0; m < b4_gjk::NUM_METHODS; m++)
		{
			if (stats[m]["all"].notImplemented == stats[m]["all"].count) continue;
			float ms = 0.f;
			runGpu(m, many, &ms, 10);
			std::printf("  %-7s %8.3f ms  (%.1f ns per pair)\n", NAMES[m], ms, 1e6 * ms / many.size());
		}
	}
	std::printf("\n%s\n", failed ? "FAILED" : "passed");
	return failed ? 1 : 0;
}
