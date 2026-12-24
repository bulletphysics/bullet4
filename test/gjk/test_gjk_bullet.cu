// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet's GJK and EPA, cleaned up (src/Metamorphysics/NarrowphaseCollision/gjk/b4_GjkEpaBullet.h), against certified
double-precision references: distances (gjk_scenarios.h, and the same cases at a hundredth of the size) and penetration
depths (gjk_penetration.h). Beside it, the original Bullet on the same cases (bullet_reference.cpp, built from a bullet3
checkout in float and in double, as PyBullet builds it: btGjkPairDetector, btVoronoiSimplexSolver,
btGjkEpaPenetrationDepthSolver), reported, not judged. The port runs on the CPU and on the GPU, the GPU through the
kernels MMP uses (kernels/b4_ConvexDistanceCUDA: GJK recording its simplexes and the overlaps, then EPA on those),
which must agree with the CPU bit for bit (both without fused multiply-adds).

	test_gjk_bullet [--random N] [--seed S] [--verbose]

The port also runs in double (bullet::Float64) and in double with float support searches (bullet::Mixed), against the
same references: within 1e-9 and 1e-6 of each case's size (plus the references' own tolerances), and the GPU giving
the CPU's answers.

Errors are judged against each case's size (the larger shape's extent, s) and the float steps of its coordinates (u:
one step of the largest of the positions and the distance): the port fails the run on
	-	a certified distance off by more than 1e-5 s + 2 u, an overlap reported for a gap over that, or a distance over
		it reported for an overlap (or the iteration limit);
	-	a certified penetration depth off by more than 1e-5 s + 2 u, a normal along which the depth (the support height
		of A - B) exceeds the reference by as much, witness points off their hulls' support planes by as much, EPA
		failing or running out of vertices;
	-	the GPU answer differing from the CPU's.
*/
#include <cstring>
#include <map>

#include "bullet4/narrowphase/gjk/gjk_epa_bullet.h"
#include "bullet4/narrowphase/kernels/convex_distance_cuda.h"
#include "gjk_penetration.h"
#include "gjk_run.cuh"

using namespace gjk_test;
namespace bullet = b4_gjk::bullet;

//	The signed distance in precision P, as double.
template <typename P>
static double signedIn(const Shape& a, const Shape& b, int& status)
{
	typename P::Answer r = bullet::signedDistance<P>(convexOf(a), convexOf(b));
	status = r.status;
	return r.distance;
}

//	Every pair's signed distance in precision P on the GPU (GJK, then EPA from its simplex where they overlap).
template <typename P>
__global__ void precisionKernel(int n, const b4_gjk::Convex* a, const b4_gjk::Convex* b, double* out)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = bullet::signedDistance<P>(a[i], b[i]).distance;
}

template <typename P>
static std::vector<double> precisionGpu(const std::vector<std::pair<const Shape*, const Shape*>>& cases)
{
	int n = (int)cases.size();
	std::vector<float4> points;
	std::vector<size_t> oa, ob;
	for (auto& c : cases)
	{
		oa.push_back(points.size());
		points.insert(points.end(), c.first->points.begin(), c.first->points.end());
		ob.push_back(points.size());
		points.insert(points.end(), c.second->points.begin(), c.second->points.end());
	}
	float4* dPoints;
	b4_gjk::Convex *dA, *dB;
	double* dOut;
	GJK_CUDA_CHECK(cudaMalloc(&dPoints, sizeof(float4) * points.size()));
	GJK_CUDA_CHECK(cudaMemcpy(dPoints, points.data(), sizeof(float4) * points.size(), cudaMemcpyHostToDevice));
	std::vector<b4_gjk::Convex> A(n), B(n);
	for (int i = 0; i < n; i++)
	{
		A[i] = convexOf(*cases[i].first);
		A[i].points = dPoints + oa[i];
		B[i] = convexOf(*cases[i].second);
		B[i].points = dPoints + ob[i];
	}
	GJK_CUDA_CHECK(cudaMalloc(&dA, sizeof(b4_gjk::Convex) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dB, sizeof(b4_gjk::Convex) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dOut, sizeof(double) * n));
	GJK_CUDA_CHECK(cudaMemcpy(dA, A.data(), sizeof(b4_gjk::Convex) * n, cudaMemcpyHostToDevice));
	GJK_CUDA_CHECK(cudaMemcpy(dB, B.data(), sizeof(b4_gjk::Convex) * n, cudaMemcpyHostToDevice));
	precisionKernel<P><<<(n + 63) / 64, 64>>>(n, dA, dB, dOut);
	GJK_CUDA_CHECK(cudaGetLastError());
	std::vector<double> out(n);
	GJK_CUDA_CHECK(cudaMemcpy(out.data(), dOut, sizeof(double) * n, cudaMemcpyDeviceToHost));
	for (void* x : std::initializer_list<void*>{dPoints, dA, dB, dOut}) cudaFree(x);
	return out;
}

#ifdef B4_BULLET_REFERENCE
extern "C" int mmp_bullet_reference_float(const float* pointsA, int countA, const float* poseA, const float* pointsB,
										  int countB, const float* poseB, double* out);
extern "C" int mmp_bullet_reference_double(const float* pointsA, int countA, const float* poseA, const float* pointsB,
										   int countB, const float* poseB, double* out);
#endif

//	An answer, from any of the implementations: the signed distance, witness points, the normal from A towards B.
struct Answer
{
	bool valid;
	double distance;
	D3 pointA, pointB, normal;
	int status;
};

static Answer fromResult(const b4_gjk::Result& r)
{
	return {std::isfinite(r.distance), r.distance, {r.pointA.x, r.pointA.y, r.pointA.z}, {r.pointB.x, r.pointB.y, r.pointB.z},
			{r.normal.x, r.normal.y, r.normal.z}, r.status};
}

#ifdef B4_BULLET_REFERENCE
static Answer original(bool doublePrecision, const Shape& a, const Shape& b)
{
	std::vector<float> pa, pb;
	for (const float4& p : a.points) pa.insert(pa.end(), {p.x, p.y, p.z});
	for (const float4& p : b.points) pb.insert(pb.end(), {p.x, p.y, p.z});
	float poseA[7] = {a.position.x, a.position.y, a.position.z, a.orientation.x, a.orientation.y, a.orientation.z, a.orientation.w};
	float poseB[7] = {b.position.x, b.position.y, b.position.z, b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w};
	double out[10];
	int ok = doublePrecision ? mmp_bullet_reference_double(pa.data(), (int)a.points.size(), poseA, pb.data(), (int)b.points.size(), poseB, out)
							 : mmp_bullet_reference_float(pa.data(), (int)a.points.size(), poseA, pb.data(), (int)b.points.size(), poseB, out);
	Answer r = {ok != 0 && std::isfinite(out[0]), out[0], {out[1], out[2], out[3]}, {out[4], out[5], out[6]}, {out[7], out[8], out[9]}, 0};
	r.status = !r.valid ? b4_gjk::EPA_FAILED : r.distance > 0. ? b4_gjk::SEPARATED : b4_gjk::OVERLAP;
	return r;
}
#endif

static double floatStep(double x) { return std::ldexp(1., std::ilogb(std::max(std::fabs(x), 1e-30)) - 23); }

static double tolerance(const Shape& a, const Shape& b, double size, double distance)
{
	double far = std::fabs(distance);
	for (const Shape* s : {&a, &b}) far = std::max({far, (double)std::fabs(s->position.x), (double)std::fabs(s->position.y), (double)std::fabs(s->position.z)});
	return 1e-5 * size + 2. * floatStep(far);
}

static double supportHeight(const std::vector<D3>& P, D3 d)
{
	double h = -INFINITY;
	for (const D3& p : P) h = std::max(h, dot(p, d));
	return h;
}

//	Per category and implementation: the worst error relative to the case's tolerance, and the failures.
struct Tally
{
	int cases = 0, failures = 0;
	double worst = 0.;	//	max error / tolerance
	long iterations = 0;
};

static const char* IMPLEMENTATIONS[] = {"port", "Bullet float", "Bullet double"};
static const int NUM_IMPLEMENTATIONS = 3;

static void printTable(const char* title, std::vector<std::string>& categories, std::map<std::string, Tally> tally[])
{
	std::printf("\n%s\n%-26s %5s |", title, "category", "cases");
	for (int m = 0; m < NUM_IMPLEMENTATIONS; m++) std::printf(" %-22s|", IMPLEMENTATIONS[m]);
	std::printf("\n%-26s %5s |", "", "");
	for (int m = 0; m < NUM_IMPLEMENTATIONS; m++) std::printf(" %10s %5s %5s|", "err/tol", "fail", "iter");
	std::printf("\n");
	categories.push_back("all");
	for (const std::string& c : categories)
	{
		std::printf("%-26s %5d |", c.c_str(), tally[0][c].cases);
		for (int m = 0; m < NUM_IMPLEMENTATIONS; m++)
		{
			const Tally& t = tally[m][c];
			if (t.cases == 0)
				std::printf(" %-22s|", "(not built)");
			else if (m == 0)
				std::printf(" %10.3g %5d %5.1f|", t.worst, t.failures, (double)t.iterations / t.cases);
			else
				std::printf(" %10.3g %5d %5s|", t.worst, t.failures, "");
		}
		std::printf("\n");
	}
}

//	Both GPU stages through MMP's kernels, one configuration per case: GJK (method BULLET, recording the stage), then EPA.
//	With timings, each stage `repeat` times: the mean milliseconds of a launch.
static std::vector<b4_cuConvexDistance> runStages(const std::vector<std::pair<const Shape*, const Shape*>>& cases,
												   float* gjkMs = nullptr, float* epaMs = nullptr, int repeat = 1)
{
	int n = (int)cases.size();
	std::vector<float4> points, poses;
	std::vector<int> offsets, counts;
	std::vector<int2> pairs;
	for (int i = 0; i < n; i++)
		for (const Shape* s : {cases[i].first, cases[i].second})
		{
			offsets.push_back((int)points.size());
			counts.push_back((int)s->points.size());
			points.insert(points.end(), s->points.begin(), s->points.end());
			poses.push_back(make_float4(s->position.x, s->position.y, s->position.z, 0.f));
			poses.push_back(make_float4(s->orientation.x, s->orientation.y, s->orientation.z, s->orientation.w));
		}
	for (int i = 0; i < n; i++) pairs.push_back(make_int2(2 * i, 2 * i + 1));
	int hulls = 2 * n;
	float4 *dPoints, *dPoses;
	int *dOffsets, *dCounts, *dOverlaps, *dNumOverlaps;
	int2* dPairs;
	b4_cuGjkSimplex* dSimplexes;
	b4_cuConvexDistance* dOut;
	GJK_CUDA_CHECK(cudaMalloc(&dPoints, sizeof(float4) * points.size()));
	GJK_CUDA_CHECK(cudaMalloc(&dPoses, sizeof(float4) * poses.size()));
	GJK_CUDA_CHECK(cudaMalloc(&dOffsets, sizeof(int) * hulls));
	GJK_CUDA_CHECK(cudaMalloc(&dCounts, sizeof(int) * hulls));
	GJK_CUDA_CHECK(cudaMalloc(&dPairs, sizeof(int2) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dOverlaps, sizeof(int) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dNumOverlaps, sizeof(int)));
	GJK_CUDA_CHECK(cudaMalloc(&dSimplexes, sizeof(b4_cuGjkSimplex) * n));
	GJK_CUDA_CHECK(cudaMalloc(&dOut, sizeof(b4_cuConvexDistance) * n));
	GJK_CUDA_CHECK(cudaMemcpy(dPoints, points.data(), sizeof(float4) * points.size(), cudaMemcpyHostToDevice));
	GJK_CUDA_CHECK(cudaMemcpy(dPoses, poses.data(), sizeof(float4) * poses.size(), cudaMemcpyHostToDevice));
	GJK_CUDA_CHECK(cudaMemcpy(dOffsets, offsets.data(), sizeof(int) * hulls, cudaMemcpyHostToDevice));
	GJK_CUDA_CHECK(cudaMemcpy(dCounts, counts.data(), sizeof(int) * hulls, cudaMemcpyHostToDevice));
	GJK_CUDA_CHECK(cudaMemcpy(dPairs, pairs.data(), sizeof(int2) * n, cudaMemcpyHostToDevice));
	b4_cuGjkStage stage = {dSimplexes, dOverlaps, dNumOverlaps};
	//	(all the hulls in one configuration: pair i is hulls 2 i and 2 i + 1)
	b4_cuda::convexDistanceHullsKernel(n, dPairs, 1, hulls, dOffsets, dCounts, dPoints, dPoses, b4_gjk::BULLET, dOut, 0, &stage);
	b4_cuda::convexPenetrationHullsKernel(n, dPairs, 1, hulls, dOffsets, dCounts, dPoints, dPoses, stage, dOut, 0);
	GJK_CUDA_CHECK(cudaGetLastError());
	if (gjkMs && epaMs)
	{
		cudaEvent_t e[3];
		for (cudaEvent_t& x : e) cudaEventCreate(&x);
		cudaEventRecord(e[0]);
		for (int r = 0; r < repeat; r++)
			b4_cuda::convexDistanceHullsKernel(n, dPairs, 1, hulls, dOffsets, dCounts, dPoints, dPoses, b4_gjk::BULLET, dOut, 0, &stage);
		cudaEventRecord(e[1]);
		for (int r = 0; r < repeat; r++)
			b4_cuda::convexPenetrationHullsKernel(n, dPairs, 1, hulls, dOffsets, dCounts, dPoints, dPoses, stage, dOut, 0);
		cudaEventRecord(e[2]);
		cudaEventSynchronize(e[2]);
		cudaEventElapsedTime(gjkMs, e[0], e[1]);
		cudaEventElapsedTime(epaMs, e[1], e[2]);
		*gjkMs /= repeat;
		*epaMs /= repeat;
		for (cudaEvent_t& x : e) cudaEventDestroy(x);
		//	(the last EPA ran on GJK answers that the repeated GJK launches rewrote: run both once more)
		b4_cuda::convexDistanceHullsKernel(n, dPairs, 1, hulls, dOffsets, dCounts, dPoints, dPoses, b4_gjk::BULLET, dOut, 0, &stage);
		b4_cuda::convexPenetrationHullsKernel(n, dPairs, 1, hulls, dOffsets, dCounts, dPoints, dPoses, stage, dOut, 0);
	}
	GJK_CUDA_CHECK(cudaDeviceSynchronize());
	std::vector<b4_cuConvexDistance> out(n);
	GJK_CUDA_CHECK(cudaMemcpy(out.data(), dOut, sizeof(b4_cuConvexDistance) * n, cudaMemcpyDeviceToHost));
	for (void* p : std::initializer_list<void*>{dPoints, dPoses, dOffsets, dCounts, dPairs, dOverlaps, dNumOverlaps, dSimplexes, dOut}) cudaFree(p);
	return out;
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
	bool failed = false;
#ifdef B4_BULLET_REFERENCE
	const int implementations = NUM_IMPLEMENTATIONS;
#else
	const int implementations = 1;
	std::printf("(the original Bullet is not built: BULLET_DIR)\n");
#endif

	//	-- distances: GJK ---------------------------------------------------------------------------------------------------
	std::vector<Scenario> scenarios = makeScenarios(seed, randomCount, 1024);
	for (size_t i = 0, n = scenarios.size(); i < n; i++)
	{
		const Scenario& s = scenarios[i];
		if (s.category.rfind("offset_", 0) == 0 || s.category == "far") continue;
		Scenario t = {"small_" + s.category, scaled(s.a, 0.01), scaled(s.b, 0.01), {}};
		t.reference = referenceDistance(t.a, t.b);
		scenarios.push_back(t);
	}
	std::vector<std::string> categories;
	std::map<std::string, Tally> distanceTally[NUM_IMPLEMENTATIONS];
	std::vector<std::pair<const Shape*, const Shape*>> distanceCases;
	for (const Scenario& s : scenarios) distanceCases.push_back({&s.a, &s.b});
	std::vector<b4_cuConvexDistance> gpu = runStages(distanceCases);
	int gpuMismatches = 0;
	for (size_t i = 0; i < scenarios.size(); i++)
	{
		const Scenario& s = scenarios[i];
		if (std::find(categories.begin(), categories.end(), s.category) == categories.end()) categories.push_back(s.category);
		b4_gjk::Result port = b4_gjk::bullet::gjk(convexOf(s.a), convexOf(s.b));
		b4_gjk::Result signedPort = b4_gjk::bullet::signedDistance(convexOf(s.a), convexOf(s.b));
		//	the GPU's two stages give the CPU's signed distance
		if (gpu[i].m_distance != signedPort.distance || gpu[i].m_status != signedPort.status) gpuMismatches++;
		if (!s.reference.certified) continue;
		double size = std::max(extent(s.a), extent(s.b)), ref = s.reference.distance;
		double tol = tolerance(s.a, s.b, size, ref);
		for (int m = 0; m < implementations; m++)
		{
			Answer r = fromResult(port);
#ifdef B4_BULLET_REFERENCE
			if (m > 0) r = original(m == 2, s.a, s.b);
#endif
			bool saysOverlap = r.status == b4_gjk::OVERLAP || r.distance <= 0.;
			double error = s.reference.overlap ? (saysOverlap ? 0. : r.distance) : std::fabs((saysOverlap ? 0. : r.distance) - ref);
			bool fail = !r.valid || error > tol || (m == 0 && port.status == b4_gjk::MAX_ITERATIONS);
			for (const char* c : {s.category.c_str(), "all"})
			{
				Tally& t = distanceTally[m][c];
				t.cases++;
				t.failures += fail;
				t.worst = std::max(t.worst, r.valid ? error / tol : INFINITY);
				if (m == 0) t.iterations += port.iterations;
			}
			if (fail && (m == 0 || verbose))
				std::printf("  distance %s %s #%zu: reference %.9g (overlap %d), got %.9g status %d (tolerance %.2g)\n", IMPLEMENTATIONS[m],
							s.category.c_str(), i, ref, (int)s.reference.overlap, r.distance, r.status, tol);
		}
	}
	printTable("GJK distances against the certified reference (err/tol: the worst error over the case's tolerance)", categories,
			   distanceTally);
	if (distanceTally[0]["all"].failures) failed = true;

	//	-- penetration: EPA -------------------------------------------------------------------------------------------------
	std::vector<PenetrationScenario> pen = makePenetrationScenarios(seed, randomCount);
	std::vector<std::string> penCategories;
	std::map<std::string, Tally> depthTally[NUM_IMPLEMENTATIONS], normalTally[NUM_IMPLEMENTATIONS];
	std::vector<std::pair<const Shape*, const Shape*>> penCases;
	for (const PenetrationScenario& s : pen) penCases.push_back({&s.a, &s.b});
	std::vector<b4_cuConvexDistance> penGpu = runStages(penCases);
	int uncertified = 0, epaFailures = 0;
	double worstWitness = 0.;
	for (size_t i = 0; i < pen.size(); i++)
	{
		const PenetrationScenario& s = pen[i];
		if (std::find(penCategories.begin(), penCategories.end(), s.category) == penCategories.end()) penCategories.push_back(s.category);
		b4_gjk::Result port = b4_gjk::bullet::signedDistance(convexOf(s.a), convexOf(s.b));
		if (penGpu[i].m_distance != port.distance || penGpu[i].m_status != port.status) gpuMismatches++;
		if (!s.reference.certified)
		{
			uncertified++;
			continue;
		}
		std::vector<D3> A = worldPoints(s.a), B = worldPoints(s.b);
		double tol = tolerance(s.a, s.b, s.size, s.reference.depth);
		for (int m = 0; m < implementations; m++)
		{
			Answer r = fromResult(port);
#ifdef B4_BULLET_REFERENCE
			if (m > 0) r = original(m == 2, s.a, s.b);
#endif
			double depth = r.valid ? std::max(0., -r.distance) : INFINITY;
			double depthError = std::fabs(depth - s.reference.depth);
			//	the depth along the answer's normal: no less than the reference's, equal for a right normal
			double normalError = 0.;
			double nn = norm(r.normal);
			if (r.valid && s.reference.depth > tol && nn > 0.5)
			{
				D3 n = (1. / nn) * r.normal;
				normalError = supportHeight(A, n) + supportHeight(B, -n) - s.reference.depth;
			}
			else if (r.valid && s.reference.depth > tol)
				normalError = INFINITY;	 //	(a depth with no normal)
			bool fail = !r.valid || depthError > tol || normalError > tol;
			if (m == 0)
			{
				bool epaFailed = port.status == b4_gjk::EPA_FAILED || port.status == b4_gjk::MAX_ITERATIONS;
				epaFailures += epaFailed;
				fail |= epaFailed;
				//	witness points on their hulls' support planes along the normal
				if (s.reference.depth > tol && nn > 0.5)
				{
					D3 n = (1. / nn) * r.normal;
					double w = std::max(std::fabs(dot(r.pointA, n) - supportHeight(A, n)), std::fabs(dot(r.pointB, n) + supportHeight(B, -n)));
					worstWitness = std::max(worstWitness, w / tol);
					fail |= w > tol;
				}
			}
			for (const char* c : {s.category.c_str(), "all"})
			{
				depthTally[m][c].cases++;
				depthTally[m][c].failures += fail;
				depthTally[m][c].worst = std::max(depthTally[m][c].worst, depthError / tol);
				normalTally[m][c].cases++;
				normalTally[m][c].failures += normalError > tol;
				normalTally[m][c].worst = std::max(normalTally[m][c].worst, normalError / tol);
				if (m == 0) depthTally[m][c].iterations += port.iterations, normalTally[m][c].iterations += port.iterations;
			}
			if (fail && (m == 0 || verbose))
				std::printf("  penetration %s %s #%zu: reference depth %.9g (flat %d), got distance %.9g status %d, normal off by %.3g "
							"(tolerance %.2g)\n",
							IMPLEMENTATIONS[m], s.category.c_str(), i, s.reference.depth, (int)s.reference.flat, r.distance, r.status,
							normalError, tol);
		}
	}
	std::vector<std::string> penCategories2 = penCategories;
	printTable("EPA penetration depths against the certified reference (err/tol; fail: depth, normal, witness or status)",
			   penCategories, depthTally);
	printTable("EPA normals: the depth along the answer's normal over the reference depth (err/tol)", penCategories2, normalTally);
	if (depthTally[0]["all"].failures) failed = true;

	std::printf("\n%zu distance cases, %zu penetration cases (%d without a certified reference); port: EPA failures %d, witness "
				"points off their planes by %.3g tolerances at most, GPU/CPU mismatches %d\n",
				scenarios.size(), pen.size(), uncertified, epaFailures, worstWitness, gpuMismatches);
	if (gpuMismatches) failed = true;

	//	-- precision: Float64 and Mixed (bullet::Float64, bullet::Mixed) against the same references --------------------------
	//	Float64 must be within 1e-9 of the size (it is near 1e-15), Mixed within 1e-6 (its float support searches can pick
	//	between points within rounding of a tie), with no failures; the GPU must give the CPU's answers.
	{
		struct Tally2
		{
			double worst = 0.;
			int failures = 0, gpuMismatches = 0;
		} tally[2];
		std::vector<std::pair<const Shape*, const Shape*>> cases;
		std::vector<double> truth, scale;
		std::vector<bool> certified;
		for (const Scenario& s : scenarios)
		{
			cases.push_back({&s.a, &s.b});
			certified.push_back(s.reference.certified);
			truth.push_back(s.reference.overlap ? 0. : s.reference.distance);
			scale.push_back(std::max(extent(s.a), extent(s.b)) + s.reference.distance);
		}
		size_t numDistances = cases.size();
		for (const PenetrationScenario& s : pen)
		{
			cases.push_back({&s.a, &s.b});
			certified.push_back(s.reference.certified);
			truth.push_back(-s.reference.depth);
			scale.push_back(s.size);
		}
		std::vector<double> gpu64 = precisionGpu<bullet::Float64>(cases), gpuMixed = precisionGpu<bullet::Mixed>(cases);
		for (size_t i = 0; i < cases.size(); i++)
		{
			for (int m = 0; m < 2; m++)
			{
				int status;
				double d = m == 0 ? signedIn<bullet::Float64>(*cases[i].first, *cases[i].second, status)
								  : signedIn<bullet::Mixed>(*cases[i].first, *cases[i].second, status);
				if ((m == 0 ? gpu64[i] : gpuMixed[i]) != d) tally[m].gpuMismatches++;
				if (!certified[i]) continue;
				//	(a distance reference's overlap is a touch, so no gap beyond the tolerance; a penetration reference's
				//	depth 0 is apart, touching or flat, so no penetration beyond it)
				double error = truth[i] != 0. ? std::fabs(d - truth[i]) : i < numDistances ? std::max(0., d) : std::max(0., -d);
				//	(plus the references' own tolerances: gaps up to REFERENCE_TOLERANCE count as touching, which is where the
				//	penetration cases' overlaps come from, and depths are certified to PENETRATION_TOLERANCE of the size)
				double limit = (m == 0 ? 1e-9 : 1e-6) * scale[i] + REFERENCE_TOLERANCE +
							   (i < numDistances ? 0. : PENETRATION_TOLERANCE * scale[i]);
				tally[m].worst = std::max(tally[m].worst, error / scale[i]);
				bool fail = error > limit || status == b4_gjk::EPA_FAILED || status == b4_gjk::MAX_ITERATIONS;
				tally[m].failures += fail;
				if (fail)
					std::printf("  precision %s #%zu: reference %.15g, got %.15g status %d\n", m == 0 ? "Float64" : "Mixed", i,
								truth[i], d, status);
			}
		}
		std::printf("\nPrecisions, %zu cases (distances and penetrations): Float64 worst error / size %.2e, failures %d, GPU/CPU "
					"mismatches %d; Mixed worst error / size %.2e, failures %d, GPU/CPU mismatches %d\n",
					cases.size(), tally[0].worst, tally[0].failures, tally[0].gpuMismatches, tally[1].worst, tally[1].failures,
					tally[1].gpuMismatches);
		for (int m = 0; m < 2; m++) failed |= tally[m].failures > 0 || tally[m].gpuMismatches > 0;
	}

	//	-- GPU throughput: both stages on overlapping pairs of 32-point clouds ------------------------------------------------
	{
		std::vector<std::pair<const Shape*, const Shape*>> pool, many;
		for (const PenetrationScenario& s : pen)
			if (s.category == "random_cloud" && s.a.points.size() == 32 && s.reference.depth > 0.) pool.push_back({&s.a, &s.b});
		for (int i = 0; i < 65536 && !pool.empty(); i++) many.push_back(pool[i % pool.size()]);
		if (!many.empty())
		{
			float gjkMs = 0.f, epaMs = 0.f;
			runStages(many, &gjkMs, &epaMs, 10);
			std::printf("\nGPU throughput, %zu overlapping pairs of 32-point clouds: GJK (recording simplexes and overlaps) %.3f ms "
						"(%.2f ns per pair), EPA %.3f ms (%.2f ns per pair)\n",
						many.size(), gjkMs, 1e6 * gjkMs / many.size(), epaMs, 1e6 * epaMs / many.size());
		}
	}
	std::printf("\n%s\n", failed ? "FAILED" : "passed");
	return failed ? 1 : 0;
}
