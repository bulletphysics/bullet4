// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
GJK on near-degenerate shapes: long thin triangles, whose simplexes get ill-conditioned as they flatten. A triangle of
length L and width w (aspect w / L from 1 down to 1e-9; its own frame keeps w exactly, a world frame rounds it into
L's float steps once rotated) against
	point_face		a point above the face, gap g along its normal
	point_edge		a point beside the long edge, in the plane, gap g
	segment_face	a segment of length L / 2 crossing over the face, gap g
	tri_crossed		the same triangle turned 90 degrees, crossing over the face, gap g
	tri_stacked		the same triangle shifted by g along the normal (parallel faces)
at random poses (rotation, and a position within `offset` of the origin), g = 1e-2 L and 1e-4 L (--gaps). The reference is
exact for the point cases (the point taken into the triangle's frame, in double, and its distance to the triangle
there: the height over its plane and the distance to it within the plane, where the coordinates are small and exact;
in world coordinates, Ericson's barycentrics cancel products of L^4 down to (L w)^2 and lose all of double's
precision near w / L = 1e-8), and the certified double GJK for the others (cases it cannot certify are counted, not
judged).

A port fails a case when its distance is off by more than 1e-3 L, it reports overlap where the shapes are apart by
more than that (or apart where they overlap), it returns a non-finite value, or its certified lower bound
(certifiedSeparation) exceeds the reference by more than 1e-6 L. Prints, per family and aspect, each port's worst
relative error and failure count, and the first aspect at which each starts failing.

	gjk_degenerate [--trials N] [--length L] [--offset M] [--gaps 1e-2,1e-4] [--seed S] [--verbose]
*/
#include <cstring>
#include <map>

#include "gjk_run.cuh"

using namespace gjk_test;

static const char* NAMES[b4_gjk::NUM_METHODS] = {"Jolt", "MuJoCo", "Bullet"};

//	The distance from p to the triangle abc lying in the plane z = 0, counterclockwise, in that plane's frame: the
//	height over the plane and the distance to the triangle within it (0 inside), in double.
static double distanceToFlatTriangle(D3 p, const D3 t[3])
{
	auto segment = [](double px, double py, D3 a, D3 b) {
		double ex = b.x - a.x, ey = b.y - a.y;
		double s = std::max(0., std::min(1., ((px - a.x) * ex + (py - a.y) * ey) / (ex * ex + ey * ey)));
		double dx = px - (a.x + s * ex), dy = py - (a.y + s * ey);
		return std::sqrt(dx * dx + dy * dy);
	};
	bool inside = true;
	double planar = INFINITY;
	for (int i = 0; i < 3; i++)
	{
		D3 a = t[i], b = t[(i + 1) % 3];
		inside &= (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) >= 0.;
		planar = std::min(planar, segment(p.x, p.y, a, b));
	}
	if (inside) planar = 0.;
	return std::sqrt(p.z * p.z + planar * planar);
}

//	A world point in a shape's frame, in double (the inverse of worldPoints).
static D3 toLocal(const Shape& s, D3 p)
{
	double qx = s.orientation.x, qy = s.orientation.y, qz = s.orientation.z, qw = s.orientation.w;
	double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
	D3 u = {-qx / n, -qy / n, -qz / n};
	D3 v = p - D3{s.position.x, s.position.y, s.position.z};
	D3 t = 2. * cross(u, v);
	return v + (qw / n) * t + cross(u, t);
}

struct Case
{
	Scenario s;
	double reference;  //	NAN: not certified
	bool overlap;
};

//	Whether a port's answer fails the case (see the top); tracks the worst relative error of those reported apart and
//	counts overlaps reported for shapes apart.
static bool judge(const b4_gjk::Result& x, const Case& c, double L, double& worst, int& overlaps)
{
	double ref = c.reference;
	bool saysOverlap = x.status == b4_gjk::OVERLAP || x.distance <= 0.f;
	double error = std::fabs(x.distance - ref) / L;
	bool fail = !std::isfinite(x.distance);
	if (!c.overlap)
	{
		overlaps += saysOverlap && ref > 1e-6 * L;
		if (!saysOverlap) worst = std::max(worst, error);
		fail |= !saysOverlap && error > 1e-3;
		fail |= saysOverlap && ref > 1e-3 * L;
	}
	else
		fail |= !saysOverlap && x.distance > 1e-3 * L;
	if (!saysOverlap && b4_gjk::length(x.normal) > 0.5f)
	{
		float lower = b4_gjk::certifiedSeparation(convexOf(c.s.a), convexOf(c.s.b), x.normal);
		fail |= !(lower <= ref + 1e-6 * L);
	}
	return fail;
}

int main(int argc, char** argv)
{
	int trials = 100;
	double L = 1., offset = 1.;
	unsigned seed = 1;
	bool verbose = false;
	std::vector<double> gaps = {1e-2, 1e-4};
	for (int i = 1; i < argc; i++)
	{
		if (!std::strcmp(argv[i], "--gaps") && i + 1 < argc)
		{
			gaps.clear();
			for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ",")) gaps.push_back(std::atof(t));
		}
		if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) trials = std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--length") && i + 1 < argc) L = std::atof(argv[++i]);
		else if (!std::strcmp(argv[i], "--offset") && i + 1 < argc) offset = std::atof(argv[++i]);
		else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)std::atoi(argv[++i]);
		else if (!std::strcmp(argv[i], "--verbose")) verbose = true;
	}
	std::mt19937 rng(seed);
	std::uniform_real_distribution<double> u(-1., 1.);
	const char* families[] = {"point_face", "point_edge", "segment_face", "tri_crossed", "tri_stacked"};
	const double aspects[] = {1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9};
	std::printf("triangle length %g m, positions within %g m of the origin, %d poses x gaps of", L, offset, trials);
	for (double gap : gaps) std::printf(" %g", gap);
	std::printf(" L per family and aspect\n\n");
	std::printf("%-13s %7s %6s |", "family", "aspect", "uncert");
	for (int m = 0; m < b4_gjk::NUM_METHODS; m++) std::printf(" %-30s|", NAMES[m]);
	std::printf("\n%-13s %7s %6s |", "", "", "");
	for (int m = 0; m < b4_gjk::NUM_METHODS; m++) std::printf(" %10s %7s %5s %5s|", "max err/L", "fail", "ovl", "iter");
	std::printf("\n");
	std::map<std::string, double> firstFailure[b4_gjk::NUM_METHODS];
	int totalFailures[b4_gjk::NUM_METHODS] = {};

	for (const char* family : families)
		for (double aspect : aspects)
		{
			double w = aspect * L;
			std::vector<float4> tri = {f4(0., 0., 0.), f4(L, 0., 0.), f4(0.3 * L, w, 0.)};
			std::vector<Case> cases;
			int uncertified = 0;
			for (int t = 0; t < trials; t++)
				for (double gap : gaps)
				{
					double g = gap * L;
					D3 at = {offset * u(rng), offset * u(rng), offset * u(rng)};
					Shape a = shape(tri, at, randomRotation(rng));
					//	a point of a's own frame, in the world (double)
					auto world = [&](D3 local) {
						Shape p = shape({f4(local.x, local.y, local.z)}, at, a.orientation);
						return worldPoints(p)[0];
					};
					Shape b;
					double reference = NAN;
					bool overlap = false;
					std::string f = family;
					if (f == "point_face" || f == "point_edge")
					{
						D3 q = f == "point_face" ? D3{0.4 * L, w / 3., g} : D3{0.5 * L, -g, 0.};
						D3 p = world(q);
						b = shape({f4(0., 0., 0.)}, p, randomRotation(rng));
						D3 pw = {b.position.x, b.position.y, b.position.z};	 //	(as rounded to float)
						const D3 flat[3] = {{0., 0., 0.}, {L, 0., 0.}, {0.3 * L, w, 0.}};
						reference = distanceToFlatTriangle(toLocal(a, pw), flat);
					}
					else if (f == "segment_face")
					{
						b = shape({f4(0.4 * L, -0.25 * L, g), f4(0.4 * L, 0.25 * L, g)}, at, a.orientation);
						Reference r = referenceDistance(a, b);
						reference = r.certified ? r.distance : NAN;
						overlap = r.overlap;
					}
					else if (f == "tri_crossed")
					{
						//	turned 90 degrees about the normal through (0.4 L, w / 3), lifted by g
						std::vector<float4> turned;
						for (const float4& v : tri)
							turned.push_back(f4(0.4 * L - (v.y - w / 3.), w / 3. + (v.x - 0.4 * L), g));
						b = shape(turned, at, a.orientation);
						Reference r = referenceDistance(a, b);
						reference = r.certified ? r.distance : NAN;
						overlap = r.overlap;
					}
					else
					{
						std::vector<float4> lifted;
						for (const float4& v : tri) lifted.push_back(f4(v.x, v.y, g));
						b = shape(lifted, at, a.orientation);
						//	parallel planes g apart in a's frame (exact there); the rotation in double moves it by rounding
						//	only, so the certified reference stands in where it certifies, else the planes' gap
						Reference r = referenceDistance(a, b);
						reference = r.certified ? r.distance : g;
					}
					if (std::isnan(reference)) uncertified++;
					cases.push_back({{f, a, b, {}}, reference, overlap});
				}
			std::vector<Scenario> scenarios;
			for (const Case& c : cases) scenarios.push_back(c.s);
			std::printf("%-13s %7.0e %6d |", family, aspect, uncertified);
			for (int m = 0; m < b4_gjk::NUM_METHODS; m++)
			{
				//	the GPU port, and the CPU one (the original's float operations: Jolt's bit for bit, MuJoCo's
				//	as Warp compiles it without contraction)
				std::vector<b4_gjk::Result> r = runGpu(m, scenarios), host = runHost(m, scenarios);
				double worst = 0., unused = 0.;
				int failures = 0, overlaps = 0, hostFailures = 0, unusedOverlaps = 0;
				long iterations = 0;
				for (size_t i = 0; i < cases.size(); i++)
				{
					iterations += r[i].iterations;
					if (std::isnan(cases[i].reference)) continue;
					if (judge(r[i], cases[i], L, worst, overlaps))
					{
						failures++;
						if (verbose)
							std::printf("\n    %s %s aspect %.0e: reference %.9g, got %.9g status %d iterations %d (cpu %.9g status %d)",
										NAMES[m], family, aspect, cases[i].reference, r[i].distance, r[i].status, r[i].iterations,
										host[i].distance, host[i].status);
					}
					hostFailures += judge(host[i], cases[i], L, unused, unusedOverlaps);
				}
				if (failures && !firstFailure[m].count(family)) firstFailure[m][family] = aspect;
				totalFailures[m] += failures;
				std::printf(" %10.2e %3d/%-3d %5d %5.1f|", worst, failures, hostFailures, overlaps, (double)iterations / cases.size());
			}
			std::printf("\n");
		}
	std::printf("\nmax err/L: worst |distance - reference| / L over the cases apart and reported apart (GPU); fail: cases failed\n"
				"(see the top) on the GPU / on the CPU (the original's float operations); ovl: reported overlap though apart by more\n"
				"than 1e-6 L (GPU), on the safe side but no distance; iter: mean iterations.\n\nfirst aspect (width / length) at which a port fails:\n");
	for (int m = 0; m < b4_gjk::NUM_METHODS; m++)
	{
		std::printf("  %-7s", NAMES[m]);
		for (const char* family : families)
			if (firstFailure[m].count(family)) std::printf("  %s %.0e", family, firstFailure[m][family]);
			else std::printf("  %s none", family);
		std::printf("   (%d failures)\n", totalFailures[m]);
	}
	return 0;
}
