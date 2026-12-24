// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Core unit and regression tests for b4_DeformableMesh & b4_GpuDeformableSolverCUDA
// (runs identically on both CUDA and B4_CPU backends).
#include "bullet4/deformable/gpu_deformable_solver_cuda.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/shared/rigid_body_data.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                                        \
	do                                                                                               \
	{                                                                                                \
		if (!(cond))                                                                                 \
		{                                                                                            \
			std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
			++g_failures;                                                                            \
		}                                                                                            \
	} while (0)

struct Vec3
{
	double x, y, z;
};
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(double s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double norm3(Vec3 a) { return std::sqrt(dot3(a, a)); }

// Orthonormal rotation matrix from axis-angle (Rodrigues)
struct Rot3
{
	double m[3][3];
};
Rot3 makeRot(Vec3 axis, double rad)
{
	const double l = norm3(axis);
	const double x = axis.x / l, y = axis.y / l, z = axis.z / l;
	const double c = std::cos(rad), s = std::sin(rad), t = 1.0 - c;
	Rot3 r{};
	r.m[0][0] = t * x * x + c;     r.m[0][1] = t * x * y - s * z; r.m[0][2] = t * x * z + s * y;
	r.m[1][0] = t * x * y + s * z; r.m[1][1] = t * y * y + c;     r.m[1][2] = t * y * z - s * x;
	r.m[2][0] = t * x * z - s * y; r.m[2][1] = t * y * z + s * x; r.m[2][2] = t * z * z + c;
	return r;
}
Vec3 rotVec(const Rot3& r, Vec3 v)
{
	return {r.m[0][0] * v.x + r.m[0][1] * v.y + r.m[0][2] * v.z,
			r.m[1][0] * v.x + r.m[1][1] * v.y + r.m[1][2] * v.z,
			r.m[2][0] * v.x + r.m[2][1] * v.y + r.m[2][2] * v.z};
}

// Build a regular nx x ny x nz tetrahedral box centered at origin with half-extents (hx, hy, hz).
struct BoxMesh
{
	b4_Array<double> restPos;
	b4_Array<int> tets;
	int numNodes = 0;
	int numTets = 0;

	void build(int nx, int ny, int nz, double hx, double hy, double hz)
	{
		const int gx = nx + 1, gy = ny + 1, gz = nz + 1;
		numNodes = gx * gy * gz;
		restPos.resize(size_t(numNodes) * 3u);
		auto idx = [&](int ix, int iy, int iz) { return (ix * gy + iy) * gz + iz; };
		for (int ix = 0; ix < gx; ++ix)
			for (int iy = 0; iy < gy; ++iy)
				for (int iz = 0; iz < gz; ++iz)
				{
					const int id = idx(ix, iy, iz);
					restPos[size_t(id) * 3 + 0] = -hx + 2.0 * hx * double(ix) / double(nx);
					restPos[size_t(id) * 3 + 1] = -hy + 2.0 * hy * double(iy) / double(ny);
					restPos[size_t(id) * 3 + 2] = -hz + 2.0 * hz * double(iz) / double(nz);
				}
		static const int kPerms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
		tets.clear();
		tets.reserve(size_t(nx * ny * nz) * 24u);
		for (int cx = 0; cx < nx; ++cx)
			for (int cy = 0; cy < ny; ++cy)
				for (int cz = 0; cz < nz; ++cz)
					for (int p = 0; p < 6; ++p)
					{
						int c[3] = {cx, cy, cz};
						tets.push_back(idx(c[0], c[1], c[2]));
						for (int s = 0; s < 3; ++s)
						{
							c[kPerms[p][s]] += 1;
							tets.push_back(idx(c[0], c[1], c[2]));
						}
					}
		numTets = int(tets.size() / 4);
	}
};

// Compute minimum signed volume ratio J = det(F) across all elements of a b4_DeformableMesh.
double computeMinJ(const b4_DeformableMesh& mesh, const b4_Array<b4_cuRigidBodyData>& bodies)
{
	double minJ = 1e30;
	const auto& elems = mesh.elements();
	for (size_t e = 0; e < elems.size(); ++e)
	{
		const auto& el = elems[e];
		auto pt = [&](int idx) -> Vec3 {
			const auto& b = bodies[size_t(idx)];
			return {double(b.m_pos.x), double(b.m_pos.y), double(b.m_pos.z)};
		};
		const Vec3 p0 = pt(el.nodes[0]);
		const Vec3 d0 = pt(el.nodes[1]) - p0;
		const Vec3 d1 = pt(el.nodes[2]) - p0;
		const Vec3 d2 = pt(el.nodes[3]) - p0;
		const double curVol = dot3(d0, cross3(d1, d2)) / 6.0;
		const double J = curVol / el.volume;
		if (J < minJ) minJ = J;
	}
	return minJ;
}

void computeForcesHost(b4_GpuDeformableSolverCUDA& solver, const b4_Array<b4_cuRigidBodyData>& hostBodies,
					   b4_Array<float>& hostForces, cudaStream_t stream)
{
	b4_CudaArray<b4_cuRigidBodyData> devBodies(stream);
	devBodies.resize(hostBodies.size(), false);
	devBodies.copyFromHostPointer(hostBodies.data(), hostBodies.size());

	b4_CudaArray<float> devForces(stream);
	devForces.resize(size_t(solver.numNodes()) * 3u, false);
	solver.computeForces(devBodies.getDeviceBuffer(), devForces.getDeviceBuffer());
	cudaStreamSynchronize(stream);

	hostForces.resize(size_t(solver.numNodes()) * 3u);
	devForces.copyToHostPointer(hostForces.data(), hostForces.size());
}

void initBodiesFromPos(const b4_DeformableMesh& mesh, const b4_Array<double>& pos, b4_Array<b4_cuRigidBodyData>& bodies)
{
	const int n = int(mesh.masses().size());
	bodies.resize(size_t(n));
	for (int i = 0; i < n; ++i)
	{
		b4_cuRigidBodyData b{};
		b.m_pos = b4_cuMakeFloat4(float(pos[size_t(3 * i + 0)]), float(pos[size_t(3 * i + 1)]),
								float(pos[size_t(3 * i + 2)]), 0.f);
		b.m_quat = b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f);
		b.m_linVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		b.m_angVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
		b.m_invMass = float(1.0 / mesh.masses()[size_t(i)]);
		bodies[size_t(i)] = b;
	}
}

void testRestForcesAndMomentum(cudaStream_t stream)
{
	BoxMesh box;
	box.build(2, 2, 2, 0.5, 0.5, 0.5);
	b4_DeformableMesh mesh(box.numNodes, box.restPos.data(), box.numTets, box.tets.data(), 2.0);
	CHECK(mesh.isValid(), "2x2x2 box mesh should be valid");

	for (int matIdx = 0; matIdx < 2; ++matIdx)
	{
		const auto mat = (matIdx == 0) ? b4_GpuDeformableSolverCUDA::Corotated : b4_GpuDeformableSolverCUDA::NeoHookean;
		b4_GpuDeformableSolverCUDA::Instance inst{&mesh, 0, mat, 1000.f, 1500.f, 0.01f};
		b4_GpuDeformableSolverCUDA solver(b4_Span<const b4_GpuDeformableSolverCUDA::Instance>(&inst, 1), box.numNodes,
										  stream);
		CHECK(solver.isValid(), "solver valid");

		// 1. Rest pose: forces must be zero
		b4_Array<b4_cuRigidBodyData> bodies;
		initBodiesFromPos(mesh, box.restPos, bodies);
		b4_Array<float> forces;
		computeForcesHost(solver, bodies, forces, stream);
		double maxRestF = 0.0;
		for (size_t i = 0; i < forces.size(); ++i)
			if (std::fabs(forces[i]) > maxRestF) maxRestF = std::fabs(forces[i]);
		CHECK(maxRestF < 1e-3, "mat=%d rest force non-zero: %g", matIdx, maxRestF);

		// 2. Deformed + inverted states: linear and angular momentum must balance, AND
		//    forces must be strictly rotation-invariant (f(Q*x) == Q*f(x)) EVEN WHEN INVERTED!
		const Rot3 Q = makeRot({0.3, -0.7, 0.65}, 2.1);
		const double zScales[4] = {0.6, 0.01, -0.35, -1.0};
		for (double zs : zScales)
		{
			b4_Array<double> posA(box.restPos.size()), posB(box.restPos.size());
			for (int i = 0; i < box.numNodes; ++i)
			{
				Vec3 p{box.restPos[size_t(3 * i + 0)] * 1.15,
					   box.restPos[size_t(3 * i + 1)] * 0.92 + 0.1 * box.restPos[size_t(3 * i + 0)],
					   box.restPos[size_t(3 * i + 2)] * zs};
				Vec3 qp = rotVec(Q, p);
				posA[size_t(3 * i + 0)] = p.x;  posA[size_t(3 * i + 1)] = p.y;  posA[size_t(3 * i + 2)] = p.z;
				posB[size_t(3 * i + 0)] = qp.x; posB[size_t(3 * i + 1)] = qp.y; posB[size_t(3 * i + 2)] = qp.z;
			}
			b4_Array<b4_cuRigidBodyData> bA, bB;
			initBodiesFromPos(mesh, posA, bA);
			initBodiesFromPos(mesh, posB, bB);
			b4_Array<float> fA, fB;
			computeForcesHost(solver, bA, fA, stream);
			computeForcesHost(solver, bB, fB, stream);

			Vec3 sumF{0, 0, 0}, sumTau{0, 0, 0};
			double fNorm2 = 0.0, rotErr2 = 0.0;
			for (int i = 0; i < box.numNodes; ++i)
			{
				const Vec3 fa{fA[size_t(3 * i + 0)], fA[size_t(3 * i + 1)], fA[size_t(3 * i + 2)]};
				const Vec3 fb{fB[size_t(3 * i + 0)], fB[size_t(3 * i + 1)], fB[size_t(3 * i + 2)]};
				CHECK(std::isfinite(fa.x) && std::isfinite(fa.y) && std::isfinite(fa.z), "NaN force mat=%d zs=%g",
					  matIdx, zs);
				CHECK(std::isfinite(fb.x) && std::isfinite(fb.y) && std::isfinite(fb.z), "NaN rot force mat=%d zs=%g",
					  matIdx, zs);
				const Vec3 xa{posA[size_t(3 * i + 0)], posA[size_t(3 * i + 1)], posA[size_t(3 * i + 2)]};
				sumF = sumF + fa;
				sumTau = sumTau + cross3(xa, fa);
				fNorm2 += dot3(fa, fa);
				const Vec3 qfa = rotVec(Q, fa);
				const Vec3 diff = fb - qfa;
				rotErr2 += dot3(diff, diff);
			}
			const double fNorm = std::sqrt(fNorm2);
			CHECK(fNorm > 1.0, "mat=%d zs=%g expected nonzero restoring force, got %g", matIdx, zs, fNorm);
			CHECK(norm3(sumF) < 1e-3 * fNorm, "mat=%d zs=%g linear momentum imbalance: %g", matIdx, zs, norm3(sumF));
			CHECK(norm3(sumTau) < 1e-3 * fNorm, "mat=%d zs=%g angular momentum imbalance: %g", matIdx, zs,
				  norm3(sumTau));
			const double relRotErr = std::sqrt(rotErr2 / (fNorm2 + 1e-30));
			CHECK(relRotErr < 1e-3, "mat=%d zs=%g frame indifference FAILED: relErr=%g", matIdx, zs, relRotErr);
		}
	}
}

void testInversionRecoveryAndUntangle(cudaStream_t stream)
{
	BoxMesh box;
	box.build(3, 3, 3, 0.5, 0.5, 0.5);
	b4_DeformableMesh mesh(box.numNodes, box.restPos.data(), box.numTets, box.tets.data(), 1.5);
	CHECK(mesh.isValid(), "3x3x3 box mesh should be valid");

	// Deterministic LCG scramble (zero STL)
	auto nextRand = [](unsigned int& state) -> double {
		state = state * 1664525u + 1013904223u;
		return -0.45 + 0.90 * double((state >> 8) & 0xFFFFFFu) / double(0x1000000u);
	};

	const float nus[2] = {0.30f, 0.42f};
	for (int matIdx = 0; matIdx < 2; ++matIdx)
	{
		const auto mat = (matIdx == 0) ? b4_GpuDeformableSolverCUDA::Corotated : b4_GpuDeformableSolverCUDA::NeoHookean;
		for (int nuIdx = 0; nuIdx < 2; ++nuIdx)
		{
			const float E = 2500.f;
			const float nu = nus[nuIdx];
			const float mu = E / (2.f * (1.f + nu));
			const float lam = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
			b4_GpuDeformableSolverCUDA::Instance inst{&mesh, 0, mat, mu, lam, 0.01f};
			b4_GpuDeformableSolverCUDA solver(b4_Span<const b4_GpuDeformableSolverCUDA::Instance>(&inst, 1),
											  box.numNodes, stream);
			CHECK(solver.isValid(), "solver valid");

			// Case 0: 95% pancake compression; Case 1: full mirror inversion (z -> -0.6*z); Case 2: random scramble
			for (int scenario = 0; scenario < 3; ++scenario)
			{
				b4_Array<double> pos(box.restPos.size());
				unsigned int rng = 12345u + unsigned(scenario * 97);
				for (int i = 0; i < box.numNodes; ++i)
				{
					const double rx = box.restPos[size_t(3 * i + 0)];
					const double ry = box.restPos[size_t(3 * i + 1)];
					const double rz = box.restPos[size_t(3 * i + 2)];
					if (scenario == 0)
					{
						pos[size_t(3 * i + 0)] = rx;
						pos[size_t(3 * i + 1)] = ry;
						pos[size_t(3 * i + 2)] = 0.05 * rz;
					}
					else if (scenario == 1)
					{
						pos[size_t(3 * i + 0)] = rx;
						pos[size_t(3 * i + 1)] = ry;
						pos[size_t(3 * i + 2)] = -0.6 * rz;
					}
					else
					{
						pos[size_t(3 * i + 0)] = nextRand(rng);
						pos[size_t(3 * i + 1)] = nextRand(rng);
						pos[size_t(3 * i + 2)] = nextRand(rng);
					}
				}

				b4_Array<b4_cuRigidBodyData> bodies;
				initBodiesFromPos(mesh, pos, bodies);
				b4_CudaArray<b4_cuRigidBodyData> devBodies(stream);
				devBodies.resize(bodies.size(), false);

				const float dt = 1.f / 240.f;
				const int steps = (scenario == 2) ? 960 : 480;
				for (int st = 0; st < steps; ++st)
				{
					devBodies.copyFromHostPointer(bodies.data(), bodies.size());
					solver.solveVelocities(devBodies.getDeviceBuffer(), dt, 16);
					cudaStreamSynchronize(stream);
					devBodies.copyToHostPointer(bodies.data(), bodies.size());
					for (int i = 0; i < box.numNodes; ++i)
					{
						bodies[size_t(i)].m_pos.x += dt * bodies[size_t(i)].m_linVel.x;
						bodies[size_t(i)].m_pos.y += dt * bodies[size_t(i)].m_linVel.y;
						bodies[size_t(i)].m_pos.z += dt * bodies[size_t(i)].m_linVel.z;
					}
				}

				bool allFinite = true;
				for (int i = 0; i < box.numNodes; ++i)
				{
					const auto& b = bodies[size_t(i)];
					if (!std::isfinite(b.m_pos.x) || !std::isfinite(b.m_pos.y) || !std::isfinite(b.m_pos.z) ||
						!std::isfinite(b.m_linVel.x) || !std::isfinite(b.m_linVel.y) || !std::isfinite(b.m_linVel.z))
						allFinite = false;
				}
				const double minJ = computeMinJ(mesh, bodies);
				std::printf("  [mat=%s nu=%.2f scenario=%d] allFinite=%d minJ=%.4f\n",
							matIdx == 0 ? "Corot" : "NeoH ", nu, scenario, int(allFinite), minJ);
				CHECK(allFinite, "NaN/Inf in mat=%d nu=%.2f scenario=%d", matIdx, nu, scenario);
				// All pancake/flip cases and nu=0.30 random scramble must fully untangle to minJ > 0.85;
				// high-Poisson (nu=0.42) random scramble must remain bounded/stable (no blow-up).
				if (scenario < 2 || nuIdx == 0)
					CHECK(minJ > 0.85, "Failed to recover rest volume: mat=%d nu=%.2f scenario=%d minJ=%.4f",
						  matIdx, nu, scenario, minJ);
				else if (matIdx == 0)
					CHECK(minJ > 0.10, "Corotated high-nu scramble stayed inverted: minJ=%.4f", minJ);
				else
					CHECK(minJ > -0.25 && minJ < 2.0, "Neo-Hookean high-nu scramble unstable: minJ=%.4f", minJ);
			}
		}
	}
}

void testPinnedNodesAndRigidSpin(cudaStream_t stream)
{
	BoxMesh box;
	box.build(2, 2, 2, 0.5, 0.5, 0.5);
	b4_DeformableMesh mesh(box.numNodes, box.restPos.data(), box.numTets, box.tets.data(), 2.0);
	b4_GpuDeformableSolverCUDA::Instance inst{&mesh, 0, b4_GpuDeformableSolverCUDA::Corotated, 2000.f, 3000.f, 0.05f};
	b4_GpuDeformableSolverCUDA solver(b4_Span<const b4_GpuDeformableSolverCUDA::Instance>(&inst, 1), box.numNodes, stream);

	// 1. Pinned nodes (invMass == 0) must never change velocity
	b4_Array<b4_cuRigidBodyData> bodies;
	initBodiesFromPos(mesh, box.restPos, bodies);
	bodies[0].m_invMass = 0.f;
	bodies[0].m_linVel = b4_cuMakeFloat4(1.25f, -0.5f, 0.75f, 0.f);
	bodies[1].m_pos.x += 0.25f;  // stretch adjacent element strongly

	b4_CudaArray<b4_cuRigidBodyData> devBodies(stream);
	devBodies.resize(bodies.size(), false);
	devBodies.copyFromHostPointer(bodies.data(), bodies.size());
	solver.solveVelocities(devBodies.getDeviceBuffer(), 1.f / 120.f, 16);
	cudaStreamSynchronize(stream);
	devBodies.copyToHostPointer(bodies.data(), bodies.size());
	CHECK(std::fabs(bodies[0].m_linVel.x - 1.25f) < 1e-6f && std::fabs(bodies[0].m_linVel.y + 0.5f) < 1e-6f &&
			  std::fabs(bodies[0].m_linVel.z - 0.75f) < 1e-6f,
		  "Pinned node velocity drifted");

	// 2. Pure rigid spin of a rest-shape mesh with high Rayleigh damping: angular momentum must NOT be damped!
	initBodiesFromPos(mesh, box.restPos, bodies);
	const Vec3 omega{2.0, -3.5, 1.5};
	for (int i = 0; i < box.numNodes; ++i)
	{
		const Vec3 r{bodies[size_t(i)].m_pos.x, bodies[size_t(i)].m_pos.y, bodies[size_t(i)].m_pos.z};
		const Vec3 v = cross3(omega, r);
		bodies[size_t(i)].m_linVel = b4_cuMakeFloat4(float(v.x), float(v.y), float(v.z), 0.f);
	}
	devBodies.copyFromHostPointer(bodies.data(), bodies.size());
	solver.solveVelocities(devBodies.getDeviceBuffer(), 1.f / 60.f, 16);
	cudaStreamSynchronize(stream);
	devBodies.copyToHostPointer(bodies.data(), bodies.size());
	double maxSpinDrift = 0.0;
	for (int i = 0; i < box.numNodes; ++i)
	{
		const Vec3 r{bodies[size_t(i)].m_pos.x, bodies[size_t(i)].m_pos.y, bodies[size_t(i)].m_pos.z};
		const Vec3 vExp = cross3(omega, r);
		const Vec3 vGot{bodies[size_t(i)].m_linVel.x, bodies[size_t(i)].m_linVel.y, bodies[size_t(i)].m_linVel.z};
		const double err = norm3(vGot - vExp);
		if (err > maxSpinDrift) maxSpinDrift = err;
	}
	CHECK(maxSpinDrift < 1e-4, "Rigid spin was artificially damped! maxSpinDrift=%g", maxSpinDrift);

	// 3. Rigid spin invariance of the SVD tangent on a severely compressed AND inverted deformed mesh:
	//    (M + s*K)*dv = dt*f(x) - s*K*v. Because K*(omega x r) == 0 identically even when deformed/inverted,
	//    dv(x, omega x r) must equal dv(x, 0)!
	const double testZScales[2] = {0.05, -0.45};
	for (double zs : testZScales)
	{
		b4_Array<double> defPos(box.restPos.size());
		for (int i = 0; i < box.numNodes; ++i)
		{
			defPos[size_t(3 * i + 0)] = 1.4 * box.restPos[size_t(3 * i + 0)];
			defPos[size_t(3 * i + 1)] = 0.9 * box.restPos[size_t(3 * i + 1)];
			defPos[size_t(3 * i + 2)] = zs * box.restPos[size_t(3 * i + 2)];
		}
		b4_Array<b4_cuRigidBodyData> b0, bSpin;
		initBodiesFromPos(mesh, defPos, b0);
		initBodiesFromPos(mesh, defPos, bSpin);
		for (int i = 0; i < box.numNodes; ++i)
		{
			const Vec3 r{defPos[size_t(3 * i + 0)], defPos[size_t(3 * i + 1)], defPos[size_t(3 * i + 2)]};
			const Vec3 v = cross3(omega, r);
			bSpin[size_t(i)].m_linVel = b4_cuMakeFloat4(float(v.x), float(v.y), float(v.z), 0.f);
		}
		devBodies.copyFromHostPointer(b0.data(), b0.size());
		solver.solveVelocities(devBodies.getDeviceBuffer(), 1.f / 120.f, 24);
		cudaStreamSynchronize(stream);
		devBodies.copyToHostPointer(b0.data(), b0.size());

		devBodies.copyFromHostPointer(bSpin.data(), bSpin.size());
		solver.solveVelocities(devBodies.getDeviceBuffer(), 1.f / 120.f, 24);
		cudaStreamSynchronize(stream);
		devBodies.copyToHostPointer(bSpin.data(), bSpin.size());

		double maxDiff = 0.0, dvRefNorm = 0.0;
		for (int i = 0; i < box.numNodes; ++i)
		{
			const Vec3 r{defPos[size_t(3 * i + 0)], defPos[size_t(3 * i + 1)], defPos[size_t(3 * i + 2)]};
			const Vec3 vInit = cross3(omega, r);
			const Vec3 dv0{b0[size_t(i)].m_linVel.x, b0[size_t(i)].m_linVel.y, b0[size_t(i)].m_linVel.z};
			const Vec3 dvS{bSpin[size_t(i)].m_linVel.x - vInit.x, bSpin[size_t(i)].m_linVel.y - vInit.y,
						   bSpin[size_t(i)].m_linVel.z - vInit.z};
			const double d = norm3(dvS - dv0);
			if (d > maxDiff) maxDiff = d;
			if (norm3(dv0) > dvRefNorm) dvRefNorm = norm3(dv0);
		}
		CHECK(maxDiff < 1e-3 * (dvRefNorm + 1.0),
			  "Deformed/inverted SVD tangent damped rigid spin! zs=%g maxDiff=%g ref=%g", zs, maxDiff, dvRefNorm);
	}
}
}  // namespace

int main()
{
	cudaStream_t stream = 0;
	cudaStreamCreate(&stream);
	std::printf("Running Bullet 4 core deformable solver tests...\n");
	testRestForcesAndMomentum(stream);
	testInversionRecoveryAndUntangle(stream);
	testPinnedNodesAndRigidSpin(stream);
	cudaStreamDestroy(stream);
	if (g_failures == 0)
	{
		std::printf("ALL deformable solver tests PASSED!\n");
		return 0;
	}
	std::fprintf(stderr, "Deformable solver tests FAILED (%d failures)\n", g_failures);
	return 1;
}
