// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: Sponge Rub (faithful C++ port of sponge_rub.py).
//
// Live Bullet 4 tetrahedral deformable foam sponge wiping a RoboSimStudio bent steel bar:
//   - Structured 7x5x3 (105 nodes, 288 tets, 24 reduced eigenmodes) yellow foam sponge.
//   - Three interactive tools: Mouse (compliant top-patch drag), Piper gripper (3 STL links),
//     and Wuji Hand 2 right hand (27 STL links with exact metallic/satin/coat/rubber finishes).
//   - Prescribed trajectory or Force-Limited World Spring Servo (`foamServo`) drive.
//   - Neo-Hookean FEM, Corotated FEM, and Reduced Deformable (modal) laws: runs on GPU via
//     `libmmp_sponge.so` (`foamCreate`/`foamStep`/`foamDrive`/`foamServo`) when available,
//     with an identical native C++ fallback for `-DB4_CPU=ON` and standalone builds.
//   - Glossy veined marble tabletop, 40 red->green wipeable stripe cells, right-drag on y=0
//     bar plane, wheel/slider grip closure, Demo / Start on table / Pick up & wipe routines.
#include "b4_sample_common.h"
#include "b4_download_ui.h"

#include "imgui.h"
#include "stb_image/stb_image.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <dirent.h>
#include <dlfcn.h>
#endif

namespace b4
{
namespace
{
// Exact geometry & simulation constants from sponge_rub.py
constexpr float kBarRadius = 0.0125f;
constexpr float kBarHalf = 0.170f;
constexpr float kBarBend = 0.032f;
constexpr float kBarAxis = 0.130f;
constexpr float kCenterX = 0.0f;
constexpr float kCenterY = 0.0f;
constexpr float kCenterZ = kBarAxis + kBarRadius + 0.015f;  // 0.1575 m
constexpr float kTableStartX = 0.326f;
constexpr float kTableStartY = 0.0f;
constexpr float kTableStartZ = 0.025f;
constexpr float kServoPress = 0.004f;
constexpr int kPickupFrames = 565;
constexpr float kFrameDt = 1.0f / 60.0f;

constexpr int kGridX = 7;
constexpr int kGridY = 5;
constexpr int kGridZ = 3;
constexpr int kSpongeN = 105;
constexpr int kSpongeT = 288;
constexpr int kSpongeK = 24;
constexpr int kStripeCount = 40;

// Exact native binary layout of SpongeMesh (sponge/cuda/Sponge.h)
struct SpongeMesh
{
	static constexpr int N = kSpongeN, T = kSpongeT, K = kSpongeK;
	int tets[T][4];
	float B[T][10];  // inverse rest matrix Dm^-1 (row-major 3x3), then volume
	int adj[N][16];  // degree, followed by adjacent vertex indices
	float rest[N][3];
	float modes[K][N][3];
	float eigen[K];
	float mass, mu, lambda, lmax;
};

// ---------------- Minimal 3D vector & 3x3 column-matrix helpers ----------------

struct F3
{
	float x = 0.f, y = 0.f, z = 0.f;
};

inline F3 operator+(F3 a, F3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline F3 operator-(F3 a, F3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline F3 operator*(float s, F3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline F3 operator*(F3 a, float s) { return {s * a.x, s * a.y, s * a.z}; }
inline float dot3(F3 a, F3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline F3 cross3(F3 a, F3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float norm3(F3 a) { return std::sqrt(dot3(a, a)); }

// Column-major 3x3 matrix (identical convention to Sponge.cu & deformable_material.h)
struct M3
{
	F3 x, y, z;  // columns
};

inline F3 mul(M3 m, F3 v) { return v.x * m.x + v.y * m.y + v.z * m.z; }
inline F3 local(M3 m, F3 v) { return {dot3(m.x, v), dot3(m.y, v), dot3(m.z, v)}; }
inline M3 cofactor(M3 f) { return {cross3(f.y, f.z), cross3(f.z, f.x), cross3(f.x, f.y)}; }
inline float inner(M3 a, M3 b) { return dot3(a.x, b.x) + dot3(a.y, b.y) + dot3(a.z, b.z); }
inline M3 combine(float a, M3 f, float b, M3 g) { return {a * f.x + b * g.x, a * f.y + b * g.y, a * f.z + b * g.z}; }

inline M3 polarDecomp(M3 f)
{
	if (dot3(f.x, cross3(f.y, f.z)) < 1024.f * FLT_EPSILON)
		return {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
	for (int i = 0; i < 6; ++i)
	{
		M3 c = cofactor(f);
		const float d = dot3(f.x, c.x);
		const float h = std::sqrt(std::sqrt(inner(c, c) / std::max(1e-20f, inner(f, f))) / d);
		f = combine(0.5f * h, f, 0.5f / (h * d), c);
		if (std::fabs(d - 1.f) < 2e-6f && std::fabs(inner(f, f) - 3.f) < 2e-6f) break;
	}
	return f;
}

inline M3 firstPiola(M3 f, M3 c, float mu, float lambda, bool corotated)
{
	const float b = lambda * (dot3(f.x, c.x) - 1.f);
	if (corotated) return combine(2.f * mu, combine(1.f, f, -1.f, polarDecomp(f)), b, c);
	const float a = mu * (1.f - 1.f / (1.f + inner(f, f)));
	return combine(a, f, b - 0.75f * mu, c);
}

inline Quat quatFromCols(F3 c0, F3 c1, F3 c2)
{
	// Columns of rotation matrix R -> unit quaternion (x, y, z, w)
	const float r00 = c0.x, r01 = c1.x, r02 = c2.x;
	const float r10 = c0.y, r11 = c1.y, r12 = c2.y;
	const float r20 = c0.z, r21 = c1.z, r22 = c2.z;
	const float tr = r00 + r11 + r22;
	float x, y, z, w;
	if (tr > 0.f)
	{
		const float s = std::sqrt(tr + 1.f) * 2.f;
		w = 0.25f * s;
		x = (r21 - r12) / s;
		y = (r02 - r20) / s;
		z = (r10 - r01) / s;
	}
	else if (r00 > r11 && r00 > r22)
	{
		const float s = std::sqrt(1.f + r00 - r11 - r22) * 2.f;
		w = (r21 - r12) / s;
		x = 0.25f * s;
		y = (r01 + r10) / s;
		z = (r02 + r20) / s;
	}
	else if (r11 > r22)
	{
		const float s = std::sqrt(1.f + r11 - r00 - r22) * 2.f;
		w = (r02 - r20) / s;
		x = (r01 + r10) / s;
		y = 0.25f * s;
		z = (r12 + r21) / s;
	}
	else
	{
		const float s = std::sqrt(1.f + r22 - r00 - r11) * 2.f;
		w = (r10 - r01) / s;
		x = (r02 + r20) / s;
		y = (r12 + r21) / s;
		z = 0.25f * s;
	}
	const float inv = 1.f / std::max(1e-8f, std::sqrt(x * x + y * y + z * z + w * w));
	return Quat(x * inv, y * inv, z * inv, w * inv);
}

inline Quat quatFromEulerXyz(float rx, float ry, float rz)
{
	const float cx = std::cos(0.5f * rx), sx = std::sin(0.5f * rx);
	const float cy = std::cos(0.5f * ry), sy = std::sin(0.5f * ry);
	const float cz = std::cos(0.5f * rz), sz = std::sin(0.5f * rz);
	return Quat(sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz,
				cx * cy * cz + sx * sy * sz);
}

inline Vec3 quatToRotvec(Quat q)
{
	const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	if (n < 1e-8f) return Vec3(0.f, 0.f, 0.f);
	float x = q.x / n, y = q.y / n, z = q.z / n, w = q.w / n;
	if (w < 0.f)
	{
		x = -x;
		y = -y;
		z = -z;
		w = -w;
	}
	const float s = std::sqrt(x * x + y * y + z * z);
	if (s < 1e-7f) return Vec3(2.f * x, 2.f * y, 2.f * z);
	const float ang = 2.f * std::atan2(s, w) / s;
	return Vec3(x * ang, y * ang, z * ang);
}

inline void mat3Mul(const float A[9], const float B[9], float out[9])
{
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
			out[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
}

inline void mat3FromRotvec(float rx, float ry, float rz, float R[9])
{
	const float th = std::sqrt(rx * rx + ry * ry + rz * rz);
	if (th < 1e-8f)
	{
		R[0] = 1; R[1] = 0; R[2] = 0;
		R[3] = 0; R[4] = 1; R[5] = 0;
		R[6] = 0; R[7] = 0; R[8] = 1;
		return;
	}
	const float ax = rx / th, ay = ry / th, az = rz / th;
	const float c = std::cos(th), s = std::sin(th), t = 1.f - c;
	R[0] = c + ax * ax * t;      R[1] = ax * ay * t - az * s; R[2] = ax * az * t + ay * s;
	R[3] = ay * ax * t + az * s; R[4] = c + ay * ay * t;      R[5] = ay * az * t - ax * s;
	R[6] = az * ax * t - ay * s; R[7] = az * ay * t + ax * s; R[8] = c + az * az * t;
}

inline Quat quatFromRowMat3(const float R[9])
{
	return quatFromCols({R[0], R[3], R[6]}, {R[1], R[4], R[7]}, {R[2], R[5], R[8]});
}

// ---------------- Exact SpongeMesh builder (with cached Householder+QL eigenmodes) ----------------

// Standard Householder tridiagonalization + implicit shifted QL eigensolver for dense symmetric n x n matrix (double).
// Runs ONCE per process (~25 ms for n = 315) to compute the exact 24 smallest elastic modes & lmax.
inline void symmetricEigen(int n, std::vector<double>& a, std::vector<double>& evals)
{
	std::vector<double> d(static_cast<size_t>(n), 0.0);
	std::vector<double> e(static_cast<size_t>(n), 0.0);
	auto A = [&](int r, int c) -> double& { return a[size_t(r) * size_t(n) + size_t(c)]; };

	// 1. Householder reduction to tridiagonal form
	for (int i = n - 1; i > 0; --i)
	{
		const int l = i - 1;
		double h = 0.0, scale = 0.0;
		if (l > 0)
		{
			for (int k = 0; k <= l; ++k) scale += std::fabs(A(i, k));
			if (scale == 0.0)
			{
				e[size_t(i)] = A(i, l);
			}
			else
			{
				for (int k = 0; k <= l; ++k)
				{
					A(i, k) /= scale;
					h += A(i, k) * A(i, k);
				}
				double f = A(i, l);
				double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
				e[size_t(i)] = scale * g;
				h -= f * g;
				A(i, l) = f - g;
				f = 0.0;
				for (int j = 0; j <= l; ++j)
				{
					A(j, i) = A(i, j) / h;
					g = 0.0;
					for (int k = 0; k <= j; ++k) g += A(j, k) * A(i, k);
					for (int k = j + 1; k <= l; ++k) g += A(k, j) * A(i, k);
					e[size_t(j)] = g / h;
					f += e[size_t(j)] * A(i, j);
				}
				const double hh = f / (h + h);
				for (int j = 0; j <= l; ++j)
				{
					f = A(i, j);
					g = e[size_t(j)] - hh * f;
					e[size_t(j)] = g;
					for (int k = 0; k <= j; ++k) A(j, k) -= (f * e[size_t(k)] + g * A(i, k));
				}
			}
		}
		else
		{
			e[size_t(i)] = A(i, l);
		}
		d[size_t(i)] = h;
	}
	d[0] = 0.0;
	e[0] = 0.0;
	for (int i = 0; i < n; ++i)
	{
		const int l = i;
		if (d[size_t(i)] != 0.0)
		{
			for (int j = 0; j < l; ++j)
			{
				double g = 0.0;
				for (int k = 0; k < l; ++k) g += A(i, k) * A(k, j);
				for (int k = 0; k < l; ++k) A(k, j) -= g * A(k, i);
			}
		}
		d[size_t(i)] = A(i, i);
		A(i, i) = 1.0;
		for (int j = 0; j < l; ++j) A(j, i) = A(i, j) = 0.0;
	}

	// 2. Implicit QL iteration with Wilkinson shift
	for (int i = 1; i < n; ++i) e[size_t(i - 1)] = e[size_t(i)];
	e[size_t(n - 1)] = 0.0;
	for (int l = 0; l < n; ++l)
	{
		int iter = 0;
		int m = l;
		do
		{
			for (m = l; m < n - 1; ++m)
			{
				const double dd = std::fabs(d[size_t(m)]) + std::fabs(d[size_t(m + 1)]);
				if (std::fabs(e[size_t(m)]) + dd == dd) break;
			}
			if (m != l)
			{
				if (++iter > 60) break;
				double g = (d[size_t(l + 1)] - d[size_t(l)]) / (2.0 * e[size_t(l)]);
				double r = std::hypot(g, 1.0);
				g = d[size_t(m)] - d[size_t(l)] + e[size_t(l)] / (g + ((g >= 0.0) ? r : -r));
				double s = 1.0, c = 1.0, p = 0.0;
				int i = m - 1;
				for (; i >= l; --i)
				{
					double f = s * e[size_t(i)];
					double b = c * e[size_t(i)];
					r = std::hypot(f, g);
					e[size_t(i + 1)] = r;
					if (r == 0.0)
					{
						d[size_t(i + 1)] -= p;
						e[size_t(m)] = 0.0;
						break;
					}
					s = f / r;
					c = g / r;
					g = d[size_t(i + 1)] - p;
					r = (d[size_t(i)] - g) * s + 2.0 * c * b;
					p = s * r;
					d[size_t(i + 1)] = g + p;
					g = c * r - b;
					for (int k = 0; k < n; ++k)
					{
						f = A(k, i + 1);
						A(k, i + 1) = s * A(k, i) + c * f;
						A(k, i) = c * A(k, i) - s * f;
					}
				}
				if (r == 0.0 && i >= l) continue;
				d[size_t(l)] -= p;
				e[size_t(l)] = g;
				e[size_t(m)] = 0.0;
			}
		} while (m != l);
	}
	evals = std::move(d);
}

inline const SpongeMesh& buildSpongeMesh(bool computeModes = true)
{
	static SpongeMesh cached{};
	static bool ready = false;
	static bool hasModes = false;
	if (ready && (!computeModes || hasModes)) return cached;

	const double young = 80000.0;
	const double nu = 0.3;
	const double rho = 110.0;
	std::memset(&cached, 0, sizeof(cached));

	auto nodeIdx = [](int ix, int iy, int iz) { return (ix * kGridY + iy) * kGridZ + iz; };
	for (int ix = 0; ix < kGridX; ++ix)
		for (int iy = 0; iy < kGridY; ++iy)
			for (int iz = 0; iz < kGridZ; ++iz)
			{
				const int id = nodeIdx(ix, iy, iz);
				cached.rest[id][0] = float((ix - 3) * (0.065 / 6.0));
				cached.rest[id][1] = float((iy - 2) * 0.01);
				cached.rest[id][2] = float((iz - 1) * 0.01);
			}

	// 6 axis permutations per brick -> 6*4*2*6 = 288 tets
	static const int kPerms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
	int tIdx = 0;
	double totalVol = 0.0;
	double dmInvD[kSpongeT][9];
	double volD[kSpongeT];
	for (int cx = 0; cx < kGridX - 1; ++cx)
	{
		for (int cy = 0; cy < kGridY - 1; ++cy)
		{
			for (int cz = 0; cz < kGridZ - 1; ++cz)
			{
				for (int p = 0; p < 6; ++p)
				{
					int c[3] = {cx, cy, cz};
					int v[4];
					v[0] = nodeIdx(c[0], c[1], c[2]);
					for (int s = 0; s < 3; ++s)
					{
						c[kPerms[p][s]] += 1;
						v[s + 1] = nodeIdx(c[0], c[1], c[2]);
					}
					double dm[3][3];
					for (int k = 0; k < 3; ++k)
						for (int a = 0; a < 3; ++a) dm[a][k] = double(cached.rest[v[k + 1]][a]) - double(cached.rest[v[0]][a]);
					double det = dm[0][0] * (dm[1][1] * dm[2][2] - dm[1][2] * dm[2][1]) -
								 dm[0][1] * (dm[1][0] * dm[2][2] - dm[1][2] * dm[2][0]) +
								 dm[0][2] * (dm[1][0] * dm[2][1] - dm[1][1] * dm[2][0]);
					if (det < 0.0)
					{
						std::swap(v[1], v[2]);
						for (int a = 0; a < 3; ++a) std::swap(dm[a][0], dm[a][1]);
						det = -det;
					}
					const double vol = det / 6.0;
					totalVol += vol;
					volD[tIdx] = vol;
					// Exact 3x3 inverse of dm (row-major)
					const double invDet = 1.0 / det;
					dmInvD[tIdx][0] = (dm[1][1] * dm[2][2] - dm[1][2] * dm[2][1]) * invDet;
					dmInvD[tIdx][1] = (dm[0][2] * dm[2][1] - dm[0][1] * dm[2][2]) * invDet;
					dmInvD[tIdx][2] = (dm[0][1] * dm[1][2] - dm[0][2] * dm[1][1]) * invDet;
					dmInvD[tIdx][3] = (dm[1][2] * dm[2][0] - dm[1][0] * dm[2][2]) * invDet;
					dmInvD[tIdx][4] = (dm[0][0] * dm[2][2] - dm[0][2] * dm[2][0]) * invDet;
					dmInvD[tIdx][5] = (dm[0][2] * dm[1][0] - dm[0][0] * dm[1][2]) * invDet;
					dmInvD[tIdx][6] = (dm[1][0] * dm[2][1] - dm[1][1] * dm[2][0]) * invDet;
					dmInvD[tIdx][7] = (dm[0][1] * dm[2][0] - dm[0][0] * dm[2][1]) * invDet;
					dmInvD[tIdx][8] = (dm[0][0] * dm[1][1] - dm[0][1] * dm[1][0]) * invDet;

					for (int k = 0; k < 4; ++k) cached.tets[tIdx][k] = v[k];
					for (int k = 0; k < 9; ++k) cached.B[tIdx][k] = float(dmInvD[tIdx][k]);
					cached.B[tIdx][9] = float(vol);
					++tIdx;
				}
			}
		}
	}

	// Build vertex adjacency lists
	for (int j = 0; j < kSpongeN; ++j)
	{
		bool seen[kSpongeN] = {};
		for (int t = 0; t < kSpongeT; ++t)
		{
			bool hasJ = false;
			for (int k = 0; k < 4; ++k)
				if (cached.tets[t][k] == j) hasJ = true;
			if (hasJ)
				for (int k = 0; k < 4; ++k)
					if (cached.tets[t][k] != j) seen[cached.tets[t][k]] = true;
		}
		int deg = 0;
		for (int nb = 0; nb < kSpongeN && deg < 15; ++nb)
			if (seen[nb]) cached.adj[j][++deg] = nb;
		cached.adj[j][0] = deg;
	}

	const double mass = rho * totalVol / double(kSpongeN);
	const double mu = young / (2.0 * (1.0 + nu));
	const double lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
	cached.mass = float(mass);
	cached.mu = float(mu);
	cached.lambda = float(lam);

	// Assemble 315 x 315 mass-normalized linear elasticity stiffness matrix (K / mass)
	constexpr int kDim = 3 * kSpongeN;
	std::vector<double> Kmat(static_cast<size_t>(kDim) * kDim, 0.0);
	for (int t = 0; t < kSpongeT; ++t)
	{
		// grad[0..3][0..2]: rows of [-sum(B), B]
		double grad[4][3] = {};
		for (int r = 0; r < 3; ++r)
		{
			for (int c = 0; c < 3; ++c)
			{
				grad[r + 1][c] = dmInvD[t][r * 3 + c];
				grad[0][c] -= dmInvD[t][r * 3 + c];
			}
		}
		const double scale = volD[t] / mass;
		for (int j = 0; j < 4; ++j)
		{
			const int nj = cached.tets[t][j];
			for (int k = 0; k < 4; ++k)
			{
				const int nk = cached.tets[t][k];
				const double uvDot =
					grad[j][0] * grad[k][0] + grad[j][1] * grad[k][1] + grad[j][2] * grad[k][2];
				for (int a = 0; a < 3; ++a)
				{
					for (int b = 0; b < 3; ++b)
					{
						double val = lam * grad[j][a] * grad[k][b] + mu * grad[j][b] * grad[k][a];
						if (a == b) val += mu * uvDot;
						Kmat[size_t(nj * 3 + a) * kDim + size_t(nk * 3 + b)] += val * scale;
					}
				}
			}
		}
	}

	if (computeModes)
	{
		std::vector<double> evals;
		symmetricEigen(kDim, Kmat, evals);
		std::vector<int> order(static_cast<size_t>(kDim));
		for (int i = 0; i < kDim; ++i) order[size_t(i)] = i;
		std::sort(order.begin(), order.end(), [&](int a, int b) { return evals[size_t(a)] < evals[size_t(b)]; });
		for (int m = 0; m < kSpongeK; ++m)
		{
			const int col = order[size_t(6 + m)];
			cached.eigen[m] = float(std::max(1e-6, evals[size_t(col)]));
			for (int v = 0; v < kSpongeN; ++v)
			{
				cached.modes[m][v][0] = float(Kmat[size_t(v * 3 + 0) * kDim + size_t(col)]);
				cached.modes[m][v][1] = float(Kmat[size_t(v * 3 + 1) * kDim + size_t(col)]);
				cached.modes[m][v][2] = float(Kmat[size_t(v * 3 + 2) * kDim + size_t(col)]);
			}
		}
		cached.lmax = float(evals[size_t(order.back())]);
		hasModes = true;
	}
	else
	{
		// Fast power iteration for lmax when running offline CTest (~0.2 ms)
		std::vector<double> x(static_cast<size_t>(kDim), 0.0), y(static_cast<size_t>(kDim), 0.0);
		for (int i = 0; i < kDim; ++i) x[size_t(i)] = (i & 1) ? 1.0 : -0.7;
		double lmax = 1e6;
		for (int it = 0; it < 30; ++it)
		{
			double nrm = 0.0;
			for (int r = 0; r < kDim; ++r)
			{
				double s = 0.0;
				const double* row = Kmat.data() + size_t(r) * kDim;
				for (int c = 0; c < kDim; ++c) s += row[c] * x[size_t(c)];
				y[size_t(r)] = s;
				nrm += s * s;
			}
			lmax = std::sqrt(nrm);
			if (lmax > 1e-12)
				for (int r = 0; r < kDim; ++r) x[size_t(r)] = y[size_t(r)] / lmax;
		}
		cached.lmax = float(lmax);
	}
	ready = true;
	return cached;
}

// ---------------- STL mesh loader & support-point hull + Wuji Hand 2 kinematics/finishes ----------------

inline bool loadStlTriangles(const std::string& path, std::vector<F3>& outTris)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz < 84) return false;
	f.seekg(0);
	std::vector<uint8_t> raw(static_cast<size_t>(sz));
	if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

	uint32_t nTris = 0;
	std::memcpy(&nTris, raw.data() + 80, sizeof(uint32_t));
	if (size_t(84) + size_t(nTris) * 50u == raw.size())
	{
		outTris.resize(static_cast<size_t>(nTris) * 3u);
		for (uint32_t t = 0; t < nTris; ++t)
		{
			const uint8_t* p = raw.data() + 84u + size_t(t) * 50u + 12u;  // skip 12-byte facet normal
			float v[9];
			std::memcpy(v, p, 9 * sizeof(float));
			outTris[size_t(t) * 3 + 0] = {v[0], v[1], v[2]};
			outTris[size_t(t) * 3 + 1] = {v[3], v[4], v[5]};
			outTris[size_t(t) * 3 + 2] = {v[6], v[7], v[8]};
		}
		return !outTris.empty();
	}
	// ASCII STL fallback
	outTris.clear();
	std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
	std::istringstream ss(text);
	std::string tok;
	while (ss >> tok)
	{
		if (tok == "vertex")
		{
			F3 v{};
			ss >> v.x >> v.y >> v.z;
			outTris.push_back(v);
		}
	}
	return outTris.size() >= 3 && (outTris.size() % 3 == 0);
}

inline std::vector<float> extractSupportPoints64(const std::vector<F3>& verts)
{
	// 64 Fibonacci-sphere directions matching robots.support_points(v, 64)
	constexpr int kDirs = 64;
	const float golden = kPi * (3.f - std::sqrt(5.f));
	std::vector<int> chosen;
	chosen.reserve(kDirs);
	for (int d = 0; d < kDirs; ++d)
	{
		const float y = 1.f - (2.f * float(d) + 1.f) / float(kDirs);
		const float rad = std::sqrt(std::max(0.f, 1.f - y * y));
		const float theta = golden * float(d);
		const F3 dir{std::cos(theta) * rad, y, std::sin(theta) * rad};
		int best = 0;
		float bestVal = -1e30f;
		for (int i = 0; i < int(verts.size()); ++i)
		{
			const float v = dot3(verts[size_t(i)], dir);
			if (v > bestVal)
			{
				bestVal = v;
				best = i;
			}
		}
		if (std::find(chosen.begin(), chosen.end(), best) == chosen.end()) chosen.push_back(best);
	}
	std::vector<float> pts4;
	pts4.reserve(chosen.size() * 4u);
	for (int idx : chosen)
	{
		const F3 p = verts[size_t(idx)];
		pts4.insert(pts4.end(), {p.x, p.y, p.z, 0.f});
	}
	return pts4;
}

inline int registerFlatMesh(ExampleScene& scene, const std::vector<F3>& tris)
{
	const int nVerts = int(tris.size());
	if (nVerts < 3) return -1;
	std::vector<float> v9(static_cast<size_t>(nVerts) * 9u, 0.f);
	std::vector<int> idx(static_cast<size_t>(nVerts));
	for (int t = 0; t + 2 < nVerts; t += 3)
	{
		const F3 a = tris[size_t(t + 0)], b = tris[size_t(t + 1)], c = tris[size_t(t + 2)];
		F3 n = cross3(b - a, c - a);
		const float l = norm3(n);
		n = (l > 1e-12f) ? (1.f / l) * n : F3{0.f, 0.f, 1.f};
		for (int k = 0; k < 3; ++k)
		{
			const int vi = t + k;
			const F3 p = tris[size_t(vi)];
			float* dst = v9.data() + size_t(vi) * 9u;
			dst[0] = p.x; dst[1] = p.y; dst[2] = p.z; dst[3] = 1.f;
			dst[4] = n.x; dst[5] = n.y; dst[6] = n.z;
			dst[7] = 0.f; dst[8] = 0.f;
			idx[size_t(vi)] = vi;
		}
	}
	return scene.registerMesh(v9.data(), nVerts, idx.data(), nVerts);
}

// Procedural veined marble texture matching sponge/finish.py::procedural_marble
inline int registerMarbleTabletop(ExampleScene& scene, const std::string& pngPath)
{
	int tex = -1;
	if (!pngPath.empty())
	{
		int w = 0, h = 0, comp = 0;
		stbi_set_flip_vertically_on_load(0);
		if (unsigned char* px = stbi_load(pngPath.c_str(), &w, &h, &comp, 3))
		{
			tex = scene.registerTexture(px, w, h, true);
			stbi_image_free(px);
		}
	}
	if (tex < 0)
	{
		constexpr int kSz = 512;
		std::vector<unsigned char> rgb(static_cast<size_t>(kSz) * kSz * 3u);
		for (int y = 0; y < kSz; ++y)
		{
			const float fy = 2.f * kPi * float(y) / float(kSz);
			for (int x = 0; x < kSz; ++x)
			{
				const float fx = 2.f * kPi * float(x) / float(kSz);
				const float warp = 0.55f * std::sin(2.f * fx + 1.f * fy) +
								   0.30f * std::sin(3.f * fx - 2.f * fy + 0.7f) +
								   0.18f * std::sin(5.f * fx + 4.f * fy + 1.9f) +
								   0.10f * std::sin(9.f * fx - 7.f * fy + 0.3f);
				const float vein = std::pow(std::fabs(std::sin(2.f * fx + fy + 1.6f * warp)), 0.35f);
				const float fine = std::pow(std::fabs(std::sin(4.f * fx - 3.f * fy + 2.2f * warp)), 0.25f);
				const float shade = std::clamp(0.70f + 0.22f * vein + 0.06f * fine, 0.f, 1.f);
				const size_t idx = (size_t(y) * kSz + size_t(x)) * 3u;
				rgb[idx + 0] = static_cast<unsigned char>(std::clamp(shade * 0.94f, 0.f, 1.f) * 255.f);
				rgb[idx + 1] = static_cast<unsigned char>(std::clamp(shade * 0.95f, 0.f, 1.f) * 255.f);
				rgb[idx + 2] = static_cast<unsigned char>(std::clamp(shade * 0.97f, 0.f, 1.f) * 255.f);
			}
		}
		tex = scene.registerTexture(rgb.data(), kSz, kSz, true);
	}
	const float z = 0.01f;
	const float verts[4 * 9] = {
		-5.f, -5.f, z, 1.f, 0.f, 0.f, 1.f, -5.f / 0.8f + 0.047f, -5.f / 0.8f + 0.069f,
		 5.f, -5.f, z, 1.f, 0.f, 0.f, 1.f,  5.f / 0.8f + 0.047f, -5.f / 0.8f + 0.069f,
		 5.f,  5.f, z, 1.f, 0.f, 0.f, 1.f,  5.f / 0.8f + 0.047f,  5.f / 0.8f + 0.069f,
		-5.f,  5.f, z, 1.f, 0.f, 0.f, 1.f, -5.f / 0.8f + 0.047f,  5.f / 0.8f + 0.069f,
	};
	const int indices[6] = {0, 1, 2, 0, 2, 3};
	const int sh = (tex >= 0) ? scene.registerTexturedMesh(verts, 4, indices, 6, tex, true)
							  : scene.registerMesh(verts, 4, indices, 6);
	scene.setShapeCoat(sh, 0.56f, 0.006f, 0.93f);
	return sh;
}

// Exact 27-link Wuji Hand 2 right-hand kinematic tree (from Wuji-Hand2-Metamorphysics/hand_model.py)
struct WujiTreeLink
{
	int parent;
	int joint;
	const char* name;
	float pos[3];
	float R[9];
	float axis[3];
};

static const WujiTreeLink kWujiTree[27] = {
	{-1, -1, "r_mount", {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}},
	{0, -1, "r_wrist", {0.003000452f, 0.f, -0.02849828f},
	 {1.f, -1.633836e-05f, 0.f, 1.633836e-05f, 1.f, 0.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}},
	{1, 0, "r_thumb_proximal", {0.01773442f, 0.008437685f, -0.01589219f},
	 {-0.2284386f, -0.2562663f, -0.9392249f, 0.446893f, 0.8294875f, -0.3350181f, 0.8649292f, -0.4962641f,
	  -0.07496332f}, {1.f, 0.f, 0.f}},
	{2, 1, "r_thumb_proximal_abd", {0.0002478779f, -0.0005365826f, -0.01475354f},
	 {0.7642712f, 0.1066579f, 0.6360138f, 0.01929244f, 0.9820058f, -0.1878627f, -0.6446063f, 0.1558483f, 0.7484611f},
	 {0.f, 1.f, 0.f}},
	{3, 2, "r_thumb_middle", {-4.20091e-05f, -2.676266e-05f, -0.03249564f},
	 {0.8401821f, -0.5372996f, 0.07350641f, 0.535255f, 0.8433914f, 0.04682875f, -0.08715574f, 0.f, 0.9961947f},
	 {1.f, 0.f, 0.f}},
	{4, 3, "r_thumb_distal", {5e-05f, 0.f, -0.035f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}},
	{5, -1, "r_thumb_tip_sensor_frame", {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{1, 4, "r_index_finger_proximal", {0.02491791f, -0.003025545f, -0.06920505f},
	 {0.9806877f, -0.09340616f, -0.171834f, 0.09928111f, 0.9947223f, 0.02590041f, 0.1685079f, -0.04246008f,
	  0.9847854f}, {1.f, 0.f, 0.f}},
	{7, 5, "r_index_finger_proximal_abd", {0.f, -0.0012f, -0.0145f},
	 {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {0.f, 1.f, 0.f}},
	{8, 6, "r_index_finger_middle", {0.f, 0.f, -0.0376f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{9, 7, "r_index_finger_distal", {0.f, 0.f, -0.0295f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{10, -1, "r_index_finger_tip_sensor_frame", {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{1, 8, "r_middle_finger_proximal", {0.003348155f, -0.008003048f, -0.07384692f},
	 {0.9997709f, 0.001456065f, -0.02135435f, -0.0007315005f, 0.999425f, 0.03389919f, 0.02139143f, -0.03387581f,
	  0.9991971f}, {1.f, 0.f, 0.f}},
	{12, 9, "r_middle_finger_proximal_abd", {0.f, -0.0012f, -0.0145f},
	 {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {0.f, 1.f, 0.f}},
	{13, 10, "r_middle_finger_middle", {0.f, 0.f, -0.0376f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{14, 11, "r_middle_finger_distal", {0.f, 0.f, -0.0295f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{15, -1, "r_middle_finger_tip_sensor_frame", {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{1, 12, "r_ring_finger_proximal", {-0.01761292f, -0.005292626f, -0.06600701f},
	 {0.9917338f, 0.06642779f, 0.1097785f, -0.06759901f, 0.9976882f, 0.006977763f, -0.1090612f, -0.014341f,
	  0.9939316f}, {1.f, 0.f, 0.f}},
	{17, 13, "r_ring_finger_proximal_abd", {0.f, -0.0012f, -0.0145f},
	 {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {0.f, 1.f, 0.f}},
	{18, 14, "r_ring_finger_middle", {0.f, 0.f, -0.0376f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{19, 15, "r_ring_finger_distal", {0.f, 0.f, -0.0295f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{20, -1, "r_ring_finger_tip_sensor_frame", {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
	{1, 16, "r_pinky_proximal", {-0.03553793f, -0.0004331667f, -0.05647954f},
	 {0.9677217f, 0.1291406f, 0.2164196f, -0.1314404f, 0.9913168f, -0.003795931f, -0.2150306f, -0.02477286f,
	  0.9762931f}, {1.f, 0.f, 0.f}},
	{22, 17, "r_pinky_proximal_abd", {0.f, -0.0012f, -0.0145f},
	 {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {0.f, 1.f, 0.f}},
	{23, 18, "r_pinky_middle", {0.f, 0.f, -0.0336f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}},
	{24, 19, "r_pinky_distal", {0.f, 0.f, -0.0275f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}},
	{25, -1, "r_pinky_tip_sensor_frame", {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
	 {1.f, 0.f, 0.f}},
};

static const float kWujiOpened[20] = {
	1.291f, -1.07779f, 0.21329f, 0.45562f, 0.17526f, -0.37698f, 1.254f,   0.71318f, 0.26029f, -0.48808f,
	1.23122f, 0.66373f, 0.18554f, -0.5513f, 1.03329f, 0.85082f, 0.26258f, -0.54447f, 0.50592f, 1.13157f};
static const float kWujiClosed[20] = {
	1.2907f, -0.87753f, 0.23175f, 0.78215f, 0.43568f, -0.3496f,  1.28368f, 0.4752f,  0.53086f, -0.38685f,
	1.25746f, 0.4085f,  0.39843f, -0.44389f, 1.17633f, 0.5678f,  0.35804f, -0.45552f, 0.83443f, 0.85208f};

struct WujiLook
{
	Vec3 color;
	int model;  // 0 matte, 1 satin, 2 coat, 3 metal
	float rough;
};
inline WujiLook wujiLook(const std::string& key)
{
	if (key == "mount") return {Vec3(0.13f, 0.14f, 0.15f), 0, 0.f};
	if (key == "rubber") return {Vec3(0.115f, 0.125f, 0.135f), 0, 0.f};
	if (key == "palm") return {Vec3(0.46f, 0.47f, 0.49f), 1, 0.18f};
	if (key == "blue") return {Vec3(0.072f, 0.31f, 0.54f), 2, 0.035f};
	if (key == "motor") return {Vec3(0.76f, 0.77f, 0.79f), 3, 0.073f};
	if (key == "cap") return {Vec3(0.90f, 0.91f, 0.93f), 3, 0.081f};
	return {Vec3(0.95f, 0.38f, 0.068f), 1, 0.10f};
}

inline int registerFinishedPart(ExampleScene& scene, const std::vector<F3>& tris, const std::string& lookKey)
{
	const int sh = registerFlatMesh(scene, tris);
	if (sh < 0) return -1;
	const WujiLook lk = wujiLook(lookKey);
	if (lk.model == 3)
		scene.setShapeMaterial(sh, MaterialType::Metal, lk.rough);
	else if (lk.model == 2)
		scene.setShapeCoat(sh, 0.19f, lk.rough, 0.83f);
	else if (lk.model == 1)
		scene.setShapeCoat(sh, 0.068f, lk.rough, 0.83f);
	return sh;
}

inline bool endsWith(const std::string& s, const char* suf)
{
	const size_t sl = std::strlen(suf);
	return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

inline bool fileExists(const std::string& p)
{
	std::ifstream f(p, std::ios::binary);
	return f.good();
}

// ---------------- Dynamic CUDA libmmp_sponge.so loader ----------------

struct SpongeLibApi
{
	using FoamCreateFn = const char* (*)(void**, void*, float*, int, int, const SpongeMesh*, size_t, const void*,
										 size_t, const void*);
	using FoamStepFn = const char* (*)(void*, int, int, float, float*);
	using FoamDriveFn = const char* (*)(void*, const float*, int, int, int, float);
	using FoamServoFn = const char* (*)(void*, const float*, float*, int, int, int, float);
	using FoamFreeFn = void (*)(void*);

	void* dl = nullptr;
	FoamCreateFn foamCreate = nullptr;
	FoamStepFn foamStep = nullptr;
	FoamDriveFn foamDrive = nullptr;
	FoamServoFn foamServo = nullptr;
	FoamFreeFn foamFree = nullptr;
	std::string loadedPath;

	bool valid() const { return foamCreate && foamStep && foamDrive && foamFree; }

	void unload()
	{
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
		if (dl) dlclose(dl);
#endif
		dl = nullptr;
		foamCreate = nullptr;
		foamStep = nullptr;
		foamDrive = nullptr;
		foamServo = nullptr;
		foamFree = nullptr;
		loadedPath.clear();
	}

	bool tryLoad()
	{
		if (valid()) return true;
#if !defined(B4_CPU) && !defined(_WIN32) && !defined(__EMSCRIPTEN__)
		const char* home = std::getenv("HOME");
		const char* xdg = std::getenv("XDG_CACHE_HOME");
		const std::string homeStr = home ? std::string(home) : std::string();
		const std::string cacheBase = (xdg && xdg[0]) ? std::string(xdg) : (homeStr + "/.cache");
		std::vector<std::string> candidates = {
			"../metamorphysics/build-cpp-rl/libmmp_sponge.so",
			homeStr + "/dev/metamorphysics/build-cpp-rl/libmmp_sponge.so",
			homeStr + "/dev/metamorphysics/examples/python/sponge/libmmp_sponge.so",
		};
		// Also search ~/.cache/mmp_sponge/*/libmmp_sponge.so (built automatically by sponge_rub.py)
		const std::string cacheDir = cacheBase + "/mmp_sponge";
		if (DIR* dir = opendir(cacheDir.c_str()))
		{
			while (struct dirent* ent = readdir(dir))
			{
				if (ent->d_name[0] == '.') continue;
				const std::string p = cacheDir + "/" + ent->d_name + "/libmmp_sponge.so";
				if (fileExists(p)) candidates.push_back(p);
			}
			closedir(dir);
		}
		for (const auto& p : candidates)
		{
			if (!fileExists(p)) continue;
			int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
			flags |= RTLD_DEEPBIND;
#endif
			void* h = dlopen(p.c_str(), flags);
			if (!h) h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (!h) continue;
			auto fCreate = reinterpret_cast<FoamCreateFn>(dlsym(h, "foamCreate"));
			auto fStep = reinterpret_cast<FoamStepFn>(dlsym(h, "foamStep"));
			auto fDrive = reinterpret_cast<FoamDriveFn>(dlsym(h, "foamDrive"));
			auto fServo = reinterpret_cast<FoamServoFn>(dlsym(h, "foamServo"));
			auto fFree = reinterpret_cast<FoamFreeFn>(dlsym(h, "foamFree"));
			if (fCreate && fStep && fDrive && fFree)
			{
				dl = h;
				foamCreate = fCreate;
				foamStep = fStep;
				foamDrive = fDrive;
				foamServo = fServo;
				foamFree = fFree;
				loadedPath = p;
				return true;
			}
			dlclose(h);
		}
#endif
		return false;
	}
};

inline SpongeLibApi& sharedSpongeLib()
{
	static SpongeLibApi lib;
	return lib;
}

// ---------------- SpongeRubSample ----------------

class SpongeRubSample : public RigidBodySample
{
public:
	~SpongeRubSample() override { cleanupFoam(); }

	void defineParams(ParamList& p) override
	{
		p.addCombo("Tool", {"Mouse", "Piper", "Wuji 2"}, 1, true, "Tool manipulating the deformable sponge");
		p.addCombo("Drive", {"Prescribed", "World Spring Servo"}, 0, true,
				   "Move hand kinematically or pull with a force-limited 9 Hz spring");
		p.addCombo("Material", {"Neo-Hookean FEM", "Corotated FEM", "Reduced deformable"}, 0, false,
				   "Tetrahedral foam elasticity law");
		p.addBool("Friction Anchors", false, true, "Enable Bullet 4 PGS friction anchors");
		p.addBool("Start Demo", true, true, "Run the automated bar-wiping demonstration on startup");
	}

	void setup(ExampleContext& ctx) override
	{
		cleanupFoam();
		m_tool = std::clamp(ctx.params->getInt("Tool", 1), 0, 2);
		m_servoRequested = (ctx.params->getInt("Drive", 0) == 1);
		m_method = std::clamp(ctx.params->getInt("Material", 0), 0, 2);
		m_frictionAnchors = ctx.params->getBool("Friction Anchors", false);
		const bool startDemo = ctx.params->getBool("Start Demo", true);
		if (ctx.offline) m_tool = 0;  // keep headless CTest fast & asset-independent

		m_links = (m_tool == 0) ? 0 : ((m_tool == 1) ? 3 : 27);
		m_servo = (m_links > 0) && m_servoRequested;
		m_message.clear();
		m_paused = false;
		m_waitingForAssets = false;
		m_pendingReq.clear();

		// Locate Piper/Wuji tool STLs BEFORE building world so missing meshes show a clean download screen
		const char* home = std::getenv("HOME");
		const std::string homeStr = home ? std::string(home) : std::string();
		const std::string mmpPy = homeStr + "/dev/metamorphysics/examples/python";
		const std::string b4Cache = AssetFetcher::cacheRoot(ctx.assetsDir);
		static const char* kPiperNames[3] = {"gripper_base", "link7", "link8"};

		std::vector<std::string> piperStlCands = {b4Cache + "/piper/meshes"};
		if (!ctx.assetsDir.empty()) piperStlCands.push_back(ctx.assetsDir + "/piper/meshes");
		if (!ctx.dataDir.empty())
		{
			piperStlCands.push_back(ctx.dataDir + "/assets/piper/meshes");
			piperStlCands.push_back(ctx.dataDir + "/../../final/metamorphysics_web/docs/data/piper/meshes");
			piperStlCands.push_back(ctx.dataDir + "/../../metamorphysics_web/docs/data/piper/meshes");
		}
		if (!homeStr.empty()) piperStlCands.push_back(mmpPy + "/sponge/assets/piper/meshes");

		std::vector<std::string> wujiStlCands = {b4Cache + "/wuji/meshes/right"};
		if (!ctx.assetsDir.empty()) wujiStlCands.push_back(ctx.assetsDir + "/wuji/meshes/right");
		if (!ctx.dataDir.empty())
		{
			wujiStlCands.push_back(ctx.dataDir + "/assets/wuji/meshes/right");
			wujiStlCands.push_back(ctx.dataDir + "/../../final/metamorphysics_web/docs/data/wuji/meshes/right");
			wujiStlCands.push_back(ctx.dataDir + "/../../metamorphysics_web/docs/data/wuji/meshes/right");
		}
		if (!homeStr.empty())
			wujiStlCands.push_back(
				homeStr + "/dev/Wuji-Hand2-Metamorphysics/third_party/wuji/wuji-description/hand2/hand2_2/body/meshes/right");

		std::string piperStlDir, wujiStlDir;
		if (!ctx.offline && m_tool == 1)
		{
			for (const auto& d : piperStlCands)
			{
				if (d.empty()) continue;
				bool ok = true;
				for (int i = 0; i < 3; ++i)
					if (!fileExists(d + "/" + kPiperNames[i] + ".stl")) { ok = false; break; }
				if (ok) { piperStlDir = d; break; }
			}
		}
		if (!ctx.offline && m_tool == 2)
		{
			for (const auto& d : wujiStlCands)
			{
				if (d.empty()) continue;
				bool ok = true;
				for (int i = 0; i < 27; ++i)
					if (!fileExists(d + "/" + std::string(kWujiTree[i].name) + ".STL")) { ok = false; break; }
				if (ok) { wujiStlDir = d; break; }
			}
		}
		m_loadedToolStls = (m_tool == 0) || (m_tool == 1 && !piperStlDir.empty()) || (m_tool == 2 && !wujiStlDir.empty());
		if (!m_loadedToolStls && !ctx.offline)
		{
			destroyWorld();
			m_waitingForAssets = true;
			if (m_tool == 1)
				m_pendingReq = {"piper/meshes/gripper_base.stl", "piper/meshes/link7.stl", "piper/meshes/link8.stl"};
			else if (m_tool == 2)
				for (int i = 0; i < 27; ++i)
					m_pendingReq.push_back("wuji/meshes/right/" + std::string(kWujiTree[i].name) + ".STL");
			ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
			ctx.bodyCount = 0;
			m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
			ctx.statusText = (m_tool == 2) ? "Sponge Rub: downloading Wuji Hand 2 STLs (~5 MB)..."
										   : "Sponge Rub: downloading Piper gripper STLs (~0.1 MB)...";
			return;
		}

		// Build (or retrieve cached) 105-node, 288-tet SpongeMesh (skip 315x315 eigensolve only in offline CTest)
		m_mesh = &buildSpongeMesh(!ctx.offline);

		// Create Bullet 4 world
		destroyWorld();
		m_upAxis = 2;
		b4_Config cfg;
		cfg.m_maxConvexBodies = 192;
		cfg.m_maxConvexShapes = 64;
		cfg.m_maxBroadphasePairs = 9600;
		cfg.m_maxContactCapacity = 2048;
		cfg.m_maxCompoundChildShapes = 64;
		cfg.m_compoundPairCapacity = 512;
		cfg.m_maxConvexVertices = 8192;
		cfg.m_maxConvexIndices = 32768;
		cfg.m_maxConvexUniqueEdges = 8192;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		m_pipeline->setSolverGridDimensions(16, 16, 8);
		const float g[3] = {0.f, 0.f, (m_links > 0) ? 0.f : -9.81f};
		m_pipeline->setGravity(g);

		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps =
#ifdef B4_CPU
			2;
#else
			4;
#endif
		o.pushIterations = 1;
		o.relaxIterations = 1;
		o.contactHertz = 240.0f;
		o.twistFriction = 0.0f;
		o.frictionAnchors = m_frictionAnchors;
		o.nesterov = false;
		m_pipeline->getPgsContactSolver()->setOptions(o);
#ifndef B4_CPU
		m_pipeline->setDeviceOnlyCounts(true);
		// Outer FrameGraph captures all 24 foam+PGS substeps together (matching sponge/foam.py::FrameGraph).
		m_pipeline->setUseStepGraph(false);
#endif
		m_hasAppliedSolver = true;
		m_appliedSolver = *ctx.solver;

		ctx.scene->reserveInstances(320);

		auto makeBoxCol = [&](float hx, float hy, float hz) {
			const float v[8 * 4] = {-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
									-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0};
			const float sc[4] = {1, 1, 1, 1};
			return m_np->registerConvexHullShape(v, 4 * sizeof(float), 8, sc);
		};
		auto addStaticBox = [&](Vec3 pos, Vec3 half, int visSh, Vec3 col, Vec3 scale) {
			const int colSh = makeBoxCol(half.x, half.y, half.z);
			const float p[4] = {pos.x, pos.y, pos.z, 0.f};
			const float q[4] = {0.f, 0.f, 0.f, 1.f};
			const int b = m_pipeline->registerPhysicsInstance(0.f, p, q, colSh, 0, false);
			m_pipeline->setBodyCollisionFilter(b, 1u, 2u);
			if (visSh >= 0) ctx.scene->addInstance(visSh, pos, Quat(), col, scale);
			return b;
		};

		// Locate optional external marble texture
		std::string marblePng;
		if (!ctx.offline && !homeStr.empty() && fileExists(mmpPy + "/assets/sponge/marble.png"))
			marblePng = mmpPy + "/assets/sponge/marble.png";

		// 1. Glossy veined marble tabletop + two bar support blocks
		const int unitBoxVis = ctx.scene->registerBox(1.f, 1.f, 1.f);
		const int marbleVis = registerMarbleTabletop(*ctx.scene, marblePng);
		ctx.scene->addInstance(marbleVis, Vec3(0.f, 0.f, 0.f), Quat(), Vec3(1.f, 1.f, 1.f));
		m_groundBody = addStaticBox(Vec3(0.f, 0.f, 0.f), Vec3(0.4f, 0.26f, 0.01f), -1, Vec3(0.37f, 0.45f, 0.5f),
									Vec3(0.4f, 0.26f, 0.01f));
		for (float s : {-1.f, 1.f})
			addStaticBox(Vec3(s * 0.222f, -0.018f, 0.045f), Vec3(0.040f, 0.038f, 0.035f), unitBoxVis,
						 Vec3(0.18f, 0.25f, 0.32f), Vec3(0.040f, 0.038f, 0.035f));

		// 2. 40 red->green wipeable stripe cells along the top of the bar
		m_stripeInst.clear();
		m_stripeInst.reserve(kStripeCount);
		for (int i = 0; i < kStripeCount; ++i)
		{
			const float x = -0.0975f + float(i) * 0.005f;
			m_stripeInst.push_back(ctx.scene->addInstance(unitBoxVis, Vec3(x, 0.f, kBarAxis + kBarRadius), Quat(),
														  Vec3(0.92f, 0.08f, 0.025f),
														  Vec3(0.00247f, 0.002f, 0.00024f)));
		}

		// 3. RoboSimStudio bent steel bar (13 capsules, metallic finish)
		std::vector<std::pair<F3, F3>> segs;
		segs.push_back({{-kBarHalf, 0.f, kBarAxis}, {kBarHalf, 0.f, kBarAxis}});
		for (float s : {-1.f, 1.f})
		{
			F3 a{s * kBarHalf, 0.f, kBarAxis};
			for (int k = 1; k <= 5; ++k)
			{
				const float ang = 0.5f * kPi * float(k) / 5.f;
				const F3 b{s * (kBarHalf + kBarBend * std::sin(ang)), 0.f, kBarAxis - kBarBend * (1.f - std::cos(ang))};
				segs.push_back({a, b});
				a = b;
			}
			segs.push_back({a, {s * (kBarHalf + kBarBend), 0.f, kBarAxis - 0.065f}});
		}
		for (const auto& [a, b] : segs)
		{
			const F3 d = b - a;
			const float half = 0.5f * norm3(d);
			const F3 mid = 0.5f * (a + b);
			const Quat q = quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), std::atan2(d.x, d.z));
			const int col = m_np->registerCapsuleShape(kBarRadius, half);
			const float p[4] = {mid.x, mid.y, mid.z, 0.f};
			const float qf[4] = {q.x, q.y, q.z, q.w};
			const int body = m_pipeline->registerPhysicsInstance(0.f, p, qf, col, 0, false);
			m_np->getInternalData()->m_bodyBufferCPU->at(body).m_frictionCoeff = 0.6f;
			m_pipeline->setBodyCollisionFilter(body, 1u, 2u);
			const int vis = ctx.scene->registerCapsule(kBarRadius, half, 2);
			ctx.scene->setShapeMaterial(vis, MaterialType::Metal, 0.22f);
			ctx.scene->addInstance(vis, Vec3(mid.x, mid.y, mid.z), q, Vec3(0.70f, 0.75f, 0.80f));
		}

		// 4. Tool links (contiguous bodies right before the 105 sponge nodes!)
		m_firstTool = m_pipeline->getNumBodies();
		m_toolVisuals.clear();
		std::vector<PoseRow> startPoses;
		evalToolPose(F3{kCenterX, kCenterY, kCenterZ}, 0.f, startPoses);

		for (int i = 0; i < m_links; ++i)
		{
			std::vector<F3> tris;
			std::string stlPath;
			if (!ctx.offline)
			{
				if (m_tool == 1 && !piperStlDir.empty())
					stlPath = piperStlDir + "/" + kPiperNames[i] + ".stl";
				else if (m_tool == 2 && !wujiStlDir.empty())
					stlPath = wujiStlDir + "/" + kWujiTree[i].name + ".STL";
				if (!stlPath.empty()) loadStlTriangles(stlPath, tris);
			}
			int colSh = -1;
			if (tris.size() >= 12)
			{
				std::vector<float> pts = extractSupportPoints64(tris);
				const float sc[4] = {1, 1, 1, 1};
				colSh = m_np->registerConvexHullShape(pts.data(), 4 * sizeof(float), int(pts.size() / 4), sc);
			}
			if (colSh < 0)
			{
				// Clean box fallback when external STLs aren't present
				if (m_tool == 1)
					colSh = (i == 0) ? makeBoxCol(0.025f, 0.045f, 0.025f) : makeBoxCol(0.012f, 0.008f, 0.032f);
				else
					colSh = makeBoxCol(0.009f, 0.009f, 0.014f);
			}
			const float mass = m_servo ? (m_handMass / float(m_links)) : 1.0f;
			const auto& row = startPoses[size_t(i)];
			const float p[4] = {row.pos.x, row.pos.y, row.pos.z, 0.f};
			const float q[4] = {row.orn.x, row.orn.y, row.orn.z, row.orn.w};
			const int body = m_pipeline->registerPhysicsInstance(mass, p, q, colSh, 0, false);
			m_np->getInternalData()->m_bodyBufferCPU->at(body).m_frictionCoeff = 1.1f;
			if (m_servo)
			{
				auto& in = m_np->getInternalData()->m_inertiaBufferCPU->at(body);
				in.m_initInvInertia.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
				in.m_invInertiaWorld.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
			}
			m_pipeline->setBodyCollisionFilter(body, 1u, 2u);

			// Visual mesh(es) for this tool link
			if (!tris.empty() && m_tool == 2)
			{
				const std::string lname(kWujiTree[i].name);
				if (lname.find("tip_sensor") != std::string::npos || lname == "r_mount" || lname == "r_wrist")
				{
					const std::string lk = (lname == "r_mount") ? "mount" : ((lname == "r_wrist") ? "palm" : "rubber");
					const int sh = registerFinishedPart(*ctx.scene, tris, lk);
					const int inst = ctx.scene->addInstance(sh, Vec3(row.pos.x, row.pos.y, row.pos.z), row.orn,
															wujiLook(lk).color);
					m_toolVisuals.push_back({i, inst});
				}
				else
				{
					const bool thumb = (lname.find("thumb") != std::string::npos);
					std::vector<F3> rubberTris, motorTris, blueTris;
					for (size_t t = 0; t + 2 < tris.size(); t += 3)
					{
						const float zmm = (tris[t].z + tris[t + 1].z + tris[t + 2].z) * (1000.f / 3.f);
						if (endsWith(lname, "_distal") && zmm < -7.2f)
						{
							rubberTris.insert(rubberTris.end(), {tris[t], tris[t + 1], tris[t + 2]});
						}
						else if ((endsWith(lname, "_proximal_abd") && zmm < -6.8f && zmm > (thumb ? -25.0f : -30.3f)) ||
								 (endsWith(lname, "_middle") && zmm < -6.8f && zmm > (thumb ? -27.5f : -22.0f)))
						{
							motorTris.insert(motorTris.end(), {tris[t], tris[t + 1], tris[t + 2]});
						}
						else
						{
							blueTris.insert(blueTris.end(), {tris[t], tris[t + 1], tris[t + 2]});
						}
					}
					auto pushPart = [&](const std::vector<F3>& pt, const char* key) {
						if (pt.size() < 3) return;
						const int sh = registerFinishedPart(*ctx.scene, pt, key);
						const int inst = ctx.scene->addInstance(sh, Vec3(row.pos.x, row.pos.y, row.pos.z), row.orn,
																wujiLook(key).color);
						m_toolVisuals.push_back({i, inst});
					};
					pushPart(rubberTris, "rubber");
					pushPart(motorTris, "motor");
					pushPart(blueTris, "blue");
				}
			}
			else if (!tris.empty())
			{
				const int sh = registerFlatMesh(*ctx.scene, tris);
				const Vec3 col = (i < 2) ? Vec3(0.20f, 0.25f, 0.32f) : Vec3(0.74f, 0.79f, 0.84f);
				const int inst = ctx.scene->addInstance(sh, Vec3(row.pos.x, row.pos.y, row.pos.z), row.orn, col);
				m_toolVisuals.push_back({i, inst});
			}
			else
			{
				const Vec3 sc = (m_tool == 1)
									? ((i == 0) ? Vec3(0.025f, 0.045f, 0.025f) : Vec3(0.012f, 0.008f, 0.032f))
									: Vec3(0.009f, 0.009f, 0.014f);
				const Vec3 col = (m_tool == 1)
									 ? ((i < 2) ? Vec3(0.20f, 0.25f, 0.32f) : Vec3(0.74f, 0.79f, 0.84f))
									 : Vec3(0.072f, 0.31f, 0.54f);
				const int inst =
					ctx.scene->addInstance(unitBoxVis, Vec3(row.pos.x, row.pos.y, row.pos.z), row.orn, col, sc);
				m_toolVisuals.push_back({i, inst});
			}
		}

		// 5. 105 deformable sponge nodes (contiguous after tool links, fixedRotation=true, group=2/mask=1)
		m_firstNode = m_pipeline->getNumBodies();
		const int sphereCol = m_np->registerSphereShape(0.005f);
		m_spongeInst.clear();
		m_spongeInst.reserve(kSpongeN);
		for (int i = 0; i < kSpongeN; ++i)
		{
			const float p[4] = {kCenterX + m_mesh->rest[i][0], kCenterY + m_mesh->rest[i][1],
								kCenterZ + m_mesh->rest[i][2], 0.f};
			const float q[4] = {0.f, 0.f, 0.f, 1.f};
			const int body = m_pipeline->registerPhysicsInstance(m_mesh->mass, p, q, sphereCol, 0, false);
			m_np->getInternalData()->m_bodyBufferCPU->at(body).m_frictionCoeff = 1.0f;
			auto& in = m_np->getInternalData()->m_inertiaBufferCPU->at(body);
			in.m_initInvInertia.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
			in.m_invInertiaWorld.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
			m_pipeline->setBodyCollisionFilter(body, 2u, 1u);

			const Vec3 col(0.94f, (i % 3) ? 0.63f : 0.42f, 0.073f);
			m_spongeInst.push_back(ctx.scene->addInstance(unitBoxVis, Vec3(p[0], p[1], p[2]), Quat(), col,
														  Vec3(0.00542f, 0.005f, 0.005f)));
		}

		uploadWorld(*ctx.scene);
#ifndef B4_CPU
		m_bp->reservePairs(9600);
		m_np->reserveCounts(0, 640);
#endif

		// Snapshot initial body states for instant reset
		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const int totalBodies = m_pipeline->getNumBodies();
		m_initialBodies.assign(m_np->getBodiesCpu(), m_np->getBodiesCpu() + totalBodies);

		// Initialize CUDA libmmp_sponge.so if available (else seamless native CPU FEM fallback)
		m_useCudaLib = false;
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_lib.tryLoad())
		{
			const char* err = m_lib.foamCreate(&m_foamH, m_stream, reinterpret_cast<float*>(m_np->getBodiesGpu()),
											   m_firstNode, 1, m_mesh, sizeof(SpongeMesh), nullptr, 0, nullptr);
			if (!err && m_foamH)
			{
				const size_t driveFloats = std::max<size_t>(7u, size_t(26 * m_links + (m_servo ? 6 : 0)));
				cudaMalloc(&m_dDriveBuf, driveFloats * sizeof(float));
				if (m_servo) cudaMalloc(&m_dServoState, 10 * sizeof(float));
				m_useCudaLib = (!m_servo || m_lib.foamServo != nullptr);
			}
			else
			{
				cleanupFoam();
			}
		}
#endif

		// Reset state (optionally start Demo right away)
		resetState(false, !startDemo);
		if (startDemo) m_demo = 0;

		ctx.scene->setBackgroundColor(0.74f, 0.80f, 0.85f);
		resetCamera(*ctx.scene, false);
		ctx.scene->setShadowMapWorldSize(1.6f);
		syncVisuals(*ctx.scene);
		ctx.bodyCount = totalBodies;
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (m_waitingForAssets)
		{
			if (m_assetFetcher.state() == AssetFetcher::State::Ready)
			{
				ctx.requestRestart = true;
				return;
			}
			ctx.statusText = m_assetFetcher.statusMessage();
			return;
		}
		if (!m_pipeline) return;
		m_method = std::clamp(ctx.params->getInt("Material", m_method), 0, 2);

		if (m_paused)
		{
			syncVisuals(*ctx.scene);
			return;
		}
		if (!m_running && m_demo < 0 && !ctx.offline)
		{
			syncVisuals(*ctx.scene);
			updateStatus(ctx);
			return;
		}

		int framesToRun = 1;
		if (!ctx.offline)
		{
			m_accumDt += std::min(dt, 0.05f);
			framesToRun = 0;
			while (m_accumDt >= kFrameDt && framesToRun < 2)
			{
				m_accumDt -= kFrameDt;
				++framesToRun;
			}
		}

		for (int f = 0; f < framesToRun; ++f)
		{
			if (m_demo >= 0)
			{
				m_running = true;
				runAutoDemo(m_demo);
				++m_demo;
				if (m_demo >= (m_pickup ? kPickupFrames : 193))
				{
					m_demo = -1;
					m_running = m_servo || !m_pickup;
				}
			}
			if (!advanceOneFrame(ctx.offline))
			{
				m_message = "Foam inverted or left scene; reset automatically.";
				resetState(false, true);
				m_paused = true;
				break;
			}
		}

		syncVisuals(*ctx.scene);
		updateStatus(ctx);
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(ctx, m_assetFetcher, "Sponge Rub",
							  (m_tool == 2) ? "Wuji Hand 2 27-link STL meshes (~5 MB)"
											: "AgileX Piper parallel-jaw gripper STL meshes (~0.1 MB)",
							  [&]() {
								  if (!m_pendingReq.empty())
									  m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir,
																   false);
							  });
	}

	void drawGui(ExampleContext& ctx) override
	{
		if (m_waitingForAssets)
		{
			drawAssetDownloadSidebar(ctx, m_assetFetcher, [&]() {
				if (!m_pendingReq.empty())
					m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
			});
			return;
		}
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.82f, 1.0f), "Sponge Controls");

		// Tool quick switch radio buttons
		static const char* kToolLabels[3] = {"1 Mouse", "2 Piper", "3 Wuji 2"};
		for (int i = 0; i < 3; ++i)
		{
			if (i > 0) ImGui::SameLine();
			if (ImGui::RadioButton(kToolLabels[i], m_tool == i))
			{
				ctx.params->setInt("Tool", i);
				ctx.requestRestart = true;
			}
		}

		if (m_links > 0)
		{
			if (m_servo)
			{
				ImGui::Separator();
				ImGui::Text("World spring %.0f Hz  %.1f kg", m_handHz, m_handMass);
				ImGui::Text("Peak drive %.2f N  %.0f mm/s", m_peakForce, 1000.f * norm3(m_servoVel));
				ImGui::SetNextItemWidth(-1.f);
				ImGui::SliderFloat("##sponge_fmax", &m_maxForce, 0.1f, 10.0f, "Force limit %.1f N");
			}
			ImGui::Separator();
			float pct = 100.f * m_grip;
			ImGui::SetNextItemWidth(-1.f);
			if (ImGui::SliderFloat("##sponge_grip", &pct, 0.f, 100.f, "Grip %.1f%% closed"))
			{
				setGrip(pct * 0.01f);
			}
		}
		else
		{
			ImGui::TextDisabled("Right-drag the sponge to rub along the bar.");
		}

		ImGui::Separator();
		const float thirdW = (ImGui::GetContentRegionAvail().x - 16.f) / 3.f;
		if (ImGui::Button(m_paused ? "Resume" : "Pause", ImVec2(thirdW, 0)))
		{
			m_running = true;
			m_paused = !m_paused;
		}
		ImGui::SameLine();
		if (ImGui::Button("Demo (T)", ImVec2(thirdW, 0)))
		{
			resetState(false, false);
			m_demo = 0;
			m_paused = false;
			resetCamera(*ctx.scene, false);
		}
		ImGui::SameLine();
		if (ImGui::Button("Reset (R)", ImVec2(thirdW, 0)))
		{
			resetState(false, true);
			m_paused = false;
			resetCamera(*ctx.scene, false);
		}

		if (m_links > 0)
		{
			if (ImGui::Button("Start on table (B)", ImVec2(-1.f, 0)))
			{
				resetState(true, true);
				m_paused = false;
				resetCamera(*ctx.scene, true);
			}
			if (ImGui::Button("Pick up from table & wipe (P)", ImVec2(-1.f, 0)))
			{
				resetState(true, false);
				m_demo = 0;
				m_paused = false;
				resetCamera(*ctx.scene, true);
			}
		}

		int wiped = 0;
		for (bool t : m_touched)
			if (t) ++wiped;
		ImGui::Text("Backend: %s (%d substeps)", m_useCudaLib ? "CUDA libmmp_sponge" : "Native CPU FEM",
					substepsPerFrame(false));
		ImGui::Text("Minimum volume ratio J: %.3f", m_minJ);
		char barLbl[48];
		std::snprintf(barLbl, sizeof(barLbl), "Stripe  %d / %d", wiped, kStripeCount);
		ImGui::ProgressBar(float(wiped) / float(kStripeCount), ImVec2(-1.f, 18.f), barLbl);
		if (!m_message.empty()) ImGui::TextWrapped("%s", m_message.c_str());
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		cleanupFoam();
		RigidBodySample::teardown(ctx);
	}

	void onKey(ExampleContext& ctx, int key, bool down) override
	{
		if (!down) return;
		const int k = std::tolower(key);
		if (k == '1' || k == '2' || k == '3')
		{
			const int targetTool = k - '1';
			if (targetTool != m_tool)
			{
				ctx.params->setInt("Tool", targetTool);
				ctx.requestRestart = true;
			}
			return;
		}
		if (m_waitingForAssets || !m_pipeline) return;
		if (k == 't')
		{
			resetState(false, false);
			m_demo = 0;
			m_paused = false;
			resetCamera(*ctx.scene, false);
		}
		else if (k == 'r')
		{
			resetState(false, true);
			m_paused = false;
			resetCamera(*ctx.scene, false);
		}
		else if (k == 'b' && m_links > 0)
		{
			resetState(true, true);
			m_paused = false;
			resetCamera(*ctx.scene, true);
		}
		else if (k == 'p' && m_links > 0)
		{
			resetState(true, false);
			m_demo = 0;
			m_paused = false;
			resetCamera(*ctx.scene, true);
		}
		else if (k == 'g' && m_links > 0)
		{
			setGrip(m_grip > 0.f ? 0.f : m_closure);
		}
		else if (k == '[' && m_links > 0)
		{
			const bool atPreset = (std::fabs(m_grip - m_closure) < 1e-4f);
			m_closure = std::clamp(m_closure - 0.05f, 0.2f, 1.0f);
			if (atPreset) m_grip = m_closure;
		}
		else if (k == ']' && m_links > 0)
		{
			const bool atPreset = (std::fabs(m_grip - m_closure) < 1e-4f);
			m_closure = std::clamp(m_closure + 0.05f, 0.2f, 1.0f);
			if (atPreset) m_grip = m_closure;
		}
		else if (k == '1' || k == '2' || k == '3')
		{
			const int targetTool = k - '1';
			if (targetTool != m_tool)
			{
				ctx.params->setInt("Tool", targetTool);
				ctx.requestRestart = true;
			}
		}
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline || std::fabs(rd.y) < 1e-6f) return false;
		const float tPlane = -ro.y / rd.y;
		if (tPlane <= 0.05f || tPlane > 5.0f) return false;
		const F3 p{ro.x + rd.x * tPlane, 0.f, ro.z + rd.z * tPlane};
		if (m_links == 0)
		{
			// Require ray within 1.5 cm of a sponge node when dragging directly with mouse
			const float invLen = 1.f / std::max(1e-8f, std::sqrt(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z));
			const F3 dir{rd.x * invLen, rd.y * invLen, rd.z * invLen};
			const F3 orig{ro.x, ro.y, ro.z};
			float minDist = 1e9f;
			F3 mean{};
			for (int i = 0; i < kSpongeN; ++i)
			{
				const F3 x = m_nodePos[size_t(i)];
				mean = mean + x;
				minDist = std::min(minDist, norm3(cross3(x - orig, dir)));
			}
			if (minDist > 0.015f) return false;
			m_center = (1.f / float(kSpongeN)) * mean;
		}
		m_target = m_center;
		m_demo = -1;
		m_dragOffset = m_center - p;
		m_grab = true;
		m_running = true;
		hitDist = tPlane;
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float /*hitDist*/) override
	{
		if (!m_grab || std::fabs(rd.y) < 1e-6f) return;
		const float tPlane = -ro.y / rd.y;
		if (tPlane <= 0.05f || tPlane > 5.0f) return;
		const F3 p{ro.x + rd.x * tPlane, 0.f, ro.z + rd.z * tPlane};
		const F3 t = p + m_dragOffset;
		// Follow either elbow below the crown; limit finger penetration into the bar (exact Drag::update)
		const float edge = std::clamp(std::fabs(t.x) - 0.171f, 0.f, kBarBend);
		const float drop = kBarBend - std::sqrt(std::max(0.f, kBarBend * kBarBend - edge * edge));
		const float press = (m_servo && m_pickup) ? kServoPress : 0.0025f;
		const float floorZ = (m_links == 0) ? 0.093f : (kCenterZ - press - drop);
		if (m_pickup && m_center.x > 0.30f && std::min(m_center.z, t.z) < 0.14f)
		{
			m_target = {std::clamp(t.x, 0.305f, 0.36f), 0.f, std::clamp(t.z, kTableStartZ, 0.265f)};
		}
		else
		{
			m_target = {std::clamp(t.x, -0.24f, m_pickup ? 0.36f : 0.24f), 0.f, std::clamp(t.z, floorZ, 0.265f)};
		}
	}

	void onRelease(ExampleContext&) override
	{
		m_grab = false;
		m_target = m_center;
	}

	const char* helpText() const override
	{
		return "sponge_rub.py: Tetrahedral deformable sponge wiping a bent steel bar with Mouse, Piper gripper, or "
			   "Wuji Hand 2. Right-drag along the bar, or press T (Demo), P (Pickup & wipe), B (Table), R (Reset), "
			   "G (Toggle grip), 1/2/3 (Tool).";
	}

private:
	struct PoseRow
	{
		F3 pos{};
		Quat orn{};
		F3 linVel{};
		F3 angVel{};
	};

	struct ToolVisual
	{
		int linkIdx = 0;
		int instIdx = -1;
	};

	int substepsPerFrame(bool /*offline*/) const
	{
		return m_useCudaLib ? 24 : 16;
	}

	int femIters(bool /*offline*/) const
	{
		return m_useCudaLib ? 32 : 24;
	}

	void resetCamera(ExampleScene& scene, bool wide)
	{
		scene.setCamera(Vec3(wide ? 0.10f : 0.f, 0.f, 0.153f), wide ? 0.56f : 0.322f, 12.f, -21.f, 2, 0.01f, 40.f);
	}

	void setGrip(float value)
	{
		if (m_demo >= 0)
		{
			m_demo = -1;
			m_target = m_center;
		}
		m_grip = std::clamp(value, 0.f, 1.f);
		m_running = true;
	}

	void evalToolPose(F3 center, float u, std::vector<PoseRow>& out) const
	{
		out.assign(static_cast<size_t>(m_links), PoseRow{});
		if (m_tool == 1)
		{
			const float gap = 0.035f - 0.015f * u;
			out[0].pos = {center.x, center.y, center.z + 0.1278f};
			out[1].pos = {center.x, center.y + gap, center.z - 0.008f};
			out[2].pos = {center.x, center.y - gap, center.z - 0.008f};
			out[0].orn = quatFromEulerXyz(kPi, 0.f, 0.f);
			out[1].orn = quatFromEulerXyz(-0.5f * kPi, 0.f, 0.f);
			out[2].orn = quatFromEulerXyz(-0.5f * kPi, 0.f, kPi);
		}
		else if (m_tool == 2)
		{
			float q[20];
			for (int j = 0; j < 20; ++j) q[j] = kWujiOpened[j] + u * (kWujiClosed[j] - kWujiOpened[j]);
			F3 P[27];
			float R[27][9];
			float baseR[9];
			mat3FromRotvec(-0.85f, 0.04326f, -0.22225f, baseR);
			const F3 baseP{-0.0065f, 0.0387f, 0.13005f};
			for (int i = 0; i < 27; ++i)
			{
				const auto& t = kWujiTree[i];
				if (t.parent < 0)
				{
					P[i] = baseP;
					std::memcpy(R[i], baseR, 9 * sizeof(float));
				}
				else
				{
					const int p = t.parent;
					float Rl[9];
					if (t.joint >= 0)
					{
						const float th = q[t.joint];
						float Rj[9];
						mat3FromRotvec(t.axis[0] * th, t.axis[1] * th, t.axis[2] * th, Rj);
						mat3Mul(t.R, Rj, Rl);
					}
					else
					{
						std::memcpy(Rl, t.R, 9 * sizeof(float));
					}
					const float* Rp = R[p];
					P[i] = {P[p].x + Rp[0] * t.pos[0] + Rp[1] * t.pos[1] + Rp[2] * t.pos[2],
							P[p].y + Rp[3] * t.pos[0] + Rp[4] * t.pos[1] + Rp[5] * t.pos[2],
							P[p].z + Rp[6] * t.pos[0] + Rp[7] * t.pos[1] + Rp[8] * t.pos[2]};
					mat3Mul(Rp, Rl, R[i]);
				}
				out[size_t(i)].pos = P[i] + center;
				out[size_t(i)].orn = quatFromRowMat3(R[i]);
			}
		}
	}

	void resetState(bool pickup, bool manual)
	{
		m_pickup = pickup;
		m_center = pickup ? F3{kTableStartX, kTableStartY, kTableStartZ} : F3{kCenterX, kCenterY, kCenterZ};
		m_target = m_center;
		m_grab = false;
		m_running = false;
		m_demo = (pickup && !manual) ? 0 : -1;
		m_grip = 0.f;
		m_closure = 1.f;
		m_u = 0.f;
		m_minJ = 1.0f;
		m_touched.fill(false);
		m_touchedVis.fill(false);
		m_servoVel = {};
		m_peakForce = 0.f;

		// Restore initial body buffer on CPU & upload to GPU
		auto& buf = *m_np->getInternalData()->m_bodyBufferCPU;
		for (size_t i = 0; i < m_initialBodies.size(); ++i) buf[int(i)] = m_initialBodies[i];

		evalToolPose(m_servo ? F3{0.f, 0.f, 0.f} : m_center, 0.f, m_lastPose);
		if (m_links > 0)
		{
			std::vector<PoseRow> worldPose;
			evalToolPose(m_center, 0.f, worldPose);
			for (int i = 0; i < m_links; ++i)
			{
				auto& b = buf[m_firstTool + i];
				b.m_pos = b4_MakeFloat4(worldPose[size_t(i)].pos.x, worldPose[size_t(i)].pos.y,
										worldPose[size_t(i)].pos.z, 0.f);
				b.m_quat = b4_Quat(worldPose[size_t(i)].orn.x, worldPose[size_t(i)].orn.y, worldPose[size_t(i)].orn.z,
								   worldPose[size_t(i)].orn.w);
				b.m_linVel = b4_MakeFloat4(0, 0, 0, 0);
				b.m_angVel = b4_MakeFloat4(0, 0, 0, 0);
			}
		}
		for (int i = 0; i < kSpongeN; ++i)
		{
			auto& b = buf[m_firstNode + i];
			const F3 p{m_center.x + m_mesh->rest[i][0], m_center.y + m_mesh->rest[i][1],
					   m_center.z + m_mesh->rest[i][2]};
			b.m_pos = b4_MakeFloat4(p.x, p.y, p.z, 0.f);
			b.m_linVel = b4_MakeFloat4(0, 0, 0, 0);
			b.m_angVel = b4_MakeFloat4(0, 0, 0, 0);
			m_nodePos[size_t(i)] = p;
		}
		m_np->writeAllBodiesToGpu();
		m_bp->writeAabbsToGpu();

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaLib && m_servo && m_dServoState)
		{
			float init[10] = {m_center.x, m_center.y, m_center.z, 0, 0, 0, 0, 0, 0, 0};
			cudaMemcpyAsync(m_dServoState, init, sizeof(init), cudaMemcpyHostToDevice, m_stream);
		}
#endif
	}

	void runAutoDemo(int i)
	{
		if (m_pickup)
		{
			m_grip = std::min(1.0f, float(i / 5 + 1) * 0.025f);
			if (i >= 432)
			{
				float x = 0.f;
				if (i <= 463)
					x = 0.f;
				else if (i <= 493)
					x = -0.075f * float(i - 463) / 30.f;
				else if (i <= 553)
					x = -0.075f + 0.150f * float(i - 493) / 60.f;
				else
					x = 0.075f;
				const float press = m_servo ? kServoPress : 0.002f;
				m_target = {kCenterX + x, kCenterY, kCenterZ - press};
			}
			else if (i >= 210)
			{
				m_target = {(i < 290) ? kTableStartX : 0.f, 0.f, 0.198f};
			}
			return;
		}
		m_grip = (i < 165) ? m_closure : 0.f;
		m_grab = (m_links == 0) && (i < 165);
		const float latU = std::clamp(float(i - 32) / 60.f, 0.f, 2.f);
		const float lateral = 0.082f * std::sin(kPi * latU);
		const float press = 0.002f * std::clamp(float(std::min(i - 22, 165 - i)) / 20.f, 0.f, 1.f);
		m_target = {kCenterX + lateral, kCenterY, kCenterZ - press};
	}

	// Native CPU implementation of Sponge.cu (foamDrive, foamServo, NeoHookean, Corotated, Reduced)
	void cpuPoseLink(b4_RigidBodyData& dst, const PoseRow& a, const PoseRow& b, float u, F3 center, F3 vel)
	{
		const F3 p = center + (a.pos + u * (b.pos - a.pos));
		dst.m_pos = b4_MakeFloat4(p.x, p.y, p.z, 0.f);
		float qx = a.orn.x + u * (b.orn.x - a.orn.x);
		float qy = a.orn.y + u * (b.orn.y - a.orn.y);
		float qz = a.orn.z + u * (b.orn.z - a.orn.z);
		float qw = a.orn.w + u * (b.orn.w - a.orn.w);
		const float inv = 1.f / std::max(1e-8f, std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw));
		dst.m_quat = b4_Quat(qx * inv, qy * inv, qz * inv, qw * inv);
		const F3 v = vel + b.linVel;
		dst.m_linVel = b4_MakeFloat4(v.x, v.y, v.z, 0.f);
		dst.m_angVel = b4_MakeFloat4(b.angVel.x, b.angVel.y, b.angVel.z, 0.f);
	}

	void cpuDrive(b4_RigidBodyData* bodies, const std::vector<PoseRow>& aPose, const std::vector<PoseRow>& bPose,
				  F3 mouseA, F3 mouseB, int phase, int steps, float subDt)
	{
		const float u = float(phase) / float(steps);
		if (m_servo)
		{
			if (phase > 0)
			{
				F3 sum{};
				for (int j = 0; j < m_links; ++j)
				{
					const auto& bd = bodies[m_firstTool + j];
					sum = sum + F3{bd.m_linVel.x - bPose[size_t(j)].linVel.x,
								   bd.m_linVel.y - bPose[size_t(j)].linVel.y,
								   bd.m_linVel.z - bPose[size_t(j)].linVel.z};
				}
				m_servoVel = (1.f / float(m_links)) * sum;
				m_center = m_center + subDt * m_servoVel;
			}
			if (phase == 0) m_peakForce = 0.f;
			if (phase < steps)
			{
				const F3 err = m_target - m_center;
				const float w = 2.f * kPi * m_handHz;
				F3 desired = (0.5f * w) * err;
				desired = std::min(1.f, 0.15f / std::max(norm3(desired), 1e-9f)) * desired;
				F3 force = (2.f * m_handMass * w / (1.f + 2.f * subDt * w)) * (desired - m_servoVel);
				force = std::min(1.f, m_maxForce / std::max(norm3(force), 1e-9f)) * force;
				m_peakForce = std::max(m_peakForce, norm3(force));
				m_servoVel = m_servoVel + (subDt / m_handMass) * force;
				for (int j = 0; j < kSpongeN; ++j) bodies[m_firstNode + j].m_linVel.z -= 9.81f * subDt;
			}
			for (int j = 0; j < m_links; ++j)
				cpuPoseLink(bodies[m_firstTool + j], aPose[size_t(j)], bPose[size_t(j)], u, m_center, m_servoVel);
		}
		else if (m_links > 0)
		{
			for (int j = 0; j < kSpongeN; ++j) bodies[m_firstNode + j].m_linVel.z -= 9.81f * subDt;
			for (int j = 0; j < m_links; ++j)
				cpuPoseLink(bodies[m_firstTool + j], aPose[size_t(j)], bPose[size_t(j)], u, {}, {});
		}
		else if (m_grab)
		{
			const float invMass = 1.f / m_mesh->mass;
			for (int j = 0; j < kSpongeN; ++j)
			{
				if (j % 3 != 2) continue;
				auto& bd = bodies[m_firstNode + j];
				const F3 rest{m_mesh->rest[j][0], m_mesh->rest[j][1], m_mesh->rest[j][2]};
				const F3 pos{bd.m_pos.x, bd.m_pos.y, bd.m_pos.z};
				const F3 vel{bd.m_linVel.x, bd.m_linVel.y, bd.m_linVel.z};
				const F3 dx = mouseA + u * (mouseB - mouseA) + rest - pos;
				const F3 force = 110.f * dx - 1.05f * vel;
				const float scale = (subDt * invMass / float(kSpongeN / 3)) *
									std::min(1.f, 2.f / std::max(norm3(force), 1e-8f));
				const F3 nv = vel + scale * force;
				bd.m_linVel = b4_MakeFloat4(nv.x, nv.y, nv.z, 0.f);
			}
		}
	}

	void cpuFoamStep(b4_RigidBodyData* bodies, int iters, float subDt)
	{
		const auto& m = *m_mesh;
		const F3 p0{bodies[m_firstNode].m_pos.x, bodies[m_firstNode].m_pos.y, bodies[m_firstNode].m_pos.z};
		if (m_method == 2)
		{
			// Exact modal solver from Sponge.cu::modal
			F3 p[kSpongeN];
			F3 mean{};
			for (int j = 0; j < kSpongeN; ++j)
			{
				const auto& bd = bodies[m_firstNode + j];
				p[j] = F3{bd.m_pos.x, bd.m_pos.y, bd.m_pos.z} - p0 + subDt * F3{bd.m_linVel.x, bd.m_linVel.y, bd.m_linVel.z};
				mean = mean + p[j];
			}
			mean = (1.f / float(kSpongeN)) * mean;
			F3 cx{}, cy{}, cz{};
			for (int j = 0; j < kSpongeN; ++j)
			{
				const F3 y = p[j] - mean;
				cx = cx + m.rest[j][0] * y;
				cy = cy + m.rest[j][1] * y;
				cz = cz + m.rest[j][2] * y;
			}
			const M3 r = polarDecomp({100.f * cx, 100.f * cy, 100.f * cz});
			F3 d[kSpongeN];
			for (int j = 0; j < kSpongeN; ++j)
				d[j] = local(r, p[j] - mean) - F3{m.rest[j][0], m.rest[j][1], m.rest[j][2]};
			float q[kSpongeK];
			for (int k = 0; k < kSpongeK; ++k)
			{
				float sum = 0.f;
				for (int v = 0; v < kSpongeN; ++v)
					sum += dot3({m.modes[k][v][0], m.modes[k][v][1], m.modes[k][v][2]}, d[v]);
				q[k] = sum / (1.f + subDt * subDt * m.eigen[k]);
			}
			for (int j = 0; j < kSpongeN; ++j)
			{
				F3 z{};
				for (int k = 0; k < kSpongeK; ++k)
					z = z + q[k] * F3{m.modes[k][j][0], m.modes[k][j][1], m.modes[k][j][2]};
				const F3 dv = (1.f / subDt) * mul(r, z - d[j]);
				auto& bd = bodies[m_firstNode + j];
				bd.m_linVel.x += dv.x;
				bd.m_linVel.y += dv.y;
				bd.m_linVel.z += dv.z;
			}
			return;
		}

		// Exact heavy-ball incremental potential NeoHookean / Corotated solver from Sponge.cu::elastic
		const bool corot = (m_method == 1);
		const float invMass = 1.f / m.mass;
		const float r = std::sqrt(1.f + 1.6f * subDt * subDt * m.lmax);
		const float step = 4.f / ((1.f + r) * (1.f + r));
		const float beta = (r - 1.f) * (r - 1.f) / ((r + 1.f) * (r + 1.f));
		F3 x[kSpongeN], pred[kSpongeN], vel[kSpongeN], delta[kSpongeN], grad[kSpongeN];
		for (int j = 0; j < kSpongeN; ++j)
		{
			const auto& bd = bodies[m_firstNode + j];
			vel[j] = {bd.m_linVel.x, bd.m_linVel.y, bd.m_linVel.z};
			pred[j] = F3{bd.m_pos.x, bd.m_pos.y, bd.m_pos.z} - p0 + subDt * vel[j];
			x[j] = pred[j];
			delta[j] = {};
		}
		for (int it = 0; it < iters; ++it)
		{
			for (int j = 0; j < kSpongeN; ++j) grad[j] = {};
			for (int t = 0; t < kSpongeT; ++t)
			{
				const int* v = m.tets[t];
				const F3 xp = x[v[0]];
				const M3 d{x[v[1]] - xp, x[v[2]] - xp, x[v[3]] - xp};
				const M3 B{{m.B[t][0], m.B[t][1], m.B[t][2]},
						   {m.B[t][3], m.B[t][4], m.B[t][5]},
						   {m.B[t][6], m.B[t][7], m.B[t][8]}};
				const M3 F{mul(d, local(B, {1, 0, 0})), mul(d, local(B, {0, 1, 0})), mul(d, local(B, {0, 0, 1}))};
				const M3 P = firstPiola(F, cofactor(F), m.mu, m.lambda, corot);
				const float vol = m.B[t][9];
				const F3 g1 = vol * mul(P, B.x);
				const F3 g2 = vol * mul(P, B.y);
				const F3 g3 = vol * mul(P, B.z);
				grad[v[1]] = grad[v[1]] + g1;
				grad[v[2]] = grad[v[2]] + g2;
				grad[v[3]] = grad[v[3]] + g3;
				grad[v[0]] = grad[v[0]] - (g1 + g2 + g3);
			}
			const float c = subDt * subDt * invMass;
			for (int j = 0; j < kSpongeN; ++j)
			{
				const F3 res = x[j] - pred[j] + c * grad[j];
				delta[j] = beta * delta[j] - step * res;
				x[j] = x[j] + delta[j];
			}
		}
		for (int j = 0; j < kSpongeN; ++j)
		{
			const F3 nv = vel[j] + (1.f / subDt) * (x[j] - pred[j]);
			bodies[m_firstNode + j].m_linVel = b4_MakeFloat4(nv.x, nv.y, nv.z, 0.f);
		}
	}

	bool advanceOneFrame(bool offline)
	{
		F3 p = {};
		if (!m_servo)
		{
			const F3 delta = m_target - m_center;
			p = m_center + delta * std::min(1.f, 0.0025f / std::max(norm3(delta), 1e-9f));
		}
		m_u += std::clamp(m_grip - m_u, -0.045f, 0.045f);

		std::vector<PoseRow> nextPose;
		if (m_links > 0)
		{
			evalToolPose(p, m_u, nextPose);
			for (int i = 0; i < m_links; ++i)
			{
				nextPose[size_t(i)].linVel = (1.f / kFrameDt) * (nextPose[size_t(i)].pos - m_lastPose[size_t(i)].pos);
				const Quat a = m_lastPose[size_t(i)].orn;
				Quat b = nextPose[size_t(i)].orn;
				if (a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w < 0.f) b = Quat(-b.x, -b.y, -b.z, -b.w);
				nextPose[size_t(i)].orn = b;
				const Quat rel = quatMul(b, Quat(-a.x, -a.y, -a.z, a.w));
				const Vec3 rv = quatToRotvec(rel);
				nextPose[size_t(i)].angVel = {rv.x / kFrameDt, rv.y / kFrameDt, rv.z / kFrameDt};
			}
		}

		const int steps = substepsPerFrame(offline);
		const int iters = femIters(offline);
		const float subDt = kFrameDt / float(steps);

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaLib)
		{
			std::vector<float> hDrive;
			if (m_links > 0)
			{
				hDrive.resize(static_cast<size_t>(26 * m_links + (m_servo ? 6 : 0)), 0.f);
				auto pack = [&](int offset, const std::vector<PoseRow>& rows) {
					for (int i = 0; i < m_links; ++i)
					{
						float* dst = hDrive.data() + offset + i * 13;
						const auto& r = rows[size_t(i)];
						dst[0] = r.pos.x; dst[1] = r.pos.y; dst[2] = r.pos.z;
						dst[3] = r.orn.x; dst[4] = r.orn.y; dst[5] = r.orn.z; dst[6] = r.orn.w;
						dst[7] = r.linVel.x; dst[8] = r.linVel.y; dst[9] = r.linVel.z;
						dst[10] = r.angVel.x; dst[11] = r.angVel.y; dst[12] = r.angVel.z;
					}
				};
				pack(0, m_lastPose);
				pack(13 * m_links, nextPose);
				if (m_servo)
				{
					float* cmd = hDrive.data() + 26 * m_links;
					cmd[0] = m_target.x; cmd[1] = m_target.y; cmd[2] = m_target.z;
					cmd[3] = m_handMass; cmd[4] = m_handHz; cmd[5] = m_maxForce;
				}
			}
			else
			{
				hDrive = {m_center.x, m_center.y, m_center.z, p.x, p.y, p.z, m_grab ? 1.f : 0.f};
			}
			cudaMemcpyAsync(m_dDriveBuf, hDrive.data(), hDrive.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
			auto runSubsteps = [&]() {
				for (int phase = 0; phase < steps; ++phase)
				{
					if (m_servo)
						m_lib.foamServo(m_foamH, m_dDriveBuf, m_dServoState, m_links, phase, steps, subDt);
					else
						m_lib.foamDrive(m_foamH, m_dDriveBuf, m_links, phase, steps, subDt);
					m_lib.foamStep(m_foamH, m_method, iters, subDt, nullptr);
					m_pipeline->stepSimulation(subDt);
				}
				if (m_servo) m_lib.foamServo(m_foamH, m_dDriveBuf, m_dServoState, m_links, steps, steps, subDt);
			};

			// Replay all 24 foam+PGS substeps in one CUDA graph (exact C++ port of sponge/foam.py::FrameGraph).
			const uint64_t gKey = (uint64_t(m_method) << 32) | (uint64_t(steps) << 16) | uint64_t(iters) |
								  (m_servo ? (1ull << 48) : 0ull);
			if (m_graphKey != gKey)
			{
				destroyFrameGraphs();
				m_graphKey = gKey;
			}
			if (m_graphWarmup < 2)
			{
				runSubsteps();
				++m_graphWarmup;
			}
			else
			{
				const int slot = m_graphPhase;
				if (!m_frameGraphs[slot])
				{
					cudaGraph_t graph = nullptr;
					if (cudaStreamBeginCapture(m_stream, cudaStreamCaptureModeRelaxed) == cudaSuccess)
					{
						runSubsteps();
						if (cudaStreamEndCapture(m_stream, &graph) == cudaSuccess && graph)
						{
							cudaGraphInstantiate(&m_frameGraphs[slot], graph, 0);
							cudaGraphDestroy(graph);
						}
					}
				}
				if (m_frameGraphs[slot])
					cudaGraphLaunch(m_frameGraphs[slot], m_stream);
				else
					runSubsteps();
				m_graphPhase ^= (steps & 1);
			}
		}
		else
#endif
		{
			for (int phase = 0; phase < steps; ++phase)
			{
				cudaStreamSynchronize(m_stream);
				m_np->readbackAllBodiesToCpu();
				b4_RigidBodyData* bodies = const_cast<b4_RigidBodyData*>(m_np->getBodiesCpu());
				cpuDrive(bodies, m_lastPose, nextPose, m_center, p, phase, steps, subDt);
				cpuFoamStep(bodies, iters, subDt);
				m_np->writeAllBodiesToGpu();
				m_pipeline->stepSimulation(subDt);
			}
			if (m_servo)
			{
				cudaStreamSynchronize(m_stream);
				m_np->readbackAllBodiesToCpu();
				b4_RigidBodyData* bodies = const_cast<b4_RigidBodyData*>(m_np->getBodiesCpu());
				cpuDrive(bodies, m_lastPose, nextPose, m_center, p, steps, steps, subDt);
				m_np->writeAllBodiesToGpu();
			}
		}

		if (m_links > 0) m_lastPose = std::move(nextPose);

		// Read back body states to update tangent frames, volume ratio J, and stripe wipe progress
		std::array<F3, kSpongeN> before = m_nodePos;
		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_useCudaLib && m_servo && m_dServoState)
		{
			float drive[10] = {};
			cudaMemcpy(drive, m_dServoState, sizeof(drive), cudaMemcpyDeviceToHost);
			m_center = {drive[0], drive[1], drive[2]};
			m_servoVel = {drive[3], drive[4], drive[5]};
			m_peakForce = drive[9];
		}
		else
#endif
		if (!m_servo)
		{
			m_center = p;
		}

		float maxCoord = 0.f;
		for (int i = 0; i < kSpongeN; ++i)
		{
			const auto& b = bodies[m_firstNode + i];
			if (!std::isfinite(b.m_pos.x) || !std::isfinite(b.m_pos.y) || !std::isfinite(b.m_pos.z)) return false;
			m_nodePos[size_t(i)] = {b.m_pos.x, b.m_pos.y, b.m_pos.z};
			maxCoord = std::max(maxCoord, std::max({std::fabs(b.m_pos.x), std::fabs(b.m_pos.y), std::fabs(b.m_pos.z)}));
		}
		if (maxCoord > 2.0f) return false;

		float frameMinJ = 1e9f;
		for (int t = 0; t < kSpongeT; ++t)
		{
			const int* v = m_mesh->tets[t];
			const F3 e1 = m_nodePos[size_t(v[1])] - m_nodePos[size_t(v[0])];
			const F3 e2 = m_nodePos[size_t(v[2])] - m_nodePos[size_t(v[0])];
			const F3 e3 = m_nodePos[size_t(v[3])] - m_nodePos[size_t(v[0])];
			const float det = dot3(e1, cross3(e2, e3));
			const float J = det / (6.f * m_mesh->B[t][9]);
			frameMinJ = std::min(frameMinJ, J);
		}
		m_minJ = std::min(m_minJ, frameMinJ);
		if (frameMinJ <= 0.f) return false;

		// Wipe detection along the bar's red stripe (exact sponge_rub.py criterion)
		for (int i = 0; i < kSpongeN; ++i)
		{
			const F3 x = m_nodePos[size_t(i)];
			const float r = std::hypot(x.y, x.z - kBarAxis);
			if (r < kBarRadius + 0.00515f && x.z > kBarAxis && std::fabs(x.y) < 0.005f &&
				std::fabs(x.x - before[size_t(i)].x) > 0.00008f)
			{
				for (int s = 0; s < kStripeCount; ++s)
				{
					const float sx = -0.0975f + float(s) * 0.005f;
					if (std::fabs(sx - x.x) < 0.005f) m_touched[size_t(s)] = true;
				}
			}
		}
		return true;
	}

	void syncVisuals(ExampleScene& scene)
	{
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
		// Update tool links
		for (const auto& tv : m_toolVisuals)
		{
			const auto& b = bodies[m_firstTool + tv.linkIdx];
			scene.setTransform(tv.instIdx, Vec3(b.m_pos.x, b.m_pos.y, b.m_pos.z),
							   Quat(b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w));
		}
		// Update 105 yellow sponge tiles with smooth local tangent-frame orientation (exact np.gradient(axis=(0,1)))
		auto gridP = [&](int ix, int iy, int iz) -> F3 {
			return m_nodePos[size_t((ix * kGridY + iy) * kGridZ + iz)];
		};
		for (int ix = 0; ix < kGridX; ++ix)
		{
			for (int iy = 0; iy < kGridY; ++iy)
			{
				for (int iz = 0; iz < kGridZ; ++iz)
				{
					const int idx = (ix * kGridY + iy) * kGridZ + iz;
					F3 a = (ix == 0) ? (gridP(1, iy, iz) - gridP(0, iy, iz))
									 : ((ix == kGridX - 1) ? (gridP(ix, iy, iz) - gridP(ix - 1, iy, iz))
														   : 0.5f * (gridP(ix + 1, iy, iz) - gridP(ix - 1, iy, iz)));
					F3 b = (iy == 0) ? (gridP(ix, 1, iz) - gridP(ix, 0, iz))
									 : ((iy == kGridY - 1) ? (gridP(ix, iy, iz) - gridP(ix, iy - 1, iz))
														   : 0.5f * (gridP(ix, iy + 1, iz) - gridP(ix, iy - 1, iz)));
					const float la = norm3(a);
					a = (la > 1e-8f) ? (1.f / la) * a : F3{1.f, 0.f, 0.f};
					F3 c = cross3(a, b);
					const float lc = norm3(c);
					c = (lc > 1e-8f) ? (1.f / lc) * c : F3{0.f, 0.f, 1.f};
					const F3 yAxis = cross3(c, a);
					const Quat q = quatFromCols(a, yAxis, c);
					const F3 pos = m_nodePos[size_t(idx)];
					scene.setTransform(m_spongeInst[size_t(idx)], Vec3(pos.x, pos.y, pos.z), q);
				}
			}
		}
		// Update wiped stripe colors
		for (int s = 0; s < kStripeCount; ++s)
		{
			if (m_touched[size_t(s)] != m_touchedVis[size_t(s)])
			{
				scene.setColor(m_stripeInst[size_t(s)],
							   m_touched[size_t(s)] ? Vec3(0.03f, 0.65f, 0.45f) : Vec3(0.92f, 0.08f, 0.025f));
				m_touchedVis[size_t(s)] = m_touched[size_t(s)];
			}
		}
		scene.commitTransforms();
	}

	void updateStatus(ExampleContext& ctx)
	{
		static const char* kTools[3] = {"Mouse", "Piper", "Wuji 2"};
		static const char* kLaws[3] = {"Neo-Hookean", "Corotated", "Reduced"};
		int wiped = 0;
		for (bool t : m_touched)
			if (t) ++wiped;
		char buf[192];
		std::snprintf(buf, sizeof(buf), "Sponge Rub (%s | %s) | stripe %d/%d | min J=%.3f", kTools[m_tool],
					  kLaws[m_method], wiped, kStripeCount, m_minJ);
		ctx.statusText = buf;
	}

	void destroyFrameGraphs()
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		for (int i = 0; i < 2; ++i)
		{
			if (m_frameGraphs[i])
			{
				cudaGraphExecDestroy(m_frameGraphs[i]);
				m_frameGraphs[i] = nullptr;
			}
		}
#endif
		m_graphKey = 0;
		m_graphWarmup = 0;
		m_graphPhase = 0;
	}

	void cleanupFoam()
	{
		destroyFrameGraphs();
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_foamH && m_lib.foamFree)
		{
			m_lib.foamFree(m_foamH);
			m_foamH = nullptr;
		}
		if (m_dDriveBuf)
		{
			cudaFree(m_dDriveBuf);
			m_dDriveBuf = nullptr;
		}
		if (m_dServoState)
		{
			cudaFree(m_dServoState);
			m_dServoState = nullptr;
		}
#endif
		m_useCudaLib = false;
	}

	const SpongeMesh* m_mesh = nullptr;
	SpongeLibApi& m_lib = sharedSpongeLib();
	void* m_foamH = nullptr;
	float* m_dDriveBuf = nullptr;
	float* m_dServoState = nullptr;
	bool m_useCudaLib = false;
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
	cudaGraphExec_t m_frameGraphs[2] = {nullptr, nullptr};
#endif
	uint64_t m_graphKey = 0;
	int m_graphWarmup = 0;
	int m_graphPhase = 0;

	int m_tool = 1;
	int m_links = 0;
	int m_method = 0;
	bool m_loadedToolStls = false;
	bool m_waitingForAssets = false;
	std::vector<std::string> m_pendingReq;
	AssetFetcher m_assetFetcher;
	bool m_servoRequested = false;
	bool m_servo = false;
	bool m_frictionAnchors = false;
	int m_firstTool = 0;
	int m_firstNode = 0;

	float m_handMass = 0.8f;
	float m_handHz = 9.0f;
	float m_maxForce = 4.0f;
	float m_peakForce = 0.0f;
	F3 m_servoVel{};

	bool m_pickup = false;
	bool m_grab = false;
	bool m_running = false;
	bool m_paused = false;
	int m_demo = -1;
	float m_grip = 0.f;
	float m_closure = 1.f;
	float m_u = 0.f;
	float m_accumDt = 0.f;
	float m_minJ = 1.f;
	F3 m_center{kCenterX, kCenterY, kCenterZ};
	F3 m_target{kCenterX, kCenterY, kCenterZ};
	F3 m_dragOffset{};
	std::string m_message;

	std::vector<b4_RigidBodyData> m_initialBodies;
	std::vector<PoseRow> m_lastPose;
	std::array<F3, kSpongeN> m_nodePos{};
	std::array<bool, kStripeCount> m_touched{};
	std::array<bool, kStripeCount> m_touchedVis{};
	std::vector<int> m_stripeInst;
	std::vector<int> m_spongeInst;
	std::vector<ToolVisual> m_toolVisuals;
};

}  // namespace

void registerSpongeRubSample()
{
	ExampleRegistry::global().add(
		"Robotics", "Sponge Rub",
		"Tetrahedral deformable foam sponge wiping a bent steel bar with Mouse, Piper gripper, or Wuji Hand 2",
		[]() -> std::unique_ptr<Example> { return std::make_unique<SpongeRubSample>(); });
}

}  // namespace b4
