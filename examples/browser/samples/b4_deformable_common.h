// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_deformable_common.h: Shared tetrahedral mesh loaders (VTK + procedural fallbacks),
// boundary surface extraction + smooth dynamic mesh rendering, Bullet 3 reduced modal
// data loader/solver, and XPBD/mass-spring cloth solver for Bullet 4 Example Browser samples.
#pragma once

#include "../b4_asset_cache.h"
#include "b4_sample_common.h"
#include "bullet4/deformable/gpu_deformable_solver_cuda.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace b4
{
namespace def
{
struct V3
{
	float x = 0.f, y = 0.f, z = 0.f;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline V3 operator*(V3 a, float s) { return {s * a.x, s * a.y, s * a.z}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(V3 a) { return std::sqrt(dot(a, a)); }

struct Mat3
{
	V3 x, y, z;  // columns
};
inline V3 mul(Mat3 m, V3 v) { return v.x * m.x + v.y * m.y + v.z * m.z; }
inline V3 mulT(Mat3 m, V3 v) { return {dot(m.x, v), dot(m.y, v), dot(m.z, v)}; }
inline Mat3 cofactor(Mat3 f) { return {cross(f.y, f.z), cross(f.z, f.x), cross(f.x, f.y)}; }
inline float inner(Mat3 a, Mat3 b) { return dot(a.x, b.x) + dot(a.y, b.y) + dot(a.z, b.z); }
inline Mat3 combine(float a, Mat3 f, float b, Mat3 g) { return {a * f.x + b * g.x, a * f.y + b * g.y, a * f.z + b * g.z}; }

inline Mat3 mulT(Mat3 a, Mat3 b)
{
	return {{a.x.x * b.x.x + a.y.x * b.y.x + a.z.x * b.z.x, a.x.y * b.x.x + a.y.y * b.y.x + a.z.y * b.z.x,
			 a.x.z * b.x.x + a.y.z * b.y.x + a.z.z * b.z.x},
			{a.x.x * b.x.y + a.y.x * b.y.y + a.z.x * b.z.y, a.x.y * b.x.y + a.y.y * b.y.y + a.z.y * b.z.y,
			 a.x.z * b.x.y + a.y.z * b.y.y + a.z.z * b.z.y},
			{a.x.x * b.x.z + a.y.x * b.y.z + a.z.x * b.z.z, a.x.y * b.x.z + a.y.y * b.y.z + a.z.y * b.z.z,
			 a.x.z * b.x.z + a.y.z * b.y.z + a.z.z * b.z.z}};
}

inline Mat3 polarDecomp(Mat3 f)
{
	const float det0 = dot(f.x, cross(f.y, f.z));
	const float ff0 = inner(f, f);
	if (det0 > 1e-3f && ff0 > 1e-6f && ff0 < 1e4f)
	{
		Mat3 r = f;
		bool ok = true;
		for (int i = 0; i < 8; ++i)
		{
			Mat3 c = cofactor(r);
			const float d = dot(r.x, c.x);
			const float rr = inner(r, r);
			if (!(d > 1e-10f) || !(rr > 1e-20f)) { ok = false; break; }
			const float h = std::sqrt(std::sqrt(inner(c, c) / rr) / d);
			if (!(h > 0.f) || !(h < 1e10f)) { ok = false; break; }
			r = combine(0.5f * h, r, 0.5f / (h * d), c);
			if (std::fabs(d - 1.f) < 2e-6f && std::fabs(inner(r, r) - 3.f) < 2e-6f) return r;
		}
		if (ok && std::fabs(dot(r.x, cross(r.y, r.z)) - 1.f) < 1e-3f && std::fabs(inner(r, r) - 3.f) < 1e-3f)
			return r;
	}
	// Exact closest SO(3) rotation R = U * V^T via cyclic Jacobi on F^T F
	float g[3][3] = {
		{dot(f.x, f.x), dot(f.x, f.y), dot(f.x, f.z)},
		{0.f, dot(f.y, f.y), dot(f.y, f.z)},
		{0.f, 0.f, dot(f.z, f.z)},
	};
	g[1][0] = g[0][1]; g[2][0] = g[0][2]; g[2][1] = g[1][2];
	V3 vc[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
	const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
	for (int sw = 0; sw < 5; ++sw)
	{
		for (int k = 0; k < 3; ++k)
		{
			const int p = pairs[k][0], q = pairs[k][1];
			const float gpq = g[p][q];
			if (std::fabs(gpq) <= 1e-12f * std::sqrt(std::max(0.f, g[p][p] * g[q][q]) + 1e-30f)) continue;
			const float tau = (g[q][q] - g[p][p]) / (2.f * gpq);
			const float t = (tau >= 0.f ? 1.f : -1.f) / (std::fabs(tau) + std::sqrt(1.f + tau * tau));
			const float c = 1.f / std::sqrt(1.f + t * t), sn = t * c;
			g[p][p] -= t * gpq; g[q][q] += t * gpq; g[p][q] = g[q][p] = 0.f;
			const int r = 3 - p - q;
			const float grp = c * g[r][p] - sn * g[r][q], grq = sn * g[r][p] + c * g[r][q];
			g[r][p] = g[p][r] = grp; g[r][q] = g[q][r] = grq;
			const V3 vp = vc[p], vq = vc[q];
			vc[p] = c * vp - sn * vq;
			vc[q] = sn * vp + c * vq;
		}
	}
	V3 b[3] = {mul(f, vc[0]), mul(f, vc[1]), mul(f, vc[2])};
	float n2[3] = {dot(b[0], b[0]), dot(b[1], b[1]), dot(b[2], b[2])};
	for (int k = 0; k < 3; ++k)
	{
		const int i = pairs[k][0], j = pairs[k][1];
		if (n2[i] < n2[j]) { std::swap(n2[i], n2[j]); V3 tb = b[i]; b[i] = b[j]; b[j] = -1.f * tb; V3 tv = vc[i]; vc[i] = vc[j]; vc[j] = -1.f * tv; }
	}
	const float s0 = std::sqrt(std::max(0.f, n2[0])), s1 = std::sqrt(std::max(0.f, n2[1]));
	if (s0 <= 1e-10f) return {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
	const V3 u0 = (1.f / s0) * b[0];
	V3 u1{0, 0, 0};
	if (s1 > 1e-10f)
	{
		const V3 orth = b[1] - dot(b[1], u0) * u0;
		const float ol2 = dot(orth, orth);
		if (ol2 > 1e-20f) u1 = (1.f / std::sqrt(ol2)) * orth;
	}
	if (dot(u1, u1) < 0.5f)
	{
		V3 ax = (std::fabs(u0.x) <= std::fabs(u0.y) && std::fabs(u0.x) <= std::fabs(u0.z)) ? V3{1, 0, 0}
				: (std::fabs(u0.y) <= std::fabs(u0.z) ? V3{0, 1, 0} : V3{0, 0, 1});
		const V3 cr = cross(u0, ax);
		u1 = (1.f / std::sqrt(std::max(1e-30f, dot(cr, cr)))) * cr;
	}
	return mulT({u0, u1, cross(u0, u1)}, {vc[0], vc[1], vc[2]});
}

inline float computeMinJ(const b4_DeformableMesh& mesh, const b4_RigidBodyData* bodies, int firstBody)
{
	if (!mesh.isValid() || !bodies) return 1.f;
	float minJ = 1e30f;
	const auto& elems = mesh.elements();
	for (size_t e = 0; e < elems.size(); ++e)
	{
		const auto& el = elems[e];
		auto pt = [&](int idx) -> V3 {
			const auto& b = bodies[firstBody + idx];
			return {b.m_pos.x, b.m_pos.y, b.m_pos.z};
		};
		const V3 p0 = pt(el.nodes[0]);
		const float vol = dot(pt(el.nodes[1]) - p0, cross(pt(el.nodes[2]) - p0, pt(el.nodes[3]) - p0)) / 6.f;
		const float J = vol / std::max(1e-12f, float(el.volume));
		if (J < minJ) minJ = J;
	}
	return minJ < 1e20f ? minJ : 1.f;
}

inline bool fileExists(const std::string& p)
{
	std::ifstream f(p, std::ios::binary);
	return f.good();
}

inline std::string findBullet3Data(const std::string& relPath, const std::string& assetsDir = "",
								   const std::string& dataDir = "")
{
	const char* envB3 = std::getenv("BULLET3_DATA");
	const char* home = std::getenv("HOME");
	const std::string homeStr = home ? std::string(home) : std::string();
	const std::string cache = AssetFetcher::cacheRoot(assetsDir);
	std::vector<std::string> dirs;
	if (!cache.empty()) dirs.push_back(cache + "/bullet3_deformables");
	if (!assetsDir.empty())
	{
		dirs.push_back(assetsDir + "/bullet3_deformables");
		dirs.push_back(assetsDir);
	}
	if (!dataDir.empty()) dirs.push_back(dataDir + "/assets/bullet3_deformables");
	if (envB3 && envB3[0]) dirs.push_back(std::string(envB3));
	dirs.push_back("../bullet3/data");
	dirs.push_back("../metamorphysics_web/docs/data/bullet3_deformables");
	if (!homeStr.empty())
	{
		dirs.push_back(homeStr + "/dev/bullet3/data");
		dirs.push_back(homeStr + "/dev/final/metamorphysics_web/docs/data/bullet3_deformables");
	}
	for (const auto& d : dirs)
	{
		if (d.empty()) continue;
		const std::string full = d + "/" + relPath;
		if (fileExists(full)) return full;
	}
	return {};
}

// ---------------- Tetrahedral mesh representation & boundary extraction ----------------

struct TetMeshData
{
	std::vector<double> restPos;  // 3 * numNodes
	std::vector<int> tets;        // 4 * numTets
	std::vector<int> surfaceTris; // 3 * numBoundaryTris (outward CCW)

	int numNodes() const { return int(restPos.size() / 3); }
	int numTets() const { return int(tets.size() / 4); }
	int numSurfaceTris() const { return int(surfaceTris.size() / 3); }

	void scale(float sx, float sy, float sz)
	{
		for (int i = 0; i < numNodes(); ++i)
		{
			restPos[size_t(i) * 3 + 0] *= sx;
			restPos[size_t(i) * 3 + 1] *= sy;
			restPos[size_t(i) * 3 + 2] *= sz;
		}
	}

	void centerToOrigin()
	{
		const int n = numNodes();
		if (n <= 0) return;
		double cx = 0, cy = 0, cz = 0;
		for (int i = 0; i < n; ++i)
		{
			cx += restPos[size_t(i) * 3 + 0];
			cy += restPos[size_t(i) * 3 + 1];
			cz += restPos[size_t(i) * 3 + 2];
		}
		cx /= n; cy /= n; cz /= n;
		for (int i = 0; i < n; ++i)
		{
			restPos[size_t(i) * 3 + 0] -= cx;
			restPos[size_t(i) * 3 + 1] -= cy;
			restPos[size_t(i) * 3 + 2] -= cz;
		}
	}

	void boundingBox(V3& lo, V3& hi) const
	{
		lo = {1e30f, 1e30f, 1e30f};
		hi = {-1e30f, -1e30f, -1e30f};
		for (int i = 0; i < numNodes(); ++i)
		{
			const float x = float(restPos[size_t(i) * 3 + 0]);
			const float y = float(restPos[size_t(i) * 3 + 1]);
			const float z = float(restPos[size_t(i) * 3 + 2]);
			lo.x = std::min(lo.x, x); lo.y = std::min(lo.y, y); lo.z = std::min(lo.z, z);
			hi.x = std::max(hi.x, x); hi.y = std::max(hi.y, y); hi.z = std::max(hi.z, z);
		}
	}

	float meanEdgeLength() const
	{
		if (numTets() == 0) return 0.1f;
		double sum = 0.0;
		int cnt = 0;
		static const int eIdx[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
		for (int t = 0; t < numTets(); ++t)
		{
			const int* v = tets.data() + size_t(t) * 4u;
			for (int e = 0; e < 6; ++e)
			{
				const int a = v[eIdx[e][0]], b = v[eIdx[e][1]];
				const double dx = restPos[size_t(b) * 3 + 0] - restPos[size_t(a) * 3 + 0];
				const double dy = restPos[size_t(b) * 3 + 1] - restPos[size_t(a) * 3 + 1];
				const double dz = restPos[size_t(b) * 3 + 2] - restPos[size_t(a) * 3 + 2];
				sum += std::sqrt(dx * dx + dy * dy + dz * dz);
				++cnt;
			}
		}
		return float(sum / std::max(1, cnt));
	}
};

inline void extractBoundaryTriangles(TetMeshData& mesh)
{
	mesh.surfaceTris.clear();
	struct FaceRec
	{
		int count = 0;
		int a = 0, b = 0, c = 0, opp = 0;
	};
	std::map<std::tuple<int, int, int>, FaceRec> faces;
	static const int kTetFaces[4][4] = {{0, 1, 2, 3}, {0, 3, 1, 2}, {0, 2, 3, 1}, {1, 3, 2, 0}};
	const int nt = mesh.numTets();
	for (int t = 0; t < nt; ++t)
	{
		const int* v = mesh.tets.data() + size_t(t) * 4u;
		for (int f = 0; f < 4; ++f)
		{
			int a = v[kTetFaces[f][0]], b = v[kTetFaces[f][1]], c = v[kTetFaces[f][2]], opp = v[kTetFaces[f][3]];
			int s[3] = {a, b, c};
			std::sort(s, s + 3);
			auto& rec = faces[{s[0], s[1], s[2]}];
			rec.count++;
			rec.a = a; rec.b = b; rec.c = c; rec.opp = opp;
		}
	}
	auto pt = [&](int i) -> V3 {
		return {float(mesh.restPos[size_t(i) * 3 + 0]), float(mesh.restPos[size_t(i) * 3 + 1]),
				float(mesh.restPos[size_t(i) * 3 + 2])};
	};
	for (const auto& kv : faces)
	{
		const auto& r = kv.second;
		if (r.count != 1) continue;
		const V3 pa = pt(r.a), pb = pt(r.b), pc = pt(r.c), po = pt(r.opp);
		const V3 n = cross(pb - pa, pc - pa);
		// Ensure outward normal points away from opposite 4th vertex
		if (dot(n, po - pa) > 0.f)
		{
			mesh.surfaceTris.push_back(r.a);
			mesh.surfaceTris.push_back(r.c);
			mesh.surfaceTris.push_back(r.b);
		}
		else
		{
			mesh.surfaceTris.push_back(r.a);
			mesh.surfaceTris.push_back(r.b);
			mesh.surfaceTris.push_back(r.c);
		}
	}
}

// ASCII VTK UNSTRUCTURED_GRID loader (parses Bullet 3's cube_mesh.vtk, beam_mesh_origin.vtk, torus.vtk, ball.vtk, banana.vtk, etc.)
inline bool loadVtkTetMesh(const std::string& path, TetMeshData& out)
{
	std::ifstream f(path);
	if (!f) return false;
	out.restPos.clear();
	out.tets.clear();
	out.surfaceTris.clear();

	std::string tok;
	int nPoints = 0;
	int nCells = 0;
	std::vector<std::vector<int>> rawCells;
	std::vector<int> cellTypes;

	while (f >> tok)
	{
		if (tok == "POINTS")
		{
			std::string dtype;
			f >> nPoints >> dtype;
			if (nPoints < 4 || nPoints > 200000) return false;
			out.restPos.resize(static_cast<size_t>(nPoints) * 3u);
			for (int i = 0; i < nPoints * 3; ++i) f >> out.restPos[size_t(i)];
		}
		else if (tok == "CELLS")
		{
			int totalInts = 0;
			f >> nCells >> totalInts;
			if (nCells < 1 || nCells > 500000) return false;
			rawCells.resize(static_cast<size_t>(nCells));
			for (int c = 0; c < nCells; ++c)
			{
				int k = 0;
				f >> k;
				rawCells[size_t(c)].resize(static_cast<size_t>(k));
				for (int j = 0; j < k; ++j) f >> rawCells[size_t(c)][size_t(j)];
			}
		}
		else if (tok == "CELL_TYPES")
		{
			int nt = 0;
			f >> nt;
			cellTypes.resize(static_cast<size_t>(nt));
			for (int i = 0; i < nt; ++i) f >> cellTypes[size_t(i)];
		}
	}
	if (out.restPos.empty() || rawCells.empty()) return false;
	for (size_t c = 0; c < rawCells.size(); ++c)
	{
		const bool isTet = (rawCells[c].size() == 4) && (cellTypes.empty() || (c < cellTypes.size() && cellTypes[c] == 10));
		if (!isTet) continue;
		for (int k = 0; k < 4; ++k) out.tets.push_back(rawCells[c][size_t(k)]);
	}
	if (out.tets.empty()) return false;
	extractBoundaryTriangles(out);
	return !out.surfaceTris.empty();
}

// ---------------- Procedural tetrahedral meshes (zero-asset fallback!) ----------------

inline TetMeshData makeProceduralTetBox(int nx, int ny, int nz, float hx, float hy, float hz)
{
	TetMeshData out;
	const int gx = nx + 1, gy = ny + 1, gz = nz + 1;
	auto idx = [&](int ix, int iy, int iz) { return (ix * gy + iy) * gz + iz; };
	out.restPos.resize(static_cast<size_t>(gx * gy * gz) * 3u);
	for (int ix = 0; ix < gx; ++ix)
		for (int iy = 0; iy < gy; ++iy)
			for (int iz = 0; iz < gz; ++iz)
			{
				const int id = idx(ix, iy, iz);
				out.restPos[size_t(id) * 3 + 0] = -hx + 2.0 * hx * double(ix) / double(nx);
				out.restPos[size_t(id) * 3 + 1] = -hy + 2.0 * hy * double(iy) / double(ny);
				out.restPos[size_t(id) * 3 + 2] = -hz + 2.0 * hz * double(iz) / double(nz);
			}
	static const int kPerms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
	out.tets.reserve(static_cast<size_t>(nx * ny * nz) * 24u);
	for (int cx = 0; cx < nx; ++cx)
		for (int cy = 0; cy < ny; ++cy)
			for (int cz = 0; cz < nz; ++cz)
				for (int p = 0; p < 6; ++p)
				{
					int c[3] = {cx, cy, cz};
					out.tets.push_back(idx(c[0], c[1], c[2]));
					for (int s = 0; s < 3; ++s)
					{
						c[kPerms[p][s]] += 1;
						out.tets.push_back(idx(c[0], c[1], c[2]));
					}
				}
	extractBoundaryTriangles(out);
	return out;
}

inline TetMeshData makeProceduralTetBall(float radius, int subdiv = 4)
{
	TetMeshData out = makeProceduralTetBox(subdiv, subdiv, subdiv, 1.f, 1.f, 1.f);
	// Elliptical grid cube-to-sphere mapping (smooth, non-degenerate tets everywhere!)
	for (int i = 0; i < out.numNodes(); ++i)
	{
		const double x = out.restPos[size_t(i) * 3 + 0];
		const double y = out.restPos[size_t(i) * 3 + 1];
		const double z = out.restPos[size_t(i) * 3 + 2];
		const double x2 = x * x, y2 = y * y, z2 = z * z;
		out.restPos[size_t(i) * 3 + 0] = double(radius) * x * std::sqrt(std::max(0.0, 1.0 - 0.5 * y2 - 0.5 * z2 + y2 * z2 / 3.0));
		out.restPos[size_t(i) * 3 + 1] = double(radius) * y * std::sqrt(std::max(0.0, 1.0 - 0.5 * z2 - 0.5 * x2 + z2 * x2 / 3.0));
		out.restPos[size_t(i) * 3 + 2] = double(radius) * z * std::sqrt(std::max(0.0, 1.0 - 0.5 * x2 - 0.5 * y2 + x2 * y2 / 3.0));
	}
	extractBoundaryTriangles(out);
	return out;
}

inline TetMeshData makeProceduralTetTorus(float majorR, float minorR, int segU = 14, int segV = 6)
{
	// Volumetric torus: centerline ring (segU vertices) + outer tube ring (segU * segV vertices).
	// Each wedge between u and u+1 is a triangular prism split into 3 conforming tetrahedra.
	TetMeshData out;
	const int nCenter = segU;
	const int nTotal = nCenter + segU * segV;
	out.restPos.resize(static_cast<size_t>(nTotal) * 3u);
	for (int u = 0; u < segU; ++u)
	{
		const double a = 2.0 * double(kPi) * double(u) / double(segU);
		const double ca = std::cos(a), sa = std::sin(a);
		out.restPos[size_t(u) * 3 + 0] = majorR * ca;
		out.restPos[size_t(u) * 3 + 1] = 0.0;
		out.restPos[size_t(u) * 3 + 2] = majorR * sa;
		for (int v = 0; v < segV; ++v)
		{
			const double b = 2.0 * double(kPi) * double(v) / double(segV);
			const double r = majorR + minorR * std::cos(b);
			const int id = nCenter + u * segV + v;
			out.restPos[size_t(id) * 3 + 0] = r * ca;
			out.restPos[size_t(id) * 3 + 1] = minorR * std::sin(b);
			out.restPos[size_t(id) * 3 + 2] = r * sa;
		}
	}
	for (int u = 0; u < segU; ++u)
	{
		const int u1 = (u + 1) % segU;
		const int c0 = u, c1 = u1;
		for (int v = 0; v < segV; ++v)
		{
			const int v1 = (v + 1) % segV;
			const int a0 = nCenter + u * segV + v;
			const int b0 = nCenter + u * segV + v1;
			const int a1 = nCenter + u1 * segV + v;
			const int b1 = nCenter + u1 * segV + v1;
			// Split triangular prism (c0,a0,b0)-(c1,a1,b1) cleanly into 3 conforming tets
			out.tets.insert(out.tets.end(), {c0, a0, b0, c1});
			out.tets.insert(out.tets.end(), {a0, b0, c1, b1});
			out.tets.insert(out.tets.end(), {a0, c1, a1, b1});
		}
	}
	extractBoundaryTriangles(out);
	return out;
}

// ---------------- Live deforming triangle surface mesh renderer ----------------

struct DynamicSurfaceMesh
{
	int shapeId = -1;
	int instId = -1;
	int numNodes = 0;
	std::vector<int> tris;       // 3 * numTris (node indices)
	std::vector<float> verts9;   // 9 * numNodes
	std::vector<V3> normals;     // numNodes

	void init(ExampleScene& scene, const std::vector<double>& pos3, const std::vector<int>& surfaceTris, Vec3 color,
			  bool doubleSided = false, int textureId = -1)
	{
		numNodes = int(pos3.size() / 3);
		tris = surfaceTris;
		verts9.assign(static_cast<size_t>(numNodes) * 9u, 0.f);
		normals.assign(static_cast<size_t>(numNodes), V3{0.f, 1.f, 0.f});
		for (int i = 0; i < numNodes; ++i)
		{
			verts9[size_t(i) * 9 + 0] = float(pos3[size_t(i) * 3 + 0]);
			verts9[size_t(i) * 9 + 1] = float(pos3[size_t(i) * 3 + 1]);
			verts9[size_t(i) * 9 + 2] = float(pos3[size_t(i) * 3 + 2]);
			verts9[size_t(i) * 9 + 3] = 1.f;
		}
		recomputeNormals();
		shapeId = scene.registerTexturedMesh(verts9.data(), numNodes, tris.data(), int(tris.size()), textureId,
											 doubleSided);
		instId = scene.addInstance(shapeId, Vec3(0.f, 0.f, 0.f), Quat(), color);
	}

	void initClothGrid(ExampleScene& scene, int nx, int ny, const std::vector<V3>& pos, Vec3 color, int textureId = -1)
	{
		numNodes = int(pos.size());
		tris.clear();
		tris.reserve(static_cast<size_t>((nx - 1) * (ny - 1)) * 6u);
		for (int j = 0; j < ny - 1; ++j)
		{
			for (int i = 0; i < nx - 1; ++i)
			{
				const int a = j * nx + i;
				const int b = a + 1;
				const int c = a + nx;
				const int d = c + 1;
				tris.insert(tris.end(), {a, b, d, a, d, c});
			}
		}
		verts9.assign(static_cast<size_t>(numNodes) * 9u, 0.f);
		normals.assign(static_cast<size_t>(numNodes), V3{0.f, 1.f, 0.f});
		for (int j = 0; j < ny; ++j)
		{
			for (int i = 0; i < nx; ++i)
			{
				const int id = j * nx + i;
				verts9[size_t(id) * 9 + 0] = pos[size_t(id)].x;
				verts9[size_t(id) * 9 + 1] = pos[size_t(id)].y;
				verts9[size_t(id) * 9 + 2] = pos[size_t(id)].z;
				verts9[size_t(id) * 9 + 3] = 1.f;
				verts9[size_t(id) * 9 + 7] = float(i) / float(std::max(1, nx - 1));
				verts9[size_t(id) * 9 + 8] = float(j) / float(std::max(1, ny - 1));
			}
		}
		recomputeNormals();
		shapeId = scene.registerTexturedMesh(verts9.data(), numNodes, tris.data(), int(tris.size()), textureId, true);
		instId = scene.addInstance(shapeId, Vec3(0.f, 0.f, 0.f), Quat(), color);
	}

	void updateFromBodies(ExampleScene& scene, const b4_RigidBodyData* bodies, int firstBody)
	{
		if (shapeId < 0 || !bodies) return;
		for (int i = 0; i < numNodes; ++i)
		{
			const auto& b = bodies[firstBody + i];
			verts9[size_t(i) * 9 + 0] = b.m_pos.x;
			verts9[size_t(i) * 9 + 1] = b.m_pos.y;
			verts9[size_t(i) * 9 + 2] = b.m_pos.z;
		}
		recomputeNormals();
		scene.updateMesh(shapeId, verts9.data());
	}

	void updateFromPositions(ExampleScene& scene, const std::vector<V3>& pos)
	{
		if (shapeId < 0 || int(pos.size()) < numNodes) return;
		for (int i = 0; i < numNodes; ++i)
		{
			verts9[size_t(i) * 9 + 0] = pos[size_t(i)].x;
			verts9[size_t(i) * 9 + 1] = pos[size_t(i)].y;
			verts9[size_t(i) * 9 + 2] = pos[size_t(i)].z;
		}
		recomputeNormals();
		scene.updateMesh(shapeId, verts9.data());
	}

private:
	void recomputeNormals()
	{
		std::fill(normals.begin(), normals.end(), V3{0.f, 0.f, 0.f});
		for (size_t t = 0; t + 2 < tris.size(); t += 3)
		{
			const int i0 = tris[t + 0], i1 = tris[t + 1], i2 = tris[t + 2];
			const V3 p0{verts9[size_t(i0) * 9 + 0], verts9[size_t(i0) * 9 + 1], verts9[size_t(i0) * 9 + 2]};
			const V3 p1{verts9[size_t(i1) * 9 + 0], verts9[size_t(i1) * 9 + 1], verts9[size_t(i1) * 9 + 2]};
			const V3 p2{verts9[size_t(i2) * 9 + 0], verts9[size_t(i2) * 9 + 1], verts9[size_t(i2) * 9 + 2]};
			const V3 n = cross(p1 - p0, p2 - p0);
			normals[size_t(i0)] = normals[size_t(i0)] + n;
			normals[size_t(i1)] = normals[size_t(i1)] + n;
			normals[size_t(i2)] = normals[size_t(i2)] + n;
		}
		for (int i = 0; i < numNodes; ++i)
		{
			const float l = length(normals[size_t(i)]);
			const V3 n = (l > 1e-12f) ? (1.f / l) * normals[size_t(i)] : V3{0.f, 1.f, 0.f};
			verts9[size_t(i) * 9 + 4] = n.x;
			verts9[size_t(i) * 9 + 5] = n.y;
			verts9[size_t(i) * 9 + 6] = n.z;
		}
	}
};

// ---------------- Reduced Modal Deformable loader & solver ----------------

struct ReducedModalModel
{
	TetMeshData mesh;
	int numModes = 0;
	std::vector<float> eigenvalues;   // [numModes]
	std::vector<float> refNodalMass;  // [numNodes] (M_diag_mat.bin, satisfies modes^T diag(M) modes = I)
	std::vector<float> modes;         // [numModes * 3 * numNodes]
};

inline bool readBullet3BinVec(const std::string& path, int wantCount, std::vector<float>& out)
{
	std::ifstream f(path, std::ios::binary);
	if (!f) return false;
	uint32_t sz = 0;
	f.read(reinterpret_cast<char*>(&sz), 4);
	if (!f || int(sz) < wantCount) return false;
	out.resize(static_cast<size_t>(wantCount));
	for (int i = 0; i < wantCount; ++i)
	{
		double v = 0.0;
		f.read(reinterpret_cast<char*>(&v), sizeof(double));
		out[size_t(i)] = float(v);
	}
	return f.good();
}

// Compute M-orthonormal elastic modes for small procedural meshes when Bullet 3 .bin assets are absent.
inline void computeFallbackModes(ReducedModalModel& model, int wantModes)
{
	const int n = model.mesh.numNodes();
	const int nt = model.mesh.numTets();
	b4_DeformableMesh dm(n, model.mesh.restPos.data(), nt, model.mesh.tets.data(), 10.0);
	model.refNodalMass.resize(static_cast<size_t>(n));
	for (int i = 0; i < n; ++i) model.refNodalMass[size_t(i)] = float(dm.masses()[size_t(i)]);

	// Lightweight analytical low-frequency polynomial modes (stretch, shear, bend, twist) orthogonalized w.r.t. M
	// -> instant (< 1 ms), smooth, and works for ANY mesh size when Bullet 3's precomputed .bin files aren't installed!
	V3 lo, hi;
	model.mesh.boundingBox(lo, hi);
	const V3 mid = 0.5f * (lo + hi);
	const V3 ext{std::max(1e-3f, 0.5f * (hi.x - lo.x)), std::max(1e-3f, 0.5f * (hi.y - lo.y)),
				 std::max(1e-3f, 0.5f * (hi.z - lo.z))};

	std::vector<std::vector<double>> basis;
	auto pushRigidAndPoly = [&]() {
		// First 6 rigid body vectors (for M-orthogonalization, discarded afterward)
		for (int a = 0; a < 3; ++a)
		{
			std::vector<double> v(static_cast<size_t>(3 * n), 0.0);
			for (int i = 0; i < n; ++i) v[size_t(3 * i + a)] = 1.0;
			basis.push_back(std::move(v));
		}
		for (int a = 0; a < 3; ++a)
		{
			std::vector<double> v(static_cast<size_t>(3 * n), 0.0);
			for (int i = 0; i < n; ++i)
			{
				const double rx = model.mesh.restPos[size_t(3 * i + 0)] - mid.x;
				const double ry = model.mesh.restPos[size_t(3 * i + 1)] - mid.y;
				const double rz = model.mesh.restPos[size_t(3 * i + 2)] - mid.z;
				if (a == 0) { v[size_t(3 * i + 1)] = -rz; v[size_t(3 * i + 2)] = ry; }
				else if (a == 1) { v[size_t(3 * i + 0)] = rz; v[size_t(3 * i + 2)] = -rx; }
				else { v[size_t(3 * i + 0)] = -ry; v[size_t(3 * i + 1)] = rx; }
			}
			basis.push_back(std::move(v));
		}
		// Linear & quadratic deformation modes (stretch, shear, bending, twisting)
		const int maxGen = std::min(wantModes, 20);
		for (int m = 0; m < maxGen; ++m)
		{
			std::vector<double> v(static_cast<size_t>(3 * n), 0.0);
			for (int i = 0; i < n; ++i)
			{
				const double x = (model.mesh.restPos[size_t(3 * i + 0)] - mid.x) / ext.x;
				const double y = (model.mesh.restPos[size_t(3 * i + 1)] - mid.y) / ext.y;
				const double z = (model.mesh.restPos[size_t(3 * i + 2)] - mid.z) / ext.z;
				double ux = 0, uy = 0, uz = 0;
				switch (m)
				{
					case 0: uy = x * x; break;                    // bend Y along X
					case 1: uz = x * x; break;                    // bend Z along X
					case 2: ux = y * y; break;                    // bend X along Y
					case 3: uy = z * z; break;                    // bend Y along Z
					case 4: uy = -x * z; uz = x * y; break;       // twist about X
					case 5: ux = y * z; uz = -y * x; break;       // twist about Y
					case 6: ux = x; uy = -0.3 * y; uz = -0.3 * z; break;  // stretch X
					case 7: uy = y; ux = -0.3 * x; uz = -0.3 * z; break;  // stretch Y
					case 8: uz = z; ux = -0.3 * x; uy = -0.3 * y; break;  // stretch Z
					case 9: ux = y; uy = x; break;                // shear XY
					case 10: ux = z; uz = x; break;               // shear XZ
					case 11: uy = z; uz = y; break;               // shear YZ
					case 12: uy = x * x * x; break;               // S-bend Y(x)
					case 13: uz = x * x * x; break;               // S-bend Z(x)
					case 14: ux = y * z; break;
					case 15: uy = x * z; break;
					case 16: uz = x * y; break;
					case 17: ux = x * x - y * y; break;
					case 18: uy = y * y - z * z; break;
					default: uz = z * z - x * x; break;
				}
				v[size_t(3 * i + 0)] = ux;
				v[size_t(3 * i + 1)] = uy;
				v[size_t(3 * i + 2)] = uz;
			}
			basis.push_back(std::move(v));
		}
	};
	pushRigidAndPoly();

	auto mDot = [&](const std::vector<double>& a, const std::vector<double>& b) {
		double s = 0.0;
		for (int i = 0; i < n; ++i)
		{
			const double mi = model.refNodalMass[size_t(i)];
			s += mi * (a[size_t(3 * i)] * b[size_t(3 * i)] + a[size_t(3 * i + 1)] * b[size_t(3 * i + 1)] +
					   a[size_t(3 * i + 2)] * b[size_t(3 * i + 2)]);
		}
		return s;
	};
	// Modified Gram-Schmidt in M-inner product
	std::vector<std::vector<double>> ortho;
	for (size_t k = 0; k < basis.size(); ++k)
	{
		auto v = basis[k];
		for (const auto& q : ortho)
		{
			const double c = mDot(v, q);
			for (size_t j = 0; j < v.size(); ++j) v[j] -= c * q[j];
		}
		const double nrm = std::sqrt(std::max(0.0, mDot(v, v)));
		if (nrm > 1e-8)
		{
			for (double& x : v) x /= nrm;
			ortho.push_back(std::move(v));
		}
	}
	const int kept = std::max(0, int(ortho.size()) - 6);
	model.numModes = std::min(wantModes, kept);
	model.eigenvalues.resize(static_cast<size_t>(model.numModes));
	model.modes.resize(static_cast<size_t>(model.numModes) * size_t(3 * n));
	for (int m = 0; m < model.numModes; ++m)
	{
		model.eigenvalues[size_t(m)] = 2.0f + 2.5f * float(m) * float(m) * 0.25f;
		const auto& v = ortho[size_t(6 + m)];
		for (int j = 0; j < 3 * n; ++j) model.modes[size_t(m) * size_t(3 * n) + size_t(j)] = float(v[size_t(j)]);
	}
}

inline bool hasBullet3ReducedModel(const std::string& folderName, const std::string& vtkFile,
								   const std::string& assetsDir = "", const std::string& dataDir = "")
{
	const std::string vtkPath = findBullet3Data(folderName + "/" + vtkFile, assetsDir, dataDir);
	if (vtkPath.empty()) return false;
	const size_t slash = vtkPath.find_last_of("/\\");
	const std::string dir = (slash == std::string::npos) ? std::string() : vtkPath.substr(0, slash + 1);
	return fileExists(dir + "eigenvalues.bin") && fileExists(dir + "M_diag_mat.bin") && fileExists(dir + "modes.bin");
}

inline bool loadBullet3ReducedModel(const std::string& folderName, const std::string& vtkFile, int wantModes,
									ReducedModalModel& out, bool offline = false,
									const std::string& assetsDir = "", const std::string& dataDir = "")
{
	const std::string vtkPath =
		offline ? std::string() : findBullet3Data(folderName + "/" + vtkFile, assetsDir, dataDir);
	if (!vtkPath.empty() && loadVtkTetMesh(vtkPath, out.mesh))
	{
		// Match Bullet 3 btReducedDeformableBodyHelpers: center mesh to origin (modes are translation-invariant).
		out.mesh.centerToOrigin();
		const size_t slash = vtkPath.find_last_of("/\\");
		const std::string dir = (slash == std::string::npos) ? std::string() : vtkPath.substr(0, slash + 1);
		const int n = out.mesh.numNodes();
		std::vector<float> ev, md, modes;
		const bool haveAllBins = fileExists(dir + "eigenvalues.bin") && fileExists(dir + "M_diag_mat.bin") &&
								 fileExists(dir + "modes.bin");
		if (haveAllBins && readBullet3BinVec(dir + "eigenvalues.bin", wantModes, ev) &&
			readBullet3BinVec(dir + "M_diag_mat.bin", n, md) &&
			readBullet3BinVec(dir + "modes.bin", wantModes * 3 * n, modes))
		{
			out.numModes = wantModes;
			out.eigenvalues = std::move(ev);
			out.refNodalMass = std::move(md);
			out.modes = std::move(modes);
			return true;
		}
		computeFallbackModes(out, wantModes);
		return haveAllBins;
	}
	// Procedural fallback if Bullet 3 data directory isn't on disk or --offline
	if (folderName.find("beam") != std::string::npos)
		out.mesh = makeProceduralTetBox(1, 1, 6, 0.5f, 0.25f, 2.0f);  // Z-aligned matching beam_mesh_origin.vtk!
	else if (folderName.find("torus") != std::string::npos)
		out.mesh = makeProceduralTetTorus(0.55f, 0.20f, 12, 6);
	else
		out.mesh = makeProceduralTetBox(3, 3, 3, 0.5f, 0.5f, 0.5f);
	computeFallbackModes(out, std::min(wantModes, 16));
	return false;
}

// Per-instance reduced modal velocity solver coupled with Bullet 4 rigid-body PGS particles
struct ReducedModalInstance
{
	const ReducedModalModel* model = nullptr;
	int firstBody = 0;
	int numNodes = 0;
	float scale = 1.f;
	float stiffnessScale = 50.f;
	float dampingAlpha = 0.0f;
	float dampingBeta = 0.001f;
	bool hasFixedNodes = false;
	V3 restCom{0.f, 0.f, 0.f};
	V3 initOrigin{0.f, 0.f, 0.f};
	Quat initRot{};
	std::vector<V3> restLocal;  // scaled rest positions centered about restCom

	void init(const ReducedModalModel& m, int first, float sc, float stiff, float alpha, float beta, Vec3 origin,
			  Quat rot, bool fixed)
	{
		model = &m;
		firstBody = first;
		numNodes = m.mesh.numNodes();
		scale = sc;
		stiffnessScale = stiff;
		dampingAlpha = alpha;
		dampingBeta = beta;
		hasFixedNodes = fixed;
		initOrigin = {origin.x, origin.y, origin.z};
		initRot = rot;

		double massSum = 0.0;
		double cx = 0.0, cy = 0.0, cz = 0.0;
		for (int i = 0; i < numNodes; ++i)
		{
			const double mi = m.refNodalMass[size_t(i)];
			massSum += mi;
			cx += mi * m.mesh.restPos[size_t(3 * i + 0)] * sc;
			cy += mi * m.mesh.restPos[size_t(3 * i + 1)] * sc;
			cz += mi * m.mesh.restPos[size_t(3 * i + 2)] * sc;
		}
		restCom = {float(cx / std::max(1e-12, massSum)), float(cy / std::max(1e-12, massSum)),
				   float(cz / std::max(1e-12, massSum))};
		restLocal.resize(static_cast<size_t>(numNodes));
		for (int i = 0; i < numNodes; ++i)
		{
			restLocal[size_t(i)] = {float(m.mesh.restPos[size_t(3 * i + 0)] * sc) - restCom.x,
									float(m.mesh.restPos[size_t(3 * i + 1)] * sc) - restCom.y,
									float(m.mesh.restPos[size_t(3 * i + 2)] * sc) - restCom.z};
		}
	}

	void step(b4_RigidBodyData* bodies, float dt) const
	{
		if (!model || numNodes <= 0 || dt <= 0.f) return;
		const int K = model->numModes;
		const auto& mRef = model->refNodalMass;
		std::vector<V3> pred(static_cast<size_t>(numNodes));
		V3 mean{0.f, 0.f, 0.f};
		float massSum = 0.f;
		for (int i = 0; i < numNodes; ++i)
		{
			const auto& b = bodies[firstBody + i];
			const V3 p{b.m_pos.x + dt * b.m_linVel.x, b.m_pos.y + dt * b.m_linVel.y, b.m_pos.z + dt * b.m_linVel.z};
			pred[size_t(i)] = p;
			mean = mean + mRef[size_t(i)] * p;
			massSum += mRef[size_t(i)];
		}
		mean = (1.f / std::max(1e-12f, massSum)) * mean;

		// Extract optimal corotational rigid frame R via polar decomposition of sum m_i (p_i - mean) r_i^T
		V3 cx{}, cy{}, cz{};
		for (int i = 0; i < numNodes; ++i)
		{
			const V3 y = pred[size_t(i)] - mean;
			const V3 r = restLocal[size_t(i)];
			const float mi = mRef[size_t(i)];
			cx = cx + (mi * r.x) * y;
			cy = cy + (mi * r.y) * y;
			cz = cz + (mi * r.z) * y;
		}
		const Mat3 R = polarDecomp({100.f * cx, 100.f * cy, 100.f * cz});

		// Project local elastic displacement onto M-orthonormal modal basis & solve diagonal backward Euler
		std::vector<V3> d(static_cast<size_t>(numNodes));
		for (int i = 0; i < numNodes; ++i) d[size_t(i)] = mulT(R, pred[size_t(i)] - mean) - restLocal[size_t(i)];

		const float invScale = 1.f / std::max(1e-6f, scale);
		std::vector<float> q(static_cast<size_t>(K), 0.f);
		for (int k = 0; k < K; ++k)
		{
			const float* mk = model->modes.data() + size_t(k) * size_t(3 * numNodes);
			float sum = 0.f;
			for (int i = 0; i < numNodes; ++i)
			{
				const V3 phi{mk[3 * i + 0], mk[3 * i + 1], mk[3 * i + 2]};
				sum += mRef[size_t(i)] * dot(phi, d[size_t(i)]) * invScale;
			}
			const float omega2 = stiffnessScale * model->eigenvalues[size_t(k)];
			const float denom = (1.f + dt * dampingAlpha) + dt * (dt + dampingBeta) * omega2;
			q[size_t(k)] = sum / std::max(1e-6f, denom);
		}

		// Reconstruct damped modal displacement & update node velocities (invMass == 0 stays pinned!)
		const float invDt = 1.f / dt;
		for (int i = 0; i < numNodes; ++i)
		{
			auto& b = bodies[firstBody + i];
			if (b.m_invMass <= 0.f) continue;
			V3 z{};
			for (int k = 0; k < K; ++k)
			{
				const float* mk = model->modes.data() + size_t(k) * size_t(3 * numNodes);
				const float qk = q[size_t(k)] * scale;
				z.x += qk * mk[3 * i + 0];
				z.y += qk * mk[3 * i + 1];
				z.z += qk * mk[3 * i + 2];
			}
			const V3 dv = invDt * mul(R, z - d[size_t(i)]);
			b.m_linVel.x += dv.x;
			b.m_linVel.y += dv.y;
			b.m_linVel.z += dv.z;
		}
	}
};

// ---------------- XPBD / Mass-Spring Cloth Patch coupled with Bullet 4 rigid bodies ----------------

struct ClothConstraint
{
	int a = 0;
	int b = 0;
	float restLen = 0.f;
	float compliance = 0.f;
};

struct ClothPatch
{
	int nx = 0, ny = 0;
	int firstBody = 0;
	std::vector<ClothConstraint> links;
	DynamicSurfaceMesh surface;

	void buildGrid(int gx, int gy, const std::vector<V3>& initPos, float stretchCompliance, float bendCompliance,
				   int first)
	{
		nx = gx;
		ny = gy;
		firstBody = first;
		links.clear();
		auto addLink = [&](int a, int b, float comp) {
			links.push_back(ClothConstraint{a, b, length(initPos[size_t(b)] - initPos[size_t(a)]), comp});
		};
		for (int j = 0; j < ny; ++j)
		{
			for (int i = 0; i < nx; ++i)
			{
				const int id = j * nx + i;
				// Structural
				if (i + 1 < nx) addLink(id, id + 1, stretchCompliance);
				if (j + 1 < ny) addLink(id, id + nx, stretchCompliance);
				// Shear
				if (i + 1 < nx && j + 1 < ny)
				{
					addLink(id, id + nx + 1, stretchCompliance * 1.5f);
					addLink(id + 1, id + nx, stretchCompliance * 1.5f);
				}
				// Bending (2-hop, matching btSoftBody::generateBendingConstraints(2))
				if (i + 2 < nx) addLink(id, id + 2, bendCompliance);
				if (j + 2 < ny) addLink(id, id + 2 * nx, bendCompliance);
			}
		}
	}

	// XPBD cloth solve on predicted positions -> velocity increment on Bullet 4 body buffer
	void solveVelocities(b4_RigidBodyData* bodies, float dt, int iterations = 12, float damping = 0.02f) const
	{
		const int n = nx * ny;
		if (n <= 0 || dt <= 0.f) return;
		std::vector<V3> x(static_cast<size_t>(n));
		std::vector<V3> pred(static_cast<size_t>(n));
		std::vector<float> w(static_cast<size_t>(n));
		for (int i = 0; i < n; ++i)
		{
			const auto& b = bodies[firstBody + i];
			w[size_t(i)] = b.m_invMass;
			const V3 p{b.m_pos.x, b.m_pos.y, b.m_pos.z};
			const V3 v{b.m_linVel.x, b.m_linVel.y, b.m_linVel.z};
			pred[size_t(i)] = p + dt * v;
			x[size_t(i)] = pred[size_t(i)];
		}
		const float invDt2 = 1.f / (dt * dt);
		for (int it = 0; it < iterations; ++it)
		{
			for (const auto& c : links)
			{
				const float wa = w[size_t(c.a)], wb = w[size_t(c.b)];
				const float wSum = wa + wb;
				if (wSum <= 0.f) continue;
				const V3 d = x[size_t(c.b)] - x[size_t(c.a)];
				const float len = length(d);
				if (len < 1e-8f) continue;
				const float alpha = c.compliance * invDt2;
				const float corr = (len - c.restLen) / (wSum + alpha);
				const V3 nrm = (corr / len) * d;
				if (wa > 0.f) x[size_t(c.a)] = x[size_t(c.a)] + wa * nrm;
				if (wb > 0.f) x[size_t(c.b)] = x[size_t(c.b)] - wb * nrm;
			}
		}
		const float invDt = 1.f / dt;
		const float damp = std::max(0.f, 1.f - damping);
		for (int i = 0; i < n; ++i)
		{
			auto& b = bodies[firstBody + i];
			if (b.m_invMass <= 0.f) continue;
			const V3 dv = invDt * (x[size_t(i)] - pred[size_t(i)]);
			b.m_linVel.x = (b.m_linVel.x + dv.x) * damp;
			b.m_linVel.y = (b.m_linVel.y + dv.y) * damp;
			b.m_linVel.z = (b.m_linVel.z + dv.z) * damp;
		}
	}
};

inline void setFixedRotation(b4_GpuNarrowPhaseCUDA* np, int bodyIdx)
{
	auto& in = np->getInternalData()->m_inertiaBufferCPU->at(bodyIdx);
	in.m_initInvInertia.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
	in.m_invInertiaWorld.setValue(0, 0, 0, 0, 0, 0, 0, 0, 0);
}

inline int makeBoxConvexCol(b4_GpuNarrowPhaseCUDA* np, float hx, float hy, float hz)
{
	const float v[8 * 4] = {-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
							-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0};
	const float sc[4] = {1, 1, 1, 1};
	return np->registerConvexHullShape(v, 4 * sizeof(float), 8, sc);
}

}  // namespace def
}  // namespace b4
