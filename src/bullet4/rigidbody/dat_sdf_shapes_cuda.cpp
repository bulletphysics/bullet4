// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_DatSdfShapesCUDA: the SDF DAT's shapes on the host (b4_DatSdfShapesCUDA.h). The comments name the numpy each step
replaces where its order of operations is not the obvious one: a row norm is sqrt((x^2 + y^2) + z^2), a row dot
product (einsum "ij,ij->i") is (x0 y0 + z0 z1) + y0 y1, np.unique(..., return_index) keeps each key's first row in
order, a cast to float32 rounds to nearest, and a Python float compared with or combined with a float32 array is a
float32 (NEP 50).
*/
#include "dat_sdf_shapes_cuda.h"

#include "bullet4/common/hash_map.h"
#include "bullet4/common/sort.h"
#include "bullet4/common/status.h"
#include "dat_hulls_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace
{
struct D3
{
	double x, y, z;
};
D3 at(const double* v, long long i) { return {v[3 * i], v[3 * i + 1], v[3 * i + 2]}; }
D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D3 operator*(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double comp(const D3& a, int k) { return k == 0 ? a.x : k == 1 ? a.y : a.z; }
//	np.cross
D3 cross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
//	np.linalg.norm(..., axis=1)
double norm(D3 a) { return std::sqrt((a.x * a.x + a.y * a.y) + a.z * a.z); }

using Hull = b4_DatSdfShapesCUDA::Hull;
struct Key
{
	long long a, b, c;
	bool operator==(const Key& o) const { return a == o.a && b == o.b && c == o.c; }
	uint64_t getHash() const
	{
		uint64_t h = 1469598103934665603ull;
		h = (h ^ (uint64_t)a) * 1099511628211ull;
		h = (h ^ (uint64_t)b) * 1099511628211ull;
		h = (h ^ (uint64_t)c) * 1099511628211ull;
		return h;
	}
};

struct EdgeKey
{
	long long first, second;
	bool operator==(const EdgeKey& o) const { return first == o.first && second == o.second; }
	uint64_t getHash() const
	{
		uint64_t h = 1469598103934665603ull;
		h = (h ^ (uint64_t)first) * 1099511628211ull;
		h = (h ^ (uint64_t)second) * 1099511628211ull;
		return h;
	}
};

//	np.unique(keys, axis=0, return_index=True)[1], sorted: each key's first row, in order.
template <class F>
b4_Array<D3> firstPerKey(const b4_Array<D3>& p, F key)
{
	b4_HashMap<Key, unsigned char> seen;
	seen.reserve(p.size());
	b4_Array<D3> out;
	out.reserve(p.size());
	for (const D3& q : p)
	{
		bool inserted = false;
		seen.insertIfAbsent(key(q), 1, &inserted);
		if (inserted)
			out.push_back(q);
	}
	return out;
}

//	sdf_exact.HullUnion: the hulls' triangles, outward face planes and boxes, on the current device.
b4_DatHullUnionCUDA* hullUnion(b4_Span<const Hull> hulls)
{
	b4_Array<float> verts, planes, lo, hi;
	b4_Array<int> tris, triRange, planeRange;
	int base = 0, triStart = 0, planeStart = 0;
	for (const Hull& h : hulls)
	{
		for (int i = 0; i < 3 * h.numVertices; i++)
			verts.push_back((float)h.vertices[i]);
		for (int t = 0; t < h.numTriangles; t++)
			for (int k = 0; k < 3; k++)
				tris.push_back((int)h.triangles[3 * t + k] + base);
		triRange.push_back(triStart);
		triRange.push_back(triStart + h.numTriangles);
		triStart += h.numTriangles;
		base += h.numVertices;
		D3 centre = at(h.vertices, 0);  //	(v.mean(0): only the planes' orientation, a sign, depends on it)
		for (int i = 1; i < h.numVertices; i++)
			centre = centre + at(h.vertices, i);
		centre = {centre.x / h.numVertices, centre.y / h.numVertices, centre.z / h.numVertices};
		int count = 0;
		for (int t = 0; t < h.numTriangles; t++)
		{
			const D3 a = at(h.vertices, h.triangles[3 * t]), b = at(h.vertices, h.triangles[3 * t + 1]),
					 c = at(h.vertices, h.triangles[3 * t + 2]);
			D3 n = cross(b - a, c - a);
			const double len = norm(n);
			if (!(len > 1e-12))
				continue;
			n = {n.x / len, n.y / len, n.z / len};
			double d = (n.x * a.x + n.z * a.z) + n.y * a.y;  //	(einsum "ij,ij->i")
			if ((n.x * centre.x + n.y * centre.y + n.z * centre.z) - d > 0)
			{
				n = {-n.x, -n.y, -n.z};
				d = -d;
			}
			planes.append({(float)n.x, (float)n.y, (float)n.z, (float)d});
			count++;
		}
		planeRange.push_back(planeStart);
		planeRange.push_back(planeStart + count);
		planeStart += count;
		for (int k = 0; k < 3; k++)
		{
			double mn = comp(at(h.vertices, 0), k), mx = mn;
			for (int i = 1; i < h.numVertices; i++)
			{
				mn = std::min(mn, comp(at(h.vertices, i), k));
				mx = std::max(mx, comp(at(h.vertices, i), k));
			}
			lo.push_back((float)(mn - 1e-6));
			hi.push_back((float)(mx + 1e-6));
		}
	}
	b4_DatHullUnionCUDA::Hulls in;
	in.vertices = verts.data();
	in.numVertices = (int)verts.size() / 3;
	in.triangles = tris.data();
	in.numTriangles = (int)tris.size() / 3;
	in.planes = planes.data();
	in.numPlanes = (int)planes.size() / 4;
	in.triangleRange = triRange.data();
	in.planeRange = planeRange.data();
	in.lo = lo.data();
	in.hi = hi.data();
	in.numHulls = (int)hulls.size();
	return new b4_DatHullUnionCUDA(in);
}

//	sdf_exact.conservative_grid: the grid lowered so its trilinear interpolation never overstates the exact distance
//	(checked at (sub + 1)^3 points per cell, in the cells within band of the surface, where the exact distance is
//	above floor), in place.
void conservativeGrid(b4_Array<float>& values, const int dims[3], const double origin[3], double voxel, double band,
					  b4_DatHullUnionCUDA& u)
{
	const int nx = dims[0], ny = dims[1], nz = dims[2];
	auto idx = [&](int i, int j, int k) { return ((size_t)i * ny + j) * nz + k; };
	const float bandF = (float)band;
	b4_Array<int> cells;
	for (int i = 0; i + 1 < nx; i++)
		for (int j = 0; j + 1 < ny; j++)
			for (int k = 0; k + 1 < nz; k++)
			{
				float m = values[idx(i, j, k)];
				for (int c = 1; c < 8; c++)
					m = std::min(m, values[idx(i + (c >> 2), j + ((c >> 1) & 1), k + (c & 1))]);
				if (std::fabs(m) < bandF)
					cells.append({i, j, k});
			}
	const int numCells = (int)cells.size() / 3;
	b4_Array<float> over((size_t)std::max(numCells, 1));
	const float originF[3] = {(float)origin[0], (float)origin[1], (float)origin[2]};
	if (numCells)
		u.cellOvershoot(values.data(), nx, ny, nz, originF, (float)voxel, cells.data(), numCells, 6,
						(float)(band + 2 * voxel), -0.0005f, over.data());
	b4_Array<float> drop(values.size(), 0.f);
	for (int c = 0; c < numCells; c++)
		for (int v = 0; v < 8; v++)
		{
			float& d = drop[idx(cells[(size_t)(3 * c)] + (v >> 2), cells[(size_t)(3 * c + 1)] + ((v >> 1) & 1),
								cells[(size_t)(3 * c + 2)] + (v & 1))];
			d = std::max(d, over[(size_t)c]);
		}
	for (size_t i = 0; i < values.size(); i++)
	{
		//	(a tiny extra margin for the sub-sampling between the checked points: drop x 1.1 + 2e-6, in float32)
		float d = drop[i];
		if (d > 0.f)
		{
			d = d * 1.1f;
			d = d + 2e-6f;
		}
		else
			d = 0.f;
		values[i] = values[i] - d;
	}
}

//	dat_sdf_mmp.extend_sdf: the grid grown so it reaches `reach` beyond the surface: outside the exact band (which
//	saturates at pad), the distance transform to the inside, lowered by half a voxel diagonal.
void extendGrid(const b4_Array<float>& values, const int dims[3], const double origin[3], double voxel, double pad,
				double reach, b4_Array<float>& out, int outDims[3], double outOrigin[3])
{
	const int e = (int)std::ceil(std::max(reach - pad, 0.0) / voxel) + 2;
	for (int k = 0; k < 3; k++)
	{
		outDims[k] = dims[k] + 2 * e;
		outOrigin[k] = origin[k] - e * voxel;
	}
	const int nx = outDims[0], ny = outDims[1], nz = outDims[2];
	const size_t count = (size_t)nx * ny * nz;
	b4_Array<float> big(count, NAN);
	for (int i = 0; i < dims[0]; i++)
		for (int j = 0; j < dims[1]; j++)
			for (int k = 0; k < dims[2]; k++)
				big[((size_t)(i + e) * ny + (j + e)) * nz + (k + e)] = values[((size_t)i * dims[1] + j) * dims[2] + k];
	b4_Array<unsigned char> outside(count);
	for (size_t i = 0; i < count; i++)
		outside[i] = (std::isnan(big[i]) ? 1.f : big[i]) <= 0.f ? 0 : 1;
	b4_Array<double> dist(count);
	b4_DatSdfShapesCUDA::distanceTransform(outside.data(), nx, ny, nz, dist.data());
	const float saturatedAt = (float)(pad - 1e-6);
	out.resize(count);
	for (size_t i = 0; i < count; i++)
	{
		const double far = std::max(dist[i] * voxel - 0.87 * voxel, 0.0);
		const bool saturated = std::isnan(big[i]) || big[i] >= saturatedAt;
		out[i] = saturated ? (float)std::max(far, pad) : big[i];
	}
}

//	dat_sdf_mmp.feature_edge_points: points every `spacing` along the hulls' sharp edges (their two faces' normals more
//	than 10 degrees apart, or not two faces).
b4_Array<D3> featureEdgePoints(b4_Span<const Hull> hulls, double spacing)
{
	const double kPi = 3.141592653589793;  //	(np.pi)
	const double cosAngle = std::cos(10.0 * (kPi / 180.0));  //	(np.cos(np.radians(10.0)))
	b4_Array<D3> out;
	for (const Hull& h : hulls)
	{
		b4_Array<D3> normals((size_t)h.numTriangles);
		b4_Array<double> lengths((size_t)h.numTriangles);
		for (int t = 0; t < h.numTriangles; t++)
		{
			const D3 a = at(h.vertices, h.triangles[3 * t]), b = at(h.vertices, h.triangles[3 * t + 1]),
					 c = at(h.vertices, h.triangles[3 * t + 2]);
			const D3 n = cross(b - a, c - a);
			lengths[(size_t)t] = norm(n);
			const double l = std::max(lengths[(size_t)t], 1e-30);
			normals[(size_t)t] = {n.x / l, n.y / l, n.z / l};
		}
		//	b4_HashMap preserves insertion order (matching Python's dict)
		b4_HashMap<EdgeKey, b4_Array<int>> faces;
		for (int t = 0; t < h.numTriangles; t++)
		{
			if (lengths[(size_t)t] < 1e-12)
				continue;
			const long long i = h.triangles[3 * t], j = h.triangles[3 * t + 1], k = h.triangles[3 * t + 2];
			const EdgeKey edges[3] = {{i, j}, {j, k}, {k, i}};
			for (const EdgeKey& e : edges)
			{
				const EdgeKey key{std::min(e.first, e.second), std::max(e.first, e.second)};
				faces[key].push_back(t);
			}
		}
		for (const auto& entry : faces)
		{
			const EdgeKey& key = entry.key;
			const b4_Array<int>& ts = entry.value;
			if (ts.size() == 2)
			{
				const D3 &n0 = normals[(size_t)ts[0]], &n1 = normals[(size_t)ts[1]];
				if (std::fabs(n0.x * n1.x + n0.y * n1.y + n0.z * n1.z) > cosAngle)
					continue;
			}
			const D3 vi = at(h.vertices, key.first), vj = at(h.vertices, key.second);
			const int k = std::max(1, (int)std::ceil(norm(vj - vi) / spacing));
			const double step = 1.0 / k;  //	(np.linspace(0, 1, k + 1))
			for (int m = 0; m <= k; m++)
			{
				const double u = m == k ? 1.0 : m * step + 0.0;
				out.push_back(vi + (vj - vi) * u);
			}
		}
	}
	return out;
}

//	dat_sdf_mmp.sample_phi: trilinear samples of the grid, in double.
double samplePhi(const b4_Array<float>& values, const int dims[3], const double origin[3], double voxel, D3 p)
{
	double g[3];
	int i[3];
	double f[3];
	for (int k = 0; k < 3; k++)
	{
		g[k] = (comp(p, k) - origin[k]) / voxel;
		g[k] = std::min(std::max(g[k], 0.0), (double)dims[k] - 1.0001);
		i[k] = (int)std::floor(g[k]);
		f[k] = g[k] - i[k];
	}
	double out = 0.0;
	for (int dx = 0; dx < 2; dx++)
		for (int dy = 0; dy < 2; dy++)
			for (int dz = 0; dz < 2; dz++)
			{
				const double w = ((dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1])) * (dz ? f[2] : 1 - f[2]);
				out = out + w * (double)values[((size_t)(i[0] + dx) * dims[1] + (i[1] + dy)) * dims[2] + (i[2] + dz)];
			}
	return out;
}

//	dat_sdf_mmp.surface_points: points on the plate's surface every ~spacing - its hulls' vertices and their triangles
//	subdivided - kept exactly where they are not buried in another hull (union), or snapped to 0.25 mm and kept where
//	the grid has them not half a voxel inside.
b4_Array<float> surfacePoints(b4_Span<const Hull> hulls, const b4_Array<float>& values, const int dims[3],
							  const double origin[3], double voxel, double spacing, b4_DatHullUnionCUDA* u,
							  double edgeSpacing)
{
	b4_Array<D3> first, rest;
	for (const Hull& h : hulls)
		for (int i = 0; i < h.numVertices; i++)
			first.push_back(at(h.vertices, i));
	for (const Hull& h : hulls)
	{
		b4_Array<int> ks((size_t)h.numTriangles);
		for (int t = 0; t < h.numTriangles; t++)
		{
			const D3 a = at(h.vertices, h.triangles[3 * t]), b = at(h.vertices, h.triangles[3 * t + 1]),
					 c = at(h.vertices, h.triangles[3 * t + 2]);
			const double edge = std::max(std::max(norm(b - a), norm(c - b)), norm(a - c));
			ks[(size_t)t] = std::max(1, (int)std::ceil(edge / spacing));
		}
		b4_Array<int> unique = ks;
		b4_Sort(unique.begin(), unique.end());
		if (!unique.empty())
		{
			size_t w = 1;
			for (size_t i = 1; i < unique.size(); ++i)
				if (unique[i] != unique[w - 1])
					unique[w++] = unique[i];
			unique.resize(w);
		}
		for (int kk : unique)
			for (int t = 0; t < h.numTriangles; t++)
			{
				if (ks[(size_t)t] != kk)
					continue;
				const D3 a = at(h.vertices, h.triangles[3 * t]), b = at(h.vertices, h.triangles[3 * t + 1]),
						 c = at(h.vertices, h.triangles[3 * t + 2]);
				const D3 ab = b - a, ac = c - a;
				for (int i = 0; i <= kk; i++)
					for (int j = 0; i + j <= kk; j++)
					{
						const double uu = (double)i / kk, ww = (double)j / kk;
						rest.push_back((a + ab * uu) + ac * ww);
					}
			}
	}
	b4_Array<D3> p;
	if (u)
	{
		if (edgeSpacing > 0)  //	(the sharp edges every edgeSpacing, one per edgeSpacing / 2 cell)
		{
			const double cell = 0.5 * edgeSpacing;
			const b4_Array<D3> e = firstPerKey(featureEdgePoints(hulls, edgeSpacing), [&](const D3& q) {
				return Key{(long long)std::floor(q.x / cell), (long long)std::floor(q.y / cell),
						   (long long)std::floor(q.z / cell)};
			});
			first.append(e.data(), e.size());
		}
		//	every hull vertex once (to 1e-7 m), and of the rest one point per spacing / 4 cell
		p = firstPerKey(first, [](const D3& q) {
			return Key{(long long)std::nearbyint(q.x / 1e-7), (long long)std::nearbyint(q.y / 1e-7),
					   (long long)std::nearbyint(q.z / 1e-7)};
		});
		const double cell = 0.25 * spacing;
		const b4_Array<D3> r = firstPerKey(rest, [&](const D3& q) {
			return Key{(long long)std::floor(q.x / cell), (long long)std::floor(q.y / cell),
					   (long long)std::floor(q.z / cell)};
		});
		p.append(r.data(), r.size());
		b4_Array<float> f(3 * p.size());
		for (size_t i = 0; i < p.size(); i++)
		{
			f[3 * i] = (float)p[i].x;
			f[3 * i + 1] = (float)p[i].y;
			f[3 * i + 2] = (float)p[i].z;
		}
		b4_Array<float> phi(std::max<size_t>(p.size(), 1));
		if (!p.empty())
			u->phi(f.data(), (int)p.size(), 0.05f, phi.data());
		b4_Array<float> out;
		for (size_t i = 0; i < p.size(); i++)
			if (phi[i] > -0.00005f)
				out.append({f[3 * i], f[3 * i + 1], f[3 * i + 2]});
		return out;
	}
	//	(the first version's: snapped to 0.25 mm, which moves points off the surface by up to 0.2 mm; np.unique sorts.
	//	A snapped coordinate of -0 is +0 here, where np.unique kept whichever of the two its sort came to first.)
	p = first;
	p.append(rest.data(), rest.size());
	for (D3& q : p)
		q = {std::nearbyint(q.x / 0.00025) * 0.00025 + 0.0, std::nearbyint(q.y / 0.00025) * 0.00025 + 0.0,
			 std::nearbyint(q.z / 0.00025) * 0.00025 + 0.0};
	auto less = [](const D3& a, const D3& b) {
		return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
	};
	b4_Sort(p.begin(), p.end(), less);
	if (!p.empty())
	{
		size_t w = 1;
		for (size_t i = 1; i < p.size(); ++i)
			if (!(p[i].x == p[w - 1].x && p[i].y == p[w - 1].y && p[i].z == p[w - 1].z))
				p[w++] = p[i];
		p.resize(w);
	}
	b4_Array<float> out;
	for (const D3& q : p)
		if (samplePhi(values, dims, origin, voxel, q) > -0.5 * voxel)
			out.append({(float)q.x, (float)q.y, (float)q.z});
	return out;
}

//	dat_sdf_mmp.box_edge_points: points along a box's 12 edges every ~spacing (its frame), corners included, sorted.
b4_Array<float> boxEdgePoints(const double half[3], double spacing)
{
	b4_Array<D3> p;
	for (int axis = 0; axis < 3; axis++)
	{
		const int k = std::max(1, (int)std::ceil(2 * half[axis] / spacing));
		const double step = (half[axis] - -half[axis]) / k;  //	(np.linspace(-h, h, k + 1))
		const int o1 = axis == 0 ? 1 : 0, o2 = axis == 2 ? 1 : 2;
		for (int s1 = -1; s1 <= 1; s1 += 2)
			for (int s2 = -1; s2 <= 1; s2 += 2)
				for (int m = 0; m <= k; m++)
				{
					double q[3];
					q[axis] = m == k ? half[axis] : m * step + -half[axis];
					q[o1] = s1 * half[o1];
					q[o2] = s2 * half[o2];
					p.push_back({q[0], q[1], q[2]});
				}
	}
	for (D3& q : p)  //	(np.round(x, 7))
		q = {std::nearbyint(q.x * 1e7) / 1e7, std::nearbyint(q.y * 1e7) / 1e7, std::nearbyint(q.z * 1e7) / 1e7};
	b4_Sort(p.begin(), p.end(), [](const D3& a, const D3& b) {
		return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
	});
	if (!p.empty())
	{
		size_t w = 1;
		for (size_t i = 1; i < p.size(); ++i)
			if (!(p[i].x == p[w - 1].x && p[i].y == p[w - 1].y && p[i].z == p[w - 1].z))
				p[w++] = p[i];
		p.resize(w);
	}
	b4_Array<float> out;
	for (const D3& q : p)
		out.append({(float)q.x, (float)q.y, (float)q.z});
	return out;
}

//	The squared distance transform of one line, in place (stride apart): out[q] = min over p of f[p] + (q - p)^2,
//	f < 0 meaning none there. Felzenszwalb and Huttenlocher's lower envelope of parabolas, its breakpoints compared
//	as exact fractions (int64), so every result is the exact integer.
void distanceLine(long long* f, ptrdiff_t stride, int n, b4_Array<int>& v, b4_Array<long long>& zn,
				  b4_Array<long long>& zd, b4_Array<long long>& g)
{
	for (int q = 0; q < n; q++)
		g[(size_t)q] = f[q * stride];
	int k = -1;
	auto num = [&](int q, int p) { return (g[(size_t)q] + (long long)q * q) - (g[(size_t)p] + (long long)p * p); };
	for (int q = 0; q < n; q++)
	{
		if (g[(size_t)q] < 0)
			continue;
		if (k < 0)
		{
			k = 0;
			v[0] = q;
			zd[0] = 0;  //	(z[0] = -infinity)
			continue;
		}
		long long sn = num(q, v[(size_t)k]), sd = 2ll * (q - v[(size_t)k]);
		//	(the new parabola hides v[k] where it meets it at or before v[k]'s own left breakpoint)
		while (k > 0 && sn * zd[(size_t)k] <= zn[(size_t)k] * sd)
		{
			k--;
			sn = num(q, v[(size_t)k]);
			sd = 2ll * (q - v[(size_t)k]);
		}
		k++;
		v[(size_t)k] = q;
		zn[(size_t)k] = sn;
		zd[(size_t)k] = sd;
	}
	if (k < 0)
		return;  //	(no feature on the line: all stay none)
	int j = 0;
	for (int q = 0; q < n; q++)
	{
		while (j < k && zn[(size_t)(j + 1)] < (long long)q * zd[(size_t)(j + 1)])  //	(the next breakpoint is left of q)
			j++;
		const long long d = (long long)(q - v[(size_t)j]);
		f[q * stride] = d * d + g[(size_t)v[(size_t)j]];
	}
}
}  // namespace

void b4_DatSdfShapesCUDA::distanceTransform(const unsigned char* mask, int nx, int ny, int nz, double* out)
{
	const size_t count = (size_t)nx * ny * nz;
	b4_Array<long long> f(count);
	bool any = false;
	for (size_t i = 0; i < count; i++)
	{
		f[i] = mask[i] ? -1 : 0;
		any = any || !mask[i];
	}
	if (!any)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "distanceTransform: no zero element");
		return;
	}
	const int longest = std::max(nx, std::max(ny, nz));
	b4_Array<int> v((size_t)longest);
	b4_Array<long long> zn((size_t)(longest + 1)), zd((size_t)(longest + 1)), g((size_t)longest);
	for (int x = 0; x < nx; x++)  //	along z
		for (int y = 0; y < ny; y++)
			distanceLine(f.data() + ((size_t)x * ny + y) * nz, 1, nz, v, zn, zd, g);
	for (int x = 0; x < nx; x++)  //	along y
		for (int z = 0; z < nz; z++)
			distanceLine(f.data() + (size_t)x * ny * nz + z, nz, ny, v, zn, zd, g);
	for (int y = 0; y < ny; y++)  //	along x
		for (int z = 0; z < nz; z++)
			distanceLine(f.data() + (size_t)y * nz + z, (ptrdiff_t)ny * nz, nx, v, zn, zd, g);
	for (size_t i = 0; i < count; i++)
		out[i] = std::sqrt(double(f[i]));
}

b4_DatSdfShapesCUDA::b4_DatSdfShapesCUDA(b4_Span<const Hull> hulls, const float* grid, const int dims[3],
										   const double origin[3], double voxel, const double half[3],
										   const Layout& layout, const Settings& s)
	: m_layout(layout)
{
	if (hulls.empty())
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfShapesCUDA: no hulls");
		return;
	}
	for (const Hull& h : hulls)
	{
		if (h.numVertices < 4 || h.numTriangles < 4)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfShapesCUDA: a hull needs at least 4 vertices and 4 triangles");
			return;
		}
		for (int i = 0; i < 3 * h.numTriangles; i++)
			if (h.triangles[i] < 0 || h.triangles[i] >= h.numVertices)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfShapesCUDA: a triangle's vertex index is out of range");
				return;
			}
	}
	if (dims[0] < 2 || dims[1] < 2 || dims[2] < 2 || !(voxel > 0))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfShapesCUDA: the grid needs 2 values a side and a positive voxel");
		return;
	}
	if (layout.worlds < 1 || layout.perWorld < 1 || layout.firstPlate < layout.worlds ||
		layout.numBodies < layout.firstPlate + layout.worlds * layout.perWorld)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatSdfShapesCUDA: the layout's tables and plates are not all bodies");
		return;
	}
	const size_t gridCount = (size_t)dims[0] * dims[1] * dims[2];
	b4_Array<float> values;
	values.append(grid, gridCount);
	b4_DatHullUnionCUDA* u = nullptr;
	if (s.conservative || s.exactPoints)
		u = hullUnion(hulls);
	if (s.conservative)  //	(never more than the exact distance)
		conservativeGrid(values, dims, origin, voxel, s.pad, *u);
	double extOrigin[3];
	extendGrid(values, dims, origin, voxel, s.pad, s.maxReach, m_grid, m_dims, extOrigin);
	b4_DatHullUnionCUDA* exact = s.exactPoints ? u : nullptr;
	m_points = surfacePoints(hulls, values, dims, origin, voxel, s.spacing, exact, s.exactPoints ? s.edgeSpacing : 0.0);
	m_measure = surfacePoints(hulls, values, dims, origin, voxel, 0.002, exact, 0.0);
	delete u;
	if (s.exactPoints)
		m_tablePoints = boxEdgePoints(half, s.spacing);
	for (size_t i = 0; i < m_points.size(); i += 3)  //	(np.linalg.norm of the float32 points)
	{
		const float x = m_points[i], y = m_points[i + 1], z = m_points[i + 2];
		m_plateRadius = std::max(m_plateRadius, std::sqrt((x * x + y * y) + z * z));
	}
	for (int k = 0; k < 3; k++)
	{
		m_origin[k] = (float)extOrigin[k];
		m_half[k] = (float)half[k];
	}
	m_voxel = (float)voxel;

	//	the candidate pairs: each table and its plates, the plates of a table with each other (with kinds: those the
	//	SDF side owns, as the mixed world's pair split)
	auto owned = [&](int a, int b) {
		if (!layout.kinds)
			return true;
		const int ka = layout.kinds[a], kb = layout.kinds[b];
		const bool mixed = (ka == 1 && kb == 2) || (ka == 2 && kb == 1);
		return mixed ? layout.sdfMixed : (ka == 2 || kb == 2);
	};
	for (int t = 0; t < layout.worlds; t++)
	{
		b4_Array<int> plates;
		for (int k = 0; k < layout.perWorld; k++)
			plates.push_back(layout.firstPlate + t * layout.perWorld + k);
		for (int p : plates)
			if (owned(p, t))
				m_cand.append({p, t});
		for (size_t i = 0; i < plates.size(); i++)
			for (size_t j = i + 1; j < plates.size(); j++)
				if (owned(plates[i], plates[j]))
					m_cand.append({plates[i], plates[j]});
	}
	m_radii.assign((size_t)layout.numBodies, 0.f);
	for (int b = layout.firstPlate; b < layout.numBodies; b++)
		m_radii[(size_t)b] = m_plateRadius;
}

b4_DatSdfCUDA::Shapes b4_DatSdfShapesCUDA::shapes() const
{
	b4_DatSdfCUDA::Shapes s;
	s.grid = m_grid.data();
	s.nx = m_dims[0];
	s.ny = m_dims[1];
	s.nz = m_dims[2];
	for (int k = 0; k < 3; k++)
	{
		s.origin[k] = m_origin[k];
		s.half[k] = m_half[k];
	}
	s.voxel = m_voxel;
	s.points = m_points.data();
	s.numPoints = (int)m_points.size() / 3;
	s.tablePoints = m_tablePoints.data();
	s.numTablePoints = (int)m_tablePoints.size() / 3;
	s.measure = m_measure.data();
	s.numMeasure = (int)m_measure.size() / 3;
	s.cand = m_cand.data();
	s.numCand = (int)m_cand.size() / 2;
	s.firstPlate = m_layout.firstPlate;
	s.perWorld = m_layout.perWorld;
	s.worlds = m_layout.worlds;
	s.plateRadius = m_plateRadius;
	return s;
}
