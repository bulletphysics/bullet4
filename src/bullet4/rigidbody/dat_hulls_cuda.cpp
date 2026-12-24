// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
b4_DatHullUnionCUDA and b4_DatHullRulerCUDA (b4_DatHullsCUDA.h): their buffers, and the launches of
kernels/b4_DatHullsKernelsCUDA.cu.
*/
#include "dat_hulls_cuda.h"

#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "kernels/dat_hulls_kernels_cuda.h"

#include <algorithm>

namespace
{
bool check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
	{
		b4_ReportErrorf(B4_ERR_CUDA, "b4_DatHulls: %s: %s", what, cudaGetErrorString(e));
		return false;
	}
	return true;
}

//	A device array (at least one element, so a pointer is always there).
template <class T>
struct DeviceArray
{
	T* p = nullptr;
	size_t n = 0;

	DeviceArray() = default;
	DeviceArray(const DeviceArray&) = delete;
	DeviceArray& operator=(const DeviceArray&) = delete;
	~DeviceArray() { release(); }

	void release()
	{
		if (p)
			cudaFree(p);
		p = nullptr;
		n = 0;
	}
	void allocate(size_t count)
	{
		release();
		check(cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
		n = count;
	}
	//	(grows only)
	void reserve(size_t count)
	{
		if (!p || count > n)
			allocate(count);
	}
	void upload(const T* host, size_t count)
	{
		allocate(count);
		if (count)
			check(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
	}
};

//	n points of `width` floats (3: xyz, w 0; 4: as they are) as float4s
b4_Array<b4_cuFloat4> float4s(const float* data, size_t n, int width)
{
	b4_Array<b4_cuFloat4> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = b4_cuMakeFloat4(data[width * i], data[width * i + 1], data[width * i + 2],
								width == 4 ? data[width * i + 3] : 0.f);
	return v;
}

void uploadFloat4s(DeviceArray<b4_cuFloat4>& a, const float* data, size_t n, int width)
{
	const b4_Array<b4_cuFloat4> v = float4s(data, n, width);
	a.upload(v.data(), v.size());
}

//	A hull's runs: 2 ints each, within [0, count]
bool checkRanges(const int* range, int numHulls, int count, const char* what)
{
	for (int h = 0; h < numHulls; h++)
		if (range[2 * h] < 0 || range[2 * h] > range[2 * h + 1] || range[2 * h + 1] > count)
		{
			b4_ReportErrorf(B4_ERR_INVALID_ARG, "b4_DatHulls: %s: a run outside the array", what);
			return false;
		}
	return true;
}

int currentDevice()
{
	int device = 0;
	check(cudaGetDevice(&device), "cudaGetDevice");
	return device;
}
}  // namespace

struct b4_DatHullUnionCUDA::Impl
{
	int device = 0, numHulls = 0;
	DeviceArray<b4_cuFloat4> vertices, planes, lo, hi, points;
	DeviceArray<int> triangles, triangleRange, planeRange, cells;
	DeviceArray<float> grid, out;

	b4_cuda::dat::hulls::Union view() const
	{
		return {vertices.p, triangles.p, triangleRange.p, planes.p, planeRange.p, lo.p, hi.p, numHulls};
	}
};

b4_DatHullUnionCUDA::b4_DatHullUnionCUDA(const Hulls& h) : m_impl(new Impl)
{
	Impl& m = *m_impl;
	if (h.numHulls < 0 || h.numVertices < 0 || h.numTriangles < 0 || h.numPlanes < 0)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatHullUnionCUDA: negative counts");
		return;
	}
	if (!checkRanges(h.triangleRange, h.numHulls, h.numTriangles, "triangle runs") ||
		!checkRanges(h.planeRange, h.numHulls, h.numPlanes, "plane runs"))
		return;
	for (int i = 0; i < 3 * h.numTriangles; i++)
		if (h.triangles[i] < 0 || h.triangles[i] >= h.numVertices)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatHullUnionCUDA: a triangle's vertex index outside the vertices");
			return;
		}
	m.device = currentDevice();
	m.numHulls = h.numHulls;
	uploadFloat4s(m.vertices, h.vertices, h.numVertices, 3);
	uploadFloat4s(m.planes, h.planes, h.numPlanes, 4);
	uploadFloat4s(m.lo, h.lo, h.numHulls, 3);
	uploadFloat4s(m.hi, h.hi, h.numHulls, 3);
	m.triangles.upload(h.triangles, size_t(3) * h.numTriangles);
	m.triangleRange.upload(h.triangleRange, size_t(2) * h.numHulls);
	m.planeRange.upload(h.planeRange, size_t(2) * h.numHulls);
}

b4_DatHullUnionCUDA::~b4_DatHullUnionCUDA() { delete m_impl; }

int b4_DatHullUnionCUDA::device() const { return m_impl->device; }

void b4_DatHullUnionCUDA::phi(const float* points, int n, float maxDist, float* out, cudaStream_t stream)
{
	Impl& m = *m_impl;
	if (n <= 0)
		return;
	uploadFloat4s(m.points, points, n, 3);
	m.out.reserve(n);
	b4_cuda::dat::hulls::exactPhi(m.view(), m.points.p, n, maxDist, m.out.p, stream);
	check(cudaGetLastError(), "exactPhi");
	check(cudaMemcpyAsync(out, m.out.p, size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, stream), "read back");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

void b4_DatHullUnionCUDA::cellOvershoot(const float* values, int nx, int ny, int nz, const float origin[3],
										 float voxel, const int* cells, int numCells, int sub, float maxDist,
										 float floor, float* out, cudaStream_t stream)
{
	Impl& m = *m_impl;
	if (numCells <= 0)
		return;
	if (nx < 2 || ny < 2 || nz < 2 || sub < 1)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatHullUnionCUDA::cellOvershoot: a grid of at least 2 x 2 x 2, sub >= 1");
		return;
	}
	for (int i = 0; i < numCells; i++)
		if (cells[3 * i] < 0 || cells[3 * i] >= nx - 1 || cells[3 * i + 1] < 0 || cells[3 * i + 1] >= ny - 1 ||
			cells[3 * i + 2] < 0 || cells[3 * i + 2] >= nz - 1)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatHullUnionCUDA::cellOvershoot: a cell outside the grid");
			return;
		}
	m.grid.upload(values, size_t(nx) * ny * nz);
	m.cells.upload(cells, size_t(3) * numCells);
	m.out.reserve(numCells);
	b4_cuda::dat::hulls::Grid g{m.grid.p, nx, ny, nz, {origin[0], origin[1], origin[2]}, voxel};
	b4_cuda::dat::hulls::cellOvershoot(m.view(), g, m.cells.p, numCells, sub, maxDist, floor, m.out.p, stream);
	check(cudaGetLastError(), "cellOvershoot");
	check(cudaMemcpyAsync(out, m.out.p, size_t(numCells) * sizeof(float), cudaMemcpyDeviceToHost, stream),
		  "read back");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	m.grid.release();  //	(a one-time setup: the grid's megabytes are not kept)
	m.cells.release();
}

struct b4_DatHullRulerCUDA::Impl
{
	int device = 0;
	b4_cuda::dat::hulls::Ruler r{};
	DeviceArray<b4_cuFloat4> vertices, normals, edges, centre;
	DeviceArray<int> vertexRange, normalRange, edgeRange, cand, flags, near;
	DeviceArray<float> radius, out;
	b4_Array<int> hostFlags, hostNear;
	b4_Array<float> far;
};

b4_DatHullRulerCUDA::b4_DatHullRulerCUDA(const Hulls& h) : m_impl(new Impl)
{
	Impl& m = *m_impl;
	if (h.numHulls <= 0 || h.plateHulls <= 0 || h.plateHulls > h.numHulls || h.tableHull < 0 ||
		h.tableHull >= h.numHulls)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_DatHullRulerCUDA: plateHulls, tableHull: within the hulls");
		return;
	}
	if (!checkRanges(h.vertexRange, h.numHulls, h.numVertices, "vertex runs") ||
		!checkRanges(h.normalRange, h.numHulls, h.numNormals, "normal runs") ||
		!checkRanges(h.edgeRange, h.numHulls, h.numEdges, "edge runs"))
		return;
	m.device = currentDevice();
	uploadFloat4s(m.vertices, h.vertices, h.numVertices, 3);
	uploadFloat4s(m.normals, h.normals, h.numNormals, 3);
	uploadFloat4s(m.edges, h.edges, h.numEdges, 3);
	uploadFloat4s(m.centre, h.centre, h.numHulls, 3);
	m.vertexRange.upload(h.vertexRange, size_t(2) * h.numHulls);
	m.normalRange.upload(h.normalRange, size_t(2) * h.numHulls);
	m.edgeRange.upload(h.edgeRange, size_t(2) * h.numHulls);
	m.radius.upload(h.radius, h.numHulls);
	m.cand.upload(h.cand, size_t(2) * h.numCand);
	m.flags.allocate(h.numCand);
	m.near.allocate(h.numCand);
	m.out.allocate(h.numCand);
	m.hostFlags.resize(h.numCand);
	m.far.assign(h.numCand, 1.0e30f);
	m.r = {m.vertices.p, m.vertexRange.p, m.normals.p, m.normalRange.p, m.edges.p, m.edgeRange.p, m.centre.p,
		   m.radius.p, m.cand.p, h.numCand, h.firstPlate, h.plateHulls, h.tableHull, h.plateRadius,
		   {h.half[0], h.half[1], h.half[2]}};
}

b4_DatHullRulerCUDA::~b4_DatHullRulerCUDA() { delete m_impl; }

int b4_DatHullRulerCUDA::device() const { return m_impl->device; }

int b4_DatHullRulerCUDA::numCand() const { return m_impl->r.numCand; }

void b4_DatHullRulerCUDA::clearances(const b4_cuRigidBodyData* bodies, float* out, cudaStream_t stream)
{
	Impl& m = *m_impl;
	const int c = m.r.numCand;
	if (c <= 0)
		return;
	check(cudaMemcpyAsync(m.out.p, m.far.data(), size_t(c) * sizeof(float), cudaMemcpyHostToDevice, stream),
		  "upload");
	b4_cuda::dat::hulls::nearBodies(m.r, bodies, m.flags.p, stream);
	check(cudaGetLastError(), "nearBodies");
	check(cudaMemcpyAsync(m.hostFlags.data(), m.flags.p, size_t(c) * sizeof(int), cudaMemcpyDeviceToHost, stream),
		  "read back");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
	m.hostNear.clear();
	for (int i = 0; i < c; i++)
		if (m.hostFlags[i])
			m.hostNear.push_back(i);
	const int numNear = int(m.hostNear.size());
	if (numNear)
	{
		check(cudaMemcpyAsync(m.near.p, m.hostNear.data(), size_t(numNear) * sizeof(int), cudaMemcpyHostToDevice,
							  stream),
			  "upload");
		b4_cuda::dat::hulls::satPairs(m.r, m.near.p, numNear, bodies, m.out.p, stream);
		check(cudaGetLastError(), "satPairs");
	}
	check(cudaMemcpyAsync(out, m.out.p, size_t(c) * sizeof(float), cudaMemcpyDeviceToHost, stream), "read back");
	check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}
