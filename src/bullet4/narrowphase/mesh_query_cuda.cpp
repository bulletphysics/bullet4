// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The host side of the mesh queries: the scene's primitives and BVH, the pieces and groups, their upload, and the
launches. See b4_MeshQueryCUDA.h.
*/
#include "bullet4/narrowphase/mesh_query_cuda.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>

#include "bullet4/collision/narrow_phase/quantized_bvh.h"
#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "bullet4/geometry/convex_hull_computer.h"
#include "bullet4/narrowphase/gjk/gjk_within.h"

namespace
{
//	A leaf names its primitive in 21 bits (b4_QuantizedBvh: the rest are the part id).
const int kMaxPrimitives = 1 << 21;
//	(B4_MESH_QUERY_MAX_HITS in kernels/b4_MeshQueryCUDA.cu)
const int kMaxRayHits = 64;

bool finite3(const float* p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); }

bool check(cudaError_t e, const char* what)
{
	if (e == cudaSuccess)
		return true;
	char msg[192];
	std::snprintf(msg, sizeof(msg), "b4_MeshQueryCUDA: %s: %s", what, cudaGetErrorString(e));
	b4_ReportError(B4_ERR_CUDA, msg);
	return false;
}

//	A 3x4 transform's rows, checked; identity for null.
bool poseRows(const float* pose, float4 rows[3])
{
	for (int k = 0; k < 3; k++)
	{
		if (!pose)
		{
			rows[k] = make_float4(k == 0, k == 1, k == 2, 0.f);
			continue;
		}
		const float* r = pose + 4 * k;
		if (!finite3(r) || !std::isfinite(r[3]))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: a pose must be finite");
			return false;
		}
		rows[k] = make_float4(r[0], r[1], r[2], r[3]);
	}
	return true;
}
}  // namespace

void b4_MeshQueryCUDA::Buffer::upload(const void* data, size_t bytes, cudaStream_t stream)
{
	if (bytes > size)
	{
		release();
		if (!check(cudaMalloc(&ptr, bytes), "cudaMalloc"))
			return;
		size = bytes;
	}
	if (bytes)
		check(cudaMemcpyAsync(ptr, data, bytes, cudaMemcpyHostToDevice, stream), "upload");
}

void b4_MeshQueryCUDA::Buffer::release()
{
	if (ptr)
		cudaFree(ptr);
	ptr = nullptr;
	size = 0;
}

b4_MeshQueryCUDA::b4_MeshQueryCUDA(const float* vertices, int numVertices, const int* triangles, int numTriangles)
{
	if (numVertices < 0 || numTriangles < 0 || (numTriangles && (!vertices || !triangles)))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: bad mesh");
		return;
	}
	if (numTriangles >= kMaxPrimitives)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: more than 2^21 - 1 triangles");
		return;
	}
	for (int i = 0; i < numVertices; i++)
		if (!finite3(vertices + 3 * i))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: vertices must be finite");
			return;
		}
	m_numTriangles = numTriangles;
	m_points.reserve(3 * (size_t)numTriangles);
	for (int t = 0; t < numTriangles; t++)
		for (int k = 0; k < 3; k++)
		{
			const int v = triangles[3 * t + k];
			if (v < 0 || v >= numVertices)
			{
				b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: triangle vertex index out of range");
				m_numTriangles = 0;
				m_points.clear();
				return;
			}
			m_points.push_back(make_float4(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2], 0.f));
		}
	buildBvh();
}

b4_MeshQueryCUDA::~b4_MeshQueryCUDA()
{
	Buffer* bufs[] = {&m_nodesGpu, &m_pointsGpu, &m_obstaclesGpu, &m_hullPointsGpu, &m_hullRangesGpu, &m_hullBoxesGpu,
					  &m_groupRangesGpu, &m_memberHullsGpu, &m_memberPosesGpu, &m_orderGpu, &m_hitsGpu, &m_hullGraphsGpu};
	for (Buffer* b : bufs)
		b->release();
}

int b4_MeshQueryCUDA::addObstacle(const float* points, int count, const float* pose)
{
	if (count < 1 || !points)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: an obstacle needs a point");
		return -1;
	}
	if (m_numTriangles + numObstacles() + 1 >= kMaxPrimitives)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: too many primitives");
		return -1;
	}
	float4 rows[3];
	if (!poseRows(pose, rows))
		return -1;
	const size_t start = m_points.size();
	for (int i = 0; i < count; i++)
	{
		const float* p = points + 3 * i;
		if (!finite3(p))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: points must be finite");
			m_points.resize(start);
			return -1;
		}
		float q[3];
		for (int k = 0; k < 3; k++)
			q[k] = rows[k].x * p[0] + rows[k].y * p[1] + rows[k].z * p[2] + rows[k].w;
		m_points.push_back(make_float4(q[0], q[1], q[2], 0.f));
	}
	m_obstacleRanges.push_back(make_int2((int)start, count));
	buildBvh();
	return m_numTriangles + numObstacles() - 1;
}

static bool hullGraph(const float* points, int count, b4_Array<float4>* vertices, b4_Array<int>* graph)
{
	if (count < 4)
		return false;
	b4_Array<double> coords(3 * (size_t)count);
	for (int i = 0; i < 3 * count; i++)
		coords[(size_t)i] = points[i];
	b4_ConvexHullComputer hull;
	hull.compute(coords.data(), 3 * sizeof(double), count, 0., 0.);
	const int n = hull.vertices.size();
	if (n < 4 || hull.faces.size() < 4)
		return false;
	vertices->clear();
	for (int v = 0; v < n; v++)
	{
		const b4_Vector3& h = hull.vertices[v];
		int best = 0;
		double bestSq = 1e300;
		for (int i = 0; i < count; i++)
		{
			const double dx = points[3 * i] - h[0], dy = points[3 * i + 1] - h[1], dz = points[3 * i + 2] - h[2];
			const double sq = dx * dx + dy * dy + dz * dz;
			if (sq < bestSq)
				bestSq = sq, best = i;
		}
		vertices->push_back(make_float4(points[3 * best], points[3 * best + 1], points[3 * best + 2], 0.f));
	}
	b4_Array<b4_Array<int>> neighbours;
	neighbours.resize((size_t)n);
	for (int e = 0; e < hull.edges.size(); e++)
	{
		const b4_ConvexHullComputer::Edge& edge = hull.edges[e];
		const int a = edge.getSourceVertex(), b = edge.getTargetVertex();
		if (a < 0 || a >= n || b < 0 || b >= n || a == b)
			return false;
		bool exists = false;
		for (int nb : neighbours[(size_t)a])
			if (nb == b)
			{
				exists = true;
				break;
			}
		if (!exists)
			neighbours[(size_t)a].push_back(b);
	}
	graph->assign((size_t)(6 + n + 1), 0);
	auto along = [&](int axis, float sign) {
		int best = 0;
		for (int v = 1; v < n; v++)
			if (sign * (&(*vertices)[(size_t)v].x)[axis] > sign * (&(*vertices)[(size_t)best].x)[axis])
				best = v;
		return best;
	};
	for (int k = 0; k < 6; k++)
		(*graph)[(size_t)k] = along(k / 2, k % 2 ? -1.f : 1.f);
	for (int v = 0; v < n; v++)
	{
		(*graph)[(size_t)(6 + v)] = (int)graph->size();
		for (int nb : neighbours[(size_t)v])
			graph->push_back(nb);
	}
	(*graph)[(size_t)(6 + n)] = (int)graph->size();
	b4_gjk::HullGraphA climb;
	climb.points = vertices->data();
	climb.count = n;
	climb.graph = graph->data();
	unsigned int seed = 12345u;
	auto random = [&seed]() {
		seed = seed * 1664525u + 1013904223u;
		return (float)(seed >> 8) / (float)(1u << 24) * 2.f - 1.f;
	};
	float scale = 0.f;
	for (const float4& p : *vertices)
		scale = std::max(scale, std::fabs(p.x) + std::fabs(p.y) + std::fabs(p.z));
	for (int trial = 0; trial < 200; trial++)
	{
		const b4_gjk::Vec3 d = b4_gjk::makeVec3(random(), random(), random());
		float best = -FLT_MAX;
		for (const float4& p : *vertices)
			best = std::max(best, d.x * p.x + d.y * p.y + d.z * p.z);
		const b4_gjk::Vec3 s = climb.point(climb.support(d));
		if (b4_gjk::dot(s, d) < best - 1e-5f * scale)
			return false;
	}
	return true;
}

int b4_MeshQueryCUDA::addHull(const float* points, int count)
{
	if (count < 1 || !points)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: a hull needs a point");
		return -1;
	}
	float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
	for (int i = 0; i < count; i++)
	{
		const float* p = points + 3 * i;
		if (!finite3(p))
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: points must be finite");
			return -1;
		}
		for (int k = 0; k < 3; k++)
		{
			lo[k] = std::min(lo[k], p[k]);
			hi[k] = std::max(hi[k], p[k]);
		}
	}
	b4_Array<float4> vertices;
	b4_Array<int> graph;
	int graphOffset = -1;
	if (hullGraph(points, count, &vertices, &graph))
	{
		graphOffset = (int)m_hullGraphs.size();
		m_hullGraphs.reserve(m_hullGraphs.size() + graph.size());
		for (int g : graph)
			m_hullGraphs.push_back(g);
	}
	else
	{
		vertices.clear();
		for (int i = 0; i < count; i++)
			vertices.push_back(make_float4(points[3 * i], points[3 * i + 1], points[3 * i + 2], 0.f));
	}
	m_hullRanges.push_back(make_int4((int)m_hullPoints.size(), (int)vertices.size(), graphOffset, 0));
	m_hullPoints.reserve(m_hullPoints.size() + vertices.size());
	for (const float4& v : vertices)
		m_hullPoints.push_back(v);
	m_hullBoxes.push_back(make_float4(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]), 0.f));
	float half[3];
	for (int k = 0; k < 3; k++)
		half[k] = 0.5f * (hi[k] - lo[k]) * (1.f + 1e-6f) + 1e-9f;
	m_hullBoxes.push_back(make_float4(half[0], half[1], half[2], 0.f));
	m_shapesDirty = true;
	return numHulls() - 1;
}

int b4_MeshQueryCUDA::addGroup(const int* hulls, const float* poses, int count)
{
	if (count < 0 || (count && !hulls))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: bad group");
		return -1;
	}
	b4_Array<float4> rows(3 * (size_t)count);
	for (int i = 0; i < count; i++)
	{
		if (hulls[i] < 0 || hulls[i] >= numHulls())
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA: hull index out of range");
			return -1;
		}
		if (!poseRows(poses ? poses + 12 * i : nullptr, &rows[3 * (size_t)i]))
			return -1;
	}
	m_groupRanges.push_back(make_int2((int)m_memberHulls.size(), count));
	m_memberHulls.reserve(m_memberHulls.size() + (size_t)count);
	for (int i = 0; i < count; i++)
		m_memberHulls.push_back(hulls[i]);
	m_memberPoses.reserve(m_memberPoses.size() + rows.size());
	for (const float4& r : rows)
		m_memberPoses.push_back(r);
	m_maxGroupSize = std::max(m_maxGroupSize, count);
	m_shapesDirty = true;
	return numGroups() - 1;
}

void b4_MeshQueryCUDA::buildBvh()
{
	const int numPrimitives = m_numTriangles + numObstacles();
	b4_Array<float> boxes(6 * (size_t)numPrimitives);
	float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
	for (int i = 0; i < numPrimitives; i++)
	{
		const int first = i < m_numTriangles ? 3 * i : m_obstacleRanges[(size_t)(i - m_numTriangles)].x;
		const int count = i < m_numTriangles ? 3 : m_obstacleRanges[(size_t)(i - m_numTriangles)].y;
		float* b = &boxes[6 * (size_t)i];
		b[0] = b[1] = b[2] = FLT_MAX;
		b[3] = b[4] = b[5] = -FLT_MAX;
		for (int j = first; j < first + count; j++)
		{
			const float p[3] = {m_points[(size_t)j].x, m_points[(size_t)j].y, m_points[(size_t)j].z};
			for (int k = 0; k < 3; k++)
			{
				b[k] = std::min(b[k], p[k]);
				b[3 + k] = std::max(b[3 + k], p[k]);
			}
		}
		for (int k = 0; k < 3; k++)
		{
			lo[k] = std::min(lo[k], b[k]);
			hi[k] = std::max(hi[k], b[3 + k]);
		}
	}
	m_nodes.clear();
	m_sceneDirty = true;
	if (!numPrimitives)
	{
		m_aabbMin = m_aabbMax = m_quantization = make_float4(0.f, 0.f, 0.f, 0.f);
		return;
	}
	const float extent = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2]));
	const float margin = std::max(1e-5f * extent, 1e-6f);
	b4_QuantizedBvh bvh;
	bvh.setQuantizationValues(b4_MakeVector3(lo[0], lo[1], lo[2]), b4_MakeVector3(hi[0], hi[1], hi[2]), margin);
	QuantizedNodeArray& leaves = bvh.getLeafNodeArray();
	for (int i = 0; i < numPrimitives; i++)
	{
		const float* b = &boxes[6 * (size_t)i];
		b4_QuantizedBvhNode node;
		bvh.quantize(&node.m_quantizedAabbMin[0], b4_MakeVector3(b[0], b[1], b[2]), 0);
		bvh.quantize(&node.m_quantizedAabbMax[0], b4_MakeVector3(b[3], b[4], b[5]), 1);
		node.m_escapeIndexOrTriangleIndex = i;
		leaves.push_back(node);
	}
	bvh.buildInternal();
	const QuantizedNodeArray& nodes = bvh.getQuantizedNodeArray();
	const int used = nodes[0].isLeafNode() ? 1 : nodes[0].getEscapeIndex();
	static_assert(sizeof(b4_cuMeshQueryNode) == sizeof(b4_QuantizedBvhNode), "a node is b4_QuantizedBvhNode");
	m_nodes.resize((size_t)used);
	for (int i = 0; i < used; i++)
	{
		const b4_QuantizedBvhNode& n = nodes[i];
		b4_cuMeshQueryNode& out = m_nodes[(size_t)i];
		for (int k = 0; k < 3; k++)
		{
			out.m_quantizedAabbMin[k] = n.m_quantizedAabbMin[k];
			out.m_quantizedAabbMax[k] = n.m_quantizedAabbMax[k];
		}
		out.m_escapeIndexOrTriangleIndex = n.m_escapeIndexOrTriangleIndex;
	}
	const b4_Vector3 bMin = bvh.m_bvhAabbMin, bMax = bvh.m_bvhAabbMax, q = bvh.m_bvhQuantization;
	m_aabbMin = make_float4(bMin[0], bMin[1], bMin[2], 0.f);
	m_aabbMax = make_float4(bMax[0], bMax[1], bMax[2], 0.f);
	m_quantization = make_float4(q[0], q[1], q[2], 0.f);
}

void b4_MeshQueryCUDA::upload(cudaStream_t stream)
{
	if (m_sceneDirty)
	{
		m_nodesGpu.upload(m_nodes.data(), sizeof(b4_cuMeshQueryNode) * m_nodes.size(), stream);
		m_pointsGpu.upload(m_points.data(), sizeof(float4) * m_points.size(), stream);
		m_obstaclesGpu.upload(m_obstacleRanges.data(), sizeof(int2) * m_obstacleRanges.size(), stream);
		m_sceneDirty = false;
	}
	if (m_shapesDirty)
	{
		m_hullPointsGpu.upload(m_hullPoints.data(), sizeof(float4) * m_hullPoints.size(), stream);
		m_hullRangesGpu.upload(m_hullRanges.data(), sizeof(int4) * m_hullRanges.size(), stream);
		m_hullGraphsGpu.upload(m_hullGraphs.data(), sizeof(int) * m_hullGraphs.size(), stream);
		m_hullBoxesGpu.upload(m_hullBoxes.data(), sizeof(float4) * m_hullBoxes.size(), stream);
		m_groupRangesGpu.upload(m_groupRanges.data(), sizeof(int2) * m_groupRanges.size(), stream);
		m_memberHullsGpu.upload(m_memberHulls.data(), sizeof(int) * m_memberHulls.size(), stream);
		m_memberPosesGpu.upload(m_memberPoses.data(), sizeof(float4) * m_memberPoses.size(), stream);
		b4_Array<int> order(m_memberHulls.size());
		for (size_t i = 0; i < order.size(); i++)
			order[i] = (int)i;
		m_orderGpu.upload(order.data(), sizeof(int) * order.size(), stream);
		b4_Array<int> zeros(2 * m_memberHulls.size(), 0);
		m_hitsGpu.upload(zeros.data(), sizeof(int) * zeros.size(), stream);
		m_shapesDirty = false;
	}
}

b4_cuMeshQueryScene b4_MeshQueryCUDA::scene() const
{
	b4_cuMeshQueryScene s;
	s.nodes = static_cast<const b4_cuMeshQueryNode*>(m_nodesGpu.ptr);
	s.numNodes = numNodes();
	s.numTriangles = m_numTriangles;
	s.numObstacles = numObstacles();
	s.points = static_cast<const float4*>(m_pointsGpu.ptr);
	s.obstacles = static_cast<const int2*>(m_obstaclesGpu.ptr);
	s.aabbMin = m_aabbMin;
	s.aabbMax = m_aabbMax;
	s.quantization = m_quantization;
	return s;
}

b4_cuMeshQueryShapes b4_MeshQueryCUDA::shapes() const
{
	b4_cuMeshQueryShapes s;
	s.points = static_cast<const float4*>(m_hullPointsGpu.ptr);
	s.hulls = static_cast<const int4*>(m_hullRangesGpu.ptr);
	s.graphs = static_cast<const int*>(m_hullGraphsGpu.ptr);
	s.boxes = static_cast<const float4*>(m_hullBoxesGpu.ptr);
	s.groups = static_cast<const int2*>(m_groupRangesGpu.ptr);
	s.memberHulls = static_cast<const int*>(m_memberHullsGpu.ptr);
	s.memberPoses = static_cast<const float4*>(m_memberPosesGpu.ptr);
	s.order = m_adaptiveOrder ? static_cast<const int*>(m_orderGpu.ptr) : nullptr;
	s.stats = m_adaptiveOrder ? static_cast<int*>(m_hitsGpu.ptr) : nullptr;
	s.numGroups = numGroups();
	s.maxGroupSize = m_maxGroupSize;
	return s;
}

void b4_MeshQueryCUDA::overlap(int numQueries, const int* groups, const float* poses, float margin, int* out,
								cudaStream_t stream)
{
	if (numQueries < 0 || !(margin >= 0.f) || (numQueries && (!groups || !poses || !out)))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA::overlap: bad arguments");
		return;
	}
	upload(stream);
	const b4_cuMeshQueryShapes sh = shapes();
	b4_cuda::meshQueryOverlapKernel(scene(), sh, numQueries, groups, poses, margin, out, stream);
	if (numQueries)
		b4_cuda::meshQueryOrderKernel(sh, static_cast<int*>(m_orderGpu.ptr), stream);
}

void b4_MeshQueryCUDA::distance(int numQueries, const int* groups, const float* poses, float maxDistance, float* out,
								 cudaStream_t stream)
{
	if (numQueries < 0 || !(maxDistance >= 0.f) || (numQueries && (!groups || !poses || !out)))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA::distance: bad arguments");
		return;
	}
	upload(stream);
	const b4_cuMeshQueryShapes sh = shapes();
	b4_cuda::meshQueryDistanceKernel(scene(), sh, numQueries, groups, poses, maxDistance, out, stream);
	if (numQueries)
		b4_cuda::meshQueryOrderKernel(sh, static_cast<int*>(m_orderGpu.ptr), stream);
}

void b4_MeshQueryCUDA::raycast(int numRays, const float* origins, const float* directions, const float* maxDistances,
								float maxDistance, int maxHits, float mergeDistance, float* distances, int* triangles,
								int* counts, float* normals, float* points, cudaStream_t stream)
{
	if (numRays < 0 || maxHits < 1 || maxHits > kMaxRayHits || !(mergeDistance >= 0.f) ||
		(numRays && (!origins || !directions || !distances || !triangles)))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "b4_MeshQueryCUDA::raycast: bad arguments");
		return;
	}
	upload(stream);
	b4_cuda::meshQueryRaycastKernel(scene(), numRays, origins, directions, maxDistances, maxDistance, maxHits,
									 mergeDistance, distances, triangles, counts, normals, points, stream);
}

int b4_MeshQueryCUDA::maxRayHits() { return kMaxRayHits; }

size_t b4_MeshQueryCUDA::deviceBytes() const
{
	size_t n = 0;
	const Buffer* bufs[] = {&m_nodesGpu, &m_pointsGpu, &m_obstaclesGpu, &m_hullPointsGpu, &m_hullRangesGpu, &m_hullBoxesGpu,
							&m_groupRangesGpu, &m_memberHullsGpu, &m_memberPosesGpu, &m_orderGpu, &m_hitsGpu, &m_hullGraphsGpu};
	for (const Buffer* b : bufs)
		n += b->size;
	return n;
}
