// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Overlap, distance and ray queries against a static scene (a triangle mesh and convex obstacles) under one quantized
BVH. See b4_MeshQueryCUDA.h.
*/
#include "mesh_query_cuda.h"
#include "ray_triangle_cuda.h"
#include "bullet4/narrowphase/gjk/gjk_within.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
using b4_gjk::Vec3;
using b4_gjk::makeVec3;
using b4_gjk::dot;
using b4_gjk::cross;

#define B4_MESH_QUERY_BLOCK 128

__device__ __forceinline__ Vec3 xyz(float4 v) { return makeVec3(v.x, v.y, v.z); }
__device__ __forceinline__ Vec3 absolute(Vec3 v) { return makeVec3(fabsf(v.x), fabsf(v.y), fabsf(v.z)); }

//	A piece's frame in the scene's: rows r0, r1, r2 of the rotation, and the translation.
struct Frame
{
	Vec3 r0, r1, r2;
	Vec3 t;
};

//	A point of the scene's frame in the piece's (R^T (p - t)).
__device__ __forceinline__ Vec3 intoPiece(const Frame& f, Vec3 p)
{
	const Vec3 d = p - f.t;
	return d.x * f.r0 + d.y * f.r1 + d.z * f.r2;
}

//	Query q's pose (4x4 row-major) times member m's (3x4 rows): the piece in the scene.
__device__ Frame pieceFrame(const float* pose, const float4* member)
{
	float4 q[3];
	for (int k = 0; k < 3; k++) q[k] = make_float4(pose[4 * k], pose[4 * k + 1], pose[4 * k + 2], pose[4 * k + 3]);
	const float4 m0 = member[0], m1 = member[1], m2 = member[2];
	Vec3 rows[3];
	float t[3];
	for (int k = 0; k < 3; k++)
	{
		rows[k] = q[k].x * xyz(m0) + q[k].y * xyz(m1) + q[k].z * xyz(m2);
		t[k] = q[k].x * m0.w + q[k].y * m1.w + q[k].z * m2.w + q[k].w;
	}
	Frame f;
	f.r0 = rows[0];
	f.r1 = rows[1];
	f.r2 = rows[2];
	f.t = makeVec3(t[0], t[1], t[2]);
	return f;
}

// --- the BVH -------------------------------------------------------------------------------------------------------

//	A node as one 16-byte load: its quantized corners and its escape or primitive index.
struct Node
{
	unsigned int lo[3], hi[3];
	int index;	//	>= 0: a leaf, the primitive's index in the low 21 bits; < 0: minus the subtree's size
};

__device__ __forceinline__ Node loadNode(const b4_cuMeshQueryNode* nodes, int i)
{
	const int4 raw = reinterpret_cast<const int4*>(nodes)[i];
	Node n;
	n.lo[0] = (unsigned int)raw.x & 0xffffu;
	n.lo[1] = (unsigned int)raw.x >> 16;
	n.lo[2] = (unsigned int)raw.y & 0xffffu;
	n.hi[0] = (unsigned int)raw.y >> 16;
	n.hi[1] = (unsigned int)raw.z & 0xffffu;
	n.hi[2] = (unsigned int)raw.z >> 16;
	n.index = raw.w;
	return n;
}

__device__ __forceinline__ int leafPrimitive(const Node& n) { return n.index & ((1 << 21) - 1); }

//	A point quantized outwards (Bullet's quantizeWithClamp).
__device__ __forceinline__ void quantize(const b4_cuMeshQueryScene& s, Vec3 p, bool isMax, unsigned int out[3])
{
	const float v[3] = {(fminf(fmaxf(p.x, s.aabbMin.x), s.aabbMax.x) - s.aabbMin.x) * s.quantization.x,
						(fminf(fmaxf(p.y, s.aabbMin.y), s.aabbMax.y) - s.aabbMin.y) * s.quantization.y,
						(fminf(fmaxf(p.z, s.aabbMin.z), s.aabbMax.z) - s.aabbMin.z) * s.quantization.z};
	for (int i = 0; i < 3; i++)
		out[i] = isMax ? ((unsigned int)(unsigned short)(v[i] + 1.f) | 1u) : ((unsigned int)(unsigned short)v[i] & 0xfffeu);
}

__device__ __forceinline__ bool quantizedOverlap(const Node& n, const unsigned int lo[3], const unsigned int hi[3])
{
	return !(lo[0] > n.hi[0] || hi[0] < n.lo[0] || lo[1] > n.hi[1] || hi[1] < n.lo[1] || lo[2] > n.hi[2] ||
			 hi[2] < n.lo[2]);
}

//	A node's box in the scene's frame, as its centre and half extents.
__device__ __forceinline__ void nodeBox(const b4_cuMeshQueryScene& s, const Node& n, Vec3* centre, Vec3* half)
{
	const Vec3 lo = makeVec3(n.lo[0] / s.quantization.x, n.lo[1] / s.quantization.y, n.lo[2] / s.quantization.z);
	const Vec3 hi = makeVec3(n.hi[0] / s.quantization.x, n.hi[1] / s.quantization.y, n.hi[2] / s.quantization.z);
	*centre = xyz(s.aabbMin) + 0.5f * (lo + hi);
	*half = 0.5f * (hi - lo);
}

// --- a piece against a primitive ----------------------------------------------------------------------------------

//	Separating axes of a triangle (in the box's frame) and a box (centre c, half extents e), Akenine-Moeller's 13: the
//	box's three, the triangle's normal and the nine cross products of their edges. True when none separates.
__device__ bool triangleBoxOverlap(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 c, Vec3 e)
{
	const Vec3 v0 = p0 - c, v1 = p1 - c, v2 = p2 - c;
	if (fminf(v0.x, fminf(v1.x, v2.x)) > e.x || fmaxf(v0.x, fmaxf(v1.x, v2.x)) < -e.x) return false;
	if (fminf(v0.y, fminf(v1.y, v2.y)) > e.y || fmaxf(v0.y, fmaxf(v1.y, v2.y)) < -e.y) return false;
	if (fminf(v0.z, fminf(v1.z, v2.z)) > e.z || fmaxf(v0.z, fmaxf(v1.z, v2.z)) < -e.z) return false;
	const Vec3 f[3] = {v1 - v0, v2 - v1, v0 - v2};
	const Vec3 n = cross(f[0], f[1]);
	if (fabsf(dot(n, v0)) > dot(e, absolute(n))) return false;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
		{
			//	axis = (box axis i) x f[j]
			const Vec3 u = i == 0 ? makeVec3(1.f, 0.f, 0.f) : (i == 1 ? makeVec3(0.f, 1.f, 0.f) : makeVec3(0.f, 0.f, 1.f));
			const Vec3 a = cross(u, f[j]);
			const float d0 = dot(a, v0), d1 = dot(a, v1), d2 = dot(a, v2);
			const float r = dot(e, absolute(a));
			if (fminf(d0, fminf(d1, d2)) > r || fmaxf(d0, fmaxf(d1, d2)) < -r) return false;
		}
	return true;
}

enum Mode
{
	OVERLAP = 0,
	DISTANCE = 1,
};

//	What a piece's run of a query cost (GJK calls, and one for the run) and whether it decided the query (touching, or
//	for distances at 0), added to the piece's counts (stats[0] decided, stats[1] cost) when the run ends.
struct Tally
{
	int* stats;
	int work = 1;
	bool hit = false;
	__device__ explicit Tally(int* s) : stats(s) {}
	__device__ ~Tally()
	{
		if (!stats) return;
		if (hit) atomicAdd(stats, 1);
		atomicAdd(stats + 1, work);
	}
};

//	Whether another piece has decided the query (overlap: found it touching; distance: found it at 0); for distances,
//	the limit lowered to the query's best so far.
template <int M>
__device__ __forceinline__ bool decided(volatile int* flags, volatile float* best, int query, float touch, float* limit,
										float* reach)
{
	if (M == OVERLAP) return flags[query] != 0;
	*limit = fminf(*limit, best[query]);
	*reach = fmaxf(*limit, touch);
	return !(*limit > 0.f);
}

//	One piece of one query against the scene. Overlap: out is the queries' int flags; distance: their floats.
//
//	GJK's distances below about a millionth of the piece's size (`touch`, the float resolution of its coordinates)
//	count as touching: GJK can end a hair short of the origin in a symmetric deep overlap (a cube centred in a cube) and
//	report a distance of 1e-9 m. So within `margin` means within margin + touch, and a distance that small is
//	reported as 0.
template <int M>
__device__ void pieceQuery(const b4_cuMeshQueryScene& s, const b4_cuMeshQueryShapes& sh, int query, int member,
						   const float* pose, float margin, void* out)
{
	volatile int* flags = static_cast<volatile int*>(out);
	volatile float* best = static_cast<volatile float*>(out);
	float limit = M == OVERLAP ? margin : best[query];	//	distance: the query's best so far
	if (M == OVERLAP ? flags[query] != 0 : !(limit > 0.f)) return;

	const int hull = sh.memberHulls[member];
	const int4 range = sh.hulls[hull];
	b4_gjk::HullGraphA piece;
	piece.points = sh.points + range.x;
	piece.count = range.y;
	piece.graph = range.z >= 0 ? sh.graphs + range.z : nullptr;
	const Vec3 boxCentre = xyz(sh.boxes[2 * hull]), boxHalf = xyz(sh.boxes[2 * hull + 1]);
	const Frame f = pieceFrame(pose, sh.memberPoses + 3 * member);
	const float touch = 1e-6f * (b4_gjk::length(boxCentre) + b4_gjk::length(boxHalf));
	//	how far from the piece anything still counts
	float reach = M == OVERLAP ? margin + touch : fmaxf(limit, touch);
	//	(every eighth query is counted, for the order of the pieces)
	Tally tally(sh.stats && (query & 7) == 0 ? sh.stats + 2 * member : nullptr);

	//	The piece's box in the scene's frame (as a box around the rotated one), grown by the limit, quantized.
	const Vec3 centre = makeVec3(dot(f.r0, boxCentre), dot(f.r1, boxCentre), dot(f.r2, boxCentre)) + f.t;
	const Vec3 half = makeVec3(dot(absolute(f.r0), boxHalf), dot(absolute(f.r1), boxHalf), dot(absolute(f.r2), boxHalf)) +
					  makeVec3(reach, reach, reach);
	const Vec3 lo = centre - half, hi = centre + half;
	if (lo.x > s.aabbMax.x || hi.x < s.aabbMin.x || lo.y > s.aabbMax.y || hi.y < s.aabbMin.y || lo.z > s.aabbMax.z ||
		hi.z < s.aabbMin.z)
		return;
	unsigned int qLo[3], qHi[3];
	quantize(s, lo, false, qLo);
	quantize(s, hi, true, qHi);
	//	|R| columns, for boxes of the scene carried into the piece's frame
	const Vec3 a0 = absolute(makeVec3(f.r0.x, f.r1.x, f.r2.x));
	const Vec3 a1 = absolute(makeVec3(f.r0.y, f.r1.y, f.r2.y));
	const Vec3 a2 = absolute(makeVec3(f.r0.z, f.r1.z, f.r2.z));
	for (int i = 0; i < s.numNodes;)
	{
		const Node node = loadNode(s.nodes, i);
		const bool leaf = node.index >= 0;
		bool overlap = quantizedOverlap(node, qLo, qHi);
		if (overlap && (!leaf || leafPrimitive(node) >= s.numTriangles))
		{
			//	the node's box in the piece's frame against the piece's box
			Vec3 c, h;
			nodeBox(s, node, &c, &h);
			const Vec3 cl = intoPiece(f, c);
			const Vec3 hl = makeVec3(dot(a0, h), dot(a1, h), dot(a2, h));
			overlap = fabsf(cl.x - boxCentre.x) <= hl.x + boxHalf.x + reach &&
					  fabsf(cl.y - boxCentre.y) <= hl.y + boxHalf.y + reach &&
					  fabsf(cl.z - boxCentre.z) <= hl.z + boxHalf.z + reach;
		}
		if (overlap && leaf)
		{
			const int primitive = leafPrimitive(node);
			b4_gjk::WithinResult r;
			bool tested = false;
			if (primitive < s.numTriangles)
			{
				b4_gjk::TriangleInA tri;
				tri.p0 = intoPiece(f, xyz(s.points[3 * primitive]));
				tri.p1 = intoPiece(f, xyz(s.points[3 * primitive + 1]));
				tri.p2 = intoPiece(f, xyz(s.points[3 * primitive + 2]));
				if (triangleBoxOverlap(tri.p0, tri.p1, tri.p2, boxCentre, boxHalf + makeVec3(reach, reach, reach)))
				{
					//	(another piece may have decided the query meanwhile)
					if (decided<M>(flags, best, query, touch, &limit, &reach)) return;
					r = b4_gjk::within(piece, tri, reach);
					tested = true;
					tally.work++;
				}
			}
			else
			{
				const int2 o = s.obstacles[primitive - s.numTriangles];
				if (decided<M>(flags, best, query, touch, &limit, &reach)) return;
				//	the obstacle in the piece's frame: R^T p - R^T t
				b4_gjk::Mat3 intoA;
				intoA.cx = f.r0;
				intoA.cy = f.r1;
				intoA.cz = f.r2;
				const Vec3 intoAt = -(f.t.x * f.r0 + f.t.y * f.r1 + f.t.z * f.r2);
				r = b4_gjk::within(piece, b4_gjk::CloudInA(s.points + o.x, o.y, intoA, intoAt), reach);
				tested = true;
				tally.work++;
			}
			if (tested && r.within)
			{
				const float d = r.distance <= touch ? 0.f : r.distance;
				tally.hit = tally.hit || M == OVERLAP || d == 0.f;	//	(it decided the query)
				if (M == OVERLAP)
				{
					flags[query] = 1;
					return;
				}
				atomicMin(reinterpret_cast<int*>(out) + query, __float_as_int(d));
				limit = fminf(limit, d);
				if (!(limit > 0.f)) return;
				reach = fmaxf(limit, touch);
			}
		}
		i += (overlap || leaf) ? 1 : -node.index;
	}
}

//	A thread per (piece, query): every query's first piece, then every query's second, ... With many queries, the
//	first pieces' blocks mostly finish before the later pieces' start, and those find their queries decided; with
//	few, a query's pieces run at once. (A thread trying several pieces in turn was no faster with many queries, and
//	slower with few.) Three blocks to an SM: left to itself nvcc takes 174 registers, two blocks, and the queries run at
//	a third of the speed (RTX 5090; 168 registers with 16 bytes spilled, or 96 with 352, are equally fast).
template <int M>
__global__ void __launch_bounds__(B4_MESH_QUERY_BLOCK, 3) meshQueryKernelImpl(b4_cuMeshQueryScene scene, b4_cuMeshQueryShapes shapes, int numQueries,
									const int* groups, const float* poses, float margin, void* out)
{
	const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= (long long)numQueries * shapes.maxGroupSize) return;
	const int slot = (int)(t / numQueries);
	const int query = (int)(t - (long long)slot * numQueries);
	const int g = groups[query];
	if (g < 0 || g >= shapes.numGroups) return;
	const int2 members = shapes.groups[g];
	if (slot >= members.y) return;
	pieceQuery<M>(scene, shapes, query, shapes.order ? shapes.order[members.x + slot] : members.x + slot,
				  poses + 16 * (long long)query, margin, out);
}

//	A thread per group: its members ordered for the next call, most touching found per cost first ((touching + 1) /
//	(cost + 1): the order that finds the first touching piece soonest, for pieces that touch independently, and a
//	piece not yet run comes early, so that it is measured), ties by index. The counts are halved when they grow large.
__global__ void meshQueryOrderKernelImpl(b4_cuMeshQueryShapes shapes, int* order)
{
	const int g = blockIdx.x * blockDim.x + threadIdx.x;
	if (g >= shapes.numGroups) return;
	const int2 members = shapes.groups[g];
	int* o = order + members.x;
	int* stats = shapes.stats;
	bool halve = false;
	for (int i = 0; i < members.y; i++) halve = halve || stats[2 * (members.x + i) + 1] > (1 << 30);
	if (halve)
		for (int i = 0; i < 2 * members.y; i++) stats[2 * members.x + i] >>= 1;
	for (int i = 0; i < members.y; i++)
	{
		const int m = members.x + i;
		const float rate = (stats[2 * m] + 1.f) / (stats[2 * m + 1] + 1.f);
		int k = i;
		for (; k > 0 && (stats[2 * o[k - 1]] + 1.f) / (stats[2 * o[k - 1] + 1] + 1.f) < rate; k--) o[k] = o[k - 1];
		o[k] = m;
	}
}

__global__ void meshQueryFillKernelImpl(int n, float value, float* out)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = value;
}

// --- rays ------------------------------------------------------------------------------------------------------------

#define B4_MESH_QUERY_MAX_HITS 64

//	Capacity: how many hits a thread can keep (1 for first hits: no arrays to hold).
template <int Capacity>
__global__ void meshQueryRaycastKernelImpl(b4_cuMeshQueryScene s, int numRays, const float* origins,
										   const float* directions, const float* maxDistances, float maxDistance,
										   int maxHits, float mergeDistance, float* distances, int* triangles,
										   int* counts, float* normals, float* points)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numRays) return;
	const Vec3 origin = makeVec3(origins[3 * i], origins[3 * i + 1], origins[3 * i + 2]);
	Vec3 direction = makeVec3(directions[3 * i], directions[3 * i + 1], directions[3 * i + 2]);
	const float length = b4_gjk::length(direction);
	float reach = maxDistances ? maxDistances[i] : maxDistance;
	float hitT[Capacity];
	int hitTriangle[Capacity];
	int found = 0, kept = 0;
	if (length > 0.f && s.numNodes > 0 && reach >= 0.f)
	{
		direction = direction / length;
		const raytri::Ray ray = raytri::prepareRay(origin, direction);
		raytri::rayWalk(s.nodes, xyz(s.aabbMin), xyz(s.quantization), origin, direction, reach,
						[&](int primitive, float* reachNow) {
							if (primitive >= s.numTriangles) return;  //	(obstacles: not for rays)
							const float t = raytri::rayTriangle(ray, xyz(s.points[3 * primitive]),
																xyz(s.points[3 * primitive + 1]),
																xyz(s.points[3 * primitive + 2]));
							if (!(t >= 0.f && t <= *reachNow)) return;
							bool merged = false;
							for (int k = 0; k < kept; k++) merged = merged || fabsf(hitT[k] - t) <= mergeDistance;
							if (mergeDistance > 0.f && merged) return;
							found++;
							//	insert among the kept, nearest first
							int k = kept < maxHits ? kept++ : maxHits;
							for (; k > 0 && hitT[k - 1] > t; k--)
								if (k < maxHits)
								{
									hitT[k] = hitT[k - 1];
									hitTriangle[k] = hitTriangle[k - 1];
								}
							if (k < maxHits)
							{
								hitT[k] = t;
								hitTriangle[k] = primitive;
							}
							//	nothing farther can be kept (unless all hits are to be counted)
							if (kept == maxHits && !counts) *reachNow = hitT[maxHits - 1];
						});
	}
	for (int k = 0; k < maxHits; k++)
	{
		const long long h = (long long)maxHits * i + k;
		distances[h] = k < kept ? hitT[k] : INFINITY;
		triangles[h] = k < kept ? hitTriangle[k] : -1;
		if (normals)
		{
			Vec3 n = makeVec3(0.f, 0.f, 0.f);
			if (k < kept)
			{
				const Vec3 p0 = xyz(s.points[3 * hitTriangle[k]]);
				n = cross(xyz(s.points[3 * hitTriangle[k] + 1]) - p0, xyz(s.points[3 * hitTriangle[k] + 2]) - p0);
				const float l = b4_gjk::length(n);
				n = l > 0.f ? n / l : makeVec3(0.f, 0.f, 0.f);
			}
			normals[3 * h] = n.x, normals[3 * h + 1] = n.y, normals[3 * h + 2] = n.z;
		}
		if (points)
		{
			const Vec3 p = k < kept ? origin + hitT[k] * direction : makeVec3(NAN, NAN, NAN);
			points[3 * h] = p.x, points[3 * h + 1] = p.y, points[3 * h + 2] = p.z;
		}
	}
	if (counts) counts[i] = found;
}
}  // namespace

void meshQueryOverlapKernel(const b4_cuMeshQueryScene& scene, const b4_cuMeshQueryShapes& shapes, int numQueries,
							const int* groups, const float* poses, float margin, int* out, cudaStream_t stream)
{
	if (numQueries <= 0) return;
	cudaMemsetAsync(out, 0, sizeof(int) * (size_t)numQueries, stream);
	const long long n = (long long)numQueries * shapes.maxGroupSize;
	if (n <= 0 || scene.numNodes <= 0) return;
	B4_LAUNCH(meshQueryKernelImpl<OVERLAP>, (int)((n + B4_MESH_QUERY_BLOCK - 1) / B4_MESH_QUERY_BLOCK), B4_MESH_QUERY_BLOCK,
			   0, stream)(scene, shapes, numQueries, groups, poses, margin, (void*)out);
}

void meshQueryDistanceKernel(const b4_cuMeshQueryScene& scene, const b4_cuMeshQueryShapes& shapes, int numQueries,
							 const int* groups, const float* poses, float maxDistance, float* out, cudaStream_t stream)
{
	if (numQueries <= 0) return;
	B4_LAUNCH(meshQueryFillKernelImpl, (numQueries + B4_MESH_QUERY_BLOCK - 1) / B4_MESH_QUERY_BLOCK, B4_MESH_QUERY_BLOCK, 0,
			   stream)(numQueries, maxDistance, out);
	const long long n = (long long)numQueries * shapes.maxGroupSize;
	if (n <= 0 || scene.numNodes <= 0 || !(maxDistance > 0.f)) return;
	B4_LAUNCH(meshQueryKernelImpl<DISTANCE>, (int)((n + B4_MESH_QUERY_BLOCK - 1) / B4_MESH_QUERY_BLOCK), B4_MESH_QUERY_BLOCK,
			   0, stream)(scene, shapes, numQueries, groups, poses, 0.f, (void*)out);
}

void meshQueryOrderKernel(const b4_cuMeshQueryShapes& shapes, int* order, cudaStream_t stream)
{
	if (shapes.numGroups <= 0 || !shapes.stats) return;
	B4_LAUNCH(meshQueryOrderKernelImpl, (shapes.numGroups + 63) / 64, 64, 0, stream)(shapes, order);
}

void meshQueryRaycastKernel(const b4_cuMeshQueryScene& scene, int numRays, const float* origins,
							const float* directions, const float* maxDistances, float maxDistance, int maxHits,
							float mergeDistance, float* distances, int* triangles, int* counts, float* normals,
							float* points, cudaStream_t stream)
{
	if (numRays <= 0) return;
	if (maxHits < 1) maxHits = 1;
	if (maxHits > B4_MESH_QUERY_MAX_HITS) maxHits = B4_MESH_QUERY_MAX_HITS;
	const int blocks = (numRays + B4_MESH_QUERY_BLOCK - 1) / B4_MESH_QUERY_BLOCK;
	if (maxHits == 1)
		B4_LAUNCH(meshQueryRaycastKernelImpl<1>, blocks, B4_MESH_QUERY_BLOCK, 0, stream)(
			scene, numRays, origins, directions, maxDistances, maxDistance, maxHits, mergeDistance, distances, triangles,
			counts, normals, points);
	else
		B4_LAUNCH(meshQueryRaycastKernelImpl<B4_MESH_QUERY_MAX_HITS>, blocks, B4_MESH_QUERY_BLOCK, 0, stream)(
			scene, numRays, origins, directions, maxDistances, maxDistance, maxHits, mergeDistance, distances, triangles,
			counts, normals, points);
}

}  // namespace b4_cuda
