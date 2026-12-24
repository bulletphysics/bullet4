// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The edge axes of the separating axis test between two convex hulls, pruned on the Gauss map as Box3D does
(box3d/src/convex_manifold_wide.inl, b3ComputeSeparatingAxis; Dirk Gregorius, "The Separating Axis Test between
Convex Polyhedra", GDC 2013).

An edge pair can only be the axis of least overlap when its two edges form a face of the Minkowski difference
A - B. On the Gauss map (the unit sphere of directions) an edge of a hull is the arc between the normals of its two
faces; the pair forms such a face when A's arc crosses the arc of B's negated normals. That test costs a few dot
products, and the pairs that pass it give their axis and their separation from one point on each edge, without
projecting the hulls. So the test needs no cap on the number of edge pairs and finds the exact axis, where testing
every pair of edge directions projects both hulls per pair (and Bullet 4 used to give up past 1,024 pairs, falling
back to 162 fixed directions).

The edges come from the hull's faces at registration (b4_GpuNarrowPhaseCUDA): after a hull's unique edge directions
in the unique-edge array, at m_gaussEdgeOffset, a header whose x is the hull's edge count (and y is 1 with
B4_SAT_GAUSS_MAP=2, which takes the Gauss map for every pair whatever it costs), then B4_SAT_EDGE_RECORD
float4s per edge, in the hull's frame: (n0, v0.x), (n1, v0.y), (n1 x n0, v0.z), (v1, 0) - the normals n0, n1 of its
two faces, their cross product (the edge's direction on the Gauss map) and its ends v0, v1. Kept whole rather than
as indices into the faces and vertices, so the inner loop reads three contiguous float4s with no dependent loads
(as Box3D's per-query edge arrays). m_gaussEdgeOffset < 0: no records (a hull whose faces do not close into a
2-manifold, records that would not fit the unique-edge capacity, or B4_SAT_GAUSS_MAP=0): the caller tests every
pair of unique edge directions instead.

The arc test is written with explicit cross products of the face normals (Gregorius' IsMinkowskiFace), so it does
not depend on how an edge's ends or faces are ordered; Box3D folds the same products into its half-edge order.
Box3D's choices otherwise: an edge pair whose edges are within B4_SAT_PARALLEL_EDGE_TOL (a sine, relative to the
edges' lengths, so the same at any scale) of parallel is skipped - its axis is ill-defined, and the faces beside
the edges cover it - and the axis is the point where the arcs cross (a lerp between B's two negated normals), which
points out of A by construction.
*/
#ifndef B4_SAT_GAUSS_MAP_H
#define B4_SAT_GAUSS_MAP_H

#include "bullet4/shared/quat.h"
#include "bullet4/shared/convex_polyhedron_data.h"

//	Box3D's B3_PARALLEL_EDGE_TOL: the sine below which two edges count as parallel
#define B4_SAT_PARALLEL_EDGE_TOL 0.005f
//	float4s per edge record
#define B4_SAT_EDGE_RECORD 4
//	What an edge pair's arc test costs in vertex projections, for b4_cuGaussMapPreferred: it reads three float4s and
//	takes up to four dot products where a projection reads one and takes one. Measured on the Jolt samples'
//	16-sided cylinders (48 edges, 9 unique directions, 32 vertices): 2,304 edge pairs ran 1.9x slower than 5,184
//	projections, about 4.3 projections a pair; 6 leaves the near-even pairs on the projections.
#define B4_SAT_GAUSS_PAIR_COST 6.f

//	A hull's edge records (see above), or -1 when it has none. (Hull: b4_cuConvexPolyhedronData or its layout twin
//	narrowphase::ConvexPolyhedronCL.)
template <typename Hull>
B4_CUDA_DEV int b4_cuGaussEdgeCount(const Hull* hull, const b4_cuFloat4* uniqueEdges)
{
	return hull->m_gaussEdgeOffset < 0 ? -1 : (int)uniqueEdges[hull->m_gaussEdgeOffset].x;
}

B4_CUDA_DEV b4_cuFloat4 b4_cuGaussDirection(b4_cuFloat4 v) { return b4_cuMakeFloat4(v.x, v.y, v.z, 0.f); }

//	Whether a hull pair's edge axes are cheaper by the Gauss map than by every pair of unique edge directions (each
//	projecting both hulls). Both are exact; the Gauss map tests edgesA x edgesB edge pairs, the other projects
//	verticesA + verticesB per direction pair. Hulls with many parallel edges (boxes, prisms, cylinders) have few
//	unique directions and stay with the projections; rounded or detailed hulls take the Gauss map.
template <typename Hull>
B4_CUDA_DEV bool b4_cuGaussMapPreferred(const Hull* hullA, const Hull* hullB, const b4_cuFloat4* uniqueEdges)
{
	if (hullA->m_gaussEdgeOffset < 0 || hullB->m_gaussEdgeOffset < 0)
		return false;
	const b4_cuFloat4 headerA = uniqueEdges[hullA->m_gaussEdgeOffset], headerB = uniqueEdges[hullB->m_gaussEdgeOffset];
	if (headerA.y != 0.f && headerB.y != 0.f)
		return true;  //	B4_SAT_GAUSS_MAP=2
	const float edgePairs = headerA.x * headerB.x;
	const float projections = (float)hullA->m_numUniqueEdges * (float)hullB->m_numUniqueEdges *
							  (float)(hullA->m_numVertices + hullB->m_numVertices);
	return B4_SAT_GAUSS_PAIR_COST * edgePairs < projections;
}

//	B's edge (as b4_cuGaussMapEdgeAxes holds it: c, d its negated face normals, dxc = d x c, pointB a point on it, in
//	A's frame) against A's edge record ea: false when their arcs do not cross on the Gauss map (Gregorius'
//	IsMinkowskiFace: c and d on either side of a-b's plane, a and b on either side of c-d's, on the same hemisphere)
//	or the edges are within B4_SAT_PARALLEL_EDGE_TOL of parallel; else their unit axis n (A's frame, out of A) and the
//	separation along it.
B4_CUDA_DEV bool b4_cuGaussArcs(b4_cuFloat4 c, b4_cuFloat4 d, b4_cuFloat4 dxc, b4_cuFloat4 pointB,
								const b4_cuFloat4* ea, b4_cuFloat4* n, float* separation)
{
	const b4_cuFloat4 bxa = b4_cuGaussDirection(ea[2]);
	const float cba = b4_cuDot3F4(c, bxa), dba = b4_cuDot3F4(d, bxa);
	if (cba * dba >= 0.f)
		return false;
	const b4_cuFloat4 a = b4_cuGaussDirection(ea[0]), b = b4_cuGaussDirection(ea[1]);
	const float adc = b4_cuDot3F4(a, dxc), bdc = b4_cuDot3F4(b, dxc);
	if (adc * bdc >= 0.f || cba * bdc <= 0.f)
		return false;
	//	Nearly parallel edges: c and d both nearly perpendicular to A's edge direction (bxa)
	const float tol2 = B4_SAT_PARALLEL_EDGE_TOL * B4_SAT_PARALLEL_EDGE_TOL;
	const float maxCD = cba * cba > dba * dba ? cba * cba : dba * dba;
	if (maxCD <= tol2 * b4_cuDot3F4(bxa, bxa))
		return false;
	//	The axis: where the arcs cross, on c-d (a lerp of the two normals, then unit length)
	const float t = cba / (cba - dba);
	b4_cuFloat4 axis = c + (d - c) * t;
	const float len2 = b4_cuDot3F4(axis, axis);
	if (!(len2 > 0.f))
		return false;
	axis = axis * (1.f / sqrtf(len2));
	*n = axis;
	*separation = b4_cuDot3F4(axis, pointB - b4_cuMakeFloat4(ea[0].w, ea[1].w, ea[2].w, 0.f));
	return true;
}

//	B's edge record eb in A's frame (ornBA, posBA: B's pose in A's frame), as b4_cuGaussArcs takes it
B4_CUDA_DEV void b4_cuGaussEdgeInA(const b4_cuFloat4* eb, b4_cuQuat ornBA, b4_cuFloat4 posBA, b4_cuFloat4* c,
								   b4_cuFloat4* d, b4_cuFloat4* dxc, b4_cuFloat4* pointB)
{
	*c = -b4_cuQuatRotate(ornBA, b4_cuGaussDirection(eb[0]));
	*d = -b4_cuQuatRotate(ornBA, b4_cuGaussDirection(eb[1]));
	*pointB = b4_cuQuatRotate(ornBA, b4_cuMakeFloat4(eb[0].w, eb[1].w, eb[2].w, 0.f)) + posBA;
	*dxc = b4_cuCross3(*d, *c);
}

//	The edge axes of hulls A and B (both with edge records), at the given poses: false when an edge pair separates
//	them by more than margin; otherwise *dmin (the least overlap found so far, the face axes' included) and *sep
//	(its unit axis, world, from A towards B) take an edge pair's when it overlaps less. first, stride: B's edges
//	first, first + stride, ... only (a lane's share when a warp splits the pair; the caller combines the lanes).
//	edgePair (optional): the edge records (A's, B's) of the separating pair when it returns false, else of the pair
//	that took *dmin (left as they were when none did); *pairSeparation (optional): that pair's separation.
template <typename Hull>
B4_CUDA_DEV bool b4_cuGaussMapEdgeAxes(const Hull* hullA, const Hull* hullB, b4_cuFloat4 posA, b4_cuQuat ornA,
									   b4_cuFloat4 posB, b4_cuQuat ornB, const b4_cuFloat4* uniqueEdges,
									   b4_cuFloat4* sep, float* dmin, float margin, int first = 0, int stride = 1,
									   int* edgePair = nullptr, float* pairSeparation = nullptr)
{
	const int numA = b4_cuGaussEdgeCount(hullA, uniqueEdges), numB = b4_cuGaussEdgeCount(hullB, uniqueEdges);
	const b4_cuFloat4* edgesA = uniqueEdges + hullA->m_gaussEdgeOffset + 1;
	const b4_cuFloat4* edgesB = uniqueEdges + hullB->m_gaussEdgeOffset + 1;
	//	B in A's frame
	const b4_cuQuat invA = b4_cuQuatInvert(ornA);
	const b4_cuQuat ornBA = b4_cuQuatMul(invA, ornB);
	const b4_cuFloat4 posBA = b4_cuQuatRotate(invA, b4_cuGaussDirection(posB - posA));
	float best = -1e30f;  //	the largest separation of an edge pair (minus its overlap)
	int bestA = -1, bestB = -1;
	b4_cuFloat4 bestNormal = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
	for (int j = first; j < numB; j += stride)
	{
		b4_cuFloat4 c, d, dxc, pointB;
		b4_cuGaussEdgeInA(edgesB + j * B4_SAT_EDGE_RECORD, ornBA, posBA, &c, &d, &dxc, &pointB);
		for (int i = 0; i < numA; ++i)
		{
			b4_cuFloat4 n;
			float separation;
			if (!b4_cuGaussArcs(c, d, dxc, pointB, edgesA + i * B4_SAT_EDGE_RECORD, &n, &separation))
				continue;
			if (separation > best)
			{
				best = separation;
				bestNormal = n;
				bestA = i;
				bestB = j;
				if (separation > margin)
				{
					//	(apart along this axis: no contact)
					if (edgePair)
					{
						edgePair[0] = i;
						edgePair[1] = j;
					}
					if (pairSeparation)
						*pairSeparation = separation;
					*sep = b4_cuQuatRotate(ornA, n);
					return false;
				}
			}
		}
	}
	if (best > -1e30f && -best < *dmin)
	{
		*dmin = -best;
		*sep = b4_cuQuatRotate(ornA, bestNormal);
		if (edgePair)
		{
			edgePair[0] = bestA;
			edgePair[1] = bestB;
		}
		if (pairSeparation)
			*pairSeparation = best;
	}
	return true;
}

//	One edge pair (edge record i of A, j of B) as b4_cuGaussMapEdgeAxes tests it: false when it is not a face of the
//	Minkowski difference (or out of range); else its unit axis (world, out of A) and separation.
template <typename Hull>
B4_CUDA_DEV bool b4_cuGaussMapEdgePair(const Hull* hullA, const Hull* hullB, b4_cuFloat4 posA, b4_cuQuat ornA,
									   b4_cuFloat4 posB, b4_cuQuat ornB, const b4_cuFloat4* uniqueEdges, int i, int j,
									   b4_cuFloat4* axis, float* separation)
{
	if (hullA->m_gaussEdgeOffset < 0 || hullB->m_gaussEdgeOffset < 0 || i < 0 || j < 0 ||
		i >= b4_cuGaussEdgeCount(hullA, uniqueEdges) || j >= b4_cuGaussEdgeCount(hullB, uniqueEdges))
		return false;
	const b4_cuQuat invA = b4_cuQuatInvert(ornA);
	const b4_cuQuat ornBA = b4_cuQuatMul(invA, ornB);
	const b4_cuFloat4 posBA = b4_cuQuatRotate(invA, b4_cuGaussDirection(posB - posA));
	b4_cuFloat4 c, d, dxc, pointB, n;
	b4_cuGaussEdgeInA(uniqueEdges + hullB->m_gaussEdgeOffset + 1 + j * B4_SAT_EDGE_RECORD, ornBA, posBA, &c, &d, &dxc,
					  &pointB);
	if (!b4_cuGaussArcs(c, d, dxc, pointB, uniqueEdges + hullA->m_gaussEdgeOffset + 1 + i * B4_SAT_EDGE_RECORD, &n,
						separation))
		return false;
	*axis = b4_cuQuatRotate(ornA, n);
	return true;
}

#endif  //B4_SAT_GAUSS_MAP_H
