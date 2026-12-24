// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
DAT's exact geometry of a plate's convex hulls (b4_DatHullsCUDA.h runs these kernels; the CPU engine builds the
same source):

- the exact signed distance to a union of convex hulls (examples/Metamorphysics/python/plates/sdf_exact.py): inside
  a hull, the largest of its face-plane distances, the smallest over the hulls containing the point; outside them
  all, the distance to the nearest hull (its nearest triangle), at most maxDist. It makes the SDF DAT's shapes: a
  conservative copy of the plate's grid (cellOvershoot: never more than the exact distance) and its exact surface
  samples.
- the exact penetration of two bodies' hulls by SAT (plates/hull_ruler.py): every pair of hulls of a candidate pair
  of bodies whose bounding spheres touch, tested along all face normals of both and all edge-edge cross products;
  the depth of a hull pair is its least overlap, a body pair's its deepest hull pair.

A hull's runs (vertices, triangles, planes, normals, edges) are [range[2h], range[2h + 1]) of the flat arrays.
*/
#ifndef B4_DAT_HULLS_KERNELS_CUDA_H
#define B4_DAT_HULLS_KERNELS_CUDA_H

#include "bullet4/shared/cuda_math.h"
#include "bullet4/shared/rigid_body_data.h"

#include <cuda_runtime.h>

namespace b4_cuda
{
namespace dat
{
namespace hulls
{
//	A union of convex hulls (body frame): triangles (3 vertex indices each), face planes (n, d: n.p - d <= 0 is
//	inside) and each hull's box (grown a little: a point outside it is outside the hull).
struct Union
{
	const b4_cuFloat4* vertices;
	const int* triangles;
	const int* triangleRange;
	const b4_cuFloat4* planes;
	const int* planeRange;
	const b4_cuFloat4 *lo, *hi;
	int numHulls;
};

//	A grid of values (nx * ny * nz, x slowest), its first value at origin, voxel apart.
struct Grid
{
	const float* values;
	int nx, ny, nz;
	float origin[3];
	float voxel;
};

//	The exact signed distance at each point (xyz in a float4), at most maxDist, into out[n].
void exactPhi(const Union& u, const b4_cuFloat4* points, int n, float maxDist, float* out, cudaStream_t stream);

//	Per cell (3 ints: the grid index of its lowest corner): the most the grid's trilinear value overstates the exact
//	distance at (sub + 1)^3 points in it and on its faces, where the exact distance is above floor (0 if nowhere).
void cellOvershoot(const Union& u, const Grid& g, const int* cells, int numCells, int sub, float maxDist, float floor,
				   float* out, cudaStream_t stream);

//	The ruler's hulls: a plate's (plateHulls of them, its compound children) and the tables' box (tableHull); per
//	hull its vertices, outward face normals, edge directions (body frame), and bounding sphere (centre, radius).
//	cand: the candidate body pairs (2 ints: a plate, then a plate or a table - a body before firstPlate).
struct Ruler
{
	const b4_cuFloat4* vertices;
	const int* vertexRange;
	const b4_cuFloat4* normals;
	const int* normalRange;
	const b4_cuFloat4* edges;
	const int* edgeRange;
	const b4_cuFloat4* centre;
	const float* radius;
	const int* cand;
	int numCand;
	int firstPlate, plateHulls, tableHull;
	float plateRadius;  //	the farthest plate vertex from the plate's centre of mass
	float half[3];      //	the tables' box
};

//	Per candidate pair: 1 if their bounding spheres (a table's box) touch at the bodies' poses, else 0.
void nearBodies(const Ruler& r, const b4_cuRigidBodyData* bodies, int* flags, cudaStream_t stream);
//	Every hull pair of the near candidate pairs (indices into cand): out[c] lowered to -depth where they overlap.
void satPairs(const Ruler& r, const int* near, int numNear, const b4_cuRigidBodyData* bodies, float* out,
			  cudaStream_t stream);
}  // namespace hulls
}  // namespace dat
}  // namespace b4_cuda

#endif  //B4_DAT_HULLS_KERNELS_CUDA_H
