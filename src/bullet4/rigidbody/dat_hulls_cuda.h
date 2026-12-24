// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
DAT's exact geometry of a plate's convex hulls, on the current CUDA device when made (the CPU engine builds the same
source), over the kernels of kernels/b4_DatHullsKernelsCUDA.h:

- b4_DatHullUnionCUDA: the exact signed distance to the union of the hulls, and how far a grid's trilinear
  interpolation overstates it. b4_DatSdfShapesCUDA makes the SDF DAT's shapes with it (a conservative grid, exact
  surface samples), and examples/Metamorphysics/python/plates/plate_on_table_mmp.exact_far() the plate grid's far
  values (plates/sdf_exact.py).
- b4_DatHullRulerCUDA: the exact penetration of every candidate pair of bodies, their hulls by SAT
  (plates/hull_ruler.py, the penetration readout of the SDF and mixed modes).
*/
#ifndef B4_DAT_HULLS_CUDA_H
#define B4_DAT_HULLS_CUDA_H

#include "bullet4/shared/rigid_body_data.h"

#include <cuda_runtime.h>

class b4_DatHullUnionCUDA
{
public:
	//	The hulls (host arrays, copied; body frame): vertices (xyz), triangles (3 vertex indices each), face planes
	//	(nx, ny, nz, d: n.p - d <= 0 is inside), per hull its triangles' and planes' runs ([start, end): 2 ints) and
	//	its box (lo, hi: xyz, grown a little).
	struct Hulls
	{
		const float* vertices = nullptr;
		int numVertices = 0;
		const int* triangles = nullptr;
		int numTriangles = 0;
		const float* planes = nullptr;
		int numPlanes = 0;
		const int* triangleRange = nullptr;
		const int* planeRange = nullptr;
		const float *lo = nullptr, *hi = nullptr;
		int numHulls = 0;
	};

	explicit b4_DatHullUnionCUDA(const Hulls& hulls);
	~b4_DatHullUnionCUDA();
	b4_DatHullUnionCUDA(const b4_DatHullUnionCUDA&) = delete;
	b4_DatHullUnionCUDA& operator=(const b4_DatHullUnionCUDA&) = delete;

	int device() const;

	//	The exact signed distance at n points (host xyz), at most maxDist, into host out[n] (waits).
	void phi(const float* points, int n, float maxDist, float* out, cudaStream_t stream = 0);

	//	A grid (host: nx * ny * nz values, x slowest, its first at origin, voxel apart) and cells of it (host: 3 ints
	//	each, the index of a cell's lowest corner): per cell, the most its trilinear value overstates the exact
	//	distance at (sub + 1)^3 points in it, where the exact distance (at most maxDist) is above floor, into host
	//	out[numCells] (waits).
	void cellOvershoot(const float* values, int nx, int ny, int nz, const float origin[3], float voxel,
					   const int* cells, int numCells, int sub, float maxDist, float floor, float* out,
					   cudaStream_t stream = 0);

private:
	struct Impl;
	Impl* m_impl;
};

class b4_DatHullRulerCUDA
{
public:
	//	The hulls (host arrays, copied; body frame): a plate's plateHulls, then the tables' box (tableHull); per hull
	//	its vertices, outward face normals and edge directions (xyz each, their runs [start, end): 2 ints) and its
	//	bounding sphere (centre xyz, radius). cand: the candidate body pairs (2 ints each: a plate, then a plate or a
	//	table - a body before firstPlate). plateRadius: the plate's farthest vertex from its centre of mass; half: the
	//	tables' box.
	struct Hulls
	{
		const float* vertices = nullptr;
		int numVertices = 0;
		const int* vertexRange = nullptr;
		const float* normals = nullptr;
		int numNormals = 0;
		const int* normalRange = nullptr;
		const float* edges = nullptr;
		int numEdges = 0;
		const int* edgeRange = nullptr;
		const float* centre = nullptr;
		const float* radius = nullptr;
		int numHulls = 0;
		const int* cand = nullptr;
		int numCand = 0;
		int firstPlate = 0, plateHulls = 0, tableHull = 0;
		float plateRadius = 0.f;
		float half[3] = {0.f, 0.f, 0.f};
	};

	explicit b4_DatHullRulerCUDA(const Hulls& hulls);
	~b4_DatHullRulerCUDA();
	b4_DatHullRulerCUDA(const b4_DatHullRulerCUDA&) = delete;
	b4_DatHullRulerCUDA& operator=(const b4_DatHullRulerCUDA&) = delete;

	int device() const;
	int numCand() const;

	//	Per candidate pair at the bodies' poses: -depth of its deepest overlapping hull pair, 1e30 where none overlap,
	//	into host out[numCand] (waits).
	void clearances(const b4_cuRigidBodyData* bodies, float* out, cudaStream_t stream);

private:
	struct Impl;
	Impl* m_impl;
};

#endif  //B4_DAT_HULLS_CUDA_H
