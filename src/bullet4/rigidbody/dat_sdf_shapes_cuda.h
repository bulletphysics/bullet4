// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The SDF DAT's shapes (b4_DatSdfCUDA::Shapes), made once on the host from a plate's convex hulls and its signed
distance grid, with the exact distances to the hulls (b4_DatHullUnionCUDA, on the current CUDA device or the CPU
engine):

- The grid DAT reads never states more than the exact distance to the hulls (conservative): each value lowered by the
  most trilinear interpolation overshoots in the cells around it (up to 0.5 mm at a 20 cm plate's edges and thin
  walls at 1 mm voxels), then extended by the distance transform of its inside to maxReach beyond the surface
  (lowered by half a voxel diagonal: never more than the distance).
- The samples are on the hulls' surface, kept exactly (exactPoints): every exposed hull vertex (buried ones left out
  by exact tests), every `spacing` on the faces and every `edgeSpacing` along sharp edges; the tables' box edges every
  `spacing`. Without exactPoints: snapped to 0.25 mm and kept where the grid says they are not half a voxel inside.
- The clearance readout's samples every 2 mm; the candidate pairs: each table with its plates, the plates of a table
  with each other (with kinds, only the pairs a mixed world's SDF side owns).

Every step is the same arithmetic as numpy's in the Python version it replaced (examples/Metamorphysics/python/plates/
dat_sdf_mmp.py, in git history; its functions are named where they are), in the same order (built without
contractions), so the shapes are the same bits - but where the Python version's np.unique left the sign of a zero
coordinate to its sort (exactPoints off: +0 here).
*/
#ifndef B4_DAT_SDF_SHAPES_CUDA_H
#define B4_DAT_SDF_SHAPES_CUDA_H

#include "bullet4/common/array.h"
#include "bullet4/common/span.h"
#include "dat_sdf_cuda.h"

class b4_DatSdfShapesCUDA
{
public:
	//	A convex hull of the plate (body frame, its centre of mass at the origin): vertices (xyz) and triangles (3
	//	vertex indices each).
	struct Hull
	{
		const double* vertices = nullptr;
		int numVertices = 0;
		const long long* triangles = nullptr;
		int numTriangles = 0;
	};
	struct Settings
	{
		double pad = 0.006;          //	[m] the grid's exact band (beyond it the grid holds at least this)
		double maxReach = 0.04;      //	[m] how far beyond the surface the extended grid reaches
		double spacing = 0.002;      //	[m] the samples on the hulls' faces (and the tables' edges)
		double edgeSpacing = 0.0005; //	[m] the samples along sharp edges (0: none)
		bool conservative = true;
		bool exactPoints = true;
	};
	//	The bodies: worlds tables (bodies 0 .. worlds - 1), then perWorld plates a table from firstPlate on. kinds
	//	(per body, 0 table, 1 convex, 2 SDF; nullptr: all pairs): only the pairs of a mixed world's SDF side, a
	//	convex-SDF pair if sdfMixed.
	struct Layout
	{
		int firstPlate = 0, worlds = 0, perWorld = 1, numBodies = 0;
		const int* kinds = nullptr;
		bool sdfMixed = true;
	};

	//	grid: the plate's signed distances (dims[0] * dims[1] * dims[2], x slowest), its first value at origin, voxel
	//	apart; half: the tables' box.
	b4_DatSdfShapesCUDA(b4_Span<const Hull> hulls, const float* grid, const int dims[3], const double origin[3],
						 double voxel, const double half[3], const Layout& layout, const Settings& settings);

	//	The shapes, pointing into this (which must outlive their use), and each body's samples' farthest from its
	//	centre of mass (a table's 0).
	b4_DatSdfCUDA::Shapes shapes() const;
	const b4_Array<float>& radii() const { return m_radii; }

	const b4_Array<float>& grid() const { return m_grid; }
	const int* dims() const { return m_dims; }
	const float* origin() const { return m_origin; }
	const b4_Array<float>& points() const { return m_points; }
	const b4_Array<float>& measure() const { return m_measure; }
	const b4_Array<float>& tablePoints() const { return m_tablePoints; }
	const b4_Array<int>& candidates() const { return m_cand; }
	float plateRadius() const { return m_plateRadius; }

	//	scipy.ndimage.distance_transform_edt of a 3D array, exactly: each non-zero element's Euclidean distance (in
	//	elements) to the nearest zero one, the sqrt of the exact integer square (x slowest; out: nx * ny * nz).
	static void distanceTransform(const unsigned char* mask, int nx, int ny, int nz, double* out);

private:
	b4_Array<float> m_grid, m_points, m_measure, m_tablePoints, m_radii;
	b4_Array<int> m_cand;
	int m_dims[3] = {0, 0, 0};
	float m_origin[3] = {0.f, 0.f, 0.f}, m_voxel = 0.f, m_half[3] = {0.f, 0.f, 0.f}, m_plateRadius = 0.f;
	Layout m_layout;
};

#endif  //B4_DAT_SDF_SHAPES_CUDA_H
