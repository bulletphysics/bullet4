// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_CONVEX_POLYHEDRON_DATA_H
#define B4_CONVEX_POLYHEDRON_DATA_H

#include "bullet4/common/shared/float4.h"
#include "bullet4/common/shared/quat.h"

typedef struct b4_GpuFace b4_GpuFace_t;
struct b4_GpuFace
{
	b4_Float4 m_plane;
	int m_indexOffset;
	int m_numIndices;
	int m_edgeFlags;  //	triangle mesh faces: b4_MeshEdgeFlagBits.h; 0 otherwise
	int m_unusedPadding2;
};

typedef struct b4_ConvexPolyhedronData b4_ConvexPolyhedronData_t;

struct b4_ConvexPolyhedronData
{
	b4_Float4 m_localCenter;
	b4_Float4 m_extents;
	b4_Float4 mC;
	b4_Float4 mE;

	float m_radius;
	int m_faceOffset;
	int m_numFaces;
	int m_numVertices;

	int m_vertexOffset;
	int m_uniqueEdgesOffset;
	int m_numUniqueEdges;
	//	The hull's edge records for the Gauss-map edge test (narrowphase/kernels/sat_gauss_map.h) in the unique-edge
	//	array, or -1 when it has none
	int m_gaussEdgeOffset;
};

#endif  //B4_CONVEX_POLYHEDRON_DATA_H
