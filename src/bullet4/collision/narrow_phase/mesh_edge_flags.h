// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Triangle mesh edge flags, after Box3D's b3IdentifyEdges (Erin Catto, MIT,
https://github.com/erincatto/box3d, src/mesh.c). One byte per triangle, stored
in the triangle's b4_GpuFace::m_edgeFlags. Edge k joins corners k and k+1
(mod 3), in index order.

An edge shared by exactly two triangles is concave when the neighbour's far
corner lies in front of this triangle's plane, and inverse-concave (convex)
when it lies behind it; within 5 degrees of flat it is both, which is what
"flat" means - but only where the surface stays flat around both of its ends:
a coplanar edge with an end on a crease (a vertex with a convex, concave,
boundary or non-manifold edge, such as a diagonal of a stair's tread that ends
at its nose) is only inverse-concave. The narrowphase takes a contact across
flat edges as the neighbouring triangle's face, which holds where that neighbour
continues the surface; next to a crease the contact may lie past the crease,
where no surface is (a ball in front of a step's nose would rest on the tread's
plane, or one rolling off the step stop at the riser's), so there the edge
keeps its own contacts. Boundary and non-manifold edges get no flags. Every
triangle gets B4_MESH_EDGES_IDENTIFIED. The narrowphase
(b4_SatCUDA.cu, sat.cl) treats an axis that pushes a hull out across flat
edges only as a ghost of the neighbouring triangle's face.
*/
#ifndef B4_MESH_EDGE_FLAGS_H
#define B4_MESH_EDGE_FLAGS_H

#include "bullet4/collision/narrow_phase/shared/mesh_edge_flag_bits.h"
#include "bullet4/common/array.h"
#include "bullet4/common/hash_map.h"
#include "bullet4/common/vector3.h"

#include <cstdint>
#include <cstring>

///	Computes the flags of `numTriangles` triangles (3 indices each) into `flags`.
///	Vertices are matched by position, not index, so an unwelded mesh (each
///	triangle with its own copies of its corners) still finds its neighbours.
inline void b4_IdentifyMeshEdges(const b4_Vector3* vertices, int numVertices, const int* indices, int numTriangles,
								  unsigned char* flags)
{
	std::memset(flags, B4_MESH_EDGES_IDENTIFIED, (size_t)numTriangles);
	if (numTriangles <= 0)
		return;

	//	Canonical vertex per position.
	struct PosKey
	{
		uint32_t v[3];
		bool operator==(const PosKey& o) const { return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2]; }
	};
	struct PositionHash
	{
		uint64_t operator()(const PosKey& p) const
		{
			return ((uint64_t)p.v[0] * 73856093u) ^ ((uint64_t)p.v[1] * 19349663u) ^ ((uint64_t)p.v[2] * 83492791u);
		}
	};
	b4_HashMap<PosKey, int, PositionHash> positions;
	positions.reserve((size_t)numVertices);
	b4_Array<int> canonical((size_t)numVertices);
	for (int i = 0; i < numVertices; i++)
	{
		PosKey key;
		for (int k = 0; k < 3; k++)
		{
			float c = vertices[i][k];
			if (c == 0.f) c = 0.f;  //	-0 and +0 are the same position
			std::memcpy(&key.v[k], &c, 4);
		}
		canonical[(size_t)i] = *positions.insertIfAbsent(key, i);
	}

	//	First triangle (and its edge slot) seen per undirected edge; -2 once an
	//	edge has more than two triangles.
	struct Use
	{
		int triangle1, edge1, triangle2, edge2;
	};
	b4_HashMap<uint64_t, Use> edges;
	edges.reserve((size_t)numTriangles * 2);
	for (int t = 0; t < numTriangles; t++)
		for (int k = 0; k < 3; k++)
		{
			const int a = canonical[(size_t)indices[3 * t + k]], b = canonical[(size_t)indices[3 * t + (k + 1) % 3]];
			if (a == b)
				continue;
			const uint64_t key = (uint64_t)(uint32_t)(a < b ? a : b) << 32 | (uint32_t)(a < b ? b : a);
			Use* found = edges.find(key);
			if (!found)
				edges.insert(key, Use{t, k, -1, -1});
			else if (found->triangle2 == -1)
				found->triangle2 = t, found->edge2 = k;
			else
				found->triangle2 = -2;
		}

	const float cos5Deg = 0.9962f;
	//	the flat edges, and the vertices on a crease (an end of an edge that is not flat)
	b4_Array<unsigned char> crease((size_t)numVertices, 0);
	for (const auto& entry : edges)
	{
		const Use& use = entry.value;
		const int a = (int)(entry.key >> 32), b = (int)(entry.key & 0xffffffffu);
		bool flat = false;
		if (use.triangle2 >= 0)
		{
			const int* t1 = indices + 3 * use.triangle1;
			const int* t2 = indices + 3 * use.triangle2;
			const b4_Vector3 n1 = (vertices[t1[1]] - vertices[t1[0]]).cross(vertices[t1[2]] - vertices[t1[0]]);
			const b4_Vector3 n2 = (vertices[t2[1]] - vertices[t2[0]]).cross(vertices[t2[2]] - vertices[t2[0]]);
			const float l1 = n1.length(), l2 = n2.length();
			flat = l1 > 0.f && l2 > 0.f && n1.dot(n2) / (l1 * l2) > cos5Deg;
		}
		if (!flat)
			crease[(size_t)a] = crease[(size_t)b] = 1;
	}

	for (const auto& entry : edges)
	{
		const Use& use = entry.value;
		if (use.triangle2 < 0)
			continue;
		const bool nextToCrease = crease[(size_t)(entry.key >> 32)] || crease[(size_t)(entry.key & 0xffffffffu)];
		const int* t1 = indices + 3 * use.triangle1;
		const int* t2 = indices + 3 * use.triangle2;
		const b4_Vector3 v1 = vertices[t1[0]], v2 = vertices[t1[1]], v3 = vertices[t1[2]];
		const b4_Vector3 opposite = vertices[t2[(use.edge2 + 2) % 3]];
		const b4_Vector3 n1 = (v2 - v1).cross(v3 - v1);
		const b4_Vector3 n2 = (vertices[t2[1]] - vertices[t2[0]]).cross(vertices[t2[2]] - vertices[t2[0]]);
		const float l1 = n1.length(), l2 = n2.length();
		if (l1 <= 0.f || l2 <= 0.f)
			continue;
		const float signedVolume = n1.dot(opposite - v1);
		const float cosAngle = n1.dot(n2) / (l1 * l2);
		const bool flat = cosAngle > cos5Deg && !nextToCrease;
		if (signedVolume > 0.f || flat)
		{
			flags[use.triangle1] |= (unsigned char)(B4_CONCAVE_EDGE1 << use.edge1);
			flags[use.triangle2] |= (unsigned char)(B4_CONCAVE_EDGE1 << use.edge2);
		}
		if (signedVolume < 0.f || cosAngle > cos5Deg)
		{
			flags[use.triangle1] |= (unsigned char)(B4_INVERSE_CONCAVE_EDGE1 << use.edge1);
			flags[use.triangle2] |= (unsigned char)(B4_INVERSE_CONCAVE_EDGE1 << use.edge2);
		}
	}
}

#endif  //B4_MESH_EDGE_FLAGS_H
