// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bits of b4_GpuFace::m_edgeFlags for a triangle mesh face (see
b4_MeshEdgeFlags.h). sat.cl spells
the same values out, as OpenCL sources do not include this header.
*/
#ifndef B4_MESH_EDGE_FLAG_BITS_H
#define B4_MESH_EDGE_FLAG_BITS_H

#define B4_CONCAVE_EDGE1 0x01
#define B4_CONCAVE_EDGE2 0x02
#define B4_CONCAVE_EDGE3 0x04
#define B4_INVERSE_CONCAVE_EDGE1 0x10
#define B4_INVERSE_CONCAVE_EDGE2 0x20
#define B4_INVERSE_CONCAVE_EDGE3 0x40
///	Set on every triangle of a mesh registered with identifyEdges. Without it the
///	edges' neighbours are unknown, and the narrowphase keeps its original
///	behaviour (see findClippingFaces in b4_SatCUDA.cu).
#define B4_MESH_EDGES_IDENTIFIED 0x80

///	The face axis replaces an axis across flat edges only when it is at most this much
///	deeper (metres): twice the narrowphase's 0.02 contact margin. See b4_SatCUDA.cu.
#define B4_FLAT_EDGE_FACE_DEPTH_SLACK 0.04f

///	Edge k (0..2) is flat when it is both concave and inverse-concave.
#define B4_MESH_EDGE_IS_FLAT(flags, k) \
	((((flags) >> (k)) & 1) && (((flags) >> (4 + (k))) & 1))

///	Set in clippingFaces[i].x by findClippingFaces when hull B's face is the
///	reference face and the triangle is clipped against it: the clipped points
///	then lie on the triangle and clipFacesAndFindContactsKernel moves them
///	onto B's face.
#define B4_CLIP_HULL_REFERENCE 0x40000000

#endif  //B4_MESH_EDGE_FLAG_BITS_H
