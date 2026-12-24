// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Batched shape casts and overlaps: what goes in and comes out (b4_GpuRigidBodyPipelineCUDA::castShapes, overlapShapes and
their *Device forms). Plain structs of floats and ints, the same in host and device memory.

Each query walks the raycast PLBVH that the batched rays walk (raycast/kernels/bvh_query_cuda.h), with the same filter
(shared/query_filter.h), and tests each body it reaches exactly: the GJK ray cast of query/shape_cast.h for casts, and
Bullet 2's GJK and EPA for overlaps and for casts that start touching or overlapping. The host b4_SpatialQuery runs the
same tests over its own snapshot and tree, so the two give the same answers (test_new_features).
*/
#ifndef B4_SHAPE_QUERY_TYPES_H
#define B4_SHAPE_QUERY_TYPES_H

#include "bullet4/shared/query_filter.h"

enum b4_BatchShapeType
{
	B4_BATCH_SHAPE_SPHERE = 0,
	B4_BATCH_SHAPE_CAPSULE = 1,  //	a segment along local z, from -m_halfHeight to +m_halfHeight, plus m_radius
	B4_BATCH_SHAPE_BOX = 2,
	B4_BATCH_SHAPE_CONVEX = 3,  //	the convex hull of collidable m_collidable (one the pipeline registered)
};

///	A shape to cast or test for overlaps, posed in the world. 64 bytes.
struct b4_BatchShape
{
	float m_position[4];     //	xyz
	float m_orientation[4];  //	unit quaternion x, y, z, w (spheres ignore it)
	float m_halfExtents[4];  //	a box's half extents (xyz)
	int m_type;              //	b4_BatchShapeType
	float m_radius;          //	a sphere's or a capsule's radius
	float m_halfHeight;      //	a capsule's half segment length
	int m_collidable;        //	B4_BATCH_SHAPE_CONVEX: a convex-hull collidable index
};

///	A shape moved by m_translation from its pose. 80 bytes.
struct b4_BatchShapeCast
{
	b4_BatchShape m_shape;
	float m_translation[4];  //	xyz
};

///	The first body a cast reaches: m_fraction of the translation, ties to the lowest body index. A cast that starts
///	touching or overlapping a body hits it at fraction 0 with its contact normal and deepest point. A miss: body -1,
///	fraction 1. 48 bytes.
struct b4_BatchShapeCastHit
{
	float m_point[4];   //	on the hit body's surface, world
	float m_normal[4];  //	unit, from the hit body towards the cast shape
	float m_fraction;
	int m_bodyIndex;
	int m_triangleIndex;  //	the triangle of a mesh body, else -1
	int m_pad;
};

struct b4_BatchShapeQueryOptions
{
	///	One filter per query (host memory for castShapes/overlapShapes, device memory for the *Device forms), or
	///	nullptr: m_filter for every query. As the rays': sensors are reported unless B4_QUERY_FLAG_SKIP_SENSORS.
	const b4_QueryFilter* m_filters = nullptr;
	b4_QueryFilter m_filter = b4_DefaultQueryFilter();
	///	Casts: stop at the first hit found, not necessarily the nearest. Overlaps: report at most one body.
	int m_anyHit = 0;
};

#endif  //	B4_SHAPE_QUERY_TYPES_H
