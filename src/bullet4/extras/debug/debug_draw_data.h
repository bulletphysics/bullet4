// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_EXTRAS_DEBUG_DRAW_DATA_H
#define B4_EXTRAS_DEBUG_DRAW_DATA_H

/*
Debug drawing as data: lines, points and text labels in world space, filled by the builders below from the shape
queries (query/shape_pair_query_cuda.h) and drawn by whatever renderer the host has (TinyOpenGL3 / TDS, the TDS path
tracer, a Python viewer through bindings, an ImGui overlay). Nothing here draws or depends on a graphics API.

The arrays are plain structs of floats, so a binding can hand them to numpy without copying (lines: n x 9 floats,
points: n x 7 floats).
*/

#include "bullet4/common/array.h"
#include "bullet4/query/shape_pair_query_cuda.h"

struct b4_DebugLine
{
	float from[3];
	float to[3];
	float color[3];
};

struct b4_DebugPoint
{
	float position[3];
	float color[3];
	float size;  //	in pixels, as most line renderers take it
};

struct b4_DebugText
{
	float position[3];
	float color[3];
	char text[48];
};

namespace b4_DebugColors
{
static const float kShapeA[3] = {0.35f, 0.75f, 1.f};
static const float kShapeB[3] = {1.f, 0.75f, 0.35f};
static const float kPointOnA[3] = {0.2f, 0.6f, 1.f};
static const float kPointOnB[3] = {1.f, 0.55f, 0.1f};
static const float kNormal[3] = {1.f, 1.f, 0.3f};
static const float kPenetrating[3] = {1.f, 0.2f, 0.2f};
static const float kSpeculative[3] = {0.3f, 0.9f, 0.3f};
static const float kTrace[3] = {0.7f, 0.7f, 0.7f};
static const float kHit[3] = {1.f, 0.2f, 1.f};
}  // namespace b4_DebugColors

class b4_DebugDrawData
{
public:
	b4_Array<b4_DebugLine> lines;
	b4_Array<b4_DebugPoint> points;
	b4_Array<b4_DebugText> texts;

	void clear();

	void addLine(const float from[3], const float to[3], const float color[3]);
	void addPoint(const float position[3], const float color[3], float size = 6.f);
	///	printf-style label (truncated to 47 characters).
	void addText(const float position[3], const float color[3], const char* format, ...);
	void addArrow(const float from[3], const float to[3], const float color[3], float headSize = 0.05f);
	///	The pose's frame: x red, y green, z blue.
	void addAxes(const b4_QueryPose& pose, float length = 0.25f);
	void addCircle(const float center[3], const float axis[3], float radius, const float color[3], int segments = 24);

	///	A shape's wireframe at a pose: a sphere's three great circles, a capsule's caps and sides, a hull's edges (its
	///	hull is built here: pass a b4_HullReport to addHull instead when drawing every frame), a mesh's triangles.
	void addShape(const b4_QueryShape& shape, const b4_QueryPose& pose, const float color[3], int segments = 24);
	///	A hull's edges at a pose, and optionally each face's outward normal from its centre.
	void addHull(const b4_HullReport& hull, const b4_QueryPose& pose, const float color[3], float normalLength = 0.f);

	///	A manifold: its points on A and on B, the gap or overlap between them (green apart, red penetrating), the
	///	normal from the first point, and each point's separation as a label when labels is set.
	void addManifold(const b4_ShapeManifold& manifold, float normalLength = 0.2f, bool labels = true);
	void addManifolds(const b4_Array<b4_ShapeManifold>& manifolds, float normalLength = 0.2f, bool labels = true);

	///	A distance query's witness points, the segment between them and its length.
	void addDistance(const b4_ShapeDistanceResult& result, bool label = true);

	///	A time of impact: each iteration's witness segment and the shapes where it stopped, the swept shape's
	///	(A's) start, end and hit poses, and the hit point and normal.
	void addTimeOfImpact(const b4_QueryShape& shapeA, const b4_QuerySweep& sweepA, const b4_QueryShape& shapeB,
						 const b4_QuerySweep& sweepB, const b4_TimeOfImpactResult& result,
						 const b4_Array<b4_TimeOfImpactStep>* trace, int segments = 16);

	///	The pose along a sweep at t (as b4_TimeOfImpact interpolates it).
	static b4_QueryPose poseAt(const b4_QuerySweep& sweep, float t);
};

#endif  // B4_EXTRAS_DEBUG_DRAW_DATA_H
