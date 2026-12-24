// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_QUERY_SHAPE_PAIR_QUERY_CUDA_H
#define B4_QUERY_SHAPE_PAIR_QUERY_CUDA_H

/*
Queries on two shapes alone, with no world: the contact manifolds the pipeline's own narrowphase makes for them, GJK
distance by each of its ports, a time of impact by conservative advancement with every iteration kept, and a convex
hull with its faces, edges and mass. For unit tests, debug visualizers (extras/debug/debug_draw_data.h turns the
results into lines and points for any renderer) and tools that compare Bullet 4's collision with another engine's.

Zero STL, no RTTI, no exceptions, CPU and CUDA builds.
*/

#include "bullet4/common/array.h"
#include "bullet4/geometry/mass_properties.h"

enum b4_QueryShapeType
{
	B4_QUERY_SHAPE_SPHERE = 0,
	B4_QUERY_SHAPE_CAPSULE = 1,
	B4_QUERY_SHAPE_HULL = 2,
	B4_QUERY_SHAPE_MESH = 3,  //	triangle mesh: contacts only (b4_ShapePairQuery), always static
};

///	A shape in its own frame. The arrays are the caller's; b4_ShapePairQuery copies them.
struct b4_QueryShape
{
	int type = B4_QUERY_SHAPE_SPHERE;
	float radius = 0.f;       //	sphere, capsule; a hull's rounding for b4_ShapeDistance / b4_TimeOfImpact (Box3D's proxy radius)
	float halfHeight = 0.f;   //	capsule: the points within radius of the segment from -halfHeight to +halfHeight on z
	const float* vertices = nullptr;  //	hull points (any cloud: its hull is the shape) or mesh vertices, xyz
	int numVertices = 0;
	const int* indices = nullptr;  //	mesh: 3 per triangle, counter-clockwise seen from the front
	int numTriangles = 0;
};

struct b4_QueryPose
{
	float position[3] = {0.f, 0.f, 0.f};
	float orientation[4] = {0.f, 0.f, 0.f, 1.f};  //	x, y, z, w
};

struct b4_ShapeContactPoint
{
	float pointOnA[3];
	float pointOnB[3];
	float separation;  //	along the normal; negative when penetrating
};

///	A manifold as Box3D's b3Manifold: the normal from A to B.
struct b4_ShapeManifold
{
	float normal[3];
	int numPoints;
	b4_ShapeContactPoint points[4];
	int childIndexA;  //	the triangle of a mesh, otherwise -1
	int childIndexB;
};

///	Two shapes in a private, tiny pipeline: collide() runs its stages (computeAabbs, computeOverlappingPairs,
///	computeContacts) and reads the manifolds back, so they are exactly what a world's step would solve. A is
///	registered dynamic and B static; when A is the mesh the two are swapped inside and the answer swapped back.
class b4_ShapePairQuery
{
public:
	b4_ShapePairQuery();
	~b4_ShapePairQuery();

	///	(Re)builds the pipeline for these shapes. False for two meshes, an empty hull or mesh, or no device.
	bool setShapes(const b4_QueryShape& a, const b4_QueryShape& b);
	///	Contacts while apart up to these distances (the narrowphase's speculative distances; defaults 0.02, 0.05).
	///	Takes effect at the next setShapes.
	void setSpeculativeDistances(float convex, float sphere);
	///	Meshes one-sided, as Box3D's (default false: two-sided, the narrowphase's default).
	void setOneSidedMeshes(bool oneSided);

	///	The manifolds for the shapes at these poses; returns their count (also out.size()).
	int collide(const b4_QueryPose& poseA, const b4_QueryPose& poseB, b4_Array<b4_ShapeManifold>& out);

private:
	struct Impl;
	Impl* m_impl;
	b4_ShapePairQuery(const b4_ShapePairQuery&) = delete;
	b4_ShapePairQuery& operator=(const b4_ShapePairQuery&) = delete;
};

enum b4_ShapeDistanceMethod
{
	B4_SHAPE_DISTANCE_JOLT = 0,    //	b4_gjk::jolt (gjk_jolt.h)
	B4_SHAPE_DISTANCE_MUJOCO = 1,  //	b4_gjk::mujoco
	B4_SHAPE_DISTANCE_BULLET = 2,  //	b4_gjk::bullet GJK alone
	B4_SHAPE_DISTANCE_BULLET_EPA = 3,  //	b4_gjk::bullet GJK then EPA: negative distances when overlapping
	B4_SHAPE_DISTANCE_NUM_METHODS = 4,
};

enum b4_ShapeDistanceStatus
{
	B4_SHAPE_DISTANCE_SEPARATED = 0,
	B4_SHAPE_DISTANCE_OVERLAP = 1,  //	the cores overlap: distance 0, or minus the depth with EPA
	B4_SHAPE_DISTANCE_MAX_ITERATIONS = 2,
	B4_SHAPE_DISTANCE_NOT_IMPLEMENTED = 3,
	B4_SHAPE_DISTANCE_EPA_FAILED = 4,
};

struct b4_ShapeDistanceResult
{
	float distance = 0.f;  //	between the surfaces (the radii taken off)
	float pointA[3] = {0.f, 0.f, 0.f};
	float pointB[3] = {0.f, 0.f, 0.f};
	float normal[3] = {0.f, 0.f, 0.f};  //	unit, from A to B; zero when the cores overlap without EPA
	float lowerBound = 0.f;  //	certified lower bound on the core distance (b4_gjk::certifiedSeparation), minus radii
	int iterations = 0;
	int status = B4_SHAPE_DISTANCE_SEPARATED;
};

///	Distance between two convex shapes (sphere, capsule, hull) by one GJK port. False for a mesh.
bool b4_ShapeDistance(int method, const b4_QueryShape& a, const b4_QueryPose& poseA, const b4_QueryShape& b,
					  const b4_QueryPose& poseB, b4_ShapeDistanceResult& out);

///	A motion from start to end over t in [0, 1]: positions linear, orientations normalized-linear (shortest arc).
struct b4_QuerySweep
{
	b4_QueryPose start;
	b4_QueryPose end;
};

///	One conservative-advancement iteration: the shapes at t and how far apart they were there.
struct b4_TimeOfImpactStep
{
	float t;
	float distance;
	float pointA[3];
	float pointB[3];
	float normal[3];
};

enum b4_TimeOfImpactState
{
	B4_TOI_HIT = 0,          //	touching (within target) at t
	B4_TOI_SEPARATED = 1,    //	no contact during the sweep: t = tMax
	B4_TOI_OVERLAPPED = 2,   //	already within target at the start: t = 0
	B4_TOI_MAX_ITERATIONS = 3,
};

struct b4_TimeOfImpactResult
{
	int state = B4_TOI_SEPARATED;
	float t = 1.f;
	float point[3] = {0.f, 0.f, 0.f};   //	on B, at t
	float normal[3] = {0.f, 0.f, 0.f};  //	from A to B, at t
	float distance = 0.f;
	int iterations = 0;
};

///	Earliest t in [0, tMax] where two convex shapes come within `target` of each other, by conservative advancement
///	on the GJK distance (Bullet's port), each step bounded by the relative linear motion along the normal plus each
///	shape's rotation times its reach (as Box3D's b3TimeOfImpact bounds it). trace, if given, gets every iteration.
bool b4_TimeOfImpact(const b4_QueryShape& a, const b4_QuerySweep& sweepA, const b4_QueryShape& b,
					 const b4_QuerySweep& sweepB, float tMax, float target, b4_TimeOfImpactResult& out,
					 b4_Array<b4_TimeOfImpactStep>* trace = nullptr);

///	A translation-only cast of A by `translation` against B at rest (Box3D's b3ShapeCast): b4_TimeOfImpact with the
///	sweeps that make.
bool b4_ShapeCast(const b4_QueryShape& a, const b4_QueryPose& poseA, const float translation[3],
				  const b4_QueryShape& b, const b4_QueryPose& poseB, float target, b4_TimeOfImpactResult& out,
				  b4_Array<b4_TimeOfImpactStep>* trace = nullptr);

///	The convex hull of a point cloud, as the narrowphase registers it (b4_ConvexUtility), plus its mass properties at
///	unit density.
struct b4_HullReport
{
	b4_Array<float> vertices;     //	xyz of the hull's vertices
	b4_Array<int> faceStart;      //	per face: its first entry in faceVertices; one past the last face at the end
	b4_Array<int> faceVertices;   //	the faces' vertex indices, counter-clockwise from outside
	b4_Array<float> facePlanes;   //	per face: unit outward normal and offset (n.x, n.y, n.z, d), n.p + d = 0 on it
	b4_Array<int> edges;          //	pairs of vertex indices, each edge once
	float volume = 0.f;
	float surfaceArea = 0.f;
	float innerRadius = 0.f;  //	the largest sphere about the centroid inside the hull
	float centroid[3] = {0.f, 0.f, 0.f};
	float inertia[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  //	about the centroid, unit density, row-major
};

///	False when the points span no volume (fewer than 4, or flat): the report keeps what was found. maxVertices > 0 keeps
///	at most that many of the hull's vertices (at least 4), furthest first as quickhull adds them (Box3D's
///	b3CreateHull vertex budget).
bool b4_BuildHullReport(const float* points, int numPoints, bool mergeCoplanarFaces, b4_HullReport& out,
						int maxVertices = 0);

///	Mass properties of a solid shape at a density (geometry/mass_properties.h): mass, center of mass and the inertia
///	about it in the shape's frame. Sphere and capsule (on z) in closed form; a hull from its b4_BuildHullReport.
bool b4_ComputeMassProperties(const b4_QueryShape& shape, float density, b4_MassProperties& out);

#endif  // B4_QUERY_SHAPE_PAIR_QUERY_CUDA_H
