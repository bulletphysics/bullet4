// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_GEOMETRY_MASS_PROPERTIES_H
#define B4_GEOMETRY_MASS_PROPERTIES_H

/*
Exact mass properties of solid shapes at a uniform density: mass, center of mass and the inertia tensor about it (all
nine terms, products of inertia included). Spheres and capsules in closed form; convex hulls and other closed
polyhedra by summing signed tetrahedra (double precision); compounds by combining parts. Zero STL, CPU only.

b4_GpuRigidBodyPipelineCUDA::computeCollidableMassProperties applies these to registered collidables, and bodies get
them by default (B4_INERTIA_AUTO). A body's center of mass is its origin in Bullet 4, so the inertia it gets is about
the body origin (b4_InertiaAboutPoint); shapes whose center (b4_MassProperties::center) is off the origin should be
registered centered for exact dynamics.
*/

struct b4_MassProperties
{
	float mass = 0.f;
	float center[3] = {0.f, 0.f, 0.f};  //	center of mass, in the shape's frame
	float inertia[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  //	about the center of mass, row-major
};

void b4_ComputeSphereMass(float radius, float density, b4_MassProperties& out);

///	A capsule: the points within radius of the segment from -halfHeight to +halfHeight on local z.
void b4_ComputeCapsuleMass(float radius, float halfHeight, float density, b4_MassProperties& out);

///	A closed polyhedron given by polygon faces: face f uses faceIndices[faceStart[f] .. faceStart[f + 1]) into the
///	vertices (vertexStride floats apart, xyz first). With faceNormals (normalStride floats apart, outward), each face
///	is wound to agree with its normal; without, faces are taken counter-clockwise from outside (all clockwise works
///	too: the sign is fixed at the end). False when it encloses no volume.
bool b4_ComputePolyhedronMass(const float* vertices, int vertexStride, int numVertices, const int* faceStart,
							  const int* faceIndices, int numFaces, const float* faceNormals, int normalStride,
							  float density, b4_MassProperties& out);

///	The convex hull of a point cloud (xyz, strideFloats apart), built exactly (b4_ConvexHullComputer: planar
///	polygon faces, counter-clockwise from outside) and integrated. False when the points span no volume.
bool b4_ComputeConvexHullMass(const float* points, int strideFloats, int numPoints, float density,
							  b4_MassProperties& out, float* surfaceArea = nullptr);

///	The same body described in another frame: its frame turned by orientation (x, y, z, w) and moved to position.
void b4_TransformMass(const b4_MassProperties& in, const float position[3], const float orientation[4],
					  b4_MassProperties& out);

///	Two bodies as one.
void b4_AddMass(const b4_MassProperties& a, const b4_MassProperties& b, b4_MassProperties& out);

///	The same shape with a total mass (density scaled).
void b4_ScaleMass(b4_MassProperties& m, float mass);

///	The inertia about a point instead of the center of mass (parallel axis theorem), row-major.
void b4_InertiaAboutPoint(const b4_MassProperties& m, const float point[3], float inertia[9]);

#endif  // B4_GEOMETRY_MASS_PROPERTIES_H
