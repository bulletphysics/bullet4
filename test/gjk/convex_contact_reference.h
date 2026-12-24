// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The C interface between test_convex_contact_jolt.cu and the original, Jolt (convex_contact_jolt_reference.cpp, compiled
with Jolt's headers and linked with the Jolt library built from its sources): plain structs of floats, so that the test
does not see Jolt's headers and Jolt does not see the port's.
*/
#ifndef B4_CONVEX_CONTACT_REFERENCE_H
#define B4_CONVEX_CONTACT_REFERENCE_H

//	A Jolt shape to make, by its settings (b4_gjk::SupportShapeType numbering)
struct JoltShapeDesc
{
	int type;			   //	0 convex hull, 1 sphere, 2 box, 3 capsule, 4 tapered capsule, 5 cylinder, 6 tapered cylinder, 7 triangle
	float halfExtent[3];   //	box
	float radius;		   //	sphere, capsule, cylinder
	float halfHeight;	   //	capsule, tapered capsule, cylinder, tapered cylinder
	float topRadius;	   //	tapered capsule, tapered cylinder
	float bottomRadius;	   //	tapered capsule, tapered cylinder
	float convexRadius;	   //	box, cylinder, tapered cylinder, triangle; the hull's mMaxConvexRadius
	float vertices[9];	   //	triangle
	const float* points;   //	hull: x, y, z per point (the hull is built from them by ConvexHullShapeSettings)
	int numPoints;
};

//	What the shape became (counts; the hull's data goes to the arrays given)
struct JoltShapeInfo
{
	float centerOfMass[3];	//	Shape::GetCenterOfMass
	float convexRadius;		//	the hull's ConvexHullShape::GetConvexRadius (0 for the others)
	int subType;			//	EShapeSubType (a tapered capsule can become a sphere or capsule, ...)
	int numPoints;			//	hull
	int numFaces;
	int numIndices;
};

//	The contact manifold Jolt's narrow phase made (PhysicsSystem::Update, a ContactListener's OnContactAdded)
struct JoltContact
{
	float comA[7];	//	the bodies' center of mass poses as Jolt has them: position, rotation (x, y, z, w)
	float comB[7];
	int numManifolds;  //	OnContactAdded calls
	int body1IsA;	   //	the manifold's body 1 is A
	int numPoints;
	float normal[3];
	float depth;
	float pointsOnA[4][3];	//	world space (GetWorldSpaceContactPointOn1)
	float pointsOnB[4][3];
};

//	The CollideShapeResult of CollisionDispatch::sCollideShapeVsShape, relative to A's center of mass
struct JoltCollideShapeResult
{
	int numHits;
	float point1[3], point2[3], axis[3], depth;
	int numFace1, numFace2;
	float face1[32][3], face2[32][3];
};

extern "C"
{
	//	Jolt's allocator, factory, types, and a PhysicsSystem; convex vs triangle goes through sCollideConvexVsConvex
	//	too (ConvexShape::sRegister again after RegisterTypes)
	int jolt_contact_reference_init();
	void* jolt_contact_reference_create_shape(const JoltShapeDesc* inDesc);
	void jolt_contact_reference_release_shape(void* inShape);
	//	outPoints: 4 floats per point; outPlanes: 4 per face (normal, constant); outFaceFirst / outFaceCount; outIndices
	//	(null: counts only)
	void jolt_contact_reference_shape_info(void* inShape, JoltShapeInfo* outInfo, float* outPoints, float* outPlanes, int* outFaceFirst,
										   int* outFaceCount, int* outIndices);
	//	Bodies with these center of mass poses (as near as Jolt places them, see JoltContact::comA / comB): A dynamic,
	//	B static, one PhysicsSystem::Update
	void jolt_contact_reference_collide(void* inShapeA, const float* inComA, void* inShapeB, const float* inComB, JoltContact* outContact);
	//	sCollideShapeVsShape with ProcessBodyPair's transforms and settings from the center of mass poses
	void jolt_contact_reference_collide_shape(void* inShapeA, const float* inComA, void* inShapeB, const float* inComB,
											  JoltCollideShapeResult* outResult);
	int jolt_contact_reference_assert_failures();
}

#endif  //B4_CONVEX_CONTACT_REFERENCE_H
