// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/shared/b4_cuCollidable.h
*/
#ifndef B4_CUDA_COLLIDABLE_H
#define B4_CUDA_COLLIDABLE_H

#include "bullet4/shared/quat.h"

enum b4_cuShapeTypes
{
	B4_CU_SHAPE_HEIGHT_FIELD = 1,

	B4_CU_SHAPE_CONVEX_HULL = 3,
	B4_CU_SHAPE_PLANE = 4,
	B4_CU_SHAPE_CONCAVE_TRIMESH = 5,
	B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS = 6,
	B4_CU_SHAPE_SPHERE = 7,
	//	The points within m_radius of a segment along its local z axis, from -m_height to +m_height (m_height: half
	//	the segment's length, where m_shapeIndex is for other shapes). Its contacts are closed form
	//	(b4_PrimitiveContactsCUDA.cu), and it reaches as far as a sphere's speculative contacts.
	B4_CU_SHAPE_CAPSULE = 8,
	B4_CU_MAX_NUM_SHAPE_TYPES,
};

//	Spheres can touch planes and triangles from this far apart on (speculative contacts), and their bounding boxes
//	then reach as far (see b4_cuSpeculative), so that a sphere coming down between two collision detections - a robot's foot, once per step:
//	up to 2.5 m/s at 50 steps per second - is caught at the surface instead of found sunk in at the next.
#define B4_CU_SPHERE_SPECULATIVE_DISTANCE 0.05f

//	Convex hulls can touch planes and each other from this far apart on (speculative contacts), and their bounding
//	boxes (and compounds' and meshes') then reach as far: against a plane, the vertices of the hull's face that faces
//	it, up to this far above it; against another hull, the points face clipping keeps along an axis that separates
//	them by less. So a part landing on one end of a long face, rocking or rolling onto the next face, or a fingertip
//	coming down on it is caught at the surface instead of found sunk in at the next collision detection. (As far as
//	the solver's speculative distance, 4 x linear slop, and as hull clipping keeps points.)
#define B4_CU_CONVEX_SPECULATIVE_DISTANCE 0.02f

//	How far apart shapes get contacts, per world (b4_GpuNarrowPhaseCUDA::setSpeculativeDistances): convex hulls,
//	with compounds' children and meshes' triangles, and spheres. 0, the default, for none: a scene that never moves
//	fast against its collision detection rate need not pay for the extra pairs and contacts. The usual distances are
//	B4_CU_CONVEX_SPECULATIVE_DISTANCE and B4_CU_SPHERE_SPECULATIVE_DISTANCE.
struct b4_cuSpeculative
{
	float convex;
	float sphere;
	//	At most this many speculative (child, child) pairs per compound body pair, 0 (the default) for no limit
	//	(b4_GpuNarrowPhaseCUDA::setMaxSpeculativePairs; the BVH compound midphase). Children whose boxes overlap
	//	without the speculative reach - touching, or nearly - are always paired; of the others, the most urgent
	//	are kept, spread out: see b4_CompoundMidphaseCUDA.cu.
	int maxSpeculativePairs;
	//	The convex reach as a device float, read by every kernel in place of `convex` when set
	//	(b4_GpuNarrowPhaseCUDA::setConvexSpeculativeGpu): a reach computed on the device for the coming step - DAT's,
	//	from the bodies' motion (DAT's auto reach, World.set_dat) - with no read-back; `convex` is
	//	then its upper bound. nullptr: `convex`.
	const float* convexGpu;
	//	Each body's own convex reach, a device float per body, in place of both (setConvexSpeculativeBodiesGpu): DAT's,
	//	from each body's own motion, or the ones a world sets (World.set_body_speculative). A body's bounding box reaches
	//	its own; a pair's contacts reach the mean of its two bodies' (a body may move half its reach in a step, so a
	//	pair can close by at most the mean - with every body at the world's distance, the world's). A body's value NaN:
	//	the world's (`convex`, or convexGpu's); negative: none - no speculative contacts for any pair with it, and its
	//	bounding box without a margin. nullptr: one reach for all.
	const float* convexBodies;
	//	Triangle meshes one-sided (b4_GpuNarrowPhaseCUDA::setOneSidedMeshes): a sphere, capsule or hull whose centre is
	//	behind a triangle's plane (by more than B4_CU_ONE_SIDED_SLOP for hulls) gets no contact with it, as Box3D's,
	//	Jolt's (IgnoreBackFaces) and PhysX's meshes: a body pushed past a triangle is pushed out through the front,
	//	not out of the back. 0 (the default): two-sided.
	int oneSidedMeshes;
	//	How a capsule meets a convex hull (b4_GpuNarrowPhaseCUDA::setCapsuleHullMode, B4_CAPSULE_HULL=box3d|gjk|spheres):
	//	b4_CuCapsuleHullMode. 0 (the default, and what aggregate initializers that end earlier leave): Box3D's.
	int capsuleHullMode;
};

//	b4_cuSpeculative::capsuleHullMode (primitive_contacts_cuda.cu, capsuleConvexManifold)
enum b4_CuCapsuleHullMode
{
	//	Box3D's b3CollideHullAndCapsule: GJK closest points of the segment and the hull when apart, two points clipped
	//	to the hull face they are nearly parallel to; when the segment touches the hull, SAT over the hull's faces and
	//	its edges against the segment, a face clipped to two points or an edge-segment point
	B4_CU_CAPSULE_HULL_BOX3D = 0,
	//	GJK, then EPA when the segment touches the hull (b4_gjk::bullet::signedDistance): one point
	B4_CU_CAPSULE_HULL_GJK = 1,
	//	the segment's ends and middle as spheres against the hull, along the deepest one's normal (the original)
	B4_CU_CAPSULE_HULL_SPHERES = 2,
};

//	How far behind a triangle's plane a hull's centre may be and still collide with a one-sided mesh (Box3D's
//	linear slop): what a resting hull sinks in by, so its contact does not flicker on and off.
#define B4_CU_ONE_SIDED_SLOP 0.005f

//	A body's own convex reach as convexBodies holds it: NaN for the world's (`world`), negative for none.
B4_CUDA_HD float b4_cuOwnReach(float own, float world) { return own != own ? world : own; }

B4_CUDA_HD float b4_cuBodyMargin(float reach) { return reach < 0.f ? 0.f : reach; }

//	A body's convex reach (its bounding box's margin): its own, or the world's; none: 0.
#define B4_CU_BODY_REACH(spec, body)                                                                                 \
	((spec).convexBodies ? b4_cuBodyMargin(b4_cuOwnReach((spec).convexBodies[(body)], (spec).convex)) : (spec).convex)

//	A kernel's b4_cuSpeculative (a by-value copy) with the convex reach of the pair of bodies a and b, when the bodies
//	have their own (convexBodies): the mean of theirs, 0 if either has none. Right where a kernel knows the pair's
//	bodies, after B4_CU_SPECULATIVE_FROM_DEVICE, before it reads spec.convex.
#define B4_CU_SPECULATIVE_FOR_PAIR(spec, a, b)                                                                       \
	do                                                                                                                 \
	{                                                                                                                  \
		if ((spec).convexBodies)                                                                                       \
		{                                                                                                              \
			const float mmpReachA = b4_cuOwnReach((spec).convexBodies[(a)], (spec).convex);                          \
			const float mmpReachB = b4_cuOwnReach((spec).convexBodies[(b)], (spec).convex);                          \
			(spec).convex = mmpReachA < 0.f || mmpReachB < 0.f ? 0.f : 0.5f * (mmpReachA + mmpReachB);                \
		}                                                                                                              \
	} while (0)

//	A kernel's b4_cuSpeculative (a by-value parameter) with its convex reach from the device, when that is set.
#define B4_CU_SPECULATIVE_FROM_DEVICE(spec)                                                                          \
	do                                                                                                                 \
	{                                                                                                                  \
		if ((spec).convexGpu)                                                                                          \
			(spec).convex = *(spec).convexGpu;                                                                         \
	} while (0)

//	Whether two shapes' projections on a separating axis test, [min0, max0] and [min1, max1], are further apart
//	than margin (a speculative distance): separated, without contacts.
#define B4_CU_PROJECTIONS_APART(min0, max0, min1, max1, margin) \
	((max0) + (margin) < (min1) || (max1) + (margin) < (min0))

//	Flags of a collidable (b4_GpuNarrowPhaseCUDA::setCollidableFlags), kept in an array of their own beside the
//	collidables. With this one, the contact manifolds of a body of that shape are built anew every step, never recycled
//	(the PGS manifold model's contact recycling): as for a part that rolls, or turns in a grasp, whose recycled
//	anchors would lift off with it.
#define B4_COLLIDABLE_NO_CONTACT_RECYCLING 1
//	DAT (Divide and Truncate, RigidBody/b4_DatCUDA.h): a World's step is truncated so that the convex hulls of a body
//	of this shape end it not crossing the hulls it has contacts with whose shape has it too - a pair is checked when
//	both have it (World.set_shape_dat, set_dat): a plate and its table, not the plate and the fingers holding it.
#define B4_COLLIDABLE_DAT 2
//	The PGS manifold model's manifold reduction (max_manifolds_per_pair) leaves a body pair with a body of this shape
//	as it is, however many manifolds it has: contacts a reduction to one manifold per normal direction would merge
//	wrongly, such as a nut's thread contacts, whose normals are all within a few degrees of each other but which hold
//	it on the helix only together.
#define B4_COLLIDABLE_NO_MANIFOLD_REDUCTION 4

typedef struct b4_cuCollidable b4_cuCollidable_t;

struct b4_cuCollidable
{
	union
	{
		int m_numChildShapes;
		int m_bvhIndex;
	};
	union
	{
		float m_radius;
		int m_compoundBvhIndex;
	};

	int m_shapeType;
	union
	{
		int m_shapeIndex;
		float m_height;
	};
};

typedef struct b4_cuGpuChildShape b4_cuGpuChildShape_t;
struct b4_cuGpuChildShape
{
	b4_cuFloat4 m_childPosition;
	b4_cuQuat m_childOrientation;
	union
	{
		int m_shapeIndex;  //used for B4_CU_SHAPE_COMPOUND_OF_CONVEX_HULLS
		int m_capsuleAxis;
	};
	union
	{
		float m_radius;        //used for childshape of SHAPE_COMPOUND_OF_SPHERES or SHAPE_COMPOUND_OF_CAPSULES
		int m_numChildShapes;  //used for compound shape
	};
	union
	{
		float m_height;  //used for childshape of SHAPE_COMPOUND_OF_CAPSULES
		int m_collidableShapeIndex;
	};
	int m_shapeType;
};

struct b4_cuCompoundOverlappingPair
{
	int m_bodyIndexA;
	int m_bodyIndexB;
	int m_childShapeIndexA;
	int m_childShapeIndexB;
};

#endif  //B4_CUDA_COLLIDABLE_H
