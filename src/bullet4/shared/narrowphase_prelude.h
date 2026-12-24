// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of the prelude shared by the four b4_OpenCL narrowphase kernel
files:

  primitiveContacts.cl  sat.cl  satClipHullContacts.cl  satConcave.cl

Each of those repeats these ~220 lines - its own BodyData / btCollidableGpu /
ConvexPolyhedronCL / btGpuFace / btAabbCL structs and the vector and quaternion
helpers - with only cosmetic differences. Note that these struct declarations
are the .cl files' own, not the shared MMP_*.h ones: btGpuFace here has two int
fields where b4_cuGpuFace has four, and btCollidableGpu spells the second field
m_radius. The layouts are reproduced exactly as declared.

Originally written by Erwin Coumans and Takahiro Harada (AMD).
*/
#ifndef B4_CUDA_NARROWPHASE_PRELUDE_H
#define B4_CUDA_NARROWPHASE_PRELUDE_H

#include "bullet4/shared/contact4_data.h"

namespace b4_cuda
{
namespace narrowphase
{
#define B4_NP_SHAPE_CONVEX_HULL 3
#define B4_NP_SHAPE_PLANE 4
#define B4_NP_SHAPE_CONCAVE_TRIMESH 5
#define B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS 6
#define B4_NP_SHAPE_SPHERE 7
#define B4_NP_SHAPE_CAPSULE 8

typedef unsigned int u32;
typedef b4_cuFloat4 Quaternion;

struct btAabbCL
{
	union
	{
		b4_cuFloat4 m_min;
		float m_minElems[4];
		int m_minIndices[4];
	};
	union
	{
		b4_cuFloat4 m_max;
		float m_maxElems[4];
		int m_maxIndices[4];
	};
};

///keep this in sync with btCollidable.h
//	sat.cl declares the first two fields as unions (primitiveContacts.cl spells
//	them as plain int/float); the layout is identical either way, so the union
//	form is used here and serves both.
struct btCollidableGpu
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
		float m_height;  // a capsule's: half the length of its segment
	};
};

struct btGpuChildShape
{
	b4_cuFloat4 m_childPosition;
	b4_cuFloat4 m_childOrientation;
	int m_shapeIndex;
	int m_unused0;
	int m_unused1;
	int m_unused2;
};

struct BodyData
{
	b4_cuFloat4 m_pos;
	b4_cuFloat4 m_quat;
	b4_cuFloat4 m_linVel;
	b4_cuFloat4 m_angVel;

	u32 m_collidableIdx;
	float m_invMass;
	float m_restituitionCoeff;
	float m_frictionCoeff;
};

struct ConvexPolyhedronCL
{
	b4_cuFloat4 m_localCenter;
	b4_cuFloat4 m_extents;
	b4_cuFloat4 mC;
	b4_cuFloat4 mE;

	float m_radius;
	int m_faceOffset;
	int m_numFaces;
	int m_numVertices;

	int m_vertexOffset;
	int m_uniqueEdgesOffset;
	int m_numUniqueEdges;
	int m_gaussEdgeOffset;  //	b4_cuConvexPolyhedronData's: the Gauss-map edge records (sat_gauss_map.h), or -1
};

//	Two int fields, matching these .cl files' own declaration.
struct btGpuFace
{
	b4_cuFloat4 m_plane;
	int m_indexOffset;
	int m_numIndices;
	int m_edgeFlags;  //	triangle mesh faces: b4_MeshEdgeFlagBits.h (the host's b4_GpuFace::m_edgeFlags)
};

#define GET_NPOINTS(x) (x).m_worldNormalOnB.w

// ---------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------

B4_CUDA_DEV float fastDiv(float numerator, float denominator) { return native_divide(numerator, denominator); }

B4_CUDA_DEV b4_cuFloat4 fastDiv4(const b4_cuFloat4& numerator, const b4_cuFloat4& denominator)
{
	return b4_cuMakeFloat4(native_divide(numerator.x, denominator.x), native_divide(numerator.y, denominator.y),
						native_divide(numerator.z, denominator.z), native_divide(numerator.w, denominator.w));
}

B4_CUDA_DEV b4_cuFloat4 cross3(b4_cuFloat4 a, b4_cuFloat4 b) { return cross(a, b); }

B4_CUDA_DEV float dot3F4(b4_cuFloat4 a, b4_cuFloat4 b)
{
	b4_cuFloat4 a1 = b4_cuMakeFloat4(a.x, a.y, a.z, 0.f);
	b4_cuFloat4 b1 = b4_cuMakeFloat4(b.x, b.y, b.z, 0.f);
	return dot(a1, b1);
}

B4_CUDA_DEV b4_cuFloat4 fastNormalize4(b4_cuFloat4 v) { return fast_normalize(v); }

// ---------------------------------------------------------------------------
// Quaternion
// ---------------------------------------------------------------------------

B4_CUDA_DEV Quaternion qtMul(Quaternion a, Quaternion b)
{
	Quaternion ans;
	ans = cross3(a, b);
	ans += a.w * b + b.w * a;
	ans.w = a.w * b.w - dot3F4(a, b);
	return ans;
}

B4_CUDA_DEV Quaternion qtNormalize(Quaternion in) { return fastNormalize4(in); }

B4_CUDA_DEV Quaternion qtInvert(Quaternion q) { return b4_cuMakeFloat4(-q.x, -q.y, -q.z, q.w); }

B4_CUDA_DEV b4_cuFloat4 qtRotate(Quaternion q, b4_cuFloat4 vec)
{
	Quaternion qInv = qtInvert(q);
	b4_cuFloat4 vcpy = vec;
	vcpy.w = 0.f;
	b4_cuFloat4 out = qtMul(qtMul(q, vcpy), qInv);
	return out;
}

B4_CUDA_DEV b4_cuFloat4 qtInvRotate(const Quaternion q, b4_cuFloat4 vec) { return qtRotate(qtInvert(q), vec); }

B4_CUDA_DEV b4_cuFloat4 transform(const b4_cuFloat4* p, const b4_cuFloat4* translation, const Quaternion* orientation)
{
	return qtRotate(*orientation, *p) + (*translation);
}

B4_CUDA_DEV void trInverse(b4_cuFloat4 translationIn, Quaternion orientationIn, b4_cuFloat4* translationOut,
						   Quaternion* orientationOut)
{
	*orientationOut = qtInvert(orientationIn);
	*translationOut = qtRotate(*orientationOut, -translationIn);
}

B4_CUDA_DEV void trMul(b4_cuFloat4 translationA, Quaternion orientationA, b4_cuFloat4 translationB,
					   Quaternion orientationB, b4_cuFloat4* translationOut, Quaternion* orientationOut)
{
	*orientationOut = qtMul(orientationA, orientationB);
	*translationOut = transform(&translationB, &translationA, &orientationA);
}

B4_CUDA_DEV b4_cuFloat4 normalize3(const b4_cuFloat4 a)
{
	b4_cuFloat4 n = b4_cuMakeFloat4(a.x, a.y, a.z, 0.f);
	return fastNormalize4(n);
}

#define max2 max
#define min2 min

//	The child shape of a compound of one child (its index in the compound children, b4_cuGpuChildShape), else -1.
B4_CUDA_DEV int singleChild(const btCollidableGpu* collidables, int collidable)
{
	const btCollidableGpu& c = collidables[collidable];
	return c.m_shapeType == B4_NP_SHAPE_COMPOUND_OF_CONVEX_HULLS && c.m_numChildShapes == 1 ? c.m_shapeIndex : -1;
}

//	A capsule's partners in primitiveContactsKernel's capsule contacts.
B4_CUDA_DEV bool capsuleContactPartner(int type)
{
	return type == B4_NP_SHAPE_CAPSULE || type == B4_NP_SHAPE_SPHERE || type == B4_NP_SHAPE_PLANE ||
		   type == B4_NP_SHAPE_CONVEX_HULL;
}

//	Whether a pair with a compound of one child (a robot's link with its one shape off the link's origin, which takes
//	a compound to place) has the capsule contacts of its child: primitiveContactsKernel takes it, as the child at its
//	pose - the same call of computeContactCapsule as the compound pair's - and the compound midphase leaves it (a
//	warp walking a tree of one node for each of a robot's pairs, then a compound pair to process).
B4_CUDA_DEV bool singleChildCapsulePair(const btCollidableGpu* collidables, const btGpuChildShape* children,
										 int collidableA, int collidableB)
{
	if (!children)
		return false;
	const int a = singleChild(collidables, collidableA), b = singleChild(collidables, collidableB);
	if (a < 0 && b < 0)
		return false;
	const int typeA = collidables[a >= 0 ? children[a].m_shapeIndex : collidableA].m_shapeType;
	const int typeB = collidables[b >= 0 ? children[b].m_shapeIndex : collidableB].m_shapeType;
	return (typeA == B4_NP_SHAPE_CAPSULE || typeB == B4_NP_SHAPE_CAPSULE) && capsuleContactPartner(typeA) &&
		   capsuleContactPartner(typeB);
}

}  // namespace narrowphase
}  // namespace b4_cuda

#endif  //B4_CUDA_NARROWPHASE_PRELUDE_H
