// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_COLLIDABLE_H
#define B4_COLLIDABLE_H

#include "bullet4/common/shared/float4.h"
#include "bullet4/common/shared/quat.h"

enum b4_ShapeTypes
{
	SHAPE_HEIGHT_FIELD = 1,

	SHAPE_CONVEX_HULL = 3,
	SHAPE_PLANE = 4,
	SHAPE_CONCAVE_TRIMESH = 5,
	SHAPE_COMPOUND_OF_CONVEX_HULLS = 6,
	SHAPE_SPHERE = 7,
	SHAPE_CAPSULE = 8,  // m_radius, and m_height: half the length of its segment along local z
	MAX_NUM_SHAPE_TYPES,
};

typedef struct b4_Collidable b4_Collidable_t;

struct b4_Collidable
{
	union {
		int m_numChildShapes;
		int m_bvhIndex;
	};
	union {
		float m_radius;
		int m_compoundBvhIndex;
	};

	int m_shapeType;
	union {
		int m_shapeIndex;
		float m_height;
	};
};

typedef struct b4_GpuChildShape b4_GpuChildShape_t;
struct b4_GpuChildShape
{
	b4_Float4 m_childPosition;
	b4_Quat m_childOrientation;
	union {
		int m_shapeIndex;  //used for SHAPE_COMPOUND_OF_CONVEX_HULLS
		int m_capsuleAxis;
	};
	union {
		float m_radius;        //used for childshape of SHAPE_COMPOUND_OF_SPHERES or SHAPE_COMPOUND_OF_CAPSULES
		int m_numChildShapes;  //used for compound shape
	};
	union {
		float m_height;  //used for childshape of SHAPE_COMPOUND_OF_CAPSULES
		int m_collidableShapeIndex;
	};
	int m_shapeType;
};

struct b4_CompoundOverlappingPair
{
	int m_bodyIndexA;
	int m_bodyIndexB;
	//	int	m_pairType;
	int m_childShapeIndexA;
	int m_childShapeIndexB;
};

#endif  //B4_COLLIDABLE_H
