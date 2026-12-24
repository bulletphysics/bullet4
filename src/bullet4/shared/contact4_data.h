// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/collision/NarrowPhaseCollision/shared/b4_cuContact4Data.h
*/
#ifndef B4_CUDA_CONTACT4DATA_H
#define B4_CUDA_CONTACT4DATA_H

#include "bullet4/shared/float4_utils.h"

typedef struct b4_cuContact4Data b4_cuContact4Data_t;

struct b4_cuContact4Data
{
	b4_cuFloat4 m_worldPosB[4];
	b4_cuFloat4 m_worldNormalOnB;  //	w: m_nPoints
	unsigned short m_restituitionCoeffCmp;
	unsigned short m_frictionCoeffCmp;
	int m_batchIdx;
	int m_bodyAPtrAndSignBit;  //x:m_bodyAPtr, y:m_bodyBPtr
	int m_bodyBPtrAndSignBit;

	int m_childIndexA;
	int m_childIndexB;
	int m_unused1;
	int m_unused2;
};

B4_CUDA_DEV int b4_cuContact4Data_getNumPoints(const struct b4_cuContact4Data* contact)
{
	return (int)contact->m_worldNormalOnB.w;
}

B4_CUDA_DEV void b4_cuContact4Data_setNumPoints(struct b4_cuContact4Data* contact, int numPoints)
{
	contact->m_worldNormalOnB.w = (float)numPoints;
}

#endif  //B4_CUDA_CONTACT4DATA_H
