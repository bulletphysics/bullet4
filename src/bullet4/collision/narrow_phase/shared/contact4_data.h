// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CONTACT4DATA_H
#define B4_CONTACT4DATA_H

#include "bullet4/common/shared/float4.h"

typedef struct b4_Contact4Data b4_Contact4Data_t;

struct b4_Contact4Data
{
	b4_Float4 m_worldPosB[4];
	//	b4_Float4	m_localPosA[4];
	//	b4_Float4	m_localPosB[4];
	b4_Float4 m_worldNormalOnB;  //	w: m_nPoints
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

inline int b4_Contact4Data_getNumPoints(const struct b4_Contact4Data* contact)
{
	return (int)contact->m_worldNormalOnB.w;
};

inline void b4_Contact4Data_setNumPoints(struct b4_Contact4Data* contact, int numPoints)
{
	contact->m_worldNormalOnB.w = (float)numPoints;
};

#endif  //B4_CONTACT4DATA_H