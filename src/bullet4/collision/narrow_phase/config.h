// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CONFIG_H
#define B4_CONFIG_H

struct b4_Config
{
	int m_maxConvexBodies;
	int m_maxConvexShapes;
	int m_maxBroadphasePairs;
	int m_maxContactCapacity;
	int m_compoundPairCapacity;

	int m_maxVerticesPerFace;
	int m_maxFacesPerShape;
	int m_maxConvexVertices;
	int m_maxConvexIndices;
	int m_maxConvexUniqueEdges;

	int m_maxCompoundChildShapes;

	int m_maxTriConvexPairCapacity;

	b4_Config()
		: m_maxConvexBodies(128 * 1024),
		  m_maxVerticesPerFace(64),
		  m_maxFacesPerShape(12),
		  m_maxConvexVertices(8192),
		  m_maxConvexIndices(81920),
		  m_maxConvexUniqueEdges(8192),
		  m_maxCompoundChildShapes(8192),
		  m_maxTriConvexPairCapacity(256 * 1024)
	{
		m_maxConvexShapes = m_maxConvexBodies;
		m_maxBroadphasePairs = 16 * m_maxConvexBodies;
		m_maxContactCapacity = m_maxBroadphasePairs;
		m_compoundPairCapacity = 1024 * 1024;
	}
};

#endif  //B4_CONFIG_H
