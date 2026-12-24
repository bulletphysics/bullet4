// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_FIND_SEPARATING_AXIS_H
#define B4_FIND_SEPARATING_AXIS_H

inline void b4_ProjectAxis(const b4_ConvexPolyhedronData& hull, const b4_Float4& pos, const b4_Quaternion& orn, const b4_Float4& dir, const b4_AlignedObjectArray<b4_Vector3>& vertices, b4_Scalar& min, b4_Scalar& max)
{
	min = FLT_MAX;
	max = -FLT_MAX;
	int numVerts = hull.m_numVertices;

	const b4_Float4 localDir = b4_QuatRotate(orn.inverse(), dir);

	b4_Scalar offset = b4_Dot3F4(pos, dir);

	for (int i = 0; i < numVerts; i++)
	{
		//b4_Vector3 pt = trans * vertices[m_vertexOffset+i];
		//b4_Scalar dp = pt.dot(dir);
		//b4_Vector3 vertex = vertices[hull.m_vertexOffset+i];
		b4_Scalar dp = b4_Dot3F4((b4_Float4&)vertices[hull.m_vertexOffset + i], localDir);
		//b4_Assert(dp==dpL);
		if (dp < min) min = dp;
		if (dp > max) max = dp;
	}
	if (min > max)
	{
		b4_Scalar tmp = min;
		min = max;
		max = tmp;
	}
	min += offset;
	max += offset;
}

inline bool b4_TestSepAxis(const b4_ConvexPolyhedronData& hullA, const b4_ConvexPolyhedronData& hullB,
						  const b4_Float4& posA, const b4_Quaternion& ornA,
						  const b4_Float4& posB, const b4_Quaternion& ornB,
						  const b4_Float4& sep_axis, const b4_AlignedObjectArray<b4_Vector3>& verticesA, const b4_AlignedObjectArray<b4_Vector3>& verticesB, b4_Scalar& depth)
{
	b4_Scalar Min0, Max0;
	b4_Scalar Min1, Max1;
	b4_ProjectAxis(hullA, posA, ornA, sep_axis, verticesA, Min0, Max0);
	b4_ProjectAxis(hullB, posB, ornB, sep_axis, verticesB, Min1, Max1);

	if (Max0 < Min1 || Max1 < Min0)
		return false;

	b4_Scalar d0 = Max0 - Min1;
	b4_Assert(d0 >= 0.0f);
	b4_Scalar d1 = Max1 - Min0;
	b4_Assert(d1 >= 0.0f);
	depth = d0 < d1 ? d0 : d1;
	return true;
}

inline bool b4_FindSeparatingAxis(const b4_ConvexPolyhedronData& hullA, const b4_ConvexPolyhedronData& hullB,
								 const b4_Float4& posA1,
								 const b4_Quaternion& ornA,
								 const b4_Float4& posB1,
								 const b4_Quaternion& ornB,
								 const b4_AlignedObjectArray<b4_Vector3>& verticesA,
								 const b4_AlignedObjectArray<b4_Vector3>& uniqueEdgesA,
								 const b4_AlignedObjectArray<b4_GpuFace>& facesA,
								 const b4_AlignedObjectArray<int>& indicesA,
								 const b4_AlignedObjectArray<b4_Vector3>& verticesB,
								 const b4_AlignedObjectArray<b4_Vector3>& uniqueEdgesB,
								 const b4_AlignedObjectArray<b4_GpuFace>& facesB,
								 const b4_AlignedObjectArray<int>& indicesB,

								 b4_Vector3& sep)
{
	B4_PROFILE("findSeparatingAxis");

	b4_Float4 posA = posA1;
	posA.w = 0.f;
	b4_Float4 posB = posB1;
	posB.w = 0.f;
	//#ifdef TEST_INTERNAL_OBJECTS
	b4_Float4 c0local = (b4_Float4&)hullA.m_localCenter;

	b4_Float4 c0 = b4_TransformPoint(c0local, posA, ornA);
	b4_Float4 c1local = (b4_Float4&)hullB.m_localCenter;
	b4_Float4 c1 = b4_TransformPoint(c1local, posB, ornB);
	const b4_Float4 deltaC2 = c0 - c1;
	//#endif

	b4_Scalar dmin = FLT_MAX;
	int curPlaneTests = 0;

	int numFacesA = hullA.m_numFaces;
	// Test normals from hullA
	for (int i = 0; i < numFacesA; i++)
	{
		const b4_Float4& normal = (b4_Float4&)facesA[hullA.m_faceOffset + i].m_plane;
		b4_Float4 faceANormalWS = b4_QuatRotate(ornA, normal);

		if (b4_Dot3F4(deltaC2, faceANormalWS) < 0)
			faceANormalWS *= -1.f;

		curPlaneTests++;
#ifdef TEST_INTERNAL_OBJECTS
		gExpectedNbTests++;
		if (gUseInternalObject && !TestInternalObjects(transA, transB, DeltaC2, faceANormalWS, hullA, hullB, dmin))
			continue;
		gActualNbTests++;
#endif

		b4_Scalar d;
		if (!b4_TestSepAxis(hullA, hullB, posA, ornA, posB, ornB, faceANormalWS, verticesA, verticesB, d))
			return false;

		if (d < dmin)
		{
			dmin = d;
			sep = (b4_Vector3&)faceANormalWS;
		}
	}

	int numFacesB = hullB.m_numFaces;
	// Test normals from hullB
	for (int i = 0; i < numFacesB; i++)
	{
		b4_Float4 normal = (b4_Float4&)facesB[hullB.m_faceOffset + i].m_plane;
		b4_Float4 WorldNormal = b4_QuatRotate(ornB, normal);

		if (b4_Dot3F4(deltaC2, WorldNormal) < 0)
		{
			WorldNormal *= -1.f;
		}
		curPlaneTests++;
#ifdef TEST_INTERNAL_OBJECTS
		gExpectedNbTests++;
		if (gUseInternalObject && !TestInternalObjects(transA, transB, DeltaC2, WorldNormal, hullA, hullB, dmin))
			continue;
		gActualNbTests++;
#endif

		b4_Scalar d;
		if (!b4_TestSepAxis(hullA, hullB, posA, ornA, posB, ornB, WorldNormal, verticesA, verticesB, d))
			return false;

		if (d < dmin)
		{
			dmin = d;
			sep = (b4_Vector3&)WorldNormal;
		}
	}

	//	b4_Vector3 edgeAstart,edgeAend,edgeBstart,edgeBend;

	int curEdgeEdge = 0;
	// Test edges
	for (int e0 = 0; e0 < hullA.m_numUniqueEdges; e0++)
	{
		const b4_Float4& edge0 = (b4_Float4&)uniqueEdgesA[hullA.m_uniqueEdgesOffset + e0];
		b4_Float4 edge0World = b4_QuatRotate(ornA, (b4_Float4&)edge0);

		for (int e1 = 0; e1 < hullB.m_numUniqueEdges; e1++)
		{
			const b4_Vector3 edge1 = uniqueEdgesB[hullB.m_uniqueEdgesOffset + e1];
			b4_Float4 edge1World = b4_QuatRotate(ornB, (b4_Float4&)edge1);

			b4_Float4 crossje = b4_Cross3(edge0World, edge1World);

			curEdgeEdge++;
			if (!b4_IsAlmostZero((b4_Vector3&)crossje))
			{
				crossje = b4_FastNormalized3(crossje);
				if (b4_Dot3F4(deltaC2, crossje) < 0)
					crossje *= -1.f;

#ifdef TEST_INTERNAL_OBJECTS
				gExpectedNbTests++;
				if (gUseInternalObject && !TestInternalObjects(transA, transB, DeltaC2, Cross, hullA, hullB, dmin))
					continue;
				gActualNbTests++;
#endif

				b4_Scalar dist;
				if (!b4_TestSepAxis(hullA, hullB, posA, ornA, posB, ornB, crossje, verticesA, verticesB, dist))
					return false;

				if (dist < dmin)
				{
					dmin = dist;
					sep = (b4_Vector3&)crossje;
				}
			}
		}
	}

	if ((b4_Dot3F4(-deltaC2, (b4_Float4&)sep)) > 0.0f)
		sep = -sep;

	return true;
}

#endif  //B4_FIND_SEPARATING_AXIS_H
