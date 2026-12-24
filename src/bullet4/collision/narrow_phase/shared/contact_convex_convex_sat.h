// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#ifndef B4_CONTACT_CONVEX_CONVEX_SAT_H
#define B4_CONTACT_CONVEX_CONVEX_SAT_H

#include "bullet4/collision/narrow_phase/shared/contact4_data.h"
#include "bullet4/collision/narrow_phase/shared/find_separating_axis.h"
#include "bullet4/collision/narrow_phase/shared/reduce_contacts.h"

#define B4_MAX_VERTS 1024

inline b4_Float4 b4_Lerp3(const b4_Float4& a, const b4_Float4& b, float t)
{
	return b4_MakeVector3(a.x + (b.x - a.x) * t,
						 a.y + (b.y - a.y) * t,
						 a.z + (b.z - a.z) * t,
						 0.f);
}

// Clips a face to the back of a plane, return the number of vertices out, stored in ppVtxOut
inline int b4_ClipFace(const b4_Float4* pVtxIn, int numVertsIn, b4_Float4& planeNormalWS, float planeEqWS, b4_Float4* ppVtxOut)
{
	int ve;
	float ds, de;
	int numVertsOut = 0;
	if (numVertsIn < 2)
		return 0;

	b4_Float4 firstVertex = pVtxIn[numVertsIn - 1];
	b4_Float4 endVertex = pVtxIn[0];

	ds = b4_Dot3F4(planeNormalWS, firstVertex) + planeEqWS;

	for (ve = 0; ve < numVertsIn; ve++)
	{
		endVertex = pVtxIn[ve];

		de = b4_Dot3F4(planeNormalWS, endVertex) + planeEqWS;

		if (ds < 0)
		{
			if (de < 0)
			{
				// Start < 0, end < 0, so output endVertex
				ppVtxOut[numVertsOut++] = endVertex;
			}
			else
			{
				// Start < 0, end >= 0, so output intersection
				ppVtxOut[numVertsOut++] = b4_Lerp3(firstVertex, endVertex, (ds * 1.f / (ds - de)));
			}
		}
		else
		{
			if (de < 0)
			{
				// Start >= 0, end < 0 so output intersection and end
				ppVtxOut[numVertsOut++] = b4_Lerp3(firstVertex, endVertex, (ds * 1.f / (ds - de)));
				ppVtxOut[numVertsOut++] = endVertex;
			}
		}
		firstVertex = endVertex;
		ds = de;
	}
	return numVertsOut;
}

inline int b4_ClipFaceAgainstHull(const b4_Float4& separatingNormal, const b4_ConvexPolyhedronData* hullA,
								 const b4_Float4& posA, const b4_Quaternion& ornA, b4_Float4* worldVertsB1, int numWorldVertsB1,
								 b4_Float4* worldVertsB2, int capacityWorldVertsB2,
								 const float minDist, float maxDist,
								 const b4_AlignedObjectArray<b4_Float4>& verticesA, const b4_AlignedObjectArray<b4_GpuFace>& facesA, const b4_AlignedObjectArray<int>& indicesA,
								 //const b4_Float4* verticesB,	const b4_GpuFace* facesB,	const int* indicesB,
								 b4_Float4* contactsOut,
								 int contactCapacity)
{
	int numContactsOut = 0;

	b4_Float4* pVtxIn = worldVertsB1;
	b4_Float4* pVtxOut = worldVertsB2;

	int numVertsIn = numWorldVertsB1;
	int numVertsOut = 0;

	int closestFaceA = -1;
	{
		float dmin = FLT_MAX;
		for (int face = 0; face < hullA->m_numFaces; face++)
		{
			const b4_Float4 Normal = b4_MakeVector3(
				facesA[hullA->m_faceOffset + face].m_plane.x,
				facesA[hullA->m_faceOffset + face].m_plane.y,
				facesA[hullA->m_faceOffset + face].m_plane.z, 0.f);
			const b4_Float4 faceANormalWS = b4_QuatRotate(ornA, Normal);

			float d = b4_Dot3F4(faceANormalWS, separatingNormal);
			if (d < dmin)
			{
				dmin = d;
				closestFaceA = face;
			}
		}
	}
	if (closestFaceA < 0)
		return numContactsOut;

	b4_GpuFace polyA = facesA[hullA->m_faceOffset + closestFaceA];

	// clip polygon to back of planes of all faces of hull A that are adjacent to witness face
	//int numContacts = numWorldVertsB1;
	int numVerticesA = polyA.m_numIndices;
	for (int e0 = 0; e0 < numVerticesA; e0++)
	{
		const b4_Float4 a = verticesA[hullA->m_vertexOffset + indicesA[polyA.m_indexOffset + e0]];
		const b4_Float4 b = verticesA[hullA->m_vertexOffset + indicesA[polyA.m_indexOffset + ((e0 + 1) % numVerticesA)]];
		const b4_Float4 edge0 = a - b;
		const b4_Float4 WorldEdge0 = b4_QuatRotate(ornA, edge0);
		b4_Float4 planeNormalA = b4_MakeFloat4(polyA.m_plane.x, polyA.m_plane.y, polyA.m_plane.z, 0.f);
		b4_Float4 worldPlaneAnormal1 = b4_QuatRotate(ornA, planeNormalA);

		b4_Float4 planeNormalWS1 = -b4_Cross3(WorldEdge0, worldPlaneAnormal1);
		b4_Float4 worldA1 = b4_TransformPoint(a, posA, ornA);
		float planeEqWS1 = -b4_Dot3F4(worldA1, planeNormalWS1);

		b4_Float4 planeNormalWS = planeNormalWS1;
		float planeEqWS = planeEqWS1;

		//clip face
		//clipFace(*pVtxIn, *pVtxOut,planeNormalWS,planeEqWS);
		numVertsOut = b4_ClipFace(pVtxIn, numVertsIn, planeNormalWS, planeEqWS, pVtxOut);

		//btSwap(pVtxIn,pVtxOut);
		b4_Float4* tmp = pVtxOut;
		pVtxOut = pVtxIn;
		pVtxIn = tmp;
		numVertsIn = numVertsOut;
		numVertsOut = 0;
	}

	// only keep points that are behind the witness face
	{
		b4_Float4 localPlaneNormal = b4_MakeFloat4(polyA.m_plane.x, polyA.m_plane.y, polyA.m_plane.z, 0.f);
		float localPlaneEq = polyA.m_plane.w;
		b4_Float4 planeNormalWS = b4_QuatRotate(ornA, localPlaneNormal);
		float planeEqWS = localPlaneEq - b4_Dot3F4(planeNormalWS, posA);
		for (int i = 0; i < numVertsIn; i++)
		{
			float depth = b4_Dot3F4(planeNormalWS, pVtxIn[i]) + planeEqWS;
			if (depth <= minDist)
			{
				depth = minDist;
			}
			if (numContactsOut < contactCapacity)
			{
				if (depth <= maxDist)
				{
					b4_Float4 pointInWorld = pVtxIn[i];
					//resultOut.addContactPoint(separatingNormal,point,depth);
					contactsOut[numContactsOut++] = b4_MakeVector3(pointInWorld.x, pointInWorld.y, pointInWorld.z, depth);
					//printf("depth=%f\n",depth);
				}
			}
			else
			{
				b4_Error("exceeding contact capacity (%d,%df)\n", numContactsOut, contactCapacity);
			}
		}
	}

	return numContactsOut;
}

inline int b4_ClipHullAgainstHull(const b4_Float4& separatingNormal,
								 const b4_ConvexPolyhedronData& hullA, const b4_ConvexPolyhedronData& hullB,
								 const b4_Float4& posA, const b4_Quaternion& ornA, const b4_Float4& posB, const b4_Quaternion& ornB,
								 b4_Float4* worldVertsB1, b4_Float4* worldVertsB2, int capacityWorldVerts,
								 const float minDist, float maxDist,
								 const b4_AlignedObjectArray<b4_Float4>& verticesA, const b4_AlignedObjectArray<b4_GpuFace>& facesA, const b4_AlignedObjectArray<int>& indicesA,
								 const b4_AlignedObjectArray<b4_Float4>& verticesB, const b4_AlignedObjectArray<b4_GpuFace>& facesB, const b4_AlignedObjectArray<int>& indicesB,

								 b4_Float4* contactsOut,
								 int contactCapacity)
{
	int numContactsOut = 0;
	int numWorldVertsB1 = 0;

	B4_PROFILE("clipHullAgainstHull");

	//float curMaxDist=maxDist;
	int closestFaceB = -1;
	float dmax = -FLT_MAX;

	{
		//B4_PROFILE("closestFaceB");
		if (hullB.m_numFaces != 1)
		{
			//printf("wtf\n");
		}
		static bool once = true;
		//printf("separatingNormal=%f,%f,%f\n",separatingNormal.x,separatingNormal.y,separatingNormal.z);

		for (int face = 0; face < hullB.m_numFaces; face++)
		{
#ifdef BT_DEBUG_SAT_FACE
			if (once)
				printf("face %d\n", face);
			const b4_GpuFace* faceB = &facesB[hullB.m_faceOffset + face];
			if (once)
			{
				for (int i = 0; i < faceB->m_numIndices; i++)
				{
					b4_Float4 vert = verticesB[hullB.m_vertexOffset + indicesB[faceB->m_indexOffset + i]];
					printf("vert[%d] = %f,%f,%f\n", i, vert.x, vert.y, vert.z);
				}
			}
#endif  //BT_DEBUG_SAT_FACE \
	//if (facesB[hullB.m_faceOffset+face].m_numIndices>2)
			{
				const b4_Float4 Normal = b4_MakeVector3(facesB[hullB.m_faceOffset + face].m_plane.x,
													  facesB[hullB.m_faceOffset + face].m_plane.y, facesB[hullB.m_faceOffset + face].m_plane.z, 0.f);
				const b4_Float4 WorldNormal = b4_QuatRotate(ornB, Normal);
#ifdef BT_DEBUG_SAT_FACE
				if (once)
					printf("faceNormal = %f,%f,%f\n", Normal.x, Normal.y, Normal.z);
#endif
				float d = b4_Dot3F4(WorldNormal, separatingNormal);
				if (d > dmax)
				{
					dmax = d;
					closestFaceB = face;
				}
			}
		}
		once = false;
	}

	b4_Assert(closestFaceB >= 0);
	{
		//B4_PROFILE("worldVertsB1");
		const b4_GpuFace& polyB = facesB[hullB.m_faceOffset + closestFaceB];
		const int numVertices = polyB.m_numIndices;
		for (int e0 = 0; e0 < numVertices; e0++)
		{
			const b4_Float4& b = verticesB[hullB.m_vertexOffset + indicesB[polyB.m_indexOffset + e0]];
			worldVertsB1[numWorldVertsB1++] = b4_TransformPoint(b, posB, ornB);
		}
	}

	if (closestFaceB >= 0)
	{
		//B4_PROFILE("clipFaceAgainstHull");
		numContactsOut = b4_ClipFaceAgainstHull((b4_Float4&)separatingNormal, &hullA,
											   posA, ornA,
											   worldVertsB1, numWorldVertsB1, worldVertsB2, capacityWorldVerts, minDist, maxDist,
											   verticesA, facesA, indicesA,
											   contactsOut, contactCapacity);
	}

	return numContactsOut;
}

inline int b4_ClipHullHullSingle(
	int bodyIndexA, int bodyIndexB,
	const b4_Float4& posA,
	const b4_Quaternion& ornA,
	const b4_Float4& posB,
	const b4_Quaternion& ornB,

	int collidableIndexA, int collidableIndexB,

	const b4_AlignedObjectArray<b4_RigidBodyData>* bodyBuf,
	b4_AlignedObjectArray<b4_Contact4Data>* globalContactOut,
	int& nContacts,

	const b4_AlignedObjectArray<b4_ConvexPolyhedronData>& hostConvexDataA,
	const b4_AlignedObjectArray<b4_ConvexPolyhedronData>& hostConvexDataB,

	const b4_AlignedObjectArray<b4_Vector3>& verticesA,
	const b4_AlignedObjectArray<b4_Vector3>& uniqueEdgesA,
	const b4_AlignedObjectArray<b4_GpuFace>& facesA,
	const b4_AlignedObjectArray<int>& indicesA,

	const b4_AlignedObjectArray<b4_Vector3>& verticesB,
	const b4_AlignedObjectArray<b4_Vector3>& uniqueEdgesB,
	const b4_AlignedObjectArray<b4_GpuFace>& facesB,
	const b4_AlignedObjectArray<int>& indicesB,

	const b4_AlignedObjectArray<b4_Collidable>& hostCollidablesA,
	const b4_AlignedObjectArray<b4_Collidable>& hostCollidablesB,
	const b4_Vector3& sepNormalWorldSpace,
	int maxContactCapacity)
{
	int contactIndex = -1;
	b4_ConvexPolyhedronData hullA, hullB;

	b4_Collidable colA = hostCollidablesA[collidableIndexA];
	hullA = hostConvexDataA[colA.m_shapeIndex];
	//printf("numvertsA = %d\n",hullA.m_numVertices);

	b4_Collidable colB = hostCollidablesB[collidableIndexB];
	hullB = hostConvexDataB[colB.m_shapeIndex];
	//printf("numvertsB = %d\n",hullB.m_numVertices);

	b4_Float4 contactsOut[B4_MAX_VERTS];
	int localContactCapacity = B4_MAX_VERTS;

#ifdef _WIN32
	b4_Assert(_finite(bodyBuf->at(bodyIndexA).m_pos.x));
	b4_Assert(_finite(bodyBuf->at(bodyIndexB).m_pos.x));
#endif

	{
		b4_Float4 worldVertsB1[B4_MAX_VERTS];
		b4_Float4 worldVertsB2[B4_MAX_VERTS];
		int capacityWorldVerts = B4_MAX_VERTS;

		b4_Float4 hostNormal = b4_MakeFloat4(sepNormalWorldSpace.x, sepNormalWorldSpace.y, sepNormalWorldSpace.z, 0.f);
		int shapeA = hostCollidablesA[collidableIndexA].m_shapeIndex;
		int shapeB = hostCollidablesB[collidableIndexB].m_shapeIndex;

		b4_Scalar minDist = -1;
		b4_Scalar maxDist = 0.;

		b4_Transform trA, trB;
		{
			//B4_PROFILE("b4_TransformPoint computation");
			//trA.setIdentity();
			trA.setOrigin(b4_MakeVector3(posA.x, posA.y, posA.z));
			trA.setRotation(b4_Quaternion(ornA.x, ornA.y, ornA.z, ornA.w));

			//trB.setIdentity();
			trB.setOrigin(b4_MakeVector3(posB.x, posB.y, posB.z));
			trB.setRotation(b4_Quaternion(ornB.x, ornB.y, ornB.z, ornB.w));
		}

		b4_Quaternion trAorn = trA.getRotation();
		b4_Quaternion trBorn = trB.getRotation();

		int numContactsOut = b4_ClipHullAgainstHull(hostNormal,
												   hostConvexDataA.at(shapeA),
												   hostConvexDataB.at(shapeB),
												   (b4_Float4&)trA.getOrigin(), (b4_Quaternion&)trAorn,
												   (b4_Float4&)trB.getOrigin(), (b4_Quaternion&)trBorn,
												   worldVertsB1, worldVertsB2, capacityWorldVerts,
												   minDist, maxDist,
												   verticesA, facesA, indicesA,
												   verticesB, facesB, indicesB,

												   contactsOut, localContactCapacity);

		if (numContactsOut > 0)
		{
			B4_PROFILE("overlap");

			b4_Float4 normalOnSurfaceB = (b4_Float4&)hostNormal;
			//			b4_Float4 centerOut;

			b4_Int4 contactIdx;
			contactIdx.x = 0;
			contactIdx.y = 1;
			contactIdx.z = 2;
			contactIdx.w = 3;

			int numPoints = 0;

			{
				B4_PROFILE("extractManifold");
				numPoints = b4_ReduceContacts(contactsOut, numContactsOut, normalOnSurfaceB, &contactIdx);
			}

			b4_Assert(numPoints);

			if (nContacts < maxContactCapacity)
			{
				contactIndex = nContacts;
				globalContactOut->expand();
				b4_Contact4Data& contact = globalContactOut->at(nContacts);
				contact.m_batchIdx = 0;  //i;
				contact.m_bodyAPtrAndSignBit = (bodyBuf->at(bodyIndexA).m_invMass == 0) ? -bodyIndexA : bodyIndexA;
				contact.m_bodyBPtrAndSignBit = (bodyBuf->at(bodyIndexB).m_invMass == 0) ? -bodyIndexB : bodyIndexB;

				contact.m_frictionCoeffCmp = 45874;
				contact.m_restituitionCoeffCmp = 0;

				//	float distance = 0.f;
				for (int p = 0; p < numPoints; p++)
				{
					contact.m_worldPosB[p] = contactsOut[contactIdx.s[p]];  //check if it is actually on B
					contact.m_worldNormalOnB = normalOnSurfaceB;
				}
				//printf("bodyIndexA %d,bodyIndexB %d,normal=%f,%f,%f numPoints %d\n",bodyIndexA,bodyIndexB,normalOnSurfaceB.x,normalOnSurfaceB.y,normalOnSurfaceB.z,numPoints);
				contact.m_worldNormalOnB.w = (b4_Scalar)numPoints;
				nContacts++;
			}
			else
			{
				b4_Error("Error: exceeding contact capacity (%d/%d)\n", nContacts, maxContactCapacity);
			}
		}
	}
	return contactIndex;
}

inline int b4_ContactConvexConvexSAT(
	int pairIndex,
	int bodyIndexA, int bodyIndexB,
	int collidableIndexA, int collidableIndexB,
	const b4_AlignedObjectArray<b4_RigidBodyData>& rigidBodies,
	const b4_AlignedObjectArray<b4_Collidable>& collidables,
	const b4_AlignedObjectArray<b4_ConvexPolyhedronData>& convexShapes,
	const b4_AlignedObjectArray<b4_Float4>& convexVertices,
	const b4_AlignedObjectArray<b4_Float4>& uniqueEdges,
	const b4_AlignedObjectArray<int>& convexIndices,
	const b4_AlignedObjectArray<b4_GpuFace>& faces,
	b4_AlignedObjectArray<b4_Contact4Data>& globalContactsOut,
	int& nGlobalContactsOut,
	int maxContactCapacity)
{
	int contactIndex = -1;

	b4_Float4 posA = rigidBodies[bodyIndexA].m_pos;
	b4_Quaternion ornA = rigidBodies[bodyIndexA].m_quat;
	b4_Float4 posB = rigidBodies[bodyIndexB].m_pos;
	b4_Quaternion ornB = rigidBodies[bodyIndexB].m_quat;

	b4_ConvexPolyhedronData hullA, hullB;

	b4_Float4 sepNormalWorldSpace;

	b4_Collidable colA = collidables[collidableIndexA];
	hullA = convexShapes[colA.m_shapeIndex];
	//printf("numvertsA = %d\n",hullA.m_numVertices);

	b4_Collidable colB = collidables[collidableIndexB];
	hullB = convexShapes[colB.m_shapeIndex];
	//printf("numvertsB = %d\n",hullB.m_numVertices);

#ifdef _WIN32
	b4_Assert(_finite(rigidBodies[bodyIndexA].m_pos.x));
	b4_Assert(_finite(rigidBodies[bodyIndexB].m_pos.x));
#endif

	bool foundSepAxis = b4_FindSeparatingAxis(hullA, hullB,
											 posA,
											 ornA,
											 posB,
											 ornB,

											 convexVertices, uniqueEdges, faces, convexIndices,
											 convexVertices, uniqueEdges, faces, convexIndices,

											 sepNormalWorldSpace);

	if (foundSepAxis)
	{
		contactIndex = b4_ClipHullHullSingle(
			bodyIndexA, bodyIndexB,
			posA, ornA,
			posB, ornB,
			collidableIndexA, collidableIndexB,
			&rigidBodies,
			&globalContactsOut,
			nGlobalContactsOut,

			convexShapes,
			convexShapes,

			convexVertices,
			uniqueEdges,
			faces,
			convexIndices,

			convexVertices,
			uniqueEdges,
			faces,
			convexIndices,

			collidables,
			collidables,
			sepNormalWorldSpace,
			maxContactCapacity);
	}

	return contactIndex;
}

#endif  //B4_CONTACT_CONVEX_CONVEX_SAT_H
