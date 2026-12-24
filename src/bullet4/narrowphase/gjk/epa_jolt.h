/*
Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
SPDX-FileCopyrightText: 2021 Jorrit Rouwe
SPDX-License-Identifier: MIT

Copyright 2021 Jorrit Rouwe

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

-----------------------------------------------------------------------------------------------------------------------

A CUDA port (__host__ __device__, scalar float, fixed capacity, no heap, no recursion) of Jolt Physics' penetration
depth, EPAPenetrationDepth: GetPenetrationDepthStepGJK (GJK with convex radius) and GetPenetrationDepthStepEPA (the
expanding polytope), over any support objects (convex_support.h's Support, TransformedConvexObject, AddConvexRadius).
Ported from JoltPhysics at commit db80c26d7d063594d6e6151f452a262afa468c58:

	Jolt/Geometry/EPAPenetrationDepth.h		EPAPenetrationDepth: SupportPoints, GetPenetrationDepthStepGJK,
											GetPenetrationDepthStepEPA, GetPenetrationDepth
	Jolt/Geometry/EPAConvexHullBuilder.h	EPAConvexHullBuilder: Edge, Triangle (its constructor), TriangleFactory,
											TriangleQueue, Initialize, FindFacingTriangle, AddPoint, FreeTriangle,
											CreateTriangle, sLinkTriangle, UnlinkTriangle, FindEdge
	Jolt/Core/BinaryHeap.h					BinaryHeapPush, BinaryHeapPop
	Jolt/Geometry/GJKClosestPoint.h			GetClosestPoints (as gjk_jolt.h) and GetClosestPointsSimplex
	Jolt/Geometry/ConvexSupport.h			AddConvexRadius (TransformedConvexObject is gjk_jolt.h's)

Checked against Jolt, compiled from its sources, by test/gjk/test_convex_contact_jolt.cu (through
convex_contact_jolt.h's ConvexShape::sCollideConvexVsConvex port, which is what calls it): on the CPU bit for bit.

Deviations from the original:
	1.	The math is gjk_jolt.h's and convex_support.h's (Jolt's SSE operation order, scalar floats).
	2.	gjk_jolt.h's GJKClosestPoint keeps its simplex private and has no GetClosestPointsSimplex (which EPA needs to
		start from GJK's simplex), so GJKClosestPointSimplex below is a copy of its GetClosestPoints with Jolt's
		GetClosestPointsSimplex added: the same code, line for line. (Adding GetClosestPointsSimplex to gjk_jolt.h's
		class, as Jolt has it, would remove the copy.)
	3.	Pointers become indices: a triangle is an index into the factory's fixed array (-1 for none), its edges hold
		16 / 8 bit indices, the priority queue holds triangle indices. The free list, the heap and the order of every
		visit are Jolt's, so the same triangles are created, compared and popped in the same order. Jolt's capacities
		are the defaults (cMaxTriangles 256, cMaxPoints 128, cMaxEdgeLength 128): define B4_JOLT_EPA_MAX_TRIANGLES /
		B4_JOLT_EPA_MAX_EDGE_LENGTH smaller to use less local memory per GPU thread (about 20 KB at Jolt's), which
		changes results only where Jolt would run past the smaller capacity (it stops there as it stops at its own).
	4.	GetPenetrationDepthStepEPA has an overload taking an EPAWorkspace: the support points, the hull builder (triangle
		factory, priority queue, FindEdge's edge list and stack, all locals in Jolt) and the new triangles list, so that a
		GPU kernel can keep them out of its stack. The original signature makes one on the stack and calls it.
	5.	Where Jolt asserts on a full StaticArray (FindEdge's edge list and stack, never in practice) the port stops adding
		the point (AddPoint fails, as when the triangle factory is full).
	6.	Triangle::mLambda / mLambdaRelativeTo0 start as 0 / true (Jolt leaves them uninitialized for a degenerate triangle,
		which it reads only when such a triangle ends up closest).
	7.	No JPH_EPA_CONVEX_BUILDER_DRAW / _VALIDATE / JPH_EPA_PENETRATION_DEPTH_DEBUG code, no asserts, no profiling, no
		CastShape (shape casts are not ported).
*/
#ifndef B4_EPA_JOLT_H
#define B4_EPA_JOLT_H

#include "convex_support.h"

#ifndef B4_JOLT_EPA_MAX_TRIANGLES
	#define B4_JOLT_EPA_MAX_TRIANGLES 256
#endif
#ifndef B4_JOLT_EPA_MAX_EDGE_LENGTH
	#define B4_JOLT_EPA_MAX_EDGE_LENGTH 128
#endif

//	(GCC cannot see that EPA reads only the support points GJK's simplex and Add filled: -Wmaybe-uninitialized)
#if defined(__GNUC__) && !defined(__clang__)
	#pragma GCC diagnostic push
	#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace b4_gjk
{
namespace jolt
{
//	-- Jolt/Geometry/ConvexSupport.h --------------------------------------------------------------------------------------------

//	Structure that adds a convex radius
template <typename ConvexObject>
struct AddConvexRadius
{
	B4_GJK_HD AddConvexRadius(const ConvexObject& inObject, float inRadius) : mObject(inObject), mRadius(inRadius) {}

	//	Calculate the support vector for this convex shape.
	B4_GJK_HD Vec3 GetSupport(Vec3 inDirection) const
	{
		float length = Length(inDirection);
		return length > 0.0f ? mObject.GetSupport(inDirection) + (mRadius / length) * inDirection : mObject.GetSupport(inDirection);
	}

	const ConvexObject& mObject;
	float mRadius;
};

//	-- Jolt/Geometry/GJKClosestPoint.h: GetClosestPoints (a copy of gjk_jolt.h's, deviation 2) + GetClosestPointsSimplex -------

class GJKClosestPointSimplex
{
private:
	//	Get new closest point to origin given simplex mY of mNumPoints points (see gjk_jolt.h)
	template <bool LastPointPartOfClosestFeature>
	B4_GJK_HD bool GetClosest(float inPrevVLenSq, Vec3& outV, float& outVLenSq, uint32& outSet) const
	{
		uint32 set;
		Vec3 v;

		switch (mNumPoints)
		{
			case 1:
				//	Single point
				set = 0b0001;
				v = mY[0];
				break;

			case 2:
				//	Line segment
				v = ClosestPoint::GetClosestPointOnLine(mY[0], mY[1], set);
				break;

			case 3:
				//	Triangle
				v = ClosestPoint::GetClosestPointOnTriangle<LastPointPartOfClosestFeature>(mY[0], mY[1], mY[2], set);
				break;

			case 4:
				//	Tetrahedron
				v = ClosestPoint::GetClosestPointOnTetrahedron<LastPointPartOfClosestFeature>(mY[0], mY[1], mY[2], mY[3], set);
				break;

			default:
				return false;
		}

		float v_len_sq = lengthSq(v);
		if (v_len_sq < inPrevVLenSq)  //	Note, comparison order important: If v_len_sq is NaN then this expression will be false so we will return false
		{
			//	Return closest point
			outV = v;
			outVLenSq = v_len_sq;
			outSet = set;
			return true;
		}

		//	No better match found
		return false;
	}

	//	Get max(|Y_0|^2 .. |Y_n|^2)
	B4_GJK_HD float GetMaxYLengthSq() const
	{
		float y_len_sq = lengthSq(mY[0]);
		for (int i = 1; i < mNumPoints; ++i) y_len_sq = Max(y_len_sq, lengthSq(mY[i]));
		return y_len_sq;
	}

	//	Remove points that are not in the set, updates mY, mP and mQ
	B4_GJK_HD void UpdatePointSetYPQ(uint32 inSet)
	{
		int num_points = 0;
		for (int i = 0; i < mNumPoints; ++i)
			if ((inSet & (1 << i)) != 0)
			{
				mY[num_points] = mY[i];
				mP[num_points] = mP[i];
				mQ[num_points] = mQ[i];
				++num_points;
			}
		mNumPoints = num_points;
	}

	//	Calculate closest points on A and B
	B4_GJK_HD void CalculatePointAAndB(Vec3& outPointA, Vec3& outPointB) const
	{
		switch (mNumPoints)
		{
			case 1:
				outPointA = mP[0];
				outPointB = mQ[0];
				break;

			case 2:
			{
				float u, v;
				ClosestPoint::GetBaryCentricCoordinates(mY[0], mY[1], u, v);
				outPointA = u * mP[0] + v * mP[1];
				outPointB = u * mQ[0] + v * mQ[1];
			}
			break;

			case 3:
			{
				float u, v, w;
				ClosestPoint::GetBaryCentricCoordinates(mY[0], mY[1], mY[2], u, v, w);
				outPointA = u * mP[0] + v * mP[1] + w * mP[2];
				outPointB = u * mQ[0] + v * mQ[1] + w * mQ[2];
			}
			break;

			case 4:
				break;
		}
	}

public:
	//	Get closest points between inA and inB (see gjk_jolt.h): the squared distance, or FLT_MAX when they are further
	//	than inMaxDistSq apart. ioV: the separating axis from A to B (0 when they collide).
	template <typename A, typename B>
	B4_GJK_HD float GetClosestPoints(const A& inA, const B& inB, float inTolerance, float inMaxDistSq, Vec3& ioV, Vec3& outPointA,
									 Vec3& outPointB)
	{
		float tolerance_sq = Square(inTolerance);

		//	Reset state
		mNumPoints = 0;

		//	Length^2 of v
		float v_len_sq = lengthSq(ioV);

		//	Previous length^2 of v
		float prev_v_len_sq = FLT_MAX;

		for (;;)
		{
			//	Get support points for shape A and B in the direction of v
			Vec3 p = inA.GetSupport(ioV);
			Vec3 q = inB.GetSupport(Neg(ioV));

			//	Get support point of the minkowski sum A - B of v
			Vec3 w = p - q;

			float d = dot(ioV, w);

			//	Test if we have a separation of more than inMaxDistSq, in which case we terminate early
			if (d < 0.0f && d * d > v_len_sq * inMaxDistSq) return FLT_MAX;

			//	Store the point for later use
			mY[mNumPoints] = w;
			mP[mNumPoints] = p;
			mQ[mNumPoints] = q;
			++mNumPoints;

			uint32 set;
			if (!GetClosest<true>(prev_v_len_sq, ioV, v_len_sq, set))
			{
				--mNumPoints;  //	Undo add last point
				break;
			}

			//	If there are 4 points, the origin is inside the tetrahedron and we're done
			if (set == 0xf)
			{
				ioV = sZero();
				v_len_sq = 0.0f;
				break;
			}

			//	Update the points of the simplex
			UpdatePointSetYPQ(set);

			//	If v is very close to zero, we consider this a collision
			if (v_len_sq <= tolerance_sq)
			{
				ioV = sZero();
				v_len_sq = 0.0f;
				break;
			}

			//	If v is very small compared to the length of y, we also consider this a collision
			if (v_len_sq <= FLT_EPSILON * GetMaxYLengthSq())
			{
				ioV = sZero();
				v_len_sq = 0.0f;
				break;
			}

			//	The next separation axis to test is the negative of the closest point of the Minkowski sum to the origin
			//	Note: This must be done before terminating as converged since the separating axis is -v
			ioV = Neg(ioV);

			//	If the squared length of v is not changing enough, we've converged and there is no collision
			if (prev_v_len_sq - v_len_sq <= FLT_EPSILON * prev_v_len_sq)
			{
				//	v is a separating axis
				break;
			}
			prev_v_len_sq = v_len_sq;
		}

		//	Get the closest points
		CalculatePointAAndB(outPointA, outPointB);

		return v_len_sq;
	}

	//	Get the resulting simplex after the GetClosestPoints algorithm finishes.
	//	If it returned a squared distance of 0, the origin will be contained in the simplex.
	B4_GJK_HD void GetClosestPointsSimplex(Vec3* outY, Vec3* outP, Vec3* outQ, int& outNumPoints) const
	{
		for (int i = 0; i < mNumPoints; ++i)
		{
			outY[i] = mY[i];
			outP[i] = mP[i];
			outQ[i] = mQ[i];
		}
		outNumPoints = mNumPoints;
	}

private:
	Vec3 mY[4];			//	Support points on A - B
	Vec3 mP[4];			//	Support point on A
	Vec3 mQ[4];			//	Support point on B
	int mNumPoints = 0;	//	Number of points in mY, mP and mQ that are valid
};

//	-- Jolt/Geometry/EPAConvexHullBuilder.h --------------------------------------------------------------------------------------

//	A convex hull builder specifically made for the EPA penetration depth calculation. It trades accuracy for speed and
//	will simply abort of the hull forms defects due to numerical precision problems.
class EPAConvexHullBuilder
{
public:
	//	Due to the Euler characteristic (https://en.wikipedia.org/wiki/Euler_characteristic) we know that Vertices - Edges +
	//	Faces = 2. In our case we only have triangles and they are always fully connected, so each edge is shared exactly
	//	between 2 faces: Edges = Faces * 3 / 2. Substituting: Vertices = Faces / 2 + 2 which is approximately Faces / 2.
	static constexpr int cMaxTriangles = B4_JOLT_EPA_MAX_TRIANGLES;  //	Max triangles in hull
	static constexpr int cMaxPoints = cMaxTriangles / 2;			   //	Max number of points in hull

	//	Constants
	static constexpr int cMaxEdgeLength = B4_JOLT_EPA_MAX_EDGE_LENGTH;  //	Max number of edges in FindEdge
	static constexpr float cMinTriangleArea = 1.0e-10f;  //	Minimum area of a triangle before, if smaller than this it will not be added to the priority queue
	static constexpr float cBarycentricEpsilon = 1.0e-3f;  //	Epsilon value used to determine if a point is in the interior of a triangle

	static_assert(cMaxTriangles <= 32767 && cMaxPoints <= 256, "triangle / point indices are 16 / 8 bit");

	//	Class that holds the information of an edge
	struct Edge
	{
		short mNeighbourTriangle;	 //	Triangle that neighbours this triangle (-1: none)
		signed char mNeighbourEdge;	 //	Index in mEdge that specifies edge that this Edge is connected to
		unsigned char mStartIdx;	 //	Vertex index in mPositions that indicates the start vertex of this edge
	};

	//	Class that holds the information of one triangle
	struct Triangle
	{
		//	Check if triangle is facing inPosition
		B4_GJK_HD bool IsFacing(Vec3 inPosition) const { return dot(mNormal, inPosition - mCentroid) > 0.0f; }

		//	Check if triangle is facing the origin
		B4_GJK_HD bool IsFacingOrigin() const { return dot(mNormal, mCentroid) < 0.0f; }

		//	Get the next edge of edge inIndex
		B4_GJK_HD const Edge& GetNextEdge(int inIndex) const { return mEdge[(inIndex + 1) % 3]; }

		Edge mEdge[3];					//	3 edges of this triangle
		Vec3 mNormal;					//	Normal of this triangle, length is 2 times area of triangle
		Vec3 mCentroid;					//	Center of the triangle
		float mClosestLenSq;			//	Closest distance^2 from origin to triangle
		float mLambda[2];				//	Barycentric coordinates of closest point to origin on triangle
		bool mLambdaRelativeTo0;		//	How to calculate the closest point, true: y0 + l0 * (y1 - y0) + l1 * (y2 - y0), false: y1 + l0 * (y0 - y1) + l1 * (y2 - y1)
		bool mClosestPointInterior;		//	Flag that indicates that the closest point from this triangle to the origin is an interior point
		bool mRemoved;					//	Flag that indicates that triangle has been removed
		bool mInQueue;					//	Flag that indicates that this triangle was placed in the sorted heap
		short mNextFree;				//	(TriangleFactory's free list: the next free triangle, -1 for none)
	};

	//	Edges of FindEdge, new triangles of AddPoint
	struct Edges
	{
		Edge mData[cMaxEdgeLength];
		int mSize;
	};
	struct NewTriangles
	{
		short mData[cMaxEdgeLength];
		int mSize;
	};

	//	FindEdge's stack (instead of recursing)
	struct StackEntry
	{
		short mTriangle;
		signed char mEdge;
		signed char mIter;
	};

	//	Constructor
	B4_GJK_HD explicit EPAConvexHullBuilder(const Vec3* inPositions) : mPositions(inPositions) {}

	//	(A builder in a workspace: made once, then pointed at the positions before each Initialize)
	B4_GJK_HD EPAConvexHullBuilder() : mPositions(0) {}
	B4_GJK_HD void SetPositions(const Vec3* inPositions) { mPositions = inPositions; }

	B4_GJK_HD Triangle& Get(int inT) { return mTriangles[inT]; }
	B4_GJK_HD const Triangle& Get(int inT) const { return mTriangles[inT]; }

	//	Initialize the hull with 3 points
	B4_GJK_HD void Initialize(int inIdx1, int inIdx2, int inIdx3)
	{
		//	Release triangles
		FactoryClear();
		mQueueSize = 0;

		//	Create triangles (back to back)
		int t1 = CreateTriangle(inIdx1, inIdx2, inIdx3);
		int t2 = CreateTriangle(inIdx1, inIdx3, inIdx2);

		//	Link triangles edges
		sLinkTriangle(t1, 0, t2, 2);
		sLinkTriangle(t1, 1, t2, 1);
		sLinkTriangle(t1, 2, t2, 0);

		//	Always add both triangles to the priority queue
		QueuePush(t1);
		QueuePush(t2);
	}

	//	Check if there's another triangle to process from the queue
	B4_GJK_HD bool HasNextTriangle() const { return mQueueSize != 0; }

	//	Access to the next closest triangle to the origin (won't remove it from the queue).
	B4_GJK_HD int PeekClosestTriangleInQueue() const { return mQueue[0]; }

	//	Access to the next closest triangle to the origin and remove it from the queue.
	B4_GJK_HD int PopClosestTriangleFromQueue()
	{
		//	Move closest to end
		BinaryHeapPop(mQueueSize);

		//	Remove last triangle
		return mQueue[--mQueueSize];
	}

	//	Find the triangle on which inPosition is the furthest to the front
	//	Note this function works as long as all points added have been added with AddPoint(..., FLT_MAX).
	B4_GJK_HD int FindFacingTriangle(Vec3 inPosition, float& outBestDistSq) const
	{
		int best = -1;
		float best_dist_sq = 0.0f;

		for (int i = 0; i < mQueueSize; ++i)
		{
			const Triangle& t = mTriangles[mQueue[i]];
			if (!t.mRemoved)
			{
				float d = dot(t.mNormal, inPosition - t.mCentroid);
				if (d > 0.0f)
				{
					float dist_sq = d * d / lengthSq(t.mNormal);
					if (dist_sq > best_dist_sq)
					{
						best = mQueue[i];
						best_dist_sq = dist_sq;
					}
				}
			}
		}

		outBestDistSq = best_dist_sq;
		return best;
	}

	//	Add a new point to the convex hull
	B4_GJK_HD bool AddPoint(int inFacingTriangle, int inIdx, float inClosestDistSq, NewTriangles& outTriangles)
	{
		//	Get position
		Vec3 pos = mPositions[inIdx];

		//	Find edge of convex hull of triangles that are not facing the new vertex w
		Edges& edges = mEdges;
		edges.mSize = 0;
		if (!FindEdge(inFacingTriangle, pos, edges)) return false;

		//	Create new triangles
		int num_edges = edges.mSize;
		for (int i = 0; i < num_edges; ++i)
		{
			//	Create new triangle
			int nt = CreateTriangle(edges.mData[i].mStartIdx, edges.mData[(i + 1) % num_edges].mStartIdx, inIdx);
			if (nt < 0) return false;
			outTriangles.mData[outTriangles.mSize++] = (short)nt;

			//	Check if we need to put this triangle in the priority queue
			const Triangle& t = mTriangles[nt];
			if ((t.mClosestPointInterior && t.mClosestLenSq < inClosestDistSq)	//	For the main algorithm
				|| t.mClosestLenSq < 0.0f)										//	For when the origin is not inside the hull yet
				QueuePush(nt);
		}

		//	Link edges
		for (int i = 0; i < num_edges; ++i)
		{
			sLinkTriangle(outTriangles.mData[i], 0, edges.mData[i].mNeighbourTriangle, edges.mData[i].mNeighbourEdge);
			sLinkTriangle(outTriangles.mData[i], 1, outTriangles.mData[(i + 1) % num_edges], 2);
		}

		return true;
	}

	//	Free a triangle (TriangleFactory::FreeTriangle: add it to the free list)
	B4_GJK_HD void FreeTriangle(int inT)
	{
		mTriangles[inT].mNextFree = mNextFree;
		mNextFree = (short)inT;
	}

private:
	//	-- TriangleFactory: creates triangles in a fixed size buffer ---------------------------------------------------------

	//	Return all triangles to the free pool
	B4_GJK_HD void FactoryClear()
	{
		mNextFree = -1;
		mHighWatermark = 0;
	}

	//	Allocate a new triangle with 3 indexes (-1: buffer full), and call its constructor
	B4_GJK_HD int CreateTriangle(int inIdx0, int inIdx1, int inIdx2)
	{
		int t;
		if (mNextFree >= 0)
		{
			//	Entry available from the free list
			t = mNextFree;
			mNextFree = mTriangles[t].mNextFree;
		}
		else
		{
			//	Allocate from never used before triangle store
			if (mHighWatermark >= cMaxTriangles) return -1;  //	Buffer full
			t = mHighWatermark;
			++mHighWatermark;
		}

		//	Call constructor
		ConstructTriangle(mTriangles[t], inIdx0, inIdx1, inIdx2);
		return t;
	}

	//	Triangle::Triangle (JPH_PRECISE_MATH_ON)
	B4_GJK_HD void ConstructTriangle(Triangle& ioT, int inIdx0, int inIdx1, int inIdx2) const
	{
		//	(the member initializers)
		ioT.mClosestLenSq = FLT_MAX;
		ioT.mClosestPointInterior = false;
		ioT.mRemoved = false;
		ioT.mInQueue = false;
		ioT.mLambda[0] = ioT.mLambda[1] = 0.0f;  //	(deviation 6)
		ioT.mLambdaRelativeTo0 = true;
		ioT.mNextFree = -1;

		//	Fill in indexes
		ioT.mEdge[0].mStartIdx = (unsigned char)inIdx0;
		ioT.mEdge[1].mStartIdx = (unsigned char)inIdx1;
		ioT.mEdge[2].mStartIdx = (unsigned char)inIdx2;

		//	Clear links
		ioT.mEdge[0].mNeighbourTriangle = -1;
		ioT.mEdge[1].mNeighbourTriangle = -1;
		ioT.mEdge[2].mNeighbourTriangle = -1;
		ioT.mEdge[0].mNeighbourEdge = ioT.mEdge[1].mNeighbourEdge = ioT.mEdge[2].mNeighbourEdge = 0;

		//	Get vertex positions
		Vec3 y0 = mPositions[inIdx0];
		Vec3 y1 = mPositions[inIdx1];
		Vec3 y2 = mPositions[inIdx2];

		//	Calculate centroid
		ioT.mCentroid = (y0 + y1 + y2) / 3.0f;

		//	Calculate edges
		Vec3 y10 = y1 - y0;
		Vec3 y20 = y2 - y0;
		Vec3 y21 = y2 - y1;

		//	The most accurate normal is calculated by using the two shortest edges
		//	See: https://box2d.org/posts/2014/01/troublesome-triangle/
		//	The difference in normals is most pronounced when one edge is much smaller than the others (in which case the
		//	other 2 must have roughly the same length). Therefore we can suffice by just picking the shortest from 2 edges
		//	and use that with the 3rd edge to calculate the normal. We first check which of the edges is shorter.
		float y20_dot_y20 = dot(y20, y20);
		float y21_dot_y21 = dot(y21, y21);
		if (y20_dot_y20 < y21_dot_y21)
		{
			//	We select the edges y10 and y20
			ioT.mNormal = CrossPrecise(y10, y20);

			//	Check if triangle is degenerate
			float normal_len_sq = lengthSq(ioT.mNormal);
			if (normal_len_sq > cMinTriangleArea)
			{
				//	Determine distance between triangle and origin: distance = (centroid - origin) . normal / |normal|
				//	Note that this way of calculating the closest point is much more accurate than first calculating
				//	barycentric coordinates and then calculating the closest point based on those coordinates. Note that we
				//	preserve the sign of the distance to check on which side the origin is.
				float c_dot_n = dot(ioT.mCentroid, ioT.mNormal);
				ioT.mClosestLenSq = fabsf(c_dot_n) * c_dot_n / normal_len_sq;

				//	Calculate closest point to origin using barycentric coordinates (Cramer's rule, see Jolt):
				//	v = y0 + l0 * (y1 - y0) + l1 * (y2 - y0), v . (y1 - y0) = 0, v . (y2 - y0) = 0
				float y10_dot_y10 = lengthSq(y10);
				float y10_dot_y20 = dot(y10, y20);
				float determinant = DifferenceOfProducts(y10_dot_y10, y20_dot_y20, y10_dot_y20, y10_dot_y20);
				if (determinant > 0.0f)	 //	If determinant == 0 then the system is linearly dependent and the triangle is degenerate
				{
					float y0_dot_y10 = dot(y0, y10);
					float y0_dot_y20 = dot(y0, y20);
					float l0 = DifferenceOfProducts(y10_dot_y20, y0_dot_y20, y20_dot_y20, y0_dot_y10) / determinant;
					float l1 = DifferenceOfProducts(y10_dot_y20, y0_dot_y10, y10_dot_y10, y0_dot_y20) / determinant;
					ioT.mLambda[0] = l0;
					ioT.mLambda[1] = l1;
					ioT.mLambdaRelativeTo0 = true;

					//	Check if closest point is interior to the triangle. For a convex hull which contains the origin each face
					//	must contain the origin, but because our faces are triangles, we can have multiple coplanar triangles
					//	and only 1 will have the origin as an interior point. We want to use this triangle to calculate the
					//	contact points because it gives the most accurate results, so we will only add these triangles to the
					//	priority queue.
					if (l0 > -cBarycentricEpsilon && l1 > -cBarycentricEpsilon && l0 + l1 < 1.0f + cBarycentricEpsilon)
						ioT.mClosestPointInterior = true;
				}
			}
		}
		else
		{
			//	We select the edges y10 and y21
			ioT.mNormal = CrossPrecise(y10, y21);

			//	Check if triangle is degenerate
			float normal_len_sq = lengthSq(ioT.mNormal);
			if (normal_len_sq > cMinTriangleArea)
			{
				//	Again calculate distance between triangle and origin
				float c_dot_n = dot(ioT.mCentroid, ioT.mNormal);
				ioT.mClosestLenSq = fabsf(c_dot_n) * c_dot_n / normal_len_sq;

				//	Calculate closest point to origin using barycentric coordinates but this time using y1 as the reference
				//	vertex: v = y1 + l0 * (y0 - y1) + l1 * (y2 - y1), v . (y0 - y1) = 0, v . (y2 - y1) = 0
				float y10_dot_y10 = lengthSq(y10);
				float y10_dot_y21 = dot(y10, y21);
				float determinant = DifferenceOfProducts(y10_dot_y10, y21_dot_y21, y10_dot_y21, y10_dot_y21);
				if (determinant > 0.0f)
				{
					float y1_dot_y10 = dot(y1, y10);
					float y1_dot_y21 = dot(y1, y21);
					float l0 = DifferenceOfProducts(y21_dot_y21, y1_dot_y10, y10_dot_y21, y1_dot_y21) / determinant;
					float l1 = DifferenceOfProducts(y10_dot_y21, y1_dot_y10, y10_dot_y10, y1_dot_y21) / determinant;
					ioT.mLambda[0] = l0;
					ioT.mLambda[1] = l1;
					ioT.mLambdaRelativeTo0 = false;

					//	Again check if the closest point is inside the triangle
					if (l0 > -cBarycentricEpsilon && l1 > -cBarycentricEpsilon && l0 + l1 < 1.0f + cBarycentricEpsilon)
						ioT.mClosestPointInterior = true;
				}
			}
		}
	}

	//	-- TriangleQueue: keeps the triangles sorted on closest distance to origin (Jolt/Core/BinaryHeap.h) ------------------------

	//	Function to sort triangles on closest distance to origin
	B4_GJK_HD bool sTriangleSorter(int inT1, int inT2) const { return mTriangles[inT1].mClosestLenSq > mTriangles[inT2].mClosestLenSq; }

	B4_GJK_HD void Swap(int inA, int inB)
	{
		short t = mQueue[inA];
		mQueue[inA] = mQueue[inB];
		mQueue[inB] = t;
	}

	//	BinaryHeapPush: element inCount - 1 is inserted into the heap [0, inCount - 1)
	B4_GJK_HD void BinaryHeapPush(int inCount)
	{
		//	Start from the last element
		int current = inCount - 1;
		while (current > 0)
		{
			//	Get parent element
			int parent = (current - 1) >> 1;

			//	Sort them so that the parent is larger than the child
			if (sTriangleSorter(mQueue[parent], mQueue[current]))
			{
				Swap(parent, current);
				current = parent;
			}
			else
			{
				//	When there's no change, we're done
				break;
			}
		}
	}

	//	BinaryHeapPop: the largest element is moved to inCount - 1, [0, inCount - 1) is a heap again
	B4_GJK_HD void BinaryHeapPop(int inCount)
	{
		//	Begin by moving the highest element to the end, this is the popped element
		Swap(inCount - 1, 0);

		//	New heap size
		int count = inCount - 1;

		//	Start from the root
		int largest = 0;
		for (;;)
		{
			//	Get first child
			int child = (largest << 1) + 1;

			//	Check if we're beyond the end of the heap, if so the 2nd child is also beyond the end
			if (child >= count) break;

			//	Remember the largest element from the previous iteration
			int prev_largest = largest;

			//	Check if first child is bigger, if so select it
			if (sTriangleSorter(mQueue[largest], mQueue[child])) largest = child;

			//	Switch to the second child
			++child;

			//	Check if second child is bigger, if so select it
			if (child < count && sTriangleSorter(mQueue[largest], mQueue[child])) largest = child;

			//	If there was no change, we're done
			if (prev_largest == largest) break;

			//	Swap element
			Swap(prev_largest, largest);
		}
	}

	//	TriangleQueue::push_back: add triangle to the list
	B4_GJK_HD void QueuePush(int inT)
	{
		//	Add to base
		mQueue[mQueueSize++] = (short)inT;

		//	Mark in queue
		mTriangles[inT].mInQueue = true;

		//	Resort heap
		BinaryHeapPush(mQueueSize);
	}

	//	Link triangle edge to other triangle edge
	B4_GJK_HD void sLinkTriangle(int inT1, int inEdge1, int inT2, int inEdge2)
	{
		Edge& e1 = mTriangles[inT1].mEdge[inEdge1];
		Edge& e2 = mTriangles[inT2].mEdge[inEdge2];

		//	Link up
		e1.mNeighbourTriangle = (short)inT2;
		e1.mNeighbourEdge = (signed char)inEdge2;
		e2.mNeighbourTriangle = (short)inT1;
		e2.mNeighbourEdge = (signed char)inEdge1;
	}

	//	Unlink this triangle
	B4_GJK_HD void UnlinkTriangle(int inT)
	{
		//	Unlink from neighbours
		Triangle& t = mTriangles[inT];
		for (int i = 0; i < 3; ++i)
		{
			Edge& edge = t.mEdge[i];
			if (edge.mNeighbourTriangle >= 0)
			{
				Edge& neighbour_edge = mTriangles[edge.mNeighbourTriangle].mEdge[edge.mNeighbourEdge];

				//	Unlink
				neighbour_edge.mNeighbourTriangle = -1;
				edge.mNeighbourTriangle = -1;
			}
		}

		//	If this triangle is not in the priority queue, we can delete it now
		if (!t.mInQueue) FreeTriangle(inT);
	}

	//	Given one triangle that faces inVertex, find the edges of the triangles that are not facing inVertex.
	//	Will flag all those triangles for removal.
	B4_GJK_HD bool FindEdge(int inFacingTriangle, Vec3 inVertex, Edges& outEdges)
	{
		//	Flag as removed
		mTriangles[inFacingTriangle].mRemoved = true;

		//	Instead of recursing, we build our own stack with the information we need
		StackEntry* stack = mStack;
		int cur_stack_pos = 0;

		//	Start with the triangle / edge provided
		stack[0].mTriangle = (short)inFacingTriangle;
		stack[0].mEdge = 0;
		stack[0].mIter = -1;  //	Start with edge 0 (is incremented below before use)

		//	Next index that we expect to find, if we don't then there are 'islands'
		int next_expected_start_idx = -1;

		for (;;)
		{
			StackEntry& cur_entry = stack[cur_stack_pos];

			//	Next iteration
			if (++cur_entry.mIter >= 3)
			{
				//	This triangle needs to be removed, unlink it now
				UnlinkTriangle(cur_entry.mTriangle);

				//	Pop from stack
				if (--cur_stack_pos < 0) break;
			}
			else
			{
				//	Visit neighbour
				Edge& e = mTriangles[cur_entry.mTriangle].mEdge[(cur_entry.mEdge + cur_entry.mIter) % 3];
				int n = e.mNeighbourTriangle;
				if (n >= 0 && !mTriangles[n].mRemoved)
				{
					//	Check if vertex is on the front side of this triangle
					if (mTriangles[n].IsFacing(inVertex))
					{
						//	Vertex on front, this triangle needs to be removed
						mTriangles[n].mRemoved = true;

						//	Add element to the stack of elements to visit
						cur_stack_pos++;
						if (cur_stack_pos >= cMaxEdgeLength) return false;  //	(deviation 5)
						StackEntry& new_entry = stack[cur_stack_pos];
						new_entry.mTriangle = (short)n;
						new_entry.mEdge = e.mNeighbourEdge;
						new_entry.mIter = 0;  //	Is incremented before use, we don't need to test this edge again since we came from it
					}
					else
					{
						//	Detect if edge doesn't connect to previous edge, if this happens we have found and 'island' which
						//	means the newly added point is so close to the triangles of the hull that we classified some
						//	(nearly) coplanar triangles as before and some behind the point. At this point we just abort adding
						//	the point because we've reached numerical precision. Note that we do not need to test if the first
						//	and last edge connect, since when there are islands there should be at least 2 disconnects.
						if (e.mStartIdx != next_expected_start_idx && next_expected_start_idx != -1) return false;

						//	Next expected index is the start index of our neighbour's edge
						next_expected_start_idx = mTriangles[n].mEdge[e.mNeighbourEdge].mStartIdx;

						//	Vertex behind, keep edge
						if (outEdges.mSize >= cMaxEdgeLength) return false;  //	(deviation 5)
						outEdges.mData[outEdges.mSize++] = e;
					}
				}
			}
		}

		//	When we start with two triangles facing away from each other and adding a point that is on the plane, sometimes
		//	we consider the point in front of both causing both triangles to be removed resulting in an empty edge list.
		//	In this case we fail to add the point which will result in no collision reported (the shapes are contacting in 1
		//	point so there's 0 penetration)
		return outEdges.mSize >= 3;
	}

	Triangle mTriangles[cMaxTriangles];  //	TriangleFactory: storage for triangles
	short mNextFree;					 //	TriangleFactory: list of free triangles (-1: empty)
	int mHighWatermark;					 //	TriangleFactory: high water mark for used triangles
	const Vec3* mPositions;				 //	List of positions (some of them are part of the hull)
	short mQueue[cMaxTriangles];		 //	TriangleQueue: triangles of the hull that still need to be checked (if !mRemoved)
	int mQueueSize;
	Edges mEdges;						 //	AddPoint's edges (a local in Jolt)
	StackEntry mStack[cMaxEdgeLength];	 //	FindEdge's stack (a local in Jolt)
};

//	-- EPAPenetrationDepth::SupportPoints, and the workspace of GetPenetrationDepthStepEPA ------------------------------------------

//	A list of support points for the EPA algorithm
struct EPASupportPoints
{
	static constexpr int cMaxPoints = EPAConvexHullBuilder::cMaxPoints;

	//	List of support points
	Vec3 mY[cMaxPoints];
	int mNumY;
	Vec3 mP[cMaxPoints];
	Vec3 mQ[cMaxPoints];

	//	Calculate and add new support point to the list of points
	template <typename A, typename B>
	B4_GJK_HD Vec3 Add(const A& inA, const B& inB, Vec3 inDirection, int& outIndex)
	{
		//	Get support point of the minkowski sum A - B
		Vec3 p = inA.GetSupport(inDirection);
		Vec3 q = inB.GetSupport(Neg(inDirection));
		Vec3 w = p - q;

		//	Store new point
		outIndex = mNumY;
		mY[mNumY++] = w;
		mP[outIndex] = p;
		mQ[outIndex] = q;

		return w;
	}
};

//	What GetPenetrationDepthStepEPA works in (Jolt: locals, about 20 KB at Jolt's capacities): give it one that is not on
//	the stack (e.g. in a global array indexed by a persistent GPU thread) to keep the stack small. Nothing in it needs
//	initializing or survives a call.
struct EPAWorkspace
{
	EPASupportPoints mSupportPoints;
	EPAConvexHullBuilder mHull;
	EPAConvexHullBuilder::NewTriangles mNewTriangles;
};

//	-- Jolt/Geometry/EPAPenetrationDepth.h -------------------------------------------------------------------------------------------

//	Implementation of Expanding Polytope Algorithm as described in:
//
//	Proximity Queries and Penetration Depth Computation on 3D Game Objects - Gino van den Bergen
//
//	The implementation of this algorithm does not completely follow the article, instead of splitting triangles at each
//	edge as in fig. 7 in the article, we build a convex hull (removing any triangles that are facing the new point,
//	thereby avoiding the problem of getting really oblong triangles as mentioned in the article). (See Jolt.)
class EPAPenetrationDepth
{
private:
	//	Typedefs
	static constexpr int cMaxPoints = EPAConvexHullBuilder::cMaxPoints;
	static constexpr int cMaxPointsToIncludeOriginInHull = 32;
	static_assert(cMaxPointsToIncludeOriginInHull < cMaxPoints, "");

	typedef EPAConvexHullBuilder::Triangle Triangle;

	//	The GJK algorithm, used to start the EPA algorithm
	GJKClosestPointSimplex mGJK;

	typedef EPASupportPoints SupportPoints;

public:
	//	Return code for GetPenetrationDepthStepGJK
	enum EStatus
	{
		NotColliding,  //	Returned if the objects don't collide, in this case outPointA/outPointB are invalid
		Colliding,	   //	Returned if the objects penetrate
		Indeterminate  //	Returned if the objects penetrate further than the convex radius. In this case you need to call GetPenetrationDepthStepEPA to get the actual penetration depth.
	};

	//	Calculates penetration depth between two objects, first step of two (the GJK step)
	//
	//	@param inAExcludingConvexRadius Object A without convex radius.
	//	@param inBExcludingConvexRadius Object B without convex radius.
	//	@param inConvexRadiusA Convex radius for A.
	//	@param inConvexRadiusB Convex radius for B.
	//	@param ioV Pass in previously returned value or (1, 0, 0). On return this value is changed to direction to move B out
	//	of collision along the shortest path (magnitude is meaningless).
	//	@param inTolerance Minimal distance before A and B are considered colliding.
	//	@param outPointA Position on A that has the least amount of penetration.
	//	@param outPointB Position on B that has the least amount of penetration.
	//	Use |outPointB - outPointA| to get the distance of penetration.
	template <typename AE, typename BE>
	B4_GJK_HD EStatus GetPenetrationDepthStepGJK(const AE& inAExcludingConvexRadius, float inConvexRadiusA, const BE& inBExcludingConvexRadius,
												 float inConvexRadiusB, float inTolerance, Vec3& ioV, Vec3& outPointA, Vec3& outPointB)
	{
		//	Get closest points
		float combined_radius = inConvexRadiusA + inConvexRadiusB;
		float combined_radius_sq = combined_radius * combined_radius;
		float closest_points_dist_sq =
			mGJK.GetClosestPoints(inAExcludingConvexRadius, inBExcludingConvexRadius, inTolerance, combined_radius_sq, ioV, outPointA, outPointB);
		if (closest_points_dist_sq > combined_radius_sq)
		{
			//	No collision
			return NotColliding;
		}
		if (closest_points_dist_sq > 0.0f)
		{
			//	Collision within convex radius, adjust points for convex radius
			float v_len = sqrtf(closest_points_dist_sq);  //	GetClosestPoints function returns |ioV|^2 when return value < FLT_MAX
			outPointA += ioV * (inConvexRadiusA / v_len);
			outPointB -= ioV * (inConvexRadiusB / v_len);
			return Colliding;
		}

		return Indeterminate;
	}

	//	Calculates penetration depth between two objects, second step (the EPA step)
	//
	//	@param inAIncludingConvexRadius Object A with convex radius
	//	@param inBIncludingConvexRadius Object B with convex radius
	//	@param inTolerance A factor that determines the accuracy of the result. If the change of the squared distance is less
	//	than inTolerance * current_penetration_depth^2 the algorithm will terminate. Should be bigger or equal to FLT_EPSILON.
	//	@param outV Direction to move B out of collision along the shortest path (magnitude is meaningless)
	//	@param outPointA Position on A that has the least amount of penetration
	//	@param outPointB Position on B that has the least amount of penetration
	//	Use |outPointB - outPointA| to get the distance of penetration
	//
	//	@return False if the objects don't collide, in this case outPointA/outPointB are invalid. True if the objects penetrate
	template <typename AI, typename BI>
	B4_GJK_HD bool GetPenetrationDepthStepEPA(const AI& inAIncludingConvexRadius, const BI& inBIncludingConvexRadius, float inTolerance,
											  Vec3& outV, Vec3& outPointA, Vec3& outPointB)
	{
		EPAWorkspace workspace;
		return GetPenetrationDepthStepEPA(inAIncludingConvexRadius, inBIncludingConvexRadius, inTolerance, outV, outPointA, outPointB,
										  workspace);
	}

	//	The same, with its large state (support points, hull) in ioWorkspace
	template <typename AI, typename BI>
	B4_GJK_HD bool GetPenetrationDepthStepEPA(const AI& inAIncludingConvexRadius, const BI& inBIncludingConvexRadius, float inTolerance,
											  Vec3& outV, Vec3& outPointA, Vec3& outPointB, EPAWorkspace& ioWorkspace)
	{
		//	Fetch the simplex from GJK algorithm
		SupportPoints& support_points = ioWorkspace.mSupportPoints;
		mGJK.GetClosestPointsSimplex(support_points.mY, support_points.mP, support_points.mQ, support_points.mNumY);

		//	Fill up the amount of support points to 4
		switch (support_points.mNumY)
		{
			case 1:
			{
				//	1 vertex, which must be at the origin, which is useless for our purpose
				--support_points.mNumY;

				//	Add support points in 4 directions to form a tetrahedron around the origin
				int p1, p2, p3, p4;
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, makeVec3(0, 1, 0), p1);
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, makeVec3(-1, -1, -1), p2);
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, makeVec3(1, -1, -1), p3);
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, makeVec3(0, -1, 1), p4);
				break;
			}

			case 2:
			{
				//	Two vertices, create 3 extra by taking perpendicular axis and rotating it around in 120 degree increments
				Vec3 axis = Normalized(support_points.mY[1] - support_points.mY[0]);
				Mat44 rotation = sRotationAxisAngle(axis, DegreesToRadians(120.0f));
				Vec3 dir1 = GetNormalizedPerpendicular(axis);
				Vec3 dir2 = rotation * dir1;
				Vec3 dir3 = rotation * dir2;
				int p1, p2, p3;
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, dir1, p1);
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, dir2, p2);
				(void)support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, dir3, p3);
				break;
			}

			case 3:
			case 4:
				//	We already have enough points
				break;
		}

		//	Create hull out of the initial points
		EPAConvexHullBuilder& hull = ioWorkspace.mHull;
		hull.SetPositions(support_points.mY);
		hull.Initialize(0, 1, 2);
		for (int i = 3; i < support_points.mNumY; ++i)
		{
			float dist_sq;
			int t = hull.FindFacingTriangle(support_points.mY[i], dist_sq);
			if (t >= 0)
			{
				EPAConvexHullBuilder::NewTriangles& new_triangles = ioWorkspace.mNewTriangles;
				new_triangles.mSize = 0;
				if (!hull.AddPoint(t, i, FLT_MAX, new_triangles))
				{
					//	We can't recover from a failure to add a point to the hull because the old triangles have been unlinked
					//	already. Assume no collision. This can happen if the shapes touch in 1 point (or plane) in which case
					//	the hull is degenerate.
					return false;
				}
			}
		}

		//	Loop until we are sure that the origin is inside the hull
		for (;;)
		{
			//	Get the next closest triangle
			int t = hull.PeekClosestTriangleInQueue();

			//	Don't process removed triangles, just free them (because they're in a heap we don't remove them earlier since
			//	we would have to rebuild the sorted heap)
			if (hull.Get(t).mRemoved)
			{
				hull.PopClosestTriangleFromQueue();

				//	If we run out of triangles, we couldn't include the origin in the hull so there must be very little
				//	penetration and we report no collision.
				if (!hull.HasNextTriangle()) return false;

				hull.FreeTriangle(t);
				continue;
			}

			//	If the closest to the triangle is zero or positive, the origin is in the hull and we can proceed to the main
			//	algorithm
			if (hull.Get(t).mClosestLenSq >= 0.0f) break;

			//	Remove the triangle from the queue before we start adding new ones (which may result in a new closest
			//	triangle at the front of the queue)
			hull.PopClosestTriangleFromQueue();

			//	Add a support point to get the origin inside the hull
			int new_index;
			Vec3 w = support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, hull.Get(t).mNormal, new_index);

			//	Add the point to the hull, if we fail we terminate and report no collision
			EPAConvexHullBuilder::NewTriangles& new_triangles = ioWorkspace.mNewTriangles;
			new_triangles.mSize = 0;
			if (!hull.Get(t).IsFacing(w) || !hull.AddPoint(t, new_index, FLT_MAX, new_triangles)) return false;

			//	The triangle is facing the support point "w" and can now be safely removed
			hull.FreeTriangle(t);

			//	If we run out of triangles or points, we couldn't include the origin in the hull so there must be very little
			//	penetration and we report no collision.
			if (!hull.HasNextTriangle() || support_points.mNumY >= cMaxPointsToIncludeOriginInHull) return false;
		}

		//	Current closest distance to origin
		float closest_dist_sq = FLT_MAX;

		//	Remember last good triangle
		int last = -1;

		//	If we want to flip the penetration depth
		bool flip_v_sign = false;

		//	Loop until closest point found
		do
		{
			//	Get closest triangle to the origin
			int ti = hull.PopClosestTriangleFromQueue();
			const Triangle& t = hull.Get(ti);

			//	Don't process removed triangles, just free them (because they're in a heap we don't remove them earlier since
			//	we would have to rebuild the sorted heap)
			if (t.mRemoved)
			{
				hull.FreeTriangle(ti);
				continue;
			}

			//	Check if next triangle is further away than closest point, we've found the closest point
			if (t.mClosestLenSq >= closest_dist_sq) break;

			//	Replace last good with this triangle
			if (last >= 0) hull.FreeTriangle(last);
			last = ti;

			//	Add support point in direction of normal of the plane
			//	Note that the article uses the closest point between the origin and plane, but this always has the exact same
			//	direction as the normal (if the origin is behind the plane) and this way we do less calculations and lose less
			//	precision
			int new_index;
			Vec3 w = support_points.Add(inAIncludingConvexRadius, inBIncludingConvexRadius, t.mNormal, new_index);

			//	Project w onto the triangle normal
			float d = dot(t.mNormal, w);

			//	Check if we just found a separating axis. This can happen if the shape shrunk by convex radius and then expanded
			//	by convex radius is bigger then the original shape due to inaccuracies in the shrinking process.
			if (d < 0.0f) return false;

			//	Get the distance squared (along normal) to the support point
			float dist_sq = Square(d) / lengthSq(t.mNormal);

			//	If the error became small enough, we've converged
			if (dist_sq - t.mClosestLenSq < t.mClosestLenSq * inTolerance) break;

			//	Keep track of the minimum distance
			closest_dist_sq = Min(closest_dist_sq, dist_sq);

			//	If the triangle thinks this point is not front facing, we've reached numerical precision and we're done
			if (!t.IsFacing(w)) break;

			//	Add point to hull
			EPAConvexHullBuilder::NewTriangles& new_triangles = ioWorkspace.mNewTriangles;
			new_triangles.mSize = 0;
			if (!hull.AddPoint(ti, new_index, closest_dist_sq, new_triangles)) break;

			//	If the hull is starting to form defects then we're reaching numerical precision and we have to stop
			bool has_defect = false;
			for (int k = 0; k < new_triangles.mSize; ++k)
				if (hull.Get(new_triangles.mData[k]).IsFacingOrigin())
				{
					has_defect = true;
					break;
				}
			if (has_defect)
			{
				//	When the hull has defects it is possible that the origin has been classified on the wrong side of the
				//	triangle so we do an additional check to see if the penetration in the -triangle normal direction is
				//	smaller than the penetration in the triangle normal direction. If so we must flip the sign of the
				//	penetration depth.
				Vec3 w2 = inAIncludingConvexRadius.GetSupport(Neg(t.mNormal)) - inBIncludingConvexRadius.GetSupport(t.mNormal);
				float dot2 = -dot(t.mNormal, w2);
				if (dot2 < d) flip_v_sign = true;
				break;
			}
		} while (hull.HasNextTriangle() && support_points.mNumY < cMaxPoints);

		//	Determine closest points, if last == null it means the hull was a plane so there's no penetration
		if (last < 0) return false;
		const Triangle& lt = hull.Get(last);

		//	Calculate penetration by getting the vector from the origin to the closest point on the triangle:
		//	distance = (centroid - origin) . normal / |normal|, closest = origin + distance * normal / |normal|
		outV = (dot(lt.mCentroid, lt.mNormal) / lengthSq(lt.mNormal)) * lt.mNormal;

		//	If penetration is near zero, treat this as a non collision since we cannot find a good normal
		if (IsNearZero(outV)) return false;

		//	Check if we have to flip the sign of the penetration depth
		if (flip_v_sign) outV = Neg(outV);

		//	Use the barycentric coordinates for the closest point to the origin to find the contact points on A and B
		Vec3 p0 = support_points.mP[lt.mEdge[0].mStartIdx];
		Vec3 p1 = support_points.mP[lt.mEdge[1].mStartIdx];
		Vec3 p2 = support_points.mP[lt.mEdge[2].mStartIdx];

		Vec3 q0 = support_points.mQ[lt.mEdge[0].mStartIdx];
		Vec3 q1 = support_points.mQ[lt.mEdge[1].mStartIdx];
		Vec3 q2 = support_points.mQ[lt.mEdge[2].mStartIdx];

		if (lt.mLambdaRelativeTo0)
		{
			//	y0 was the reference vertex
			outPointA = p0 + lt.mLambda[0] * (p1 - p0) + lt.mLambda[1] * (p2 - p0);
			outPointB = q0 + lt.mLambda[0] * (q1 - q0) + lt.mLambda[1] * (q2 - q0);
		}
		else
		{
			//	y1 was the reference vertex
			outPointA = p1 + lt.mLambda[0] * (p0 - p1) + lt.mLambda[1] * (p2 - p1);
			outPointB = q1 + lt.mLambda[0] * (q0 - q1) + lt.mLambda[1] * (q2 - q1);
		}

		return true;
	}

	//	This function combines the GJK and EPA steps and is provided as a convenience function.
	//	Note: You need to initialize ioV, see documentation at GetPenetrationDepthStepGJK!
	template <typename AE, typename AI, typename BE, typename BI>
	B4_GJK_HD bool GetPenetrationDepth(const AE& inAExcludingConvexRadius, const AI& inAIncludingConvexRadius, float inConvexRadiusA,
									   const BE& inBExcludingConvexRadius, const BI& inBIncludingConvexRadius, float inConvexRadiusB,
									   float inCollisionToleranceSq, float inPenetrationTolerance, Vec3& ioV, Vec3& outPointA, Vec3& outPointB)
	{
		//	Check result of collision detection
		switch (GetPenetrationDepthStepGJK(inAExcludingConvexRadius, inConvexRadiusA, inBExcludingConvexRadius, inConvexRadiusB,
										   inCollisionToleranceSq, ioV, outPointA, outPointB))
		{
			case Colliding:
				return true;

			case NotColliding:
				return false;

			case Indeterminate:
				return GetPenetrationDepthStepEPA(inAIncludingConvexRadius, inBIncludingConvexRadius, inPenetrationTolerance, ioV,
												  outPointA, outPointB);
		}

		return false;
	}
};

}  // namespace jolt
}  // namespace b4_gjk

#if defined(__GNUC__) && !defined(__clang__)
	#pragma GCC diagnostic pop
#endif

#endif  //B4_EPA_JOLT_H
