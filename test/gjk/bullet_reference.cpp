// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The original Bullet's GJK and EPA, for test_gjk_bullet: built from a bullet3 checkout (BULLET_DIR) into a shared library
with hidden symbols, once in float and once in double (BT_USE_DOUBLE_PRECISION, as PyBullet's setup.py builds it), each
exporting only its own entry, BULLET_REFERENCE. A query runs as PyBullet's btConvexConvexAlgorithm runs one: a
btGjkPairDetector with a btVoronoiSimplexSolver and a btGjkEpaPenetrationDepthSolver (btDefaultCollisionConfiguration's),
on btConvexPointCloudShapes (MMP's point clouds, support by their points) with no collision margin.
*/
#include <vector>

#include "BulletCollision/CollisionShapes/btConvexPointCloudShape.h"
#include "BulletCollision/narrow_phase/btGjkEpaPenetrationDepthSolver.h"
#include "BulletCollision/narrow_phase/btGjkPairDetector.h"
#include "BulletCollision/narrow_phase/btPointCollector.h"
#include "BulletCollision/narrow_phase/btVoronoiSimplexSolver.h"

static btTransform transformOf(const float* pose)
{
	return btTransform(btQuaternion(pose[3], pose[4], pose[5], pose[6]), btVector3(pose[0], pose[1], pose[2]));
}

//	One query: each shape's points (x, y, z floats in its own frame) and pose (position, then quaternion x, y, z, w).
//	out: the signed distance, the point on A (3), the point on B (3) and the normal from A towards B (3). Returns 0 when
//	Bullet has no result.
extern "C" __attribute__((visibility("default"))) int BULLET_REFERENCE(const float* pointsA, int countA, const float* poseA,
																	   const float* pointsB, int countB, const float* poseB,
																	   double* out)
{
	std::vector<btVector3> a((size_t)countA), b((size_t)countB);
	for (int i = 0; i < countA; i++) a[i] = btVector3(pointsA[3 * i], pointsA[3 * i + 1], pointsA[3 * i + 2]);
	for (int i = 0; i < countB; i++) b[i] = btVector3(pointsB[3 * i], pointsB[3 * i + 1], pointsB[3 * i + 2]);
	btConvexPointCloudShape shapeA(a.data(), countA, btVector3(1, 1, 1)), shapeB(b.data(), countB, btVector3(1, 1, 1));
	shapeA.setMargin(0);
	shapeB.setMargin(0);
	btVoronoiSimplexSolver simplexSolver;
	btGjkEpaPenetrationDepthSolver penetrationSolver;
	btGjkPairDetector detector(&shapeA, &shapeB, &simplexSolver, &penetrationSolver);
	btGjkPairDetector::ClosestPointInput input;
	input.m_transformA = transformOf(poseA);
	input.m_transformB = transformOf(poseB);
	btPointCollector output;
	detector.getClosestPoints(input, output, nullptr);
	if (!output.m_hasResult) return 0;
	//	(Bullet's normal is on B, towards A; its point is on B)
	btVector3 n = output.m_normalOnBInWorld, onB = output.m_pointInWorld;
	btVector3 onA = onB + n * output.m_distance;
	out[0] = output.m_distance;
	for (int k = 0; k < 3; k++)
	{
		out[1 + k] = onA[k];
		out[4 + k] = onB[k];
		out[7 + k] = -n[k];
	}
	return 1;
}
