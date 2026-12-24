// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cpu_rigid_body_pipeline.h"

#include "bullet4/dynamics/shared/integrate_transforms.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/collision/broad_phase/dynamic_bvh_broadphase.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/cpu_narrow_phase.h"
#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/common/vector3.h"
#include "bullet4/dynamics/shared/contact_constraint4.h"
#include "bullet4/dynamics/shared/inertia.h"

struct b4_CpuRigidBodyPipelineInternalData
{
	b4_AlignedObjectArray<b4_RigidBodyData> m_rigidBodies;
	b4_AlignedObjectArray<b4_Inertia> m_inertias;
	b4_AlignedObjectArray<b4_Aabb> m_aabbWorldSpace;

	b4_DynamicBvhBroadphase* m_bp;
	b4_CpuNarrowPhase* m_np;
	b4_Config m_config;
};

b4_CpuRigidBodyPipeline::b4_CpuRigidBodyPipeline(class b4_CpuNarrowPhase* narrowphase, struct b4_DynamicBvhBroadphase* broadphaseDbvt, const b4_Config& config)
{
	m_data = new b4_CpuRigidBodyPipelineInternalData;
	m_data->m_np = narrowphase;
	m_data->m_bp = broadphaseDbvt;
	m_data->m_config = config;
}

b4_CpuRigidBodyPipeline::~b4_CpuRigidBodyPipeline()
{
	delete m_data;
}

void b4_CpuRigidBodyPipeline::updateAabbWorldSpace()
{
	for (int i = 0; i < this->getNumBodies(); i++)
	{
		b4_RigidBodyData* body = &m_data->m_rigidBodies[i];
		b4_Float4 position = body->m_pos;
		b4_Quat orientation = body->m_quat;

		int collidableIndex = body->m_collidableIdx;
		b4_Collidable& collidable = m_data->m_np->getCollidableCpu(collidableIndex);
		int shapeIndex = collidable.m_shapeIndex;

		if (shapeIndex >= 0)
		{
			b4_Aabb localAabb = m_data->m_np->getLocalSpaceAabb(shapeIndex);
			b4_Aabb& worldAabb = m_data->m_aabbWorldSpace[i];
			float margin = 0.f;
			b4_TransformAabb2(localAabb.m_minVec, localAabb.m_maxVec, margin, position, orientation, &worldAabb.m_minVec, &worldAabb.m_maxVec);
			m_data->m_bp->setAabb(i, worldAabb.m_minVec, worldAabb.m_maxVec, 0);
		}
	}
}

void b4_CpuRigidBodyPipeline::computeOverlappingPairs()
{
	int numPairs = m_data->m_bp->getOverlappingPairCache()->getNumOverlappingPairs();
	m_data->m_bp->calculateOverlappingPairs();
	numPairs = m_data->m_bp->getOverlappingPairCache()->getNumOverlappingPairs();
	printf("numPairs=%d\n", numPairs);
}

void b4_CpuRigidBodyPipeline::computeContactPoints()
{
	b4_AlignedObjectArray<b4_Int4>& pairs = m_data->m_bp->getOverlappingPairCache()->getOverlappingPairArray();

	m_data->m_np->computeContacts(pairs, m_data->m_aabbWorldSpace, m_data->m_rigidBodies);
}
void b4_CpuRigidBodyPipeline::stepSimulation(float deltaTime)
{
	//update world space aabb's
	updateAabbWorldSpace();

	//compute overlapping pairs
	computeOverlappingPairs();

	//compute contacts
	computeContactPoints();

	//solve contacts

	//update transforms
	integrate(deltaTime);
}

static inline float b4_CalcRelVel(const b4_Vector3& l0, const b4_Vector3& l1, const b4_Vector3& a0, const b4_Vector3& a1,
								 const b4_Vector3& linVel0, const b4_Vector3& angVel0, const b4_Vector3& linVel1, const b4_Vector3& angVel1)
{
	return b4_Dot(l0, linVel0) + b4_Dot(a0, angVel0) + b4_Dot(l1, linVel1) + b4_Dot(a1, angVel1);
}

static inline void b4_SetLinearAndAngular(const b4_Vector3& n, const b4_Vector3& r0, const b4_Vector3& r1,
										 b4_Vector3& linear, b4_Vector3& angular0, b4_Vector3& angular1)
{
	linear = -n;
	angular0 = -b4_Cross(r0, n);
	angular1 = b4_Cross(r1, n);
}

static inline void b4_SolveContact(b4_ContactConstraint4& cs,
								  const b4_Vector3& posA, b4_Vector3& linVelA, b4_Vector3& angVelA, float invMassA, const b4_Matrix3x3& invInertiaA,
								  const b4_Vector3& posB, b4_Vector3& linVelB, b4_Vector3& angVelB, float invMassB, const b4_Matrix3x3& invInertiaB,
								  float maxRambdaDt[4], float minRambdaDt[4])
{
	b4_Vector3 dLinVelA;
	dLinVelA.setZero();
	b4_Vector3 dAngVelA;
	dAngVelA.setZero();
	b4_Vector3 dLinVelB;
	dLinVelB.setZero();
	b4_Vector3 dAngVelB;
	dAngVelB.setZero();

	for (int ic = 0; ic < 4; ic++)
	{
		//	dont necessary because this makes change to 0
		if (cs.m_jacCoeffInv[ic] == 0.f) continue;

		{
			b4_Vector3 angular0, angular1, linear;
			b4_Vector3 r0 = cs.m_worldPos[ic] - (b4_Vector3&)posA;
			b4_Vector3 r1 = cs.m_worldPos[ic] - (b4_Vector3&)posB;
			b4_SetLinearAndAngular((const b4_Vector3&)-cs.m_linear, (const b4_Vector3&)r0, (const b4_Vector3&)r1, linear, angular0, angular1);

			float rambdaDt = b4_CalcRelVel((const b4_Vector3&)cs.m_linear, (const b4_Vector3&)-cs.m_linear, angular0, angular1,
										  linVelA, angVelA, linVelB, angVelB) +
							 cs.m_b[ic];
			rambdaDt *= cs.m_jacCoeffInv[ic];

			{
				float prevSum = cs.m_appliedRambdaDt[ic];
				float updated = prevSum;
				updated += rambdaDt;
				updated = b4_Max(updated, minRambdaDt[ic]);
				updated = b4_Min(updated, maxRambdaDt[ic]);
				rambdaDt = updated - prevSum;
				cs.m_appliedRambdaDt[ic] = updated;
			}

			b4_Vector3 linImp0 = invMassA * linear * rambdaDt;
			b4_Vector3 linImp1 = invMassB * (-linear) * rambdaDt;
			b4_Vector3 angImp0 = (invInertiaA * angular0) * rambdaDt;
			b4_Vector3 angImp1 = (invInertiaB * angular1) * rambdaDt;
#ifdef _WIN32
			b4_Assert(_finite(linImp0.getX()));
			b4_Assert(_finite(linImp1.getX()));
#endif
			{
				linVelA += linImp0;
				angVelA += angImp0;
				linVelB += linImp1;
				angVelB += angImp1;
			}
		}
	}
}

static inline void b4_SolveFriction(b4_ContactConstraint4& cs,
								   const b4_Vector3& posA, b4_Vector3& linVelA, b4_Vector3& angVelA, float invMassA, const b4_Matrix3x3& invInertiaA,
								   const b4_Vector3& posB, b4_Vector3& linVelB, b4_Vector3& angVelB, float invMassB, const b4_Matrix3x3& invInertiaB,
								   float maxRambdaDt[4], float minRambdaDt[4])
{
	if (cs.m_fJacCoeffInv[0] == 0 && cs.m_fJacCoeffInv[0] == 0) return;
	const b4_Vector3& center = (const b4_Vector3&)cs.m_center;

	b4_Vector3 n = -(const b4_Vector3&)cs.m_linear;

	b4_Vector3 tangent[2];

	b4_PlaneSpace1(n, tangent[0], tangent[1]);

	b4_Vector3 angular0, angular1, linear;
	b4_Vector3 r0 = center - posA;
	b4_Vector3 r1 = center - posB;
	for (int i = 0; i < 2; i++)
	{
		b4_SetLinearAndAngular(tangent[i], r0, r1, linear, angular0, angular1);
		float rambdaDt = b4_CalcRelVel(linear, -linear, angular0, angular1,
									  linVelA, angVelA, linVelB, angVelB);
		rambdaDt *= cs.m_fJacCoeffInv[i];

		{
			float prevSum = cs.m_fAppliedRambdaDt[i];
			float updated = prevSum;
			updated += rambdaDt;
			updated = b4_Max(updated, minRambdaDt[i]);
			updated = b4_Min(updated, maxRambdaDt[i]);
			rambdaDt = updated - prevSum;
			cs.m_fAppliedRambdaDt[i] = updated;
		}

		b4_Vector3 linImp0 = invMassA * linear * rambdaDt;
		b4_Vector3 linImp1 = invMassB * (-linear) * rambdaDt;
		b4_Vector3 angImp0 = (invInertiaA * angular0) * rambdaDt;
		b4_Vector3 angImp1 = (invInertiaB * angular1) * rambdaDt;
#ifdef _WIN32
		b4_Assert(_finite(linImp0.getX()));
		b4_Assert(_finite(linImp1.getX()));
#endif
		linVelA += linImp0;
		angVelA += angImp0;
		linVelB += linImp1;
		angVelB += angImp1;
	}

	{  //	angular damping for point constraint
		b4_Vector3 ab = (posB - posA).normalized();
		b4_Vector3 ac = (center - posA).normalized();
		if (b4_Dot(ab, ac) > 0.95f || (invMassA == 0.f || invMassB == 0.f))
		{
			float angNA = b4_Dot(n, angVelA);
			float angNB = b4_Dot(n, angVelB);

			angVelA -= (angNA * 0.1f) * n;
			angVelB -= (angNB * 0.1f) * n;
		}
	}
}

struct b4_SolveTask  // : public ThreadPool::Task
{
	b4_SolveTask(b4_AlignedObjectArray<b4_RigidBodyData>& bodies,
				b4_AlignedObjectArray<b4_Inertia>& shapes,
				b4_AlignedObjectArray<b4_ContactConstraint4>& constraints,
				int start, int nConstraints,
				int maxNumBatches,
				b4_AlignedObjectArray<int>* wgUsedBodies, int curWgidx)
		: m_bodies(bodies), m_shapes(shapes), m_constraints(constraints), m_wgUsedBodies(wgUsedBodies), m_curWgidx(curWgidx), m_start(start), m_nConstraints(nConstraints), m_solveFriction(true), m_maxNumBatches(maxNumBatches)
	{
	}

	unsigned short int getType() { return 0; }

	void run(int tIdx)
	{
		b4_AlignedObjectArray<int> usedBodies;
		//printf("run..............\n");

		for (int bb = 0; bb < m_maxNumBatches; bb++)
		{
			usedBodies.resize(0);
			for (int ic = m_nConstraints - 1; ic >= 0; ic--)
			//for(int ic=0; ic<m_nConstraints; ic++)
			{
				int i = m_start + ic;
				if (m_constraints[i].m_batchIdx != bb)
					continue;

				float frictionCoeff = b4_GetFrictionCoeff(&m_constraints[i]);
				int aIdx = (int)m_constraints[i].m_bodyA;
				int bIdx = (int)m_constraints[i].m_bodyB;
				//int localBatch = m_constraints[i].m_batchIdx;
				b4_RigidBodyData& bodyA = m_bodies[aIdx];
				b4_RigidBodyData& bodyB = m_bodies[bIdx];

#if 0
				if ((bodyA.m_invMass) && (bodyB.m_invMass))
				{
				//	printf("aIdx=%d, bIdx=%d\n", aIdx,bIdx);
				}
				if (bIdx==10)
				{
					//printf("ic(b)=%d, localBatch=%d\n",ic,localBatch);
				}
#endif
				if (aIdx == 10)
				{
					//printf("ic(a)=%d, localBatch=%d\n",ic,localBatch);
				}
				if (usedBodies.size() < (aIdx + 1))
				{
					usedBodies.resize(aIdx + 1, 0);
				}

				if (usedBodies.size() < (bIdx + 1))
				{
					usedBodies.resize(bIdx + 1, 0);
				}

				if (bodyA.m_invMass)
				{
					b4_Assert(usedBodies[aIdx] == 0);
					usedBodies[aIdx]++;
				}

				if (bodyB.m_invMass)
				{
					b4_Assert(usedBodies[bIdx] == 0);
					usedBodies[bIdx]++;
				}

				if (!m_solveFriction)
				{
					float maxRambdaDt[4] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
					float minRambdaDt[4] = {0.f, 0.f, 0.f, 0.f};

					b4_SolveContact(m_constraints[i], (b4_Vector3&)bodyA.m_pos, (b4_Vector3&)bodyA.m_linVel, (b4_Vector3&)bodyA.m_angVel, bodyA.m_invMass, (const b4_Matrix3x3&)m_shapes[aIdx].m_invInertiaWorld,
								   (b4_Vector3&)bodyB.m_pos, (b4_Vector3&)bodyB.m_linVel, (b4_Vector3&)bodyB.m_angVel, bodyB.m_invMass, (const b4_Matrix3x3&)m_shapes[bIdx].m_invInertiaWorld,
								   maxRambdaDt, minRambdaDt);
				}
				else
				{
					float maxRambdaDt[4] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
					float minRambdaDt[4] = {0.f, 0.f, 0.f, 0.f};

					float sum = 0;
					for (int j = 0; j < 4; j++)
					{
						sum += m_constraints[i].m_appliedRambdaDt[j];
					}
					frictionCoeff = 0.7f;
					for (int j = 0; j < 4; j++)
					{
						maxRambdaDt[j] = frictionCoeff * sum;
						minRambdaDt[j] = -maxRambdaDt[j];
					}

					b4_SolveFriction(m_constraints[i], (b4_Vector3&)bodyA.m_pos, (b4_Vector3&)bodyA.m_linVel, (b4_Vector3&)bodyA.m_angVel, bodyA.m_invMass, (const b4_Matrix3x3&)m_shapes[aIdx].m_invInertiaWorld,
									(b4_Vector3&)bodyB.m_pos, (b4_Vector3&)bodyB.m_linVel, (b4_Vector3&)bodyB.m_angVel, bodyB.m_invMass, (const b4_Matrix3x3&)m_shapes[bIdx].m_invInertiaWorld,
									maxRambdaDt, minRambdaDt);
				}
			}

			if (m_wgUsedBodies)
			{
				if (m_wgUsedBodies[m_curWgidx].size() < usedBodies.size())
				{
					m_wgUsedBodies[m_curWgidx].resize(usedBodies.size());
				}
				for (int i = 0; i < usedBodies.size(); i++)
				{
					if (usedBodies[i])
					{
						//printf("cell %d uses body %d\n", m_curWgidx,i);
						m_wgUsedBodies[m_curWgidx][i] = 1;
					}
				}
			}
		}
	}

	b4_AlignedObjectArray<b4_RigidBodyData>& m_bodies;
	b4_AlignedObjectArray<b4_Inertia>& m_shapes;
	b4_AlignedObjectArray<b4_ContactConstraint4>& m_constraints;
	b4_AlignedObjectArray<int>* m_wgUsedBodies;
	int m_curWgidx;
	int m_start;
	int m_nConstraints;
	bool m_solveFriction;
	int m_maxNumBatches;
};

void b4_CpuRigidBodyPipeline::solveContactConstraints()
{
	int m_nIterations = 4;

	b4_AlignedObjectArray<b4_ContactConstraint4> contactConstraints;
	//	const b4_AlignedObjectArray<b4_Contact4Data>& contacts = m_data->m_np->getContacts();
	int n = contactConstraints.size();
	//convert contacts...

	int maxNumBatches = 250;

	for (int iter = 0; iter < m_nIterations; iter++)
	{
		b4_SolveTask task(m_data->m_rigidBodies, m_data->m_inertias, contactConstraints, 0, n, maxNumBatches, 0, 0);
		task.m_solveFriction = false;
		task.run(0);
	}

	for (int iter = 0; iter < m_nIterations; iter++)
	{
		b4_SolveTask task(m_data->m_rigidBodies, m_data->m_inertias, contactConstraints, 0, n, maxNumBatches, 0, 0);
		task.m_solveFriction = true;
		task.run(0);
	}
}

void b4_CpuRigidBodyPipeline::integrate(float deltaTime)
{
	float angDamping = 0.f;
	b4_Vector3 gravityAcceleration = b4_MakeVector3(0, -9, 0);

	//integrate transforms (external forces/gravity should be moved into constraint solver)
	for (int i = 0; i < m_data->m_rigidBodies.size(); i++)
	{
		b4_IntegrateTransform(&m_data->m_rigidBodies[i], deltaTime, angDamping, gravityAcceleration);
	}
}

int b4_CpuRigidBodyPipeline::registerPhysicsInstance(float mass, const float* position, const float* orientation, int collidableIndex, int userData)
{
	b4_RigidBodyData body;
	int bodyIndex = m_data->m_rigidBodies.size();
	body.m_invMass = mass ? 1.f / mass : 0.f;
	body.m_angVel.setValue(0, 0, 0);
	body.m_collidableIdx = collidableIndex;
	body.m_frictionCoeff = 0.3f;
	body.m_linVel.setValue(0, 0, 0);
	body.m_pos.setValue(position[0], position[1], position[2]);
	body.m_quat.setValue(orientation[0], orientation[1], orientation[2], orientation[3]);
	body.m_restituitionCoeff = 0.f;

	m_data->m_rigidBodies.push_back(body);

	if (collidableIndex >= 0)
	{
		b4_Aabb& worldAabb = m_data->m_aabbWorldSpace.expand();

		b4_Aabb localAabb = m_data->m_np->getLocalSpaceAabb(collidableIndex);
		b4_Vector3 localAabbMin = b4_MakeVector3(localAabb.m_min[0], localAabb.m_min[1], localAabb.m_min[2]);
		b4_Vector3 localAabbMax = b4_MakeVector3(localAabb.m_max[0], localAabb.m_max[1], localAabb.m_max[2]);

		b4_Scalar margin = 0.01f;
		b4_Transform t;
		t.setIdentity();
		t.setOrigin(b4_MakeVector3(position[0], position[1], position[2]));
		t.setRotation(b4_Quaternion(orientation[0], orientation[1], orientation[2], orientation[3]));
		b4_TransformAabb(localAabbMin, localAabbMax, margin, t, worldAabb.m_minVec, worldAabb.m_maxVec);

		m_data->m_bp->createProxy(worldAabb.m_minVec, worldAabb.m_maxVec, bodyIndex, 0, 1, 1);
		//		b4_Vector3 aabbMin,aabbMax;
		//	m_data->m_bp->getAabb(bodyIndex,aabbMin,aabbMax);
	}
	else
	{
		b4_Error("registerPhysicsInstance using invalid collidableIndex\n");
	}

	return bodyIndex;
}

const struct b4_RigidBodyData* b4_CpuRigidBodyPipeline::getBodyBuffer() const
{
	return m_data->m_rigidBodies.size() ? &m_data->m_rigidBodies[0] : 0;
}

int b4_CpuRigidBodyPipeline::getNumBodies() const
{
	return m_data->m_rigidBodies.size();
}
