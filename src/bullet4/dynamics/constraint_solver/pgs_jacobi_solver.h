// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_PGS_JACOBI_SOLVER
#define B4_PGS_JACOBI_SOLVER

struct b4_Contact4;
struct b4_ContactPoint;

class b4_Dispatcher;

#include "typed_constraint.h"
#include "contact_solver_info.h"
#include "solver_body.h"
#include "solver_constraint.h"

struct b4_RigidBodyData;
struct b4_InertiaData;

class b4_PgsJacobiSolver
{
protected:
	b4_AlignedObjectArray<b4_SolverBody> m_tmpSolverBodyPool;
	b4_ConstraintArray m_tmpSolverContactConstraintPool;
	b4_ConstraintArray m_tmpSolverNonContactConstraintPool;
	b4_ConstraintArray m_tmpSolverContactFrictionConstraintPool;
	b4_ConstraintArray m_tmpSolverContactRollingFrictionConstraintPool;

	b4_AlignedObjectArray<int> m_orderTmpConstraintPool;
	b4_AlignedObjectArray<int> m_orderNonContactConstraintPool;
	b4_AlignedObjectArray<int> m_orderFrictionConstraintPool;
	b4_AlignedObjectArray<b4_TypedConstraint::b4_ConstraintInfo1> m_tmpConstraintSizesPool;

	b4_AlignedObjectArray<int> m_bodyCount;
	b4_AlignedObjectArray<int> m_bodyCountCheck;

	b4_AlignedObjectArray<b4_Vector3> m_deltaLinearVelocities;
	b4_AlignedObjectArray<b4_Vector3> m_deltaAngularVelocities;

	bool m_usePgs;
	void averageVelocities();

	int m_maxOverrideNumSolverIterations;

	int m_numSplitImpulseRecoveries;

	b4_Scalar getContactProcessingThreshold(b4_Contact4* contact)
	{
		return 0.02f;
	}
	void setupFrictionConstraint(b4_RigidBodyData* bodies, b4_InertiaData* inertias, b4_SolverConstraint& solverConstraint, const b4_Vector3& normalAxis, int solverBodyIdA, int solverBodyIdB,
								 b4_ContactPoint& cp, const b4_Vector3& rel_pos1, const b4_Vector3& rel_pos2,
								 b4_RigidBodyData* colObj0, b4_RigidBodyData* colObj1, b4_Scalar relaxation,
								 b4_Scalar desiredVelocity = 0., b4_Scalar cfmSlip = 0.);

	void setupRollingFrictionConstraint(b4_RigidBodyData* bodies, b4_InertiaData* inertias, b4_SolverConstraint& solverConstraint, const b4_Vector3& normalAxis, int solverBodyIdA, int solverBodyIdB,
										b4_ContactPoint& cp, const b4_Vector3& rel_pos1, const b4_Vector3& rel_pos2,
										b4_RigidBodyData* colObj0, b4_RigidBodyData* colObj1, b4_Scalar relaxation,
										b4_Scalar desiredVelocity = 0., b4_Scalar cfmSlip = 0.);

	b4_SolverConstraint& addFrictionConstraint(b4_RigidBodyData* bodies, b4_InertiaData* inertias, const b4_Vector3& normalAxis, int solverBodyIdA, int solverBodyIdB, int frictionIndex, b4_ContactPoint& cp, const b4_Vector3& rel_pos1, const b4_Vector3& rel_pos2, b4_RigidBodyData* colObj0, b4_RigidBodyData* colObj1, b4_Scalar relaxation, b4_Scalar desiredVelocity = 0., b4_Scalar cfmSlip = 0.);
	b4_SolverConstraint& addRollingFrictionConstraint(b4_RigidBodyData* bodies, b4_InertiaData* inertias, const b4_Vector3& normalAxis, int solverBodyIdA, int solverBodyIdB, int frictionIndex, b4_ContactPoint& cp, const b4_Vector3& rel_pos1, const b4_Vector3& rel_pos2, b4_RigidBodyData* colObj0, b4_RigidBodyData* colObj1, b4_Scalar relaxation, b4_Scalar desiredVelocity = 0, b4_Scalar cfmSlip = 0.f);

	void setupContactConstraint(b4_RigidBodyData* bodies, b4_InertiaData* inertias,
								b4_SolverConstraint& solverConstraint, int solverBodyIdA, int solverBodyIdB, b4_ContactPoint& cp,
								const b4_ContactSolverInfo& infoGlobal, b4_Vector3& vel, b4_Scalar& rel_vel, b4_Scalar& relaxation,
								b4_Vector3& rel_pos1, b4_Vector3& rel_pos2);

	void setFrictionConstraintImpulse(b4_RigidBodyData* bodies, b4_InertiaData* inertias, b4_SolverConstraint& solverConstraint, int solverBodyIdA, int solverBodyIdB,
									  b4_ContactPoint& cp, const b4_ContactSolverInfo& infoGlobal);

	///m_btSeed2 is used for re-arranging the constraint rows. improves convergence/quality of friction
	unsigned long m_btSeed2;

	b4_Scalar restitutionCurve(b4_Scalar rel_vel, b4_Scalar restitution);

	void convertContact(b4_RigidBodyData* bodies, b4_InertiaData* inertias, b4_Contact4* manifold, const b4_ContactSolverInfo& infoGlobal);

	void resolveSplitPenetrationSIMD(
		b4_SolverBody& bodyA, b4_SolverBody& bodyB,
		const b4_SolverConstraint& contactConstraint);

	void resolveSplitPenetrationImpulseCacheFriendly(
		b4_SolverBody& bodyA, b4_SolverBody& bodyB,
		const b4_SolverConstraint& contactConstraint);

	//internal method
	int getOrInitSolverBody(int bodyIndex, b4_RigidBodyData* bodies, b4_InertiaData* inertias);
	void initSolverBody(int bodyIndex, b4_SolverBody* solverBody, b4_RigidBodyData* collisionObject);

	void resolveSingleConstraintRowGeneric(b4_SolverBody& bodyA, b4_SolverBody& bodyB, const b4_SolverConstraint& contactConstraint);

	void resolveSingleConstraintRowGenericSIMD(b4_SolverBody& bodyA, b4_SolverBody& bodyB, const b4_SolverConstraint& contactConstraint);

	void resolveSingleConstraintRowLowerLimit(b4_SolverBody& bodyA, b4_SolverBody& bodyB, const b4_SolverConstraint& contactConstraint);

	void resolveSingleConstraintRowLowerLimitSIMD(b4_SolverBody& bodyA, b4_SolverBody& bodyB, const b4_SolverConstraint& contactConstraint);

protected:
	virtual b4_Scalar solveGroupCacheFriendlySetup(b4_RigidBodyData* bodies, b4_InertiaData* inertias, int numBodies, b4_Contact4* manifoldPtr, int numManifolds, b4_TypedConstraint** constraints, int numConstraints, const b4_ContactSolverInfo& infoGlobal);

	virtual b4_Scalar solveGroupCacheFriendlyIterations(b4_TypedConstraint** constraints, int numConstraints, const b4_ContactSolverInfo& infoGlobal);
	virtual void solveGroupCacheFriendlySplitImpulseIterations(b4_TypedConstraint** constraints, int numConstraints, const b4_ContactSolverInfo& infoGlobal);
	b4_Scalar solveSingleIteration(int iteration, b4_TypedConstraint** constraints, int numConstraints, const b4_ContactSolverInfo& infoGlobal);

	virtual b4_Scalar solveGroupCacheFriendlyFinish(b4_RigidBodyData* bodies, b4_InertiaData* inertias, int numBodies, const b4_ContactSolverInfo& infoGlobal);

public:
	B4_DECLARE_ALIGNED_ALLOCATOR();

	b4_PgsJacobiSolver(bool usePgs);
	virtual ~b4_PgsJacobiSolver();

	//	void	solveContacts(int numBodies, b4_RigidBodyData* bodies, b4_InertiaData* inertias, int numContacts, b4_Contact4* contacts);
	void solveContacts(int numBodies, b4_RigidBodyData* bodies, b4_InertiaData* inertias, int numContacts, b4_Contact4* contacts, int numConstraints, b4_TypedConstraint** constraints);

	b4_Scalar solveGroup(b4_RigidBodyData* bodies, b4_InertiaData* inertias, int numBodies, b4_Contact4* manifoldPtr, int numManifolds, b4_TypedConstraint** constraints, int numConstraints, const b4_ContactSolverInfo& infoGlobal);

	///clear internal cached data and reset random seed
	virtual void reset();

	unsigned long b4_Rand2();

	int b4_RandInt2(int n);

	void setRandSeed(unsigned long seed)
	{
		m_btSeed2 = seed;
	}
	unsigned long getRandSeed() const
	{
		return m_btSeed2;
	}
};

#endif  //B4_PGS_JACOBI_SOLVER
