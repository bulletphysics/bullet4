// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CPU_NARROWPHASE_H
#define B4_CPU_NARROWPHASE_H

#include "bullet4/collision/narrow_phase/shared/collidable.h"
#include "bullet4/common/aligned_object_array.h"
#include "bullet4/common/vector3.h"
#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/common/shared/int4.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/collision/narrow_phase/shared/contact4_data.h"

class b4_CpuNarrowPhase
{
protected:
	struct b4_CpuNarrowPhaseInternalData* m_data;
	int m_acceleratedCompanionShapeIndex;
	int m_planeBodyIndex;
	int m_static0Index;

	int registerConvexHullShapeInternal(class b4_ConvexUtility* convexPtr, b4_Collidable& col);
	int registerConcaveMeshShape(b4_AlignedObjectArray<b4_Vector3>* vertices, b4_AlignedObjectArray<int>* indices, b4_Collidable& col, const float* scaling);

public:
	b4_CpuNarrowPhase(const struct b4_Config& config);

	virtual ~b4_CpuNarrowPhase(void);

	int registerSphereShape(float radius);
	int registerPlaneShape(const b4_Vector3& planeNormal, float planeConstant);

	int registerCompoundShape(b4_AlignedObjectArray<b4_GpuChildShape>* childShapes);
	int registerFace(const b4_Vector3& faceNormal, float faceConstant);

	int registerConcaveMesh(b4_AlignedObjectArray<b4_Vector3>* vertices, b4_AlignedObjectArray<int>* indices, const float* scaling);

	//do they need to be merged?

	int registerConvexHullShape(b4_ConvexUtility* utilPtr);
	int registerConvexHullShape(const float* vertices, int strideInBytes, int numVertices, const float* scaling);

	//int registerRigidBody(int collidableIndex, float mass, const float* position, const float* orientation, const float* aabbMin, const float* aabbMax,bool writeToGpu);
	void setObjectTransform(const float* position, const float* orientation, int bodyIndex);

	void writeAllBodiesToGpu();
	void reset();
	void readbackAllBodiesToCpu();
	bool getObjectTransformFromCpu(float* position, float* orientation, int bodyIndex) const;

	void setObjectTransformCpu(float* position, float* orientation, int bodyIndex);
	void setObjectVelocityCpu(float* linVel, float* angVel, int bodyIndex);

	//virtual void computeContacts(cl_mem broadphasePairs, int numBroadphasePairs, cl_mem aabbsWorldSpace, int numObjects);
	virtual void computeContacts(b4_AlignedObjectArray<b4_Int4>& pairs, b4_AlignedObjectArray<b4_Aabb>& aabbsWorldSpace, b4_AlignedObjectArray<b4_RigidBodyData>& bodies);

	const struct b4_RigidBodyData* getBodiesCpu() const;
	//struct b4_RigidBodyData* getBodiesCpu();

	int getNumBodiesGpu() const;

	int getNumBodyInertiasGpu() const;

	const struct b4_Collidable* getCollidablesCpu() const;
	int getNumCollidablesGpu() const;

	/*const struct b4_Contact4* getContactsCPU() const;

	
	int	getNumContactsGpu() const;
	*/

	const b4_AlignedObjectArray<b4_Contact4Data>& getContacts() const;

	int getNumRigidBodies() const;

	int allocateCollidable();

	int getStatic0Index() const
	{
		return m_static0Index;
	}
	b4_Collidable& getCollidableCpu(int collidableIndex);
	const b4_Collidable& getCollidableCpu(int collidableIndex) const;

	const b4_CpuNarrowPhaseInternalData* getInternalData() const
	{
		return m_data;
	}

	const struct b4_Aabb& getLocalSpaceAabb(int collidableIndex) const;
};

#endif  //B4_CPU_NARROWPHASE_H
