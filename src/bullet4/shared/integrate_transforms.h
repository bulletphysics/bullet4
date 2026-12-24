// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/dynamics/shared/b4_IntegrateTransforms.h
*/
#ifndef B4_CUDA_INTEGRATE_TRANSFORMS_H
#define B4_CUDA_INTEGRATE_TRANSFORMS_H

#include "bullet4/shared/rigid_body_data.h"

B4_CUDA_DEV void b4_cuIntegrateSingleTransform(b4_cuRigidBodyData_t* bodies, int nodeID, float timeStep,
										  float angularDamping, const b4_cuFloat4& gravityAcceleration)
{
	if (bodies[nodeID].m_invMass != 0.f)
	{
		float BT_GPU_ANGULAR_MOTION_THRESHOLD = (0.25f * 3.14159254f);

		//angular velocity
		{
			b4_cuFloat4 axis;
			//add some hardcoded angular damping
			bodies[nodeID].m_angVel.x *= angularDamping;
			bodies[nodeID].m_angVel.y *= angularDamping;
			bodies[nodeID].m_angVel.z *= angularDamping;

			b4_cuFloat4 angvel = bodies[nodeID].m_angVel;

			float fAngle = b4_Sqrt(b4_cuDot3F4(angvel, angvel));

			//limit the angular motion
			if (fAngle * timeStep > BT_GPU_ANGULAR_MOTION_THRESHOLD)
			{
				fAngle = BT_GPU_ANGULAR_MOTION_THRESHOLD / timeStep;
			}
			if (fAngle < 0.001f)
			{
				// use Taylor's expansions of sync function
				axis = angvel * (0.5f * timeStep - (timeStep * timeStep * timeStep) * 0.020833333333f * fAngle * fAngle);
			}
			else
			{
				// sync(fAngle) = sin(c*fAngle)/t
				axis = angvel * (b4_CuSin(0.5f * fAngle * timeStep) / fAngle);
			}

			b4_cuQuat dorn;
			dorn.x = axis.x;
			dorn.y = axis.y;
			dorn.z = axis.z;
			dorn.w = b4_CuCos(fAngle * timeStep * 0.5f);
			b4_cuQuat orn0 = bodies[nodeID].m_quat;
			b4_cuQuat predictedOrn = b4_cuQuatMul(dorn, orn0);
			predictedOrn = b4_cuQuatNormalized(predictedOrn);
			bodies[nodeID].m_quat = predictedOrn;
		}
		//linear velocity
		bodies[nodeID].m_pos += bodies[nodeID].m_linVel * timeStep;

		//apply gravity
		bodies[nodeID].m_linVel += gravityAcceleration * timeStep;
	}
}

B4_CUDA_DEV void b4_cuB3IntegrateTransform(b4_cuRigidBodyData_t* body, float timeStep, float angularDamping,
									  const b4_cuFloat4& gravityAcceleration)
{
	float BT_GPU_ANGULAR_MOTION_THRESHOLD = (0.25f * 3.14159254f);

	if ((body->m_invMass != 0.f))
	{
		//angular velocity
		{
			b4_cuFloat4 axis;
			//add some hardcoded angular damping
			body->m_angVel.x *= angularDamping;
			body->m_angVel.y *= angularDamping;
			body->m_angVel.z *= angularDamping;

			b4_cuFloat4 angvel = body->m_angVel;
			float fAngle = b4_Sqrt(b4_cuDot3F4(angvel, angvel));
			//limit the angular motion
			if (fAngle * timeStep > BT_GPU_ANGULAR_MOTION_THRESHOLD)
			{
				fAngle = BT_GPU_ANGULAR_MOTION_THRESHOLD / timeStep;
			}
			if (fAngle < 0.001f)
			{
				// use Taylor's expansions of sync function
				axis = angvel * (0.5f * timeStep - (timeStep * timeStep * timeStep) * 0.020833333333f * fAngle * fAngle);
			}
			else
			{
				// sync(fAngle) = sin(c*fAngle)/t
				axis = angvel * (b4_CuSin(0.5f * fAngle * timeStep) / fAngle);
			}
			b4_cuQuat dorn;
			dorn.x = axis.x;
			dorn.y = axis.y;
			dorn.z = axis.z;
			dorn.w = b4_CuCos(fAngle * timeStep * 0.5f);
			b4_cuQuat orn0 = body->m_quat;

			b4_cuQuat predictedOrn = b4_cuQuatMul(dorn, orn0);
			predictedOrn = b4_cuQuatNormalized(predictedOrn);
			body->m_quat = predictedOrn;
		}

		//apply gravity
		body->m_linVel += gravityAcceleration * timeStep;

		//linear velocity
		body->m_pos += body->m_linVel * timeStep;
	}
}

#endif  //B4_CUDA_INTEGRATE_TRANSFORMS_H
