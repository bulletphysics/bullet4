// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_EXTRAS_EXTERNAL_FORCES_H
#define B4_EXTRAS_EXTERNAL_FORCES_H

#include "bullet4/common/vector3.h"

class b4_GpuRigidBodyPipelineCUDA;

/// Apply a radial explosion impulse to all dynamic bodies within `radius` of `origin`.
void b4_ApplyRadialExplosion(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& origin, float radius,
							 float impulsePerArea, float falloff = 0.f);

/// Apply planar buoyancy + fluid drag impulses to dynamic bodies submerged below the plane
/// dot(p, planeNormal) <= planeOffset.
void b4_ApplyBuoyancy(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& planeNormal, float planeOffset,
					  float fluidDensity, float linearDrag, float angularDrag, float dt);

/// Apply aerodynamic wind drag forces to dynamic bodies.
void b4_ApplyWind(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& windVelocity, float dragCoeff,
				  float liftCoeff, float dt);

#endif  // B4_EXTRAS_EXTERNAL_FORCES_H
