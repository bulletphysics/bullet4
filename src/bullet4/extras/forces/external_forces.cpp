// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bullet4/extras/forces/external_forces.h"

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/array.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/shared/body_properties.h"

#include <cmath>

namespace
{
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

void downloadBodies(b4_GpuRigidBodyPipelineCUDA& pipeline, b4_Array<b4_RigidBodyData>& bodies,
					b4_Array<b4_Aabb>& aabbs)
{
	const int n = pipeline.getNumBodies();
	bodies.resize((size_t)n);
	aabbs.resize((size_t)n);
	if (n <= 0)
		return;
	B4_CUDA_CHECK(cudaMemcpyAsync(bodies.data(), pipeline.getBodiesGpu(), (size_t)n * sizeof(b4_RigidBodyData),
								  cudaMemcpyDeviceToHost, pipeline.getStream()));
	if (pipeline.getWorldSpaceAabbsGpu())
	{
		B4_CUDA_CHECK(cudaMemcpyAsync(aabbs.data(), pipeline.getWorldSpaceAabbsGpu(), (size_t)n * sizeof(b4_Aabb),
									  cudaMemcpyDeviceToHost, pipeline.getStream()));
	}
	B4_CUDA_CHECK(cudaStreamSynchronize(pipeline.getStream()));
}

void uploadBodies(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Array<b4_RigidBodyData>& bodies)
{
	if (bodies.empty())
		return;
	B4_CUDA_CHECK(cudaMemcpyAsync(pipeline.getBodiesGpu(), bodies.data(), bodies.size() * sizeof(b4_RigidBodyData),
								  cudaMemcpyHostToDevice, pipeline.getStream()));
}
}  // namespace

void b4_ApplyRadialExplosion(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& origin, float radius,
							 float impulsePerArea, float falloff)
{
	b4_Array<b4_RigidBodyData> bodies;
	b4_Array<b4_Aabb> aabbs;
	downloadBodies(pipeline, bodies, aabbs);

	const float maxRange = radius + falloff;
	bool modified = false;
	for (size_t i = 0; i < bodies.size(); ++i)
	{
		b4_RigidBodyData& b = bodies[i];
		if (b.m_invMass <= 0.f)
			continue;
		const b4_Vector3 pos = b4_MakeVector3(b.m_pos.x, b.m_pos.y, b.m_pos.z);
		const b4_Vector3 diff = pos - origin;
		const float dist = diff.length();
		if (dist > maxRange || dist <= 1e-6f)
			continue;
		float scale = 1.f;
		if (dist > radius && falloff > 1e-6f)
			scale = clampf(1.f - (dist - radius) / falloff, 0.f, 1.f);
		const b4_Vector3 ext = b4_MakeVector3(aabbs[i].m_maxVec.x - aabbs[i].m_minVec.x,
											  aabbs[i].m_maxVec.y - aabbs[i].m_minVec.y,
											  aabbs[i].m_maxVec.z - aabbs[i].m_minVec.z);
		const float area = 0.25f * (ext.x * ext.y + ext.y * ext.z + ext.z * ext.x);
		const float dv = impulsePerArea * (area > 0.01f ? area : 0.01f) * scale * b.m_invMass;
		const b4_Vector3 dir = diff * (1.f / dist);
		b.m_linVel.x += dir.x * dv;
		b.m_linVel.y += dir.y * dv;
		b.m_linVel.z += dir.z * dv;
		modified = true;
	}
	if (modified)
		uploadBodies(pipeline, bodies);
}

void b4_ApplyBuoyancy(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& planeNormal, float planeOffset,
					  float fluidDensity, float linearDrag, float angularDrag, float dt)
{
	if (dt <= 0.f)
		return;
	b4_Array<b4_RigidBodyData> bodies;
	b4_Array<b4_Aabb> aabbs;
	downloadBodies(pipeline, bodies, aabbs);

	b4_Vector3 n = planeNormal;
	if (n.length2() > 1e-12f)
		n.normalize();
	else
		n = b4_MakeVector3(0.f, 1.f, 0.f);

	const float g = 9.81f;
	bool modified = false;
	for (size_t i = 0; i < bodies.size(); ++i)
	{
		b4_RigidBodyData& b = bodies[i];
		if (b.m_invMass <= 0.f)
			continue;
		const b4_Vector3 mn = b4_MakeVector3(aabbs[i].m_minVec.x, aabbs[i].m_minVec.y, aabbs[i].m_minVec.z);
		const b4_Vector3 mx = b4_MakeVector3(aabbs[i].m_maxVec.x, aabbs[i].m_maxVec.y, aabbs[i].m_maxVec.z);
		const float hMin = mn.dot(n) - planeOffset;
		const float hMax = mx.dot(n) - planeOffset;
		if (hMin >= 0.f)
			continue;
		const float span = hMax - hMin;
		const float subFrac = span > 1e-5f ? clampf(-hMin / span, 0.f, 1.f) : 1.f;
		const float volume = (mx.x - mn.x) * (mx.y - mn.y) * (mx.z - mn.z) * 0.7f;
		const float buoyAccel = fluidDensity * volume * subFrac * g * b.m_invMass;
		b.m_linVel.x += n.x * buoyAccel * dt;
		b.m_linVel.y += n.y * buoyAccel * dt;
		b.m_linVel.z += n.z * buoyAccel * dt;
		const float linFactor = 1.f / (1.f + linearDrag * subFrac * dt);
		const float angFactor = 1.f / (1.f + angularDrag * subFrac * dt);
		b.m_linVel.x *= linFactor;
		b.m_linVel.y *= linFactor;
		b.m_linVel.z *= linFactor;
		b.m_angVel.x *= angFactor;
		b.m_angVel.y *= angFactor;
		b.m_angVel.z *= angFactor;
		modified = true;
	}
	if (modified)
		uploadBodies(pipeline, bodies);
}

void b4_ApplyWind(b4_GpuRigidBodyPipelineCUDA& pipeline, const b4_Vector3& windVelocity, float dragCoeff,
				  float /*liftCoeff*/, float dt)
{
	if (dt <= 0.f || dragCoeff <= 0.f)
		return;
	b4_Array<b4_RigidBodyData> bodies;
	b4_Array<b4_Aabb> aabbs;
	downloadBodies(pipeline, bodies, aabbs);

	bool modified = false;
	for (size_t i = 0; i < bodies.size(); ++i)
	{
		b4_RigidBodyData& b = bodies[i];
		if (b.m_invMass <= 0.f)
			continue;
		const b4_Vector3 vRel = windVelocity - b4_MakeVector3(b.m_linVel.x, b.m_linVel.y, b.m_linVel.z);
		const float speed = vRel.length();
		if (speed <= 1e-5f)
			continue;
		const b4_Vector3 ext = b4_MakeVector3(aabbs[i].m_maxVec.x - aabbs[i].m_minVec.x,
											  aabbs[i].m_maxVec.y - aabbs[i].m_minVec.y,
											  aabbs[i].m_maxVec.z - aabbs[i].m_minVec.z);
		const float area = 0.25f * (ext.x * ext.y + ext.y * ext.z + ext.z * ext.x);
		const float forceScale = 0.5f * dragCoeff * area * speed * dt * b.m_invMass;
		b.m_linVel.x += vRel.x * forceScale;
		b.m_linVel.y += vRel.y * forceScale;
		b.m_linVel.z += vRel.z * forceScale;
		modified = true;
	}
	if (modified)
		uploadBodies(pipeline, bodies);
}
