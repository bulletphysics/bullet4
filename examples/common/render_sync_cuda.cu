// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
See b4_RenderSyncCUDA.h.
*/
#include "render_sync_cuda.h"

#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/solver_grid.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
const int kBlockSize = 256;

__global__ void syncBodyTransformsKernel(const b4_cuRigidBodyData_t* bodies, float4* positions, float4* orientations,
										 int numBodies, int firstInstance)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numBodies)
		return;

	const b4_cuRigidBodyData_t& body = bodies[i];
	const int dst = firstInstance + i;

	//	The renderer's position slot is a vec4; w is unused by the shader but is
	//	written so the buffer never holds stale data.
	positions[dst] = make_float4(body.m_pos.x, body.m_pos.y, body.m_pos.z, 1.f);
	orientations[dst] = make_float4(body.m_quat.x, body.m_quat.y, body.m_quat.z, body.m_quat.w);
}

__device__ __forceinline__ float4 quatMul(float4 a, float4 b)
{
	return make_float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
					   a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

//	Rotate v by the unit quaternion q: v + 2 w (u x v) + 2 u x (u x v), with u = q.xyz.
__device__ __forceinline__ float3 quatRotate(float4 q, float3 v)
{
	const float3 u = make_float3(q.x, q.y, q.z);
	const float3 t = make_float3(2.f * (u.y * v.z - u.z * v.y), 2.f * (u.z * v.x - u.x * v.z),
								 2.f * (u.x * v.y - u.y * v.x));
	return make_float3(v.x + q.w * t.x + (u.y * t.z - u.z * t.y), v.y + q.w * t.y + (u.z * t.x - u.x * t.z),
					   v.z + q.w * t.z + (u.x * t.y - u.y * t.x));
}

__global__ void syncLinkedTransformsKernel(const b4_cuRigidBodyData_t* bodies, const RenderLink* links,
										   float4* positions, float4* orientations, int numLinks, int firstInstance)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numLinks)
		return;

	const RenderLink link = links[i];
	const b4_cuRigidBodyData_t& body = bodies[link.m_body];
	const float4 q = make_float4(body.m_quat.x, body.m_quat.y, body.m_quat.z, body.m_quat.w);
	const float3 offset = quatRotate(q, make_float3(link.m_localPosition.x, link.m_localPosition.y,
													link.m_localPosition.z));
	const int dst = firstInstance + (link.m_slot ? link.m_slot - 1 : i);
	positions[dst] = make_float4(body.m_pos.x + offset.x, body.m_pos.y + offset.y, body.m_pos.z + offset.z, 1.f);
	orientations[dst] = quatMul(q, link.m_localOrientation);
}

__global__ void queryBodyKernel(const b4_cuRigidBodyData_t* bodies, int index, float4 point,
	bool angleOnly, float4* result)
{
	const auto& b = bodies[index];
	if (angleOnly) { *result = make_float4(0, 0, 0, 2.f*atan2f(b.m_quat.z, b.m_quat.w)); return; }
	const float3 p = quatRotate(make_float4(-b.m_quat.x, -b.m_quat.y, -b.m_quat.z, b.m_quat.w),
		make_float3(point.x-b.m_pos.x, point.y-b.m_pos.y, point.z-b.m_pos.z));
	*result = make_float4(p.x, p.y, p.z, 0);
}

__global__ void colorSolverCellsKernel(const b4_cuRigidBodyData_t* bodies, float4* colors,
									 int count, int firstInstance, float scale, b4_cuInt4 grid, bool byBatch)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= count) return;
	float4 color = make_float4(.4f, .4f, .45f, 1.f);
	if (bodies[i].m_invMass != 0.f)
	{
		const b4_cuInt4 cell = b4_cuSolverGridCell(bodies[i].m_pos, scale, grid);
		if (byBatch)
			color = make_float4(.25f + .7f * (cell.x & 1), .25f + .7f * (cell.y & 1),
							 .25f + .7f * (cell.z & 1), 1.f);
		else
		{
			unsigned h = (unsigned)cell.w + 1u;
			h ^= h >> 16; h *= 0x7feb352du;
			h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
			color = make_float4(.2f + .8f * (h & 255) / 255.f,
							 .2f + .8f * ((h >> 8) & 255) / 255.f,
							 .2f + .8f * ((h >> 16) & 255) / 255.f, 1.f);
		}
	}
	colors[firstInstance + i] = color;
}

}  // namespace

void QueryBodyOnGpu(const void* bodies, int body, float4 point, bool angleOnly, float4* result, cudaStream_t stream)
{
	B4_LAUNCH(queryBodyKernel, 1,1,0,stream)(static_cast<const b4_cuRigidBodyData_t*>(bodies), body, point, angleOnly, result);
}

void SyncBodyTransformsToVbo(const void* bodies, void* positionsVbo, void* orientationsVbo, int numBodies,
							 int firstInstance, cudaStream_t stream)
{
	if (numBodies <= 0 || !bodies || !positionsVbo || !orientationsVbo)
		return;

	const int blocks = (numBodies + kBlockSize - 1) / kBlockSize;
	B4_LAUNCH(syncBodyTransformsKernel, blocks, kBlockSize, 0, stream)(
		static_cast<const b4_cuRigidBodyData_t*>(bodies), static_cast<float4*>(positionsVbo),
		static_cast<float4*>(orientationsVbo), numBodies, firstInstance);
}

__global__ void syncRobotVisualsKernel(const RobotVisual* visuals, float4* positions, float4* orientations,
									   int numVisuals, int base)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numVisuals)
		return;
	const RobotVisual visual = visuals[i];
	const float* l = visual.m_link;
	const float4 q = make_float4(l[3], l[4], l[5], l[6]);
	const float3 offset = quatRotate(q, make_float3(visual.m_localPosition.x, visual.m_localPosition.y,
													visual.m_localPosition.z));
	const int dst = base + visual.m_slot;
	positions[dst] = make_float4(visual.m_origin.x + l[0] + offset.x, visual.m_origin.y + l[1] + offset.y,
								 visual.m_origin.z + l[2] + offset.z, 1.f);
	orientations[dst] = quatMul(q, visual.m_localOrientation);
}

void SyncRobotVisualsToVbo(const RobotVisual* visuals, void* positionsVbo, void* orientationsVbo, int numVisuals,
						   int base, cudaStream_t stream)
{
	if (numVisuals <= 0 || !visuals || !positionsVbo || !orientationsVbo)
		return;
	B4_LAUNCH(syncRobotVisualsKernel, (numVisuals + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream)(
		visuals, static_cast<float4*>(positionsVbo), static_cast<float4*>(orientationsVbo), numVisuals, base);
}

void SyncLinkedTransformsToVbo(const void* bodies, const RenderLink* links, void* positionsVbo, void* orientationsVbo,
							   int numLinks, int firstInstance, cudaStream_t stream)
{
	if (numLinks <= 0 || !bodies || !links || !positionsVbo || !orientationsVbo)
		return;

	B4_LAUNCH(syncLinkedTransformsKernel, (numLinks + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream)(
		static_cast<const b4_cuRigidBodyData_t*>(bodies), links, static_cast<float4*>(positionsVbo),
		static_cast<float4*>(orientationsVbo), numLinks, firstInstance);
}

void ColorSolverCellsToVbo(const void* bodies, void* colorsVbo, int numBodies,
						 int firstInstance, float cellSize, b4_cuInt4 grid, bool byBatch, cudaStream_t stream)
{
	if (numBodies <= 0) return;
	B4_LAUNCH(colorSolverCellsKernel, (numBodies + kBlockSize - 1) / kBlockSize, kBlockSize, 0, stream)(
		static_cast<const b4_cuRigidBodyData_t*>(bodies), static_cast<float4*>(colorsVbo),
		numBodies, firstInstance, 1.f / cellSize, grid, byBatch);
}

}  // namespace b4_cuda
