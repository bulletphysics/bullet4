// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Copies rigid body world transforms straight into an OpenGL instance buffer that
has been mapped for CUDA, so the render data never travels through the CPU.

The instancing renderers in both Bullet's OpenGLWindow and tiny-differentiable-
simulator pack every instance attribute into one VBO:

    [ shape vertex data | positions vec4[N] | orientations vec4[N] |
      colors vec4[N] | scalings vec4[N] ]

Mapping that VBO with CUDA gives a device pointer per section, and this kernel
writes the position and orientation sections directly from the b4_RigidBodyData
array the pipeline already keeps on the GPU.
*/
#ifndef B4_RENDER_SYNC_CUDA_H
#define B4_RENDER_SYNC_CUDA_H

#include <cuda_runtime.h>
#include "bullet4/shared/cuda_math.h"

namespace b4_cuda
{
// Small interaction/diagnostic queries; body transforms remain device resident.
// angleOnly writes atan2-derived rotation about Z to result.w and zeros XYZ.
void QueryBodyOnGpu(const void* bodies, int body, float4 point, bool angleOnly,
	float4* result, cudaStream_t stream);
///	Writes body[i] into instance[firstInstance + i] for i in [0, numBodies).
///
///	@param bodies         device pointer to the pipeline's b4_RigidBodyData array
///	@param positionsVbo   device pointer to the mapped position section (vec4)
///	@param orientationsVbo device pointer to the mapped orientation section (vec4)
///	@param numBodies      number of bodies to copy
///	@param firstInstance  instance index body 0 maps to
void SyncBodyTransformsToVbo(const void* bodies, void* positionsVbo, void* orientationsVbo, int numBodies,
							 int firstInstance, cudaStream_t stream = 0);

///	One render instance that follows a body at a fixed local offset: a child of a compound, drawn
///	with the same box or sphere shape a plain body of that kind uses, so a compound needs no mesh.
struct RenderLink
{
	int m_body;
	int m_slot;  // 0: the link's own index; otherwise the instance slot + 1 (links of a scene split across GPUs)
	int m_unused[2];
	float4 m_localPosition;
	float4 m_localOrientation;	// x, y, z, w
};

///	Writes instance[firstInstance + i] = body[link[i].m_body] * link[i].local for i in [0, numLinks).
void SyncLinkedTransformsToVbo(const void* bodies, const RenderLink* links, void* positionsVbo, void* orientationsVbo,
							   int numLinks, int firstInstance, cudaStream_t stream = 0);

///	One render instance that follows a link of a robot with built-in dynamics
///	(b4_GpuArticulationsCUDA's robot arrays) at a fixed local offset.
struct RobotVisual
{
	const float* m_link;  // the link's pose in the robot frame: position, quaternion x y z w
	int m_slot;           // the instance, relative to the base of the sync
	int m_unused;
	float4 m_origin;      // of the robot frame
	float4 m_localPosition;
	float4 m_localOrientation;  // x, y, z, w
};

///	Writes instance[base + visual[i].m_slot] = origin + link * local for i in [0, numVisuals).
void SyncRobotVisualsToVbo(const RobotVisual* visuals, void* positionsVbo, void* orientationsVbo, int numVisuals,
						   int base, cudaStream_t stream = 0);

// Colour body centres by their wrapped solver cell, or by the eight solver
// colours when byBatch is true. Static bodies are grey.
void ColorSolverCellsToVbo(const void* bodies, void* colorsVbo, int numBodies,
						 int firstInstance, float cellSize, b4_cuInt4 grid, bool byBatch,
						 cudaStream_t stream = 0);

}  // namespace b4_cuda

#endif  //B4_RENDER_SYNC_CUDA_H
