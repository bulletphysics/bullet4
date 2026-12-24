// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_GPU_DEFORMABLE_SOLVER_CUDA_H
#define B4_GPU_DEFORMABLE_SOLVER_CUDA_H

#include "bullet4/common/array.h"
#include "bullet4/common/span.h"

#include <cuda_runtime.h>

// Immutable, reusable host topology. Vertex numbers are the input file's indices.
// Preparing it is independent of the engine on which the instances will run.
class b4_DeformableMesh
{
public:
	struct Element
	{
		int nodes[4];
		double inverse[9];  // inverse of rest edge matrix (edges as rows)
		double volume;
	};

	b4_DeformableMesh(int numNodes, const double* positions, int numElements, const int* indices, double mass);
	bool isValid() const { return m_valid; }
	const b4_Array<double>& masses() const { return m_masses; }
	const b4_Array<Element>& elements() const { return m_elements; }
	const b4_Array<b4_Array<int>>& colors() const { return m_colors; }

private:
	bool m_valid = false;
	b4_Array<double> m_masses;
	b4_Array<Element> m_elements;
	b4_Array<b4_Array<int>> m_colors;  // no two elements in one color share a node
};

class b4_GpuDeformableSolverCUDA
{
public:
	enum Material { NeoHookean, Corotated };
	struct Instance
	{
		const b4_DeformableMesh* mesh;
		int firstBody;  // contiguous native body range, one particle per vertex
		Material material;
		float mu, lambda, damping;
	};

	// Bind after the world is finalized. Instances may share rest data but must
	// own disjoint body ranges. Their hosts can be released after construction.
	b4_GpuDeformableSolverCUDA(b4_Span<const Instance> instances, int numBodies, cudaStream_t stream = 0);
	~b4_GpuDeformableSolverCUDA();
	b4_GpuDeformableSolverCUDA(const b4_GpuDeformableSolverCUDA&) = delete;
	b4_GpuDeformableSolverCUDA& operator=(const b4_GpuDeformableSolverCUDA&) = delete;

	bool isValid() const { return m_valid; }

	// Enqueue the internal velocity solve before MMP contacts and integration.
	// No host transfers, allocation, readback of convergence or stream waits.
	void solveVelocities(void* bodies, float dt, int iterations = 16);
	// Optional diagnostic. Output is a device buffer of packed xyz forces, in
	// instance order and then input node order. Leaves the bodies untouched.
	void computeForces(const void* bodies, float* deviceForces);
	int numNodes() const;

private:
	struct Data;
	Data* m_data;
	bool m_valid = false;
};

#endif
