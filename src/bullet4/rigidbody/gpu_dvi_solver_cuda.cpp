// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "gpu_dvi_solver_cuda.h"
#include "bullet4/common/array.h"
#include "bullet4/common/sort.h"
#include "bullet4/common/status.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/rigidbody/gpu_generic_constraint.h"
#include "bullet4/rigidbody/kernels/dvi_solver_cuda.h"
#include "bullet4/rigidbody/kernels/batching_kernels_fast_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
struct SortedIntSet
{
	b4_Array<int> data;
	size_t lowerBound(int v) const
	{
		size_t lo = 0, hi = data.size();
		while (lo < hi)
		{
			const size_t mid = lo + (hi - lo) / 2;
			if (data[mid] < v) lo = mid + 1;
			else hi = mid;
		}
		return lo;
	}
	void insert(int v)
	{
		const size_t pos = lowerBound(v);
		if (pos < data.size() && data[pos] == v) return;
		data.push_back(v);
		for (size_t i = data.size() - 1; i > pos; --i) data[i] = data[i - 1];
		data[pos] = v;
	}
	void erase(int v)
	{
		const size_t pos = lowerBound(v);
		if (pos >= data.size() || data[pos] != v) return;
		for (size_t i = pos; i + 1 < data.size(); ++i) data[i] = data[i + 1];
		data.pop_back();
	}
	size_t size() const { return data.size(); }
	bool empty() const { return data.empty(); }
	void clear() { data.clear(); }
	int front() const { return data[0]; }
	const int* begin() const { return data.begin(); }
	const int* end() const { return data.end(); }
};
template<class T> void upload(b4_CudaArray<T>& device, const b4_Array<T>& host)
{
	device.resize(host.size());
	if (!host.empty()) device.copyFromHostPointer(host.data(), host.size());
}
int bilateralCount(int type)
{
	switch (type)
	{
		case B4_GPU_POINT2POINT_CONSTRAINT_TYPE: return 3;
		case B4_GPU_HINGE_CONSTRAINT_TYPE:
		case B4_GPU_SLIDER_CONSTRAINT_TYPE: return 5;
		case B4_GPU_FIXED_CONSTRAINT_TYPE: return 6;
		default:
			b4_ReportError(B4_ERR_INVALID_ARG, "DVI supports point-to-point, hinge, slider and fixed GPU constraints");
			return -1;
	}
}
}

struct b4_GpuDviSolverCUDA::Data
{
	cudaStream_t stream;
	int numJoints = 0, numIslands = 0;
	bool hasHinges = false;
	b4_CudaGraphRegionCUDA graph;
	b4_GpuGenericConstraint* joints = nullptr;
	b4_Array<int> topology;
	b4_CudaArray<int> islandStarts, rowMap, rowPtr, columns, entryRows, colPtr, colSlots, degree, invOffset;
	b4_CudaArray<int> motorStart, motorJoint, motorBody, bodyStart, bodyList, localOk, jointLocal;
	int maxLocalBodies = 0, maxFusedRows = 0, largeIslands = 0;
	b4_CudaArray<int> levelRows, levelEntries, coloredJoints, largeBodyList, workCounter, rowReady;
	b4_CudaArray<int> blockStarts, rowBlock, blockInverseOffset, forwardBlocks, backwardBlocks;
	b4_CudaArray<int> forwardDepOffsets, forwardDeps, backwardDepOffsets, backwardDeps;
	b4_Array<int> levelOffsets{0}, entryOffsets{0}, colorOffsets{0};
	b4_Array<int> localOkHost;
	b4_CudaArray<double> factorD, diagonalD, solutionD, inverseD;
	b4_CudaArray<float> factorF, diagonalF, solutionF, inverseF;
	size_t nFactor = 0, nRows = 0, nInverse = 0;
	b4_CudaArray<float> delta;
	int maxDense = 0;
	bool canReuse = true;               // no joint can break: flags never change under a cached factorization
	unsigned long long linearizedKey = 0; // the call whose Jacobians/factor are still in jointRows
	unsigned long long factorizedKey = 0; // excludes RHS bias, which does not change the matrix
	unsigned long long topologyGeneration = 0;
	b4_CudaArray<unsigned int> counts, offsets;
	b4_CudaArray<b4_cuda::joint::b4_GpuSolverBody> solverBodies;
	b4_CudaArray<b4_cuda::joint::b4_SolverConstraint> sourceRows;
	b4_CudaArray<b4_cuda::dvi::Row> jointRows, contactRows;
	b4_CudaArray<b4_cuda::dvi::Velocity> bilateral, contacts, motors;
	b4_CudaArray<float> friction;

	explicit Data(cudaStream_t s) : stream(s), islandStarts(s), rowMap(s), rowPtr(s), columns(s),
		entryRows(s), colPtr(s), colSlots(s), degree(s), invOffset(s), motorStart(s), motorJoint(s), motorBody(s), bodyStart(s), bodyList(s), localOk(s), jointLocal(s), levelRows(s), levelEntries(s), coloredJoints(s), largeBodyList(s), workCounter(s), rowReady(s), blockStarts(s), rowBlock(s), blockInverseOffset(s), forwardBlocks(s), backwardBlocks(s), forwardDepOffsets(s), forwardDeps(s), backwardDepOffsets(s), backwardDeps(s), factorD(s), diagonalD(s), solutionD(s), inverseD(s), factorF(s), diagonalF(s), solutionF(s), inverseF(s), delta(s),
		counts(s), offsets(s), solverBodies(s), sourceRows(s), jointRows(s), contactRows(s),
		bilateral(s), contacts(s), motors(s), friction(s) {}
	template<class R> b4_cuda::dvi::SparseT<R> sparse();
	void reserve(int nb, int nc, bool single)
	{
		const int nj = numJoints;
		degree.resize(nb); workCounter.resize(largeIslands ? 1 : 0); rowReady.resize(largeIslands ? nRows : 0);
		bilateral.resize(nb); contacts.resize(nb); motors.resize(nb);
		solverBodies.resize(nb); sourceRows.resize(6*nj); jointRows.resize(6*nj);
		counts.resize(nj); offsets.resize(nj); contactRows.resize(12*nc); friction.resize(4*nc);
		delta.resize(std::max(1, nj));
		if (single) { factorF.resize(nFactor); diagonalF.resize(nRows); solutionF.resize(nRows); inverseF.resize(nInverse); }
		else { factorD.resize(nFactor); diagonalD.resize(nRows); solutionD.resize(nRows); inverseD.resize(nInverse); }
	}
};

template<> b4_cuda::dvi::SparseT<double> b4_GpuDviSolverCUDA::Data::sparse<double>()
{
	return {numIslands, (int)rowMap.size(), (int)columns.size(), islandStarts.getDeviceBuffer(),
		rowMap.getDeviceBuffer(), rowPtr.getDeviceBuffer(), columns.getDeviceBuffer(), entryRows.getDeviceBuffer(),
		colPtr.getDeviceBuffer(), colSlots.getDeviceBuffer(), factorD.getDeviceBuffer(), diagonalD.getDeviceBuffer(), solutionD.getDeviceBuffer(),
		invOffset.getDeviceBuffer(), inverseD.getDeviceBuffer(), maxDense,
		motorStart.getDeviceBuffer(), motorJoint.getDeviceBuffer(), motorBody.getDeviceBuffer(), bodyStart.getDeviceBuffer(),
		bodyList.getDeviceBuffer(), localOk.getDeviceBuffer(), jointLocal.getDeviceBuffer(), maxLocalBodies, maxFusedRows,
		largeIslands, (int)largeBodyList.size(), workCounter.getDeviceBuffer(), rowReady.getDeviceBuffer(),
		(int)forwardBlocks.size(), blockStarts.getDeviceBuffer(), rowBlock.getDeviceBuffer(), blockInverseOffset.getDeviceBuffer(),
		forwardBlocks.getDeviceBuffer(), backwardBlocks.getDeviceBuffer(), forwardDepOffsets.getDeviceBuffer(), forwardDeps.getDeviceBuffer(),
		backwardDepOffsets.getDeviceBuffer(), backwardDeps.getDeviceBuffer(), largeBodyList.getDeviceBuffer(),
		{(int)levelOffsets.size()-1, levelOffsets.data(), levelRows.getDeviceBuffer()},
		{(int)entryOffsets.size()-1, entryOffsets.data(), levelEntries.getDeviceBuffer()},
		{(int)colorOffsets.size()-1, colorOffsets.data(), coloredJoints.getDeviceBuffer()}};
}
template<> b4_cuda::dvi::SparseT<float> b4_GpuDviSolverCUDA::Data::sparse<float>()
{
	return {numIslands, (int)rowMap.size(), (int)columns.size(), islandStarts.getDeviceBuffer(),
		rowMap.getDeviceBuffer(), rowPtr.getDeviceBuffer(), columns.getDeviceBuffer(), entryRows.getDeviceBuffer(),
		colPtr.getDeviceBuffer(), colSlots.getDeviceBuffer(), factorF.getDeviceBuffer(), diagonalF.getDeviceBuffer(), solutionF.getDeviceBuffer(),
		invOffset.getDeviceBuffer(), inverseF.getDeviceBuffer(), maxDense,
		motorStart.getDeviceBuffer(), motorJoint.getDeviceBuffer(), motorBody.getDeviceBuffer(), bodyStart.getDeviceBuffer(),
		bodyList.getDeviceBuffer(), localOk.getDeviceBuffer(), jointLocal.getDeviceBuffer(), maxLocalBodies, maxFusedRows,
		largeIslands, (int)largeBodyList.size(), workCounter.getDeviceBuffer(), rowReady.getDeviceBuffer(),
		(int)forwardBlocks.size(), blockStarts.getDeviceBuffer(), rowBlock.getDeviceBuffer(), blockInverseOffset.getDeviceBuffer(),
		forwardBlocks.getDeviceBuffer(), backwardBlocks.getDeviceBuffer(), forwardDepOffsets.getDeviceBuffer(), forwardDeps.getDeviceBuffer(),
		backwardDepOffsets.getDeviceBuffer(), backwardDeps.getDeviceBuffer(), largeBodyList.getDeviceBuffer(),
		{(int)levelOffsets.size()-1, levelOffsets.data(), levelRows.getDeviceBuffer()},
		{(int)entryOffsets.size()-1, entryOffsets.data(), levelEntries.getDeviceBuffer()},
		{(int)colorOffsets.size()-1, colorOffsets.data(), coloredJoints.getDeviceBuffer()}};
}

b4_GpuDviSolverCUDA::b4_GpuDviSolverCUDA(cudaStream_t stream) : m_data(new Data(stream)) {}
b4_GpuDviSolverCUDA::~b4_GpuDviSolverCUDA() { delete m_data; }
void b4_GpuDviSolverCUDA::reset() { m_data->topology.clear(); m_data->graph.reset(); m_data->linearizedKey = m_data->factorizedKey = 0; ++m_data->topologyGeneration; }
int b4_GpuDviSolverCUDA::getNumBilateralRows() const { return (int)m_data->rowMap.size(); }
int b4_GpuDviSolverCUDA::getFactorNonzeros() const { return (int)m_data->columns.size(); }
int b4_GpuDviSolverCUDA::getNumIslands() const { return m_data->numIslands; }

void b4_GpuDviSolverCUDA::setJoints(const b4_AlignedObjectArray<b4_GpuGenericConstraint>& joints,
	const b4_RigidBodyData* bodies, int numBodies, b4_GpuGenericConstraint* deviceJoints)
{
	auto& d = *m_data;
	b4_Array<int> topology{numBodies, joints.size()};
	bool canReuse = true;
	for (int i = 0; i < joints.size(); ++i)
	{
		const auto& c = joints[i];
		canReuse &= !(c.m_breakingImpulseThreshold < 1.e20f);
		if (c.m_rbA < 0 || c.m_rbB < 0 || c.m_rbA >= numBodies || c.m_rbB >= numBodies || c.m_rbA == c.m_rbB)
		{
			b4_ReportError(B4_ERR_INVALID_ARG, "DVI joint endpoints must be distinct registered bodies");
			return;
		}
		const int bc = bilateralCount(c.m_constraintType);
		if (bc < 0) return;
		topology.append({c.m_uid, c.m_rbA, c.m_rbB, bc,
			bodies[c.m_rbA].m_invMass > 0.f ? 1 : 0, bodies[c.m_rbB].m_invMass > 0.f ? 1 : 0});
	}
	d.joints = deviceJoints;
	d.numJoints = joints.size();
	d.canReuse = canReuse;
	if (topology == d.topology) return;
	++d.topologyGeneration;
	d.graph.reset();
	d.linearizedKey = 0;
	d.factorizedKey = 0;
	d.hasHinges = false;
	for (int j = 0; j < joints.size(); ++j)
		d.hasHinges |= joints[j].m_constraintType == B4_GPU_HINGE_CONSTRAINT_TYPE || joints[j].m_constraintType == B4_GPU_SLIDER_CONSTRAINT_TYPE;

	// Symbolic work runs only when endpoints/types change. Flags and motor
	// targets can change on the device without invalidating this pattern.
	const int n = joints.size();
	b4_Array<SortedIntSet> graph((size_t)n), lower((size_t)n);
	b4_Array<b4_Array<int>> incident((size_t)numBodies);
	for (int j = 0; j < n; ++j)
		for (int body : {joints[j].m_rbA, joints[j].m_rbB})
			if (bodies[body].m_invMass > 0.f) incident[(size_t)body].push_back(j);
	for (const auto& edges : incident)
		for (int a : edges) for (int b : edges) if (a != b) graph[(size_t)a].insert(b);

	b4_Array<int> order, starts{0}, rowMap, jointStart((size_t)n), jointEnd((size_t)n), jointIsland((size_t)n);
	b4_Array<unsigned char> visited((size_t)n, 0);
	for (int root = 0; root < n; ++root)
	{
		if (visited[(size_t)root]) continue;
		SortedIntSet remaining;
		b4_Array<int> pending{root}; visited[(size_t)root] = 1;
		while (!pending.empty())
		{
			int j = pending.back(); pending.pop_back(); remaining.insert(j);
			for (int other : graph[(size_t)j]) if (!visited[(size_t)other]) { visited[(size_t)other] = 1; pending.push_back(other); }
		}
		// Greedy minimum-degree joint ordering, retaining scalar fill within
		// each joint block. A chain remains banded, including at high DOF.
		while (!remaining.empty())
		{
			int pivot = remaining.front();
			for (int j : remaining) if (graph[(size_t)j].size() < graph[(size_t)pivot].size()) pivot = j;
			b4_Array<int> neighbours;
			neighbours.append(graph[(size_t)pivot].begin(), graph[(size_t)pivot].size());
			for (int a : neighbours)
			{
				lower[(size_t)a].insert(pivot);
				graph[(size_t)a].erase(pivot);
				for (int b : neighbours) if (a != b) graph[(size_t)a].insert(b);
			}
			remaining.erase(pivot); graph[(size_t)pivot].clear(); order.push_back(pivot);
			jointIsland[(size_t)pivot] = (int)starts.size()-1;
			jointStart[(size_t)pivot] = (int)rowMap.size();
			for (int k = 0; k < bilateralCount(joints[pivot].m_constraintType); ++k) rowMap.push_back(6*pivot+k);
			jointEnd[(size_t)pivot] = (int)rowMap.size();
		}
		starts.push_back((int)rowMap.size());
	}
	b4_Array<int> ptr{0}, columns, entryRows;
	for (int j : order)
	{
		b4_Array<int> previous;
		for (int p : lower[(size_t)j]) for (int k = jointStart[(size_t)p]; k < jointEnd[(size_t)p]; ++k) previous.push_back(k);
		b4_Sort(previous.begin(), previous.end());
		for (int i = jointStart[(size_t)j]; i < jointEnd[(size_t)j]; ++i)
		{
			columns.append(previous.data(), previous.size());
			for (int k = jointStart[(size_t)j]; k <= i; ++k) columns.push_back(k);
			entryRows.resize(columns.size(), i);
			ptr.push_back((int)columns.size());
		}
	}
	b4_Array<b4_Array<int>> columnEntries(rowMap.size());
	for (int e = 0; e < (int)columns.size(); ++e)
		if (columns[(size_t)e] != entryRows[(size_t)e]) columnEntries[(size_t)columns[(size_t)e]].push_back(e);
	b4_Array<int> colPtr{0}, slots;
	for (const auto& entries : columnEntries)
	{
		slots.append(entries.data(), entries.size()); colPtr.push_back((int)slots.size());
	}
	upload(d.islandStarts, starts); upload(d.rowMap, rowMap); upload(d.rowPtr, ptr);
	upload(d.columns, columns); upload(d.entryRows, entryRows); upload(d.colPtr, colPtr); upload(d.colSlots, slots);
	d.nFactor = columns.size(); d.nRows = rowMap.size();
	d.numIslands = (int)starts.size()-1;
	// Per-island lists: the dynamic bodies, each joint's two bodies as island-local indices, and the
	// hinge/slider joints (the ones with a motor row). Static data; used by the shared-memory kernels.
	{
		const int kMaxMotors = 32, kMaxLocal = 64;   // threads of the motor kernel; shared memory 32 B per body
		b4_Array<int> motorStart{0}, motorJoint, motorBody, bodyStart{0}, bodyList, localOk, jointLocal((size_t)(2*n), -1);
		b4_Array<b4_Array<int>> islandJoints((size_t)d.numIslands);
		for (int j = 0; j < n; ++j) islandJoints[(size_t)jointIsland[(size_t)j]].push_back(j);
		d.maxLocalBodies = 0;
		d.localOkHost.clear();
		for (int i = 0; i < d.numIslands; ++i)
		{
			b4_Array<int> local;
			auto index = [&](int body) {
				if (bodies[body].m_invMass <= 0.f) return -1;
				for (size_t k = 0; k < local.size(); ++k) if (local[k] == body) return (int)k;
				local.push_back(body);
				return (int)local.size()-1;
			};
			int motors = 0;
			for (int j : islandJoints[(size_t)i])
			{
				jointLocal[(size_t)(2*j)] = index(joints[j].m_rbA); jointLocal[(size_t)(2*j+1)] = index(joints[j].m_rbB);
				const int type = joints[j].m_constraintType;
				if (type == B4_GPU_HINGE_CONSTRAINT_TYPE || type == B4_GPU_SLIDER_CONSTRAINT_TYPE)
				{
					motorJoint.push_back(j); motorBody.push_back(jointLocal[(size_t)(2*j)]); motorBody.push_back(jointLocal[(size_t)(2*j+1)]); ++motors;
				}
			}
			motorStart.push_back((int)motorJoint.size());
			bodyList.append(local.data(), local.size()); bodyStart.push_back((int)bodyList.size());
			const bool bodiesOk = (int)local.size() <= kMaxLocal;
			localOk.push_back((bodiesOk ? 1 : 0) | (bodiesOk && motors <= kMaxMotors ? 2 : 0));
			d.localOkHost.push_back(localOk.back());
			if (bodiesOk) d.maxLocalBodies = std::max(d.maxLocalBodies, (int)local.size());
		}
		upload(d.motorStart, motorStart); upload(d.motorJoint, motorJoint); upload(d.motorBody, motorBody);
		upload(d.bodyStart, bodyStart); upload(d.bodyList, bodyList); upload(d.localOk, localOk); upload(d.jointLocal, jointLocal);
	}
	// Dense inverses for islands small enough that A^-1 is cheap to build and apply (one robot arm: ~40
	// rows). Bigger islands use dependency-level factorization and triangular solves. 100M doubles bounds the memory at 800 MB.
	{
		const int kDenseMax = 160;
		const long long kBudget = 100000000LL;
		b4_Array<int> invOffset((size_t)d.numIslands, -1);
		long long total = 0;
		d.maxDense = 0;
		for (int i = 0; i < d.numIslands; ++i)
		{
			const long long n = starts[(size_t)i+1]-starts[(size_t)i];
			if (n > 0 && n <= kDenseMax && total + n*n <= kBudget)
			{
				invOffset[(size_t)i] = (int)total; total += n*n; d.maxDense = std::max(d.maxDense, (int)n);
			}
		}

		d.largeIslands = 0;
		for (int v : invOffset) if (v == -1) ++d.largeIslands;
		d.levelOffsets.assign(1, 0); d.entryOffsets.assign(1, 0); d.colorOffsets.assign(1, 0);
		d.levelRows.resize(0); d.levelEntries.resize(0); d.coloredJoints.resize(0); d.largeBodyList.resize(0);
		d.blockStarts.resize(0); d.forwardBlocks.resize(0); d.backwardBlocks.resize(0);
		d.forwardDepOffsets.resize(0); d.forwardDeps.resize(0); d.backwardDepOffsets.resize(0); d.backwardDeps.resize(0);
		if (d.largeIslands)
		{
			// Dependency levels of the FILLED lower triangle, not the body-conflict
			// graph. Supernodes in one level can run on different SMs without races.
			b4_Array<int> largeBodies;
			auto packLevels = [](const b4_Array<int>& levels, b4_Array<int>& offsets) {
				int count = 0;
				for (int level : levels) count = std::max(count, level+1);
				offsets.assign((size_t)(count+1), 0);
				for (int level : levels) if (level >= 0) ++offsets[(size_t)(level+1)];
				for (int i = 0; i < count; ++i) offsets[(size_t)(i+1)] += offsets[(size_t)i];
				auto cursor = offsets;
				b4_Array<int> indices((size_t)offsets.back());
				for (int i = 0; i < (int)levels.size(); ++i) if (levels[(size_t)i] >= 0) indices[(size_t)(cursor[(size_t)levels[(size_t)i]]++)] = i;
				return indices;
			};
			// Consecutive columns with identical filled suffixes form a dense
			// supernode. Keep its diagonal solve warp-sized; this fuses long dense
			// tails without serializing unrelated branches of the sparse graph.
			b4_Array<int> blockStarts{0}, rowBlock(rowMap.size()), largeNodes;
			for (int island = 0; island < d.numIslands; ++island)
			{
				for (int begin = starts[(size_t)island]; begin < starts[(size_t)island+1];)
				{
					int end = begin+1;
					while (end < starts[(size_t)island+1] && end-begin < 32)
					{
						const int a = colPtr[(size_t)(end-1)], b = colPtr[(size_t)end];
						if (b-a != colPtr[(size_t)(end+1)]-b+1 || a == b || entryRows[(size_t)slots[(size_t)a]] != end) break;
						bool same = true;
						for (int k = 1; k < b-a; ++k)
							if (entryRows[(size_t)slots[(size_t)(a+k)]] != entryRows[(size_t)slots[(size_t)(b+k-1)]]) { same = false; break; }
						if (!same) break;
						++end;
					}
					const int node = (int)blockStarts.size()-1;
					for (int row = begin; row < end; ++row) rowBlock[(size_t)row] = node;
					if (invOffset[(size_t)island] < 0) largeNodes.push_back(node);
					blockStarts.push_back(end);
					begin = end;
				}
			}
			b4_Array<int> blockInverseOffset(blockStarts.size()-1, -1);
			for (int node : largeNodes)
			{
				const long long size = blockStarts[(size_t)node+1]-blockStarts[(size_t)node];
				if (total+size*(size+1) > std::numeric_limits<int>::max())
				{
					b4_ReportError(B4_ERR_INVALID_ARG, "DVI inverse tiles exceed 32-bit offsets");
					return;
				}
				blockInverseOffset[(size_t)node] = (int)total;
				total += size*(size+1);
			}
			upload(d.blockInverseOffset, blockInverseOffset);
			b4_Array<SortedIntSet> predecessors(blockStarts.size()-1), successors(blockStarts.size()-1);
			for (int node : largeNodes)
				for (int i = blockStarts[(size_t)node]; i < blockStarts[(size_t)node+1]; ++i)
					for (int e = ptr[(size_t)i]; e < ptr[(size_t)i+1]-1; ++e)
					{
						const int other = rowBlock[(size_t)columns[(size_t)e]];
						if (other != node) { predecessors[(size_t)node].insert(other); successors[(size_t)other].insert(node); }
					}
			// The filled Cholesky graph's higher neighbours form an ancestor
			// chain. Waiting for the elimination-tree parent (backward) or
			// children (forward) transitively covers every sparse dependency.
			// Avoid polling all of those redundant edges on the device.
			for (auto& deps : predecessors) deps.clear();
			for (int node : largeNodes)
			{
				if (successors[(size_t)node].empty()) continue;
				const int parent = successors[(size_t)node].front();
				successors[(size_t)node].clear(); successors[(size_t)node].insert(parent);
				predecessors[(size_t)parent].insert(node);
			}
			b4_Array<int> forwardNodeLevel(predecessors.size(), -1), backwardNodeLevel(predecessors.size(), -1);
			b4_Array<int> forwardDepOffsets{0}, forwardDeps, backwardDepOffsets{0}, backwardDeps;
			for (int node : largeNodes)
			{
				int level = 0;
				for (int other : predecessors[(size_t)node]) level = std::max(level, forwardNodeLevel[(size_t)other]+1);
				forwardNodeLevel[(size_t)node] = level;
			}
			for (size_t idx = largeNodes.size(); idx-- > 0;)
			{
				const int node = largeNodes[idx];
				int level = 0;
				for (int other : successors[(size_t)node]) level = std::max(level, backwardNodeLevel[(size_t)other]+1);
				backwardNodeLevel[(size_t)node] = level;
			}
			for (int node = 0; node < (int)predecessors.size(); ++node)
			{
				forwardDeps.append(predecessors[(size_t)node].begin(), predecessors[(size_t)node].size());
				backwardDeps.append(successors[(size_t)node].begin(), successors[(size_t)node].size());
				forwardDepOffsets.push_back((int)forwardDeps.size()); backwardDepOffsets.push_back((int)backwardDeps.size());
			}
			b4_Array<int> unusedOffsets;
			auto forwardBlocks = packLevels(forwardNodeLevel, d.levelOffsets);
			auto backwardBlocks = packLevels(backwardNodeLevel, unusedOffsets);
			b4_Array<int> levelEntries;
			d.entryOffsets.assign(1, 0);
			for (int level = 0; level+1 < (int)d.levelOffsets.size(); ++level)
			{
				for (int t = d.levelOffsets[(size_t)level]; t < d.levelOffsets[(size_t)level+1]; ++t)
				{
					const int node = forwardBlocks[(size_t)t];
					for (int col = blockStarts[(size_t)node]; col < blockStarts[(size_t)node+1]; ++col)
					{
						levelEntries.push_back(ptr[(size_t)col+1]-1);
						for (int q = colPtr[(size_t)col]; q < colPtr[(size_t)col+1]; ++q) levelEntries.push_back(slots[(size_t)q]);
					}
				}
				d.entryOffsets.push_back((int)levelEntries.size());
			}
			upload(d.rowBlock, rowBlock); upload(d.levelRows, forwardBlocks); upload(d.levelEntries, levelEntries);
			upload(d.blockStarts, blockStarts); upload(d.forwardBlocks, forwardBlocks); upload(d.backwardBlocks, backwardBlocks);
			upload(d.forwardDepOffsets, forwardDepOffsets); upload(d.forwardDeps, forwardDeps);
			upload(d.backwardDepOffsets, backwardDepOffsets); upload(d.backwardDeps, backwardDeps);

			// Reuse the existing deterministic body-conflict graph coloring. This
			// schedule is for scattering complete joint blocks only; it is NOT a
			// valid schedule for the filled factor above. Topology changes are the
			// only time we color or read back this metadata.
			b4_Array<b4_cuContact4Data> records;
			for (int j = 0; j < n; ++j)
			{
				if (invOffset[(size_t)jointIsland[(size_t)j]] >= 0) continue;
				b4_cuContact4Data record = {};
				record.m_bodyAPtrAndSignBit = bodies[joints[j].m_rbA].m_invMass > 0.f ? joints[j].m_rbA : -1;
				record.m_bodyBPtrAndSignBit = bodies[joints[j].m_rbB].m_invMass > 0.f ? joints[j].m_rbB : -1;
				record.m_childIndexA = j;
				records.push_back(record);
				for (int body : {record.m_bodyAPtrAndSignBit, record.m_bodyBPtrAndSignBit})
					if (body >= 0) largeBodies.push_back(body);
			}
			b4_Sort(largeBodies.begin(), largeBodies.end());
			if (!largeBodies.empty())
			{
				size_t w = 1;
				for (size_t i = 1; i < largeBodies.size(); ++i)
					if (largeBodies[i] != largeBodies[w - 1]) largeBodies[w++] = largeBodies[i];
				largeBodies.resize(w);
			}
			upload(d.largeBodyList, largeBodies);
			b4_Array<int> coloredJoints;
			d.colorOffsets.assign(1, 0);
			if (!records.empty())
			{
				// The batcher's packed indices have 24 bits. Reject rather than
				// silently producing an incomplete scatter schedule.
				if (records.size() >= (1u << 24))
				{
					b4_ReportError(B4_ERR_INVALID_ARG, "DVI coloring exceeds 24-bit joint indices");
					return;
				}
				b4_CudaArray<b4_cuContact4Data> constraints(d.stream), scratch(d.stream);
				b4_CudaArray<int4> work(d.stream);
				b4_CudaArray<unsigned int> counts(d.stream), offsets(d.stream);
				b4_CudaArray<int> batches(d.stream);
				upload(constraints, records); scratch.resize(records.size()); work.resize(records.size()); batches.resize(1);
				b4_Array<unsigned int> singleCount{(unsigned int)records.size()};
				b4_Array<unsigned int> singleOffset{0u};
				upload(counts, singleCount);
				upload(offsets, singleOffset);
				b4_cuda::CreateBatchesFast(1, constraints.getDeviceBuffer(), scratch.getDeviceBuffer(), work.getDeviceBuffer(),
					counts.getDeviceBuffer(), offsets.getDeviceBuffer(), batches.getDeviceBuffer(), -1, d.stream);
				constraints.copyToHostPointer(records.data(), records.size());
				int color = 0;
				for (const auto& record : records)
				{
					while (color < record.m_batchIdx) { d.colorOffsets.push_back((int)coloredJoints.size()); ++color; }
					// Joint axes are accumulated by one thread in the scatter.
					coloredJoints.push_back(record.m_childIndexA);
				}
				d.colorOffsets.push_back((int)coloredJoints.size());
			}
			upload(d.coloredJoints, coloredJoints);

		}

		upload(d.invOffset, invOffset);
		d.nInverse = (size_t)std::max(1LL, total);
		// The fused kernel needs every island dense, <= 64 rows, <= 64 bodies and <= 32 motors.
		d.maxFusedRows = d.numIslands ? 1 : 0;
		const int kFusedRows = 64;
		for (int i = 0; i < d.numIslands && d.maxFusedRows; ++i)
		{
			const int n = starts[(size_t)i+1]-starts[(size_t)i];
			if (invOffset[(size_t)i] < 0 || n > kFusedRows || !(d.localOkHost[(size_t)i] & 2)) d.maxFusedRows = 0;
			else d.maxFusedRows = std::max(d.maxFusedRows, n);
		}
	}
	d.topology = static_cast<b4_Array<int>&&>(topology);
}

void b4_GpuDviSolverCUDA::solveAndIntegrate(const b4_GpuStepSolverArgsCUDA& args)
{
	solve(args, true);
}

void b4_GpuDviSolverCUDA::solveVelocities(const b4_GpuStepSolverArgsCUDA& args)
{
	solve(args, false);
}

unsigned long long b4_GpuDviSolverCUDA::prepareJointGraph(int nb)
{
	auto& d = *m_data;
	const auto& s = m_settings;
	d.reserve(nb, 0, s.singlePrecision);
	unsigned long long key = 1469598103934665603ULL;
	const auto mix = [&](unsigned long long v) { key = (key ^ v) * 1099511628211ULL; };
	const auto mixFloat = [&](float v) { unsigned bits; std::memcpy(&bits, &v, sizeof(bits)); mix(bits); };
	mix(d.topologyGeneration); mix(nb); mix(d.numJoints); mix(d.canReuse); mix(d.hasHinges);
	mix(s.iterations); mix(s.couplingIterations); mix(s.postStabilizeJoints);
	mix(s.singlePrecision); mix(s.warmStartMotors); mix(std::getenv("B4_DISABLE_FUSED_DVI") != nullptr);
	mix(std::getenv("B4_DISABLE_SMALL_DVI_FUSION") != nullptr);
	for (float v : {s.alpha, s.regularization, s.contactCompliance, s.relaxation,
		s.contactSlop, s.maxRecoverySpeed, s.tolerance}) mixFloat(v);
	for (const void* p : {static_cast<const void*>(d.joints),
		static_cast<const void*>(d.degree.getDeviceBuffer()), static_cast<const void*>(d.workCounter.getDeviceBuffer()),
		static_cast<const void*>(d.rowReady.getDeviceBuffer()), static_cast<const void*>(d.bilateral.getDeviceBuffer()),
		static_cast<const void*>(d.contacts.getDeviceBuffer()), static_cast<const void*>(d.motors.getDeviceBuffer()),
		static_cast<const void*>(d.solverBodies.getDeviceBuffer()), static_cast<const void*>(d.sourceRows.getDeviceBuffer()),
		static_cast<const void*>(d.jointRows.getDeviceBuffer()), static_cast<const void*>(d.counts.getDeviceBuffer()),
		static_cast<const void*>(d.offsets.getDeviceBuffer()), static_cast<const void*>(d.delta.getDeviceBuffer()),
		static_cast<const void*>(d.factorF.getDeviceBuffer()), static_cast<const void*>(d.diagonalF.getDeviceBuffer()),
		static_cast<const void*>(d.solutionF.getDeviceBuffer()), static_cast<const void*>(d.inverseF.getDeviceBuffer()),
		static_cast<const void*>(d.factorD.getDeviceBuffer()), static_cast<const void*>(d.diagonalD.getDeviceBuffer()),
		static_cast<const void*>(d.solutionD.getDeviceBuffer()), static_cast<const void*>(d.inverseD.getDeviceBuffer())}) mix((uintptr_t)p);
	return key;
}

void b4_GpuDviSolverCUDA::solve(const b4_GpuStepSolverArgsCUDA& args, bool advance)
{
	auto& d = *m_data;
	const Settings& s = m_settings;
	if (!std::isfinite(args.timeStep) || args.timeStep <= 0.f)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "DVI time step must be finite and positive");
		return;
	}
	if (s.iterations < 1 || s.couplingIterations < 1 || !std::isfinite(s.alpha) || s.alpha < 0.f ||
		!std::isfinite(s.regularization) || s.regularization <= 0.f ||
		!std::isfinite(s.contactCompliance) || s.contactCompliance < 0.f ||
		!std::isfinite(s.relaxation) || s.relaxation <= 0.f || s.relaxation > 1.f ||
		!std::isfinite(s.contactSlop) || s.contactSlop < 0.f ||
		!std::isfinite(s.maxRecoverySpeed) || s.maxRecoverySpeed < 0.f ||
		!std::isfinite(s.tolerance) || s.tolerance < 0.f)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Invalid DVI settings (positive iterations/regularization, relaxation in (0,1], other values finite and nonnegative)");
		return;
	}
	if (args.stream != d.stream)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "DVI must use its construction stream");
		return;
	}
	if (!args.numBodies) return;
	const int nb = args.numBodies, nj = d.numJoints, nc = args.numContacts;
	if (nc < 0 || nc > std::numeric_limits<int>::max()/12 || nj > std::numeric_limits<int>::max()/6)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "DVI constraint count out of range");
		return;
	}
	d.reserve(nb, nc, s.singlePrecision);
	d.bilateral.fillZeroAsync(nb); d.contacts.fillZeroAsync(nb); d.motors.fillZeroAsync(nb);
	d.sourceRows.fillZeroAsync(6*nj);
	auto* bodies = reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(args.bodies);
	auto* inertias = reinterpret_cast<b4_cuda::joint::BodyInertia*>(args.inertias);
	auto* joints = reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(d.joints);
	using namespace b4_cuda::dvi;
	// The bilateral factorization, A^-1 and solves run in double (the default) or float. Consumer GPUs run
	// FP64 at 1/64 of FP32, which made these the dominant cost with many islands; float is accurate enough
	// for well-conditioned mechanisms but not for extreme mass ratios, so it is opt-in.
	const bool single = s.singlePrecision;
	auto sparseD = d.sparse<double>(); auto sparseF = d.sparse<float>();
	auto doFactor = [&](float reg) { if (single) factorJoints(sparseF,d.jointRows.getDeviceBuffer(),reg,d.stream); else factorJoints(sparseD,d.jointRows.getDeviceBuffer(),reg,d.stream); };
	auto doFused = [&]() {
		if (single) solveJointsFused(sparseF,d.jointRows.getDeviceBuffer(),d.degree.getDeviceBuffer(),d.bilateral.getDeviceBuffer(),d.motors.getDeviceBuffer(),s,d.hasHinges,d.stream);
		else solveJointsFused(sparseD,d.jointRows.getDeviceBuffer(),d.degree.getDeviceBuffer(),d.bilateral.getDeviceBuffer(),d.motors.getDeviceBuffer(),s,d.hasHinges,d.stream);
	};
	auto doMotors = [&]() {
		if (single) iterateMotors(sparseF,d.jointRows.getDeviceBuffer(),d.delta.getDeviceBuffer(),d.degree.getDeviceBuffer(),d.bilateral.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.motors.getDeviceBuffer(),s,d.stream);
		else iterateMotors(sparseD,d.jointRows.getDeviceBuffer(),d.delta.getDeviceBuffer(),d.degree.getDeviceBuffer(),d.bilateral.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.motors.getDeviceBuffer(),s,d.stream);
	};
	auto doSolve = [&]() {
		if (single) solveAndScatterJoints(sparseF,d.jointRows.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.motors.getDeviceBuffer(),d.bilateral.getDeviceBuffer(),d.stream);
		else solveAndScatterJoints(sparseD,d.jointRows.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.motors.getDeviceBuffer(),d.bilateral.getDeviceBuffer(),d.stream);
	};
	// No allocations/readbacks below this point. Cache the numerical step;
	// topology, buffer addresses and all by-value kernel arguments form the key.
	unsigned long long key = 1469598103934665603ULL;
	auto mix = [&key](unsigned long long x) { key = (key^x)*1099511628211ULL; };
	auto mixFloat = [&mix](float x) { unsigned bits; std::memcpy(&bits,&x,sizeof(bits)); mix(bits); };
	for (const void* p : {static_cast<void*>(bodies), static_cast<void*>(inertias), static_cast<void*>(joints),
		static_cast<void*>(args.contacts), static_cast<void*>(d.degree.getDeviceBuffer()),
		static_cast<void*>(d.bilateral.getDeviceBuffer()), static_cast<void*>(d.contacts.getDeviceBuffer()),
		static_cast<void*>(d.motors.getDeviceBuffer()), static_cast<void*>(d.solverBodies.getDeviceBuffer()),
		static_cast<void*>(d.sourceRows.getDeviceBuffer()), static_cast<void*>(d.jointRows.getDeviceBuffer()),
		static_cast<void*>(d.counts.getDeviceBuffer()), static_cast<void*>(d.offsets.getDeviceBuffer()),
		static_cast<void*>(d.contactRows.getDeviceBuffer()), static_cast<void*>(d.friction.getDeviceBuffer()),
		static_cast<void*>(single ? static_cast<void*>(d.inverseF.getDeviceBuffer()) : static_cast<void*>(d.inverseD.getDeviceBuffer())), static_cast<void*>(d.delta.getDeviceBuffer())})
		mix(reinterpret_cast<uintptr_t>(p));
	mix(d.maxDense);
	mix(std::getenv("B4_DISABLE_SMALL_DVI_FUSION") != nullptr);
	mix(nb); mix(nj); mix(nc); mix(s.iterations); mix(s.couplingIterations);
	mix(s.postStabilizeJoints);
	mix(advance);
	mixFloat(args.timeStep); for (float g : args.gravity) mixFloat(g);
	for (float value : {s.alpha,s.regularization,s.contactCompliance,s.relaxation,s.contactSlop,s.maxRecoverySpeed,s.tolerance}) mixFloat(value);
	mix(s.warmStartMotors); mix(single);
	const auto geometryKey = key;
	mixFloat(args.jointBiasScale);
	// Within one push/relax phase the coupling sweeps change velocities only: the poses,
	// hence Jacobians and the factorization, are those of the phase's first call. Re-linearizing and
	// refactoring for every sweep is then wasted work, so later sweeps refresh just the right-hand sides.
	const bool eligible = !advance && nc == 0 && nj > 0 && d.canReuse;
	// Removing position bias changes the RHS, not J M^-1 J^T. Keep its
	// factorization when the caller guarantees unchanged poses/Jacobians.
	const bool reuseFactor = eligible && args.jointGeometryUnchanged && d.factorizedKey == geometryKey;
	const bool reuse = eligible && args.jointGeometryUnchanged && d.linearizedKey == key;
	if (!reuse) d.degree.fillZeroAsync(nb);
	d.linearizedKey = eligible ? key : 0;
	d.factorizedKey = eligible ? geometryKey : 0;
	mix(reuse);
	mix(reuseFactor);
	const bool fused = nc == 0 && nj > 0 && d.maxFusedRows > 0 && !std::getenv("B4_DISABLE_FUSED_DVI");
	mix(fused);
	cudaStreamCaptureStatus capture;
	B4_CUDA_CHECK(cudaStreamIsCapturing(d.stream,&capture));
	const bool cache = capture == cudaStreamCaptureStatusNone && !std::getenv("B4_DISABLE_SOLVER_GRAPHS");
	d.graph.runCached(d.stream,cache,key,[&]() {
	if (advance) predict(nb, bodies, inertias, b4_cuMakeFloat4(args.gravity[0],args.gravity[1],args.gravity[2]), args.timeStep, d.stream);
	if (reuse) refreshJointRows(6*nj, d.jointRows.getDeviceBuffer(), bodies, s.warmStartMotors, d.stream);
	else if (nj)
	{
		jointLayout(nj, joints, d.counts.getDeviceBuffer(), d.offsets.getDeviceBuffer(), d.stream);
		b4_cuda::initSolverBodies((nb+63)/64,64,d.solverBodies.getDeviceBuffer(),bodies,nb,d.stream);
		b4_cuda::getInfo2Kernel((nj+63)/64,64,d.sourceRows.getDeviceBuffer(),d.counts.getDeviceBuffer(),d.offsets.getDeviceBuffer(),
			joints,bodies,inertias,d.solverBodies.getDeviceBuffer(),args.timeStep,args.jointBiasScale*args.timeStep/(args.timeStep+s.alpha),0.f,1.f,1,nj,d.stream);
		convertJoints(nj,d.sourceRows.getDeviceBuffer(),joints,bodies,d.jointRows.getDeviceBuffer(),d.degree.getDeviceBuffer(),d.stream);
	}
	if (!reuse)
	{
		prepareContacts(nc,reinterpret_cast<b4_cuContact4Data*>(args.contacts),bodies,inertias,d.contactRows.getDeviceBuffer(),
			d.friction.getDeviceBuffer(),d.degree.getDeviceBuffer(),args.timeStep,s,d.stream);
		if (!reuseFactor) doFactor(s.regularization);
	}
	// Warm-started motors: the increments that the kept impulses produce.
	if (reuse && s.warmStartMotors && d.hasHinges)
		scatterMotors(nj,d.jointRows.getDeviceBuffer(),d.motors.getDeviceBuffer(),d.stream);
	if (fused)
		doFused();
	// With only bilateral rows there is no other impulse family to couple.
	// Repeating the same exact solve with unchanged RHS merely overwrites it.
	else for (int sweep = 0, sweeps = (!nc && !d.hasHinges) ? 1 : s.couplingIterations; sweep < sweeps; ++sweep)
	{
		// Each family keeps its impulse through the sweeps. Its own velocity
		// contribution is omitted from the direct RHS, and included in the
		// projected residual; this avoids double-applying impulses.
		if (nj)
		{
			if (d.hasHinges) doMotors();
			doSolve();
		}
		for (int it = 0; nc && it < s.iterations; ++it)
		{
			projectContacts(4*nc,d.contactRows.getDeviceBuffer(),d.friction.getDeviceBuffer(),d.degree.getDeviceBuffer(),
				d.bilateral.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.motors.getDeviceBuffer(),s,d.stream);
			d.contacts.fillZeroAsync(nb);
			scatter(12*nc,d.contactRows.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.stream);
		}
	}
	if (nj && nc && s.postStabilizeJoints)
	{
		doSolve();
	}
	breakJoints(nj,d.jointRows.getDeviceBuffer(),joints,d.stream);
	finish(nb,bodies,d.bilateral.getDeviceBuffer(),d.contacts.getDeviceBuffer(),d.motors.getDeviceBuffer(),advance ? args.timeStep : 0.f,d.stream);
	});
	B4_CUDA_CHECK(cudaGetLastError());
}
