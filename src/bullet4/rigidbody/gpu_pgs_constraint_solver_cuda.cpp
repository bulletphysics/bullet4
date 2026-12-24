// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuPgsConstraintSolver.cpp.
Originally written by Erwin Coumans.
Contacts and joints now share b4_SolverCUDA's GPU spatial batching path.
*/
#include "bullet4/rigidbody/gpu_pgs_constraint_solver_cuda.h"
#include "bullet4/parallel/prefix_scan_cuda.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include <cstdlib>
#include "bullet4/rigidbody/kernels/joint_solver_cuda.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/common/logging.h"
#ifdef B4_CPU
#include "bullet4/cpu/cpu_joints.h"
#endif

struct b4_GpuPgsJacobiSolverInternalDataCUDA
{
	cudaStream_t stream;
	b4_SolverCUDA batcher;
	b4_PrefixScanCUDA scan;
	b4_CudaArray<unsigned int> rowCounts, rowOffsets;
	b4_CudaArray<b4_cuda::joint::b4_GpuSolverBody> bodies;
	b4_CudaArray<b4_cuda::joint::b4_SolverConstraint> rows;
	b4_CudaArray<b4_Contact4> records;
	b4_CudaArray<b4_cuda::joint::SoftJointState> softJoints;
#ifndef B4_CPU
	b4_CudaArray<int> activeCells, activeCounts;
	int activeMaxPerColour = 0;
#endif
	bool dissipationOnly = false;
	// Graph-coloured joints (updateJointColours): colourJoints by colour, colourOffsets[c] .. [c + 1]. On a GPU the
	// kernels solve by them; on the CPU its contact solver's stages (describePreparedJoints), the cells still sorted
	// for the kernels' path.
	b4_CudaArray<int> colourJoints, colourOffsetsDevice;
	b4_Array<int> colourOffsets;
	unsigned long long colourSignature = 0;
	bool colourChecked = false;
	bool coloured = false;
	bool softInitialized = false;
	unsigned long long softPreparations = 0;
	b4_CudaGraphRegionCUDA iterationGraph;
	bool rowsDirty;
	float cellSize;
	const int* bodyGroups = nullptr;

	explicit b4_GpuPgsJacobiSolverInternalDataCUDA(cudaStream_t s)
		: stream(s), batcher(0, s), scan(s), rowCounts(s), rowOffsets(s), bodies(s),
		  rows(s), records(s), softJoints(s),
#ifndef B4_CPU
		  activeCells(s), activeCounts(s),
#endif
		  colourJoints(s), colourOffsetsDevice(s),
		  rowsDirty(true), cellSize(6.f) {}
};

b4_GpuPgsConstraintSolverCUDA::b4_GpuPgsConstraintSolverCUDA(bool usePgs, cudaStream_t stream)
	: m_gpuData(new b4_GpuPgsJacobiSolverInternalDataCUDA(stream))
{
	(void)usePgs;
}

b4_GpuPgsConstraintSolverCUDA::~b4_GpuPgsConstraintSolverCUDA() { delete m_gpuData; }

void b4_GpuPgsConstraintSolverCUDA::recomputeBatches()
{
	// Spatial batches follow moving bodies and are rebuilt on the GPU each step.
	// Only a change in topology requires a new row prefix scan/readback.
	m_gpuData->rowsDirty = true;
}

void b4_GpuPgsConstraintSolverCUDA::setBatchingMode(b4_BatchingModeCUDA mode)
{
	m_gpuData->batcher.m_batchingMode = mode;
}

void b4_GpuPgsConstraintSolverCUDA::setGridDimensions(int x, int y, int z)
{
	m_gpuData->batcher.setGridDimensions(x, y, z);
}

void b4_GpuPgsConstraintSolverCUDA::setBatchCellSize(float size)
{
	if (size > 0.f) m_gpuData->cellSize = size;
}

void b4_GpuPgsConstraintSolverCUDA::setIndependentGroups(const int* groups, int count)
{
	m_gpuData->bodyGroups = groups;
	m_gpuData->batcher.setIndependentGroups(count);
	m_gpuData->iterationGraph.reset();
}

void b4_GpuPgsConstraintSolverCUDA::prepareJoints(int nb, b4_CudaArray<b4_RigidBodyData>* bodies,
    b4_CudaArray<b4_InertiaData>* inertias, int nc, b4_CudaArray<b4_GpuGenericConstraint>* constraints, float dt, bool warmStarting)
{
    if (!nc) return;
    auto& d=*m_gpuData;
    ++d.softPreparations;
    bool clear=!d.softInitialized || d.softJoints.size()!=nc;
    d.softJoints.resize(nc);
    auto* c=reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(constraints->getDeviceBuffer());
    b4_cuda::prepareSoftJoints(nc,c,d.softJoints.getDeviceBuffer(),clear,warmStarting,dt,d.stream);
    d.softInitialized=true;
    // A mouse grab has no other joint to conflict with. Skip the spatial sort
    // and thousands of empty cells while retaining the same sub-step schedule.
    if (nc == 1) return;
#ifndef B4_CPU
    if (d.coloured && d.colourOffsets.size() > 1 && d.colourOffsets.back() == nc) return;  // (no cells to sort)
#endif
    auto& batcher=d.batcher;
    const int sortSize=B4_NEXTMULTIPLEOF(nc,512);
    d.records.resize(nc);
    batcher.m_sortDataBuffer->resize(sortSize);
    batcher.m_numConstraints->resize(batcher.getNumCells()+(d.bodyGroups ? 0 : 1));
    batcher.m_offsets->resize(batcher.getNumCells()+(d.bodyGroups ? 0 : 1));
    b4_cuda::setJointBatchKeys(sortSize,c,reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(bodies->getDeviceBuffer()),
        nc,d.cellSize,batcher.m_gridDimensions,reinterpret_cast<b4_cuContact4Data*>(d.records.getDeviceBuffer()),
        reinterpret_cast<b4_cuInt2*>(batcher.m_sortDataBuffer->getDeviceBuffer()),d.stream,d.bodyGroups,batcher.m_independentGroups);
    batcher.sortAndBatch(&d.records,nc,-1);
#ifndef B4_CPU
    static const bool allColours = !getenv("B4_SOFT_JOINT_ALL_COLOURS") || atoi(getenv("B4_SOFT_JOINT_ALL_COLOURS")) != 0;
    if (allColours && !d.bodyGroups && nc <= 128)
    {
        d.activeMaxPerColour = nc;
        d.activeCells.resize(9 * nc);
        d.activeCounts.resize(9);
        b4_cuda::collectSoftJointActiveCells(batcher.m_numConstraints->getDeviceBuffer(), batcher.m_gridDimensions,
            d.activeCells.getDeviceBuffer(), d.activeCounts.getDeviceBuffer(), nc, d.stream);
    }
    else
    {
        d.activeMaxPerColour = 0;
    }
#endif
}

void b4_GpuPgsConstraintSolverCUDA::iteratePreparedJoints(int nb, b4_CudaArray<b4_RigidBodyData>* bodies,
    b4_CudaArray<b4_InertiaData>* inertias, int nc, b4_CudaArray<b4_GpuGenericConstraint>* constraints,
    float h, float biasRate, float massScale, float impulseScale, bool warmStart)
{
    if (!nc) return;
    auto& d=*m_gpuData; auto& b=d.batcher;
    if (nc == 1)
    {
        b4_cuda::solveSingleSoftJoint(reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(bodies->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::BodyInertia*>(inertias->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(constraints->getDeviceBuffer()),
            d.softJoints.getDeviceBuffer(),h,biasRate,massScale,impulseScale,warmStart,d.stream,d.dissipationOnly);
        return;
    }
#ifndef B4_CPU
    if (d.coloured && d.colourOffsets.size() > 1 && d.colourOffsets.back() == nc && nc <= 256)
    {
        // a few joints: all colours in one block, one launch
        b4_cuda::solveSoftJointColoursFused(d.colourJoints.getDeviceBuffer(), d.colourOffsetsDevice.getDeviceBuffer(),
            (int)d.colourOffsets.size()-1, reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(bodies->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::BodyInertia*>(inertias->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(constraints->getDeviceBuffer()),
            d.softJoints.getDeviceBuffer(),h,biasRate,massScale,impulseScale,warmStart,d.stream,d.dissipationOnly);
        return;
    }
    if (d.coloured && d.colourOffsets.size() > 1 && d.colourOffsets.back() == nc)
    {
        for (int colour=0; colour+1<(int)d.colourOffsets.size(); ++colour)
            b4_cuda::solveSoftJointList(d.colourJoints.getDeviceBuffer()+d.colourOffsets[(size_t)colour],
                d.colourOffsets[(size_t)colour+1]-d.colourOffsets[(size_t)colour],
                reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(bodies->getDeviceBuffer()),
                reinterpret_cast<b4_cuda::joint::BodyInertia*>(inertias->getDeviceBuffer()),
                reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(constraints->getDeviceBuffer()),
                d.softJoints.getDeviceBuffer(),h,biasRate,massScale,impulseScale,warmStart,d.stream,d.dissipationOnly);
        return;
    }
    if (!d.bodyGroups && nc <= 128 && d.activeMaxPerColour >= nc)
    {
        b4_cuda::solveSoftJointAllColours(reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(bodies->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::BodyInertia*>(inertias->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(constraints->getDeviceBuffer()),
            d.softJoints.getDeviceBuffer(), reinterpret_cast<b4_cuContact4Data*>(b.m_contactBuffer2->getDeviceBuffer()),
            b.m_numConstraints->getDeviceBuffer(), b.m_offsets->getDeviceBuffer(), b.m_batchSizes.getDeviceBuffer(),
            d.activeCells.getDeviceBuffer(), d.activeCounts.getDeviceBuffer(), d.activeMaxPerColour,
            h, biasRate, massScale, impulseScale, warmStart, d.stream, d.dissipationOnly);
        return;
    }
#endif
    int width=b.m_batchingMode==B4_BATCHING_PARALLEL && nc>8*b.getNumCells()?64:32;
    for (int colour=0;colour<(d.bodyGroups ? 1 : 9);++colour)
        b4_cuda::solveSoftJointCells(reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(bodies->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::BodyInertia*>(inertias->getDeviceBuffer()),
            reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(constraints->getDeviceBuffer()),d.softJoints.getDeviceBuffer(),
            reinterpret_cast<b4_cuContact4Data*>(b.m_contactBuffer2->getDeviceBuffer()),b.m_numConstraints->getDeviceBuffer(),
            b.m_offsets->getDeviceBuffer(),b.m_batchSizes.getDeviceBuffer(),b.m_gridDimensions,colour,h,
            biasRate,massScale,impulseScale,warmStart,d.stream,width,b.m_independentGroups,d.dissipationOnly);
}

#ifdef B4_CPU
void b4_GpuPgsConstraintSolverCUDA::describePreparedJoints(int numConstraints, b4_cpu::JointBatch& batch)
{
    auto& d=*m_gpuData; auto& b=d.batcher;
    batch.states=d.softJoints.getDeviceBuffer();
    batch.dissipationOnly=d.dissipationOnly;
    batch.records=nullptr;  // one joint: solveSingleSoftJoint, as iteratePreparedJoints
    if (numConstraints==1) return;
    batch.records=reinterpret_cast<const b4_cuContact4Data*>(b.m_contactBuffer2->getDeviceBuffer());
    batch.counts=b.m_numConstraints->getDeviceBuffer();
    batch.offsets=b.m_offsets->getDeviceBuffer();
    batch.batches=b.m_batchSizes.getDeviceBuffer();
    batch.split=b.m_gridDimensions;
    batch.numGroups=b.m_independentGroups;
    // The joints by graph colour, when coloured (updateJointColours): the stages solve a colour's joints in parallel
    // (B4_SOFT_JOINT_COLOURS=0: by the cells above)
    batch.numColours=0;
    if (d.coloured && d.colourOffsets.size() > 1 && d.colourOffsets.back() == numConstraints)
    {
        batch.colourJoints=d.colourJoints.getDeviceBuffer();
        batch.colourOffsets=d.colourOffsets.data();
        batch.numColours=(int)d.colourOffsets.size()-1;
    }
}
#endif

void b4_GpuPgsConstraintSolverCUDA::setDissipationOnly(bool only)
{
    m_gpuData->dissipationOnly = only;
}

void b4_GpuPgsConstraintSolverCUDA::updateJointColours(const b4_GpuGenericConstraint* joints, int numJoints,
    const b4_RigidBodyData* bodies, int numBodies)
{
    auto& d=*m_gpuData;
    static const bool enabled=!getenv("B4_SOFT_JOINT_COLOURS") || atoi(getenv("B4_SOFT_JOINT_COLOURS"))!=0;
    const bool want=enabled && joints && numJoints>1 && !d.bodyGroups;
    const auto isDynamic=[&](int body) { return body>=0 && body<numBodies && bodies[body].m_invMass!=0.f; };
    // The joints' bodies and which of them are static: a change recolours
    unsigned long long sig=1469598103934665603ULL;
    const auto mix=[&](unsigned long long v){sig=(sig^v)*1099511628211ULL;};
    mix((unsigned long long)numJoints); mix(want ? 1 : 0); mix((unsigned long long)numBodies);
    if (want)
        for (int i=0;i<numJoints;++i)
        {
            const int a=joints[i].m_rbA, b=joints[i].m_rbB;
            mix(((unsigned long long)(unsigned int)a<<1|(isDynamic(a)?1:0))*0x9E3779B97F4A7C15ULL^
                ((unsigned long long)(unsigned int)b<<1|(isDynamic(b)?1:0)));
        }
    if (d.colourChecked && sig==d.colourSignature) return;
    d.colourChecked=true;
    d.colourSignature=sig;
    d.coloured=false;
    d.colourOffsets.clear();
    d.iterationGraph.reset();
    if (!want) return;
    // Greedy colouring in joint order (deterministic): the lowest colour neither dynamic body has yet
    const int kMaxColours=32;
    b4_Array<unsigned int> used;
    used.resize((size_t)numBodies);
    for (int i=0;i<numBodies;++i) used[(size_t)i]=0u;
    b4_Array<int> colourOf;
    colourOf.resize((size_t)numJoints);
    int numColours=0;
    for (int i=0;i<numJoints;++i)
    {
        const int a=joints[i].m_rbA, b=joints[i].m_rbB;
        const unsigned int mask=(isDynamic(a)?used[(size_t)a]:0u)|(isDynamic(b)?used[(size_t)b]:0u);
        int colour=0;
        while (colour<kMaxColours && (mask>>colour)&1u) ++colour;
        if (colour==kMaxColours) return;  // too many colours (a body with many joints): keep the spatial cells
        colourOf[(size_t)i]=colour;
        if (isDynamic(a)) used[(size_t)a]|=1u<<colour;
        if (isDynamic(b)) used[(size_t)b]|=1u<<colour;
        numColours=colour+1>numColours ? colour+1 : numColours;
    }
    d.colourOffsets.resize((size_t)numColours+1);
    for (int c=0;c<=numColours;++c) d.colourOffsets[(size_t)c]=0;
    for (int i=0;i<numJoints;++i) d.colourOffsets[(size_t)colourOf[(size_t)i]+1]++;
    for (int c=0;c<numColours;++c) d.colourOffsets[(size_t)c+1]+=d.colourOffsets[(size_t)c];
    b4_Array<int> list, fill;
    list.resize((size_t)numJoints);
    fill.resize((size_t)numColours);
    for (int c=0;c<numColours;++c) fill[(size_t)c]=d.colourOffsets[(size_t)c];
    for (int i=0;i<numJoints;++i) list[(size_t)fill[(size_t)colourOf[(size_t)i]]++]=i;
    d.colourJoints.resize(numJoints);
    d.colourJoints.copyFromHostPointer(list.data(), numJoints);
    d.colourOffsetsDevice.resize((int)d.colourOffsets.size());
    d.colourOffsetsDevice.copyFromHostPointer(d.colourOffsets.data(), d.colourOffsets.size());
    d.coloured=true;
}

unsigned long long b4_GpuPgsConstraintSolverCUDA::preparedGraphKey() const
{
    const auto& d=*m_gpuData; const auto& b=d.batcher;
    unsigned long long h=1469598103934665603ULL;
    const auto mix=[&](unsigned long long v){h=(h^v)*1099511628211ULL;};
    for (const void* p : {static_cast<const void*>(d.softJoints.getDeviceBuffer()),
        static_cast<const void*>(b.m_contactBuffer2->getDeviceBuffer()),static_cast<const void*>(b.m_numConstraints->getDeviceBuffer()),
        static_cast<const void*>(b.m_offsets->getDeviceBuffer()),static_cast<const void*>(b.m_batchSizes.getDeviceBuffer())}) mix((uintptr_t)p);
    mix(d.softJoints.size()); mix(b.m_gridDimensions.x); mix(b.m_gridDimensions.y); mix(b.m_gridDimensions.z); mix(b.m_batchingMode);
    mix((uintptr_t)d.bodyGroups); mix(b.m_independentGroups); mix(d.dissipationOnly);
    mix(d.coloured ? d.colourSignature : 0); mix((uintptr_t)d.colourJoints.getDeviceBuffer());
#ifndef B4_CPU
    mix((uintptr_t)d.activeCells.getDeviceBuffer()); mix((uintptr_t)d.activeCounts.getDeviceBuffer()); mix(d.activeMaxPerColour);
#endif
    return h;
}

unsigned long long b4_GpuPgsConstraintSolverCUDA::getSoftPreparationCount() const
{
    return m_gpuData->softPreparations;
}

b4_Scalar b4_GpuPgsConstraintSolverCUDA::solveGroupCacheFriendlySetup(
	b4_CudaArray<b4_RigidBodyData>* gpuBodies, b4_CudaArray<b4_InertiaData>* gpuInertias,
	int numBodies, b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints, int numConstraints,
	const b4_ContactSolverInfo& info)
{
	B4_PROFILE("GPU solveGroupCacheFriendlySetup");
	auto& d = *m_gpuData;
	auto* bodies = reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(gpuBodies->getDeviceBuffer());
	auto* constraints = reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(gpuConstraints->getDeviceBuffer());
	const int blocks = (numConstraints + 63) / 64;
	d.bodies.resize(numBodies);
	b4_cuda::initSolverBodies((numBodies + 63) / 64, 64, d.bodies.getDeviceBuffer(), bodies, numBodies, d.stream);
	if (d.rowsDirty)
	{
		B4_PROFILE("joint row offsets");
		d.rowCounts.resize(numConstraints);
		d.rowOffsets.resize(numConstraints);
		b4_cuda::getInfo1Kernel(blocks, 64, d.rowCounts.getDeviceBuffer(), constraints, numConstraints, d.stream);
		unsigned int total = 0;
		d.scan.execute(d.rowCounts, d.rowOffsets, numConstraints, &total);
		total += d.rowCounts.at(numConstraints - 1);
		d.rows.resize(total);
		d.rowsDirty = false;
	}
	{
		B4_PROFILE("getInfo2Kernel");
		b4_cuda::getInfo2Kernel(blocks, 64, d.rows.getDeviceBuffer(), d.rowCounts.getDeviceBuffer(),
			d.rowOffsets.getDeviceBuffer(), constraints, bodies,
			reinterpret_cast<b4_cuda::joint::BodyInertia*>(gpuInertias->getDeviceBuffer()),
			d.bodies.getDeviceBuffer(), info.m_timeStep, info.m_erp, info.m_globalCfm,
			info.m_damping, info.m_numIterations, numConstraints, d.stream);
	}
	{
		B4_PROFILE("GPU batch joints");
		auto& batcher = d.batcher;
		const int sortSize = B4_NEXTMULTIPLEOF(numConstraints, 512);
		d.records.resize(numConstraints);
		batcher.m_sortDataBuffer->resize(sortSize);
		// The final cell holds joints whose dynamic endpoints are too far apart
		// for the checkerboard independence rule. It uses the same GPU batcher.
		batcher.m_numConstraints->resize(batcher.getNumCells() + 1);
		batcher.m_offsets->resize(batcher.getNumCells() + 1);
		b4_cuda::setJointBatchKeys(sortSize, constraints, bodies, numConstraints, d.cellSize,
			batcher.m_gridDimensions, reinterpret_cast<b4_cuContact4Data*>(d.records.getDeviceBuffer()),
			reinterpret_cast<b4_cuInt2*>(batcher.m_sortDataBuffer->getDeviceBuffer()), d.stream);
		batcher.sortAndBatch(&d.records, numConstraints, -1);
	}
	return 0.f;
}

b4_Scalar b4_GpuPgsConstraintSolverCUDA::solveGroupCacheFriendlyIterations(
	b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints, int numConstraints, const b4_ContactSolverInfo& info)
{
	B4_PROFILE("GpuSolveGroupCacheFriendlyIterations");
	auto& d = *m_gpuData;
	auto& b = d.batcher;
	// Only the parallel batcher guarantees a body occurs at most once in a
	// whole batch. Keep the original lane width for the diagnostic batchers.
	const int solveWidth = b.m_batchingMode == B4_BATCHING_PARALLEL &&
		numConstraints > 8 * b.getNumCells() ? 64 : 32;
	const b4_cuInt4 split = b.m_gridDimensions;
	// Reuse the same graph cache as contacts. The schedule is fixed; cell counts,
	// row offsets and flags are read on the GPU and may change every step.
	cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
	B4_CUDA_CHECK(cudaStreamIsCapturing(d.stream, &capture));
	const bool cache = capture == cudaStreamCaptureStatusNone && !getenv("B4_DISABLE_SOLVER_GRAPHS");
	unsigned long long key = 1469598103934665603ULL;
	const auto mix = [&key](unsigned long long value) { key = (key ^ value) * 1099511628211ULL; };
	for (const void* ptr : {static_cast<void*>(d.bodies.getDeviceBuffer()),
		static_cast<void*>(d.rows.getDeviceBuffer()), static_cast<void*>(d.rowCounts.getDeviceBuffer()),
		static_cast<void*>(d.rowOffsets.getDeviceBuffer()), static_cast<void*>(gpuConstraints->getDeviceBuffer()),
		static_cast<void*>(b.m_contactBuffer2->getDeviceBuffer()), static_cast<void*>(b.m_numConstraints->getDeviceBuffer()),
		static_cast<void*>(b.m_offsets->getDeviceBuffer()), static_cast<void*>(b.m_batchSizes.getDeviceBuffer())})
		mix((uintptr_t)ptr);
	mix(split.x); mix(split.y); mix(split.z); mix(info.m_numIterations); mix(solveWidth);
	// Match contact profiling: synchronize around the complete iteration
	// sequence, not after each of the 36 individual colour/overflow launches.
	{
		B4_PROFILE("solveJointConstraintRowsKernels");
		d.iterationGraph.runCached(d.stream, cache, key, [&]() {
			for (int iteration = 0; iteration < info.m_numIterations; ++iteration)
				for (int colour = 0; colour <= 8; ++colour)
					b4_cuda::solveJointCells(d.bodies.getDeviceBuffer(), d.rows.getDeviceBuffer(),
						d.rowCounts.getDeviceBuffer(), d.rowOffsets.getDeviceBuffer(),
						reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(gpuConstraints->getDeviceBuffer()),
						reinterpret_cast<b4_cuContact4Data*>(b.m_contactBuffer2->getDeviceBuffer()),
						b.m_numConstraints->getDeviceBuffer(), b.m_offsets->getDeviceBuffer(),
						b.m_batchSizes.getDeviceBuffer(), split, colour, d.stream, solveWidth);
		});
	}

	return 0.f;
}

b4_Scalar b4_GpuPgsConstraintSolverCUDA::solveGroupCacheFriendlyFinish(
	b4_CudaArray<b4_RigidBodyData>* gpuBodies, b4_CudaArray<b4_InertiaData>* gpuInertias, int numBodies,
	b4_CudaArray<b4_GpuGenericConstraint>* gpuConstraints, int numConstraints, const b4_ContactSolverInfo& info)
{
	B4_PROFILE("solveGroupCacheFriendlyFinish");
	(void)gpuInertias;
	(void)info;
	auto& d = *m_gpuData;
	b4_cuda::breakViolatedConstraintsKernel((numConstraints + 63) / 64, 64,
		reinterpret_cast<b4_cuda::joint::b4_GpuGenericConstraint*>(gpuConstraints->getDeviceBuffer()),
		d.rowCounts.getDeviceBuffer(), d.rowOffsets.getDeviceBuffer(), d.rows.getDeviceBuffer(), numConstraints, d.stream);
	b4_cuda::writeBackVelocitiesKernel((numBodies + 63) / 64, 64,
		reinterpret_cast<b4_cuda::joint::b4_RigidBodyCL*>(gpuBodies->getDeviceBuffer()),
		d.bodies.getDeviceBuffer(), numBodies, d.stream);
	return 0.f;
}

b4_Scalar b4_GpuPgsConstraintSolverCUDA::solveGroup(
	b4_CudaArray<b4_RigidBodyData>* bodies, b4_CudaArray<b4_InertiaData>* inertias, int numBodies,
	b4_CudaArray<b4_GpuGenericConstraint>* constraints, int numConstraints, const b4_ContactSolverInfo& info)
{
	B4_PROFILE("solveJoints");
	if (!numConstraints) return 0.f;
	solveGroupCacheFriendlySetup(bodies, inertias, numBodies, constraints, numConstraints, info);
	solveGroupCacheFriendlyIterations(constraints, numConstraints, info);
	solveGroupCacheFriendlyFinish(bodies, inertias, numBodies, constraints, numConstraints, info);
	return 0.f;
}

void b4_GpuPgsConstraintSolverCUDA::solveJoints(
	int numBodies, b4_CudaArray<b4_RigidBodyData>* bodies, b4_CudaArray<b4_InertiaData>* inertias,
	int numConstraints, b4_CudaArray<b4_GpuGenericConstraint>* constraints, float timeStep, int iterations, float biasScale)
{
	b4_ContactSolverInfo info;
	info.m_splitImpulse = false;
	info.m_timeStep = timeStep;
	info.m_numIterations = iterations;
	info.m_erp *= biasScale;
	info.m_solverMode |= B4_SOLVER_USE_2_FRICTION_DIRECTIONS;
	solveGroup(bodies, inertias, numBodies, constraints, numConstraints, info);
}

size_t b4_GpuPgsConstraintSolverCUDA::softJointStateSize() { return sizeof(b4_cuda::joint::SoftJointState); }

bool b4_GpuPgsConstraintSolverCUDA::exportSoftJoints(b4_Array<unsigned char>& bytes) const
{
	const auto& d = *m_gpuData;
	bytes.clear();
	if (!d.softInitialized)
		return false;
	bytes.resize(d.softJoints.size() * sizeof(b4_cuda::joint::SoftJointState));
	if (d.softJoints.size())
		d.softJoints.copyToHostPointer(reinterpret_cast<b4_cuda::joint::SoftJointState*>(bytes.data()),
									   d.softJoints.size(), 0, true);
	return true;
}

bool b4_GpuPgsConstraintSolverCUDA::importSoftJoints(const b4_Array<unsigned char>& bytes)
{
	auto& d = *m_gpuData;
	if (bytes.size() % sizeof(b4_cuda::joint::SoftJointState))
		return false;
	const size_t count = bytes.size() / sizeof(b4_cuda::joint::SoftJointState);
	d.softJoints.resize(count, false);
	if (count)
		d.softJoints.copyFromHostPointer(reinterpret_cast<const b4_cuda::joint::SoftJointState*>(bytes.data()), count,
										 0, true);
	//	(prepareJoints keeps them when the count of joints is the same)
	d.softInitialized = true;
	return true;
}
