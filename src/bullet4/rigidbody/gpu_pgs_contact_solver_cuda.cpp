// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_GpuPgsContactSolver.cpp
Originally written by Takahiro Harada / Erwin Coumans.

See b4_GpuPgsContactSolverCUDA.h for which paths of the original are carried over.
*/
#include "bullet4/common/intrinsics.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/rigidbody/solver_warm_state_cuda.h"

#include "bullet4/parallel/async_counts_cuda.h"
#include "bullet4/parallel/bound_search_cuda.h"
#include "bullet4/parallel/cuda_graph_region_cuda.h"
#include "bullet4/parallel/prefix_scan_cuda.h"
#include "bullet4/parallel/radix_sort32_cuda.h"
#include "bullet4/rigidbody/solver_cuda.h"
#include "bullet4/rigidbody/kernels/solve_contact_cuda.h"
#include "bullet4/rigidbody/kernels/pgs_manifold_kernels_cuda.h"
#include "bullet4/rigidbody/kernels/pgs_momentum_cuda.h"
#include "bullet4/rigidbody/kernels/pgs_sequential_impulse_cuda.h"
#include "bullet4/rigidbody/kernels/solve_friction_cuda.h"
#include "bullet4/rigidbody/kernels/solver_setup2_cuda.h"
#ifdef B4_CPU
#include "bullet4/cpu/cpu_contact_solver.h"
#endif

#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/common/array.h"
#include "bullet4/common/logging.h"
#include "bullet4/common/status.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define B4_PGS_WG_SIZE 64

static int b4_PgsBlocks(int n) { return (n + B4_PGS_WG_SIZE - 1) / B4_PGS_WG_SIZE; }

struct b4_GpuBatchingPgsSolverInternalDataCUDA
{
	cudaStream_t m_stream;
	int m_pairCapacity;
	int m_nIterations;
	b4_CudaGraphRegionCUDA m_contactIterationGraph;
	b4_CudaGraphRegionCUDA m_frictionIterationGraph;
	float m_batchCellSize;
	///	High-water mark the solver buffers are reserved to, in contacts.
	int m_reservedContacts;
	bool m_contactsHaveChildIndices;

	b4_CudaArray<b4_GpuConstraint4>* m_contactCGPU;
	b4_CudaArray<unsigned int>* m_numConstraints;
	b4_CudaArray<unsigned int>* m_offsets;

	b4_SolverCUDA* m_solverGPU;

	b4_RadixSort32CUDA* m_sort32;
	b4_BoundSearchCUDA* m_search;
	b4_PrefixScanCUDA* m_scan;

	b4_CudaArray<b4_SortData>* m_sortDataBuffer;
	b4_CudaArray<b4_Contact4>* m_contactBuffer;

	b4_CudaArray<b4_RigidBodyData>* m_bodyBufferGPU;
	b4_CudaArray<b4_InertiaData>* m_inertiaBufferGPU;
	b4_CudaArray<b4_Contact4>* m_pBufContactOutGPU;

	b4_CudaArray<b4_Contact4>* m_pBufContactOutGPUCopy;
	b4_CudaArray<b4_SortData>* m_contactKeyValues;
	//	the determinism sort by CUB (DeterminismSortCub): two arrays of keys and of values, and CUB's storage
	b4_CudaArray<unsigned long long> m_determinismKeys0, m_determinismKeys1;
	b4_CudaArray<int> m_determinismValues0, m_determinismValues1;
	b4_CudaArray<unsigned char> m_determinismTemp;
	//	the manifold reduction (Options::maxManifoldsPerPair): its manifolds, its scratch, its ints (outCount, offsets,
	//	reducedAt, bigStarts, each a capacity, then numBig and the count) and CUB's scan storage
	b4_CudaArray<b4_Contact4> m_reduceOut, m_reduceScratch;
	b4_CudaArray<int> m_reduceInts;
	b4_CudaArray<unsigned char> m_reduceTemp;

	b4_AlignedObjectArray<int> m_batchSizes;
	b4_CudaArray<int>* m_batchSizesGpu;

	bool m_sortContactsForDeterminism;

	//	Carried from prepareContacts() to solvePreparedContacts().
	int m_preparedContacts;
	///	The contact count as it lives on the device, or 0 - see prepareContacts.
	const int* m_preparedNumContactsGpu;
	int m_preparedMaxNumBatches;
	int m_preparedStaticIdx;
	//	The CPU backend's manifolds in colours instead of cells (colourContacts): the contact buffer by colour, and
	//	each colour's range in it - the last is the overflow.
	bool m_coloured = false;
	bool m_gpuColoured = false;
	int m_gpuActiveColours = 8;
	struct GpuColourStats
	{
		int maxUsed;
	};
	b4_CudaArray<unsigned int> m_gpuColourWinner, m_gpuColourKeys0, m_gpuColourKeys1;
	b4_CudaArray<int> m_gpuColourVals0, m_gpuColourVals1, m_gpuColourOffsets, m_gpuColourMaxUsed;
	b4_CudaArray<unsigned char> m_gpuColourTemp;
	b4_AsyncCountsCUDA<GpuColourStats> m_gpuColourCounts;
	b4_Array<int> m_colourOffsets;
	b4_Array<uint32_t> m_colourBodies;       // per body, a bit per colour it has
	b4_Array<unsigned char> m_contactColour;
	//	the contacts' body fields (m_bodyAPtrAndSignBit, m_bodyBPtrAndSignBit), from the determinism sort's check,
	//	while the contacts are those at m_contactBodiesOf
	b4_Array<b4_cuInt2> m_contactBodies;
	//	the CPU narrowphase's report (cpu/b4_CpuRecycle.h): its contacts in order, stamped, and their bodies
	const b4_cuContact4Data* m_writtenContacts = nullptr;
	int m_writtenCount = 0;
	const b4_cuInt2* m_writtenBodies = nullptr;
	const b4_cuInt2* m_contactBodiesData = nullptr;  //	(the bodies colouring takes: m_contactBodies' or the report's)
	//	the native determinism sort's scratch (sortContactsNative): keys, orders, counts; the contacts gathered
	b4_Array<int> m_nativeSortInts;
	b4_Array<b4_cuContact4Data> m_nativeSortCopy;
	//	the coloured contacts' order: per place in colour order, the contact's index; and whether m_contactBuffer2 has
	//	them in that order (for the kernels; the CPU solver's stages read them by the order)
	b4_Array<int> m_colourOrder;
	bool m_colouredCopy = false;
	//	The recycling test's inputs from the last manifold step (getRecycleTest): valid with a cache in key order.
	bool m_recycleValid = false;
	b4_cuda::pgsmanifold::Params m_recycleParams{};
	const b4_cuda::pgsmanifold::BodyMass* m_recycleMasses = nullptr;
	int m_recycleBodies = 0;
	const b4_cuContact4Data* m_contactBodiesOf = nullptr;
	int m_contactBodiesCount = 0;
#ifdef B4_CPU
	//	The CPU backend's sub-steps of coloured manifolds, as Box3D's solver stages (cpu/b4_CpuContactSolver.h), and the
	//	soft joints' batches it solves with them.
	b4_cpu::ContactSolver m_cpuSolver;
	b4_Array<b4_cpu::JointBatch> m_cpuJointBatches;
#endif

	//	Optional sequential-impulse state (see b4_GpuPgsContactSolverCUDA::Options).
	b4_CudaArray<unsigned char> m_extras;      // b4_cuda::PgsExtra per constraint
	b4_CudaArray<unsigned char> m_pseudo;      // b4_cuda::PgsPseudoVelocity per body
	//	The manifold model's state: solver bodies, constraints and the double buffered manifold cache.
	b4_CudaArray<unsigned char> m_mStates, m_mMasses, m_mConstraints, m_mJointBodies;
	b4_CudaArray<unsigned char> m_mPushVelocities;  // Options::splitPush: per body its push velocities (2 float4)
	//	The warm start by bodies (CUDA; pgsmanifold::buildWarmRefs): the sort's keys and refs, per body its range, CUB's
	b4_CudaArray<unsigned char> m_warmKeys0, m_warmKeys1, m_warmRefs0, m_warmRefs1, m_warmRanges, m_warmTemp;
	b4_CudaGraphRegionCUDA m_mJointIterationGraph;
	b4_CudaGraphRegionCUDA m_mSubstepGraph;  // complete sub-step loop, including capturable joint backends
	//	The solver bodies as last prepared for all bodies (passes over a list of bodies keep
	//	the others' state, which a new buffer does not have).
	const void* m_mPreparedStates = nullptr;
	const void* m_mPreparedMasses = nullptr;
	int m_mPreparedBodies = -1;
	bool m_mJointWarmValid = false;
	b4_CudaArray<unsigned char> m_mWarm0, m_mWarm1, m_mImpulses0, m_mImpulses1, m_mKeys0, m_mKeys1;
	b4_CudaArray<int> m_mWarmOrder;
	b4_CudaArray<int> m_clearBodyFlags;   // clearRobotWarm's per-body flags
	b4_CudaArray<b4_SortData> m_mWarmSort;
	b4_RadixSort32CUDA* m_mSorter = nullptr;
	int m_mCurrentWarm = 0;
	bool m_mWarmInKeyOrder = false;
	int m_mNumWarm = 0;
	b4_CudaArray<int> m_mNumWarmGpu;  // the count of the cache, when the step's was on the device
	bool m_mNumWarmOnDevice = false;
	bool m_mWarmPersistent = false;  // the cache holds persistent manifolds (Options::persistentContacts)
	b4_CudaArray<unsigned char>& mWarm(int i) { return i ? m_mWarm1 : m_mWarm0; }
	b4_CudaArray<unsigned char>& mImpulses(int i) { return i ? m_mImpulses1 : m_mImpulses0; }
	b4_CudaArray<unsigned char>& mKeys(int i) { return i ? m_mKeys1 : m_mKeys0; }

	b4_CudaArray<unsigned char> m_start;       // b4_cuda::PgsStartBody per body, sub-stepping
	b4_CudaArray<unsigned char> m_sub;         // b4_cuda::PgsSubData per constraint, sub-stepping
	b4_CudaArray<unsigned char> m_warmCache;   // b4_cuda::PgsWarmEntry per manifold of the last step
	b4_CudaArray<int> m_warmTable;             // open-addressing hash into m_warmCache, -1 empty
	int m_numWarm = 0;
	int m_warmMask = 0;
	bool m_pseudoValid = false;                 // this step's pseudo velocities are in m_pseudo
	//	The step's impulses (setRecordStepImpulses): WarmImpulse per manifold, at its cache slot.
	b4_CudaArray<unsigned char> m_stepImpulses;
	b4_CudaArray<b4_cuda::pgsmomentum::History> m_classicHistory, m_manifoldHistory;
	bool m_recordStepImpulses = false;
	b4_GpuBatchingPgsSolverInternalDataCUDA(cudaStream_t s) : m_determinismKeys0(s), m_determinismKeys1(s), m_determinismValues0(s), m_determinismValues1(s), m_determinismTemp(s), m_reduceOut(s), m_reduceScratch(s), m_reduceInts(s), m_reduceTemp(s), m_gpuColourWinner(s), m_gpuColourKeys0(s), m_gpuColourKeys1(s), m_gpuColourVals0(s), m_gpuColourVals1(s), m_gpuColourOffsets(s), m_gpuColourMaxUsed(s), m_gpuColourTemp(s), m_extras(s), m_pseudo(s), m_mStates(s), m_mMasses(s), m_mConstraints(s), m_mJointBodies(s), m_mPushVelocities(s), m_mWarm0(s), m_mWarm1(s),
		  m_mImpulses0(s), m_mImpulses1(s), m_mKeys0(s), m_mKeys1(s), m_mWarmOrder(s), m_clearBodyFlags(s), m_mWarmSort(s), m_mNumWarmGpu(s), m_start(s), m_sub(s), m_warmCache(s), m_warmTable(s),
		  m_stepImpulses(s), m_classicHistory(s), m_manifoldHistory(s), m_warmKeys0(s), m_warmKeys1(s), m_warmRefs0(s),
		  m_warmRefs1(s), m_warmRanges(s), m_warmTemp(s) {}
};

b4_GpuPgsContactSolverCUDA::b4_GpuPgsContactSolverCUDA(int pairCapacity, cudaStream_t stream)
{
	m_debugOutput = 0;
	m_data = new b4_GpuBatchingPgsSolverInternalDataCUDA(stream);
	m_data->m_stream = stream;
	m_data->m_pairCapacity = pairCapacity;
	m_data->m_nIterations = 4;
	m_data->m_batchCellSize = 6.f;
	m_data->m_reservedContacts = 0;
	m_data->m_contactsHaveChildIndices = true;
	m_data->m_preparedNumContactsGpu = 0;
	m_data->m_batchSizesGpu = new b4_CudaArray<int>(stream);
	m_data->m_bodyBufferGPU = new b4_CudaArray<b4_RigidBodyData>(stream);
	m_data->m_inertiaBufferGPU = new b4_CudaArray<b4_InertiaData>(stream);
	m_data->m_pBufContactOutGPU = new b4_CudaArray<b4_Contact4>(stream);

	m_data->m_pBufContactOutGPUCopy = new b4_CudaArray<b4_Contact4>(stream);
	m_data->m_contactKeyValues = new b4_CudaArray<b4_SortData>(stream);

	m_data->m_solverGPU = new b4_SolverCUDA(512 * 1024, stream);

	m_data->m_sort32 = new b4_RadixSort32CUDA(stream);
	m_data->m_scan = new b4_PrefixScanCUDA(stream, B4_SOLVER_N_CELLS);
	m_data->m_search = new b4_BoundSearchCUDA(stream, B4_SOLVER_N_CELLS);

	m_data->m_sortDataBuffer = new b4_CudaArray<b4_SortData>(stream);
	m_data->m_contactBuffer = new b4_CudaArray<b4_Contact4>(stream);

	m_data->m_numConstraints = new b4_CudaArray<unsigned int>(stream, B4_SOLVER_N_CELLS);
	m_data->m_numConstraints->resize(B4_SOLVER_N_CELLS);

	//	(memory only as the classic solver's contacts need it, see solvePreparedContacts)
	m_data->m_contactCGPU = new b4_CudaArray<b4_GpuConstraint4>(stream);
	m_data->m_contactCGPU->reserveAddressSpace(pairCapacity);

	m_data->m_offsets = new b4_CudaArray<unsigned int>(stream, B4_SOLVER_N_CELLS);
	m_data->m_offsets->resize(B4_SOLVER_N_CELLS);

	m_data->m_sortContactsForDeterminism = true;
	m_data->m_preparedContacts = 0;
	m_data->m_preparedMaxNumBatches = 0;
	m_data->m_preparedStaticIdx = 0;
}

void b4_GpuPgsContactSolverCUDA::setOptions(const Options& options)
{
	if (m_options.warmStarting && !options.warmStarting)
		m_data->m_numWarm = 0, m_data->m_mNumWarm = 0;
	if (m_options.manifoldModel != options.manifoldModel)
		m_data->m_mNumWarm = 0;
	m_options = options;
}

const b4_GpuPgsContactSolverCUDA::Options& b4_GpuPgsContactSolverCUDA::getOptions() const { return m_options; }

const int* b4_GpuPgsContactSolverCUDA::getPreparedNumContactsGpu() const { return m_data->m_preparedNumContactsGpu; }

void b4_GpuPgsContactSolverCUDA::setTimeStep(float dt)
{
	if (dt > 0.f)
		m_timeStep = dt;
}

void b4_GpuPgsContactSolverCUDA::postIntegrate(b4_RigidBodyData* bodies, int numBodies)
{
	if (numBodies <= 0 || (!m_options.splitImpulse && m_options.linearDamping <= 0.f))
		return;
	b4_cuda::PgsPostIntegrate(numBodies, reinterpret_cast<b4_cuRigidBodyData_t*>(bodies),
							   m_options.splitImpulse && m_data->m_pseudoValid
								   ? reinterpret_cast<const b4_cuda::PgsPseudoVelocity*>(m_data->m_pseudo.getDeviceBuffer())
								   : nullptr,
							   m_timeStep / std::max(m_options.substeps, 1), m_options.linearDamping, m_data->m_stream);
	m_data->m_pseudoValid = false;
}

void b4_GpuPgsContactSolverCUDA::setNumIterations(int numIterations)
{
	if (numIterations < 1)
		numIterations = 1;
	m_data->m_nIterations = numIterations;
	m_data->m_solverGPU->m_nIterations = numIterations;
}

int b4_GpuPgsContactSolverCUDA::getNumIterations() const
{
	return m_data->m_nIterations;
}

namespace
{
template <class T>
void b4_ReserveKeepingSize(b4_CudaArray<T>& buf, int n)
{
	const size_t old = buf.size();
	if ((size_t)n > buf.capacity())
	{
		buf.resize(n);
		buf.resize(old);
	}
}
}  // namespace

void b4_GpuPgsContactSolverCUDA::reserveForContacts(int numContacts, int numBodies)
{
	if (numContacts > m_data->m_reservedContacts)
	{
		// Exact counts can drift upwards, so keep growth headroom. A caller
		// already passing a bounded capacity needs no second doubling.
		const int granularity = 8192;
		const int requested = m_contactsAreCapacity ? numContacts : numContacts * 2;
		const int reserved = ((requested + granularity - 1) / granularity) * granularity;

		b4_ReserveKeepingSize(*m_data->m_pBufContactOutGPUCopy, reserved);
		b4_ReserveKeepingSize(*m_data->m_contactKeyValues, reserved);
		b4_ReserveKeepingSize(m_data->m_determinismKeys0, reserved);
		b4_ReserveKeepingSize(m_data->m_determinismKeys1, reserved);
		b4_ReserveKeepingSize(m_data->m_determinismValues0, reserved);
		b4_ReserveKeepingSize(m_data->m_determinismValues1, reserved);
		{
			unsigned long long* keys[2] = {nullptr, nullptr};
			int* values[2] = {nullptr, nullptr};
			b4_ReserveKeepingSize(m_data->m_determinismTemp,
								   (int)b4_cuda::DeterminismSortCub(nullptr, keys, values, reserved, 1, 1, true, nullptr,
																	 0, m_data->m_stream, nullptr));
		}
		b4_ReserveKeepingSize(*m_data->m_batchSizesGpu, B4_SOLVER_N_CELLS);
		m_data->m_solverGPU->reserveForContacts(reserved);

		m_data->m_reservedContacts = reserved;
	}

	//	The sub-steps' and the optional sequential-impulse features' buffers, as
	//	solvePreparedContacts sizes them (for at most the reserved contacts).
	const int contacts = m_data->m_reservedContacts;
	// The manifold model has its own states, constraints and warm-start cache.
	// None of the classic solver's per-point scratch below is consumed by it.
	if (getManifoldModel()) return;
	b4_ReserveKeepingSize(*m_data->m_contactCGPU, contacts);
	if (m_options.nesterov && m_data->m_nIterations >= 3)
		b4_ReserveKeepingSize(m_data->m_classicHistory, contacts);
	if (m_options.substeps > 1)
	{
		b4_ReserveKeepingSize(m_data->m_start, std::max(numBodies, 1) * (int)sizeof(b4_cuda::PgsStartBody));
		b4_ReserveKeepingSize(m_data->m_sub, contacts * (int)sizeof(b4_cuda::PgsSubData));
	}
	if (m_options.splitImpulse)
	{
		b4_ReserveKeepingSize(m_data->m_extras, contacts * (int)sizeof(b4_cuda::PgsExtra));
		b4_ReserveKeepingSize(m_data->m_pseudo, std::max(numBodies, 1) * (int)sizeof(b4_cuda::PgsPseudoVelocity));
	}
	if (m_options.warmStarting)
	{
		int tableSize = 16;
		while (tableSize < 2 * contacts)
			tableSize <<= 1;
		b4_ReserveKeepingSize(m_data->m_warmTable, tableSize);
		b4_ReserveKeepingSize(m_data->m_warmCache, contacts * (int)sizeof(b4_cuda::PgsWarmEntry));
	}
}

void b4_GpuPgsContactSolverCUDA::setGridDimensions(int x, int y, int z)
{
	m_data->m_contactIterationGraph.reset();
	m_data->m_frictionIterationGraph.reset();
	m_data->m_solverGPU->setGridDimensions(x, y, z);
	m_data->m_preparedContacts = 0;
}

b4_cuInt4 b4_GpuPgsContactSolverCUDA::getGridDimensions() const
{
	return m_data->m_solverGPU->m_gridDimensions;
}

void b4_GpuPgsContactSolverCUDA::setBatchCellSize(float cellSize)
{
	if (cellSize > 0.f)
		m_data->m_batchCellSize = cellSize;
}

float b4_GpuPgsContactSolverCUDA::getBatchCellSize() const
{
	return m_data->m_batchCellSize;
}

void b4_GpuPgsContactSolverCUDA::setContactsHaveChildIndices(bool haveChildIndices)
{
	m_data->m_contactsHaveChildIndices = haveChildIndices;
}

bool b4_GpuPgsContactSolverCUDA::getContactsHaveChildIndices() const
{
	return m_data->m_contactsHaveChildIndices;
}

int b4_GpuPgsContactSolverCUDA::getReservedContacts() const
{
	return m_data->m_reservedContacts;
}

void b4_GpuPgsContactSolverCUDA::setSortContactsForDeterminism(bool sort)
{
	m_data->m_sortContactsForDeterminism = sort;
}

bool b4_GpuPgsContactSolverCUDA::getSortContactsForDeterminism() const
{
	return m_data->m_sortContactsForDeterminism;
}

void b4_GpuPgsContactSolverCUDA::setBatchingMode(b4_BatchingModeCUDA mode)
{
	m_data->m_solverGPU->m_batchingMode = mode;
}

void b4_GpuPgsContactSolverCUDA::setIndependentGroups(const int* groups, int count)
{
	m_bodyGroups = groups;
	m_numGroups = count;
	m_data->m_solverGPU->setIndependentGroups(count);
	m_data->m_mSubstepGraph.reset();
	m_data->m_mJointIterationGraph.reset();
}

b4_GpuPgsContactSolverCUDA::~b4_GpuPgsContactSolverCUDA()
{
	m_data->m_contactIterationGraph.reset();
	m_data->m_frictionIterationGraph.reset();
	delete m_data->m_batchSizesGpu;
	delete m_data->m_bodyBufferGPU;
	delete m_data->m_inertiaBufferGPU;
	delete m_data->m_pBufContactOutGPU;
	delete m_data->m_pBufContactOutGPUCopy;
	delete m_data->m_contactKeyValues;

	delete m_data->m_contactCGPU;
	delete m_data->m_numConstraints;
	delete m_data->m_offsets;
	delete m_data->m_sortDataBuffer;
	delete m_data->m_contactBuffer;

	delete m_data->m_sort32;
	delete m_data->m_scan;
	delete m_data->m_search;
	delete m_data->m_solverGPU;
	delete m_data->m_mSorter;

	delete m_data;
}

struct b4_ConstraintCfgCUDA
{
	b4_ConstraintCfgCUDA(float dt = 0.f) : m_positionDrift(0.005f), m_positionConstraintCoeff(0.2f), m_dt(dt), m_staticIdx(0) {}

	float m_positionDrift;
	float m_positionConstraintCoeff;
	float m_dt;
	bool m_enableParallelSolve;
	float m_batchCellSize;
	///	High-water mark the solver buffers are reserved to, in contacts.
	int m_reservedContacts;
	bool m_contactsHaveChildIndices;
	int m_staticIdx;
};

void b4_GpuPgsContactSolverCUDA::solveContactConstraint(const b4_CudaArray<b4_RigidBodyData>* bodyBuf,
													   const b4_CudaArray<b4_InertiaData>* shapeBuf,
													   b4_CudaArray<b4_GpuConstraint4>* constraint, void* additionalData,
													   int n, int maxNumBatches, int numIterations,
													   const b4_AlignedObjectArray<int>* batchSizes)
{
	(void)additionalData;
	(void)batchSizes;

	const int nn = m_data->m_solverGPU->getNumCells();
	const int blocks = nn / B4_SOLVER_N_BATCHES;

	b4_cuInt4 nSplit = getGridDimensions();

	b4_cuda::Body* bodies = reinterpret_cast<b4_cuda::Body*>(bodyBuf->getDeviceBuffer());
	b4_cuda::Shape* shapes = reinterpret_cast<b4_cuda::Shape*>(shapeBuf->getDeviceBuffer());
	b4_cuda::Constraint4* constraints = reinterpret_cast<b4_cuda::Constraint4*>(constraint->getDeviceBuffer());
	int* gN = (int*)m_data->m_solverGPU->m_numConstraints->getDeviceBuffer();
	int* gOffsets = (int*)m_data->m_solverGPU->m_offsets->getDeviceBuffer();
	int* gBatchSizes = m_data->m_solverGPU->m_batchSizes.getDeviceBuffer();

	// The iteration sequence has fixed arguments even as contacts change. Cache
	// it separately from preparation so profiling can still time both phases.
	// An enclosing solve graph already removes launch overhead; don't nest captures.
	cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
	B4_CUDA_CHECK(cudaStreamIsCapturing(m_data->m_stream, &captureStatus));
	const bool cacheIterations = numIterations >= 8 && captureStatus == cudaStreamCaptureStatusNone &&
		!getenv("B4_DISABLE_SOLVER_GRAPHS");
	unsigned long long key = 1469598103934665603ULL;
	const auto mix = [&key](unsigned long long value) { key = (key ^ value) * 1099511628211ULL; };
	for (const void* ptr : {static_cast<void*>(bodies), static_cast<void*>(shapes),
		static_cast<void*>(constraints), static_cast<void*>(gN), static_cast<void*>(gOffsets),
		static_cast<void*>(gBatchSizes)})
		mix((uintptr_t)ptr);
	mix(nSplit.x); mix(nSplit.y); mix(nSplit.z); mix(numIterations); mix(maxNumBatches);

	const int* count = m_data->m_preparedNumContactsGpu;
	const int capacity = count && !m_contactsAreCapacity ? std::max(n, m_data->m_reservedContacts) : n;
	b4_cuda::pgsmomentum::History* history = nullptr;
	if (m_options.nesterov && numIterations >= 3 && capacity > 0)
	{
		m_data->m_classicHistory.resize(capacity, false);
		history = m_data->m_classicHistory.getDeviceBuffer();
		mix((uintptr_t)history); mix((uintptr_t)count); mix(capacity);
	}
	auto accelerate = [&](int iter, bool normal) {
		b4_cuda::pgsmomentum::prepare(capacity, count, constraints, history, iter, normal, !normal, m_data->m_stream);
		if (iter == 1) return;
		for (int ib = 0; ib < B4_SOLVER_N_BATCHES; ++ib)
			b4_cuda::PgsWarmStartApply(blocks, bodies, shapes, constraints, gN, gOffsets, gBatchSizes, ib, nSplit, m_data->m_stream);
		b4_cuda::pgsmomentum::restore(capacity, count, constraints, history, m_data->m_stream);
	};

	{
		B4_PROFILE("m_batchSolveKernel iterations");
		m_data->m_contactIterationGraph.runCached(m_data->m_stream, cacheIterations, key, [&]() {
			for (int iter = 0; iter < numIterations; iter++)
			{
				if (history && iter) accelerate(iter, true);
				for (int ib = 0; ib < B4_SOLVER_N_BATCHES; ib++)
					b4_cuda::BatchSolveKernelContact(blocks, b4_cuda::B4_SOLVER_BATCH_WG_SIZE, bodies, shapes, constraints,
						gN, gOffsets, gBatchSizes, maxNumBatches, ib, nSplit, m_data->m_stream);
			}
		});
	}
	{
		B4_PROFILE("m_batchSolveKernel iterations2");
		m_data->m_frictionIterationGraph.runCached(m_data->m_stream, cacheIterations, key, [&]() {
			for (int iter = 0; iter < numIterations; iter++)
			{
				if (history && iter) accelerate(iter, false);
				for (int ib = 0; ib < B4_SOLVER_N_BATCHES; ib++)
					b4_cuda::BatchSolveKernelFriction(blocks, b4_cuda::B4_SOLVER_BATCH_WG_SIZE, bodies, shapes, constraints,
						gN, gOffsets, gBatchSizes, maxNumBatches, ib, nSplit, m_data->m_stream);
			}
		});
	}
}

void b4_GpuPgsContactSolverCUDA::solveContacts(int numBodies, b4_RigidBodyData* bodyBuf, b4_InertiaData* inertiaBuf,
											  int numContacts, b4_Contact4* contactBuf, const b4_Config& config,
											  int static0Index, const int* gNumContacts)
{
	sortContactsForDeterminism(numBodies, bodyBuf, inertiaBuf, numContacts, contactBuf, gNumContacts);
	prepareContacts(numBodies, bodyBuf, inertiaBuf, numContacts, contactBuf, config, static0Index, gNumContacts);
	solvePreparedContacts();
}

#ifdef B4_CPU
namespace
{
//	Whether contacts [0, n) are in the order the determinism sort gives them: by their bodies' keys (statics after the
//	dynamic bodies), then their children's.
struct DeterminismOrder
{
	b4_cuContact4Data* contacts;  //	(their slots stamped too: m_unused1, as stampSlots)
	int n, numBodies;
	bool children;
	b4_cuInt2* bodies;  //	the contacts' body fields, for colouring them
	std::atomic<bool> unsorted{false};
};

const int kOrderChunk = 4096;

void checkDeterminismOrder(void* context, size_t chunk)
{
	DeterminismOrder& d = *static_cast<DeterminismOrder*>(context);
	const auto key = [&](const b4_cuContact4Data& c, uint64_t& children) {
		const auto body = [&](int field) {
			return (uint64_t)(field >= 0 ? (unsigned)field : (unsigned)(2 * d.numBodies + field));
		};
		children = d.children ? ((uint64_t)(unsigned)c.m_childIndexA << 32) | (unsigned)c.m_childIndexB : 0;
		return body(c.m_bodyAPtrAndSignBit) << 32 | body(c.m_bodyBPtrAndSignBit);
	};
	const int first = std::max(1, (int)chunk * kOrderChunk), last = std::min(d.n, ((int)chunk + 1) * kOrderChunk);
	if (chunk == 0 && d.n > 0)
	{
		d.bodies[0] = b4_cuMakeInt2(d.contacts[0].m_bodyAPtrAndSignBit, d.contacts[0].m_bodyBPtrAndSignBit);
		d.contacts[0].m_unused1 = 0;
	}
	uint64_t prevChildren = 0, children = 0;
	uint64_t prev = first < last ? key(d.contacts[first - 1], prevChildren) : 0;
	bool sorted = true;
	for (int i = first; i < last; i++)
	{
		b4_cuContact4Data& c = d.contacts[i];
		d.bodies[i] = b4_cuMakeInt2(c.m_bodyAPtrAndSignBit, c.m_bodyBPtrAndSignBit);
		c.m_unused1 = i;
		const uint64_t k = key(c, children);
		sorted = sorted && !(k < prev || (k == prev && children < prevChildren));
		prev = k;
		prevChildren = children;
	}
	if (!sorted)
		d.unsorted.store(true, std::memory_order_relaxed);
}

//	The determinism sort on the CPU backend, natively: the order of DeterminismSortCub's stable radix sorts - by the
//	contacts' body keys (A, then B), then their children's (as unsigned), then as they came - by two stable counting
//	sorts of the body keys (B, then A: O(n + bodies)) and an insertion sort by the children within each run of equal
//	bodies (a pair's few manifolds); the contacts then gathered into that order, in parallel. ~8x less than the
//	radix sorts and the reorder kernel as kernels on the CPU (ConvexVsMesh: ~50 -> ~6 us a step).
struct NativeGather
{
	b4_cuContact4Data* contacts;
	b4_cuContact4Data* copy;
	const int* order;
	int n;
};
const int kGatherChunk = 512;

void sortContactsNative(b4_cuContact4Data* contacts, int n, int numBodies, bool children, b4_Array<int>& ints,
						b4_Array<b4_cuContact4Data>& copy)
{
	if (n <= 1)
		return;
	const int buckets = 2 * std::max(numBodies, 1);
	if ((size_t)(4 * n + buckets + 1) > ints.capacity())
		ints.reserve(std::max((size_t)(4 * n + buckets + 1), 2 * ints.capacity()));
	ints.resizeNoInit((size_t)(4 * n + buckets + 1));
	int* keyA = ints.data();
	int* keyB = keyA + n;
	int* order0 = keyB + n;
	int* order1 = order0 + n;
	int* count = order1 + n;
	const auto bodyKey = [numBodies](int field) { return field >= 0 ? field : 2 * numBodies + field; };
	for (int i = 0; i < n; i++)
	{
		keyA[i] = bodyKey(contacts[i].m_bodyAPtrAndSignBit);
		keyB[i] = bodyKey(contacts[i].m_bodyBPtrAndSignBit);
	}
	const auto countingSort = [&](const int* key, const int* in, int* out) {
		std::memset(count, 0, (size_t)(buckets + 1) * sizeof(int));
		for (int i = 0; i < n; i++)
			count[key[i] + 1]++;
		for (int b = 0; b < buckets; b++)
			count[b + 1] += count[b];
		for (int j = 0; j < n; j++)
		{
			const int i = in ? in[j] : j;
			out[count[key[i]]++] = i;
		}
	};
	countingSort(keyB, nullptr, order0);
	countingSort(keyA, order0, order1);
	if (children)
	{
		const auto childLess = [contacts](int x, int y) {
			const unsigned ax = (unsigned)contacts[x].m_childIndexA, ay = (unsigned)contacts[y].m_childIndexA;
			return ax < ay || (ax == ay && (unsigned)contacts[x].m_childIndexB < (unsigned)contacts[y].m_childIndexB);
		};
		for (int s = 0; s < n;)
		{
			int e = s + 1;
			while (e < n && keyA[order1[e]] == keyA[order1[s]] && keyB[order1[e]] == keyB[order1[s]])
				e++;
			for (int j = s + 1; j < e; j++)
			{
				const int x = order1[j];
				int k = j;
				while (k > s && childLess(x, order1[k - 1]))
				{
					order1[k] = order1[k - 1];
					k--;
				}
				order1[k] = x;
			}
			s = e;
		}
	}
	if ((size_t)n > copy.capacity())
		copy.reserve(std::max((size_t)n, 2 * copy.capacity()));
	copy.resizeNoInit((size_t)n);
	NativeGather g{contacts, copy.data(), order1, n};
	const size_t chunks = (size_t)(n + kGatherChunk - 1) / kGatherChunk;
	mmp_cpu::parallelFor(chunks, [](void* context, size_t chunk) {
		const NativeGather& g = *static_cast<const NativeGather*>(context);
		const int last = std::min(g.n, ((int)chunk + 1) * kGatherChunk);
		for (int k = (int)chunk * kGatherChunk; k < last; k++)
			g.copy[k] = g.contacts[g.order[k]];
	}, &g);
	mmp_cpu::parallelFor(chunks, [](void* context, size_t chunk) {
		const NativeGather& g = *static_cast<const NativeGather*>(context);
		const int first = (int)chunk * kGatherChunk, last = std::min(g.n, first + kGatherChunk);
		std::memcpy(static_cast<void*>(g.contacts + first), g.copy + first, (size_t)(last - first) * sizeof(b4_cuContact4Data));
	}, &g);
}

bool contactsInDeterminismOrder(b4_cuContact4Data* contacts, int n, int numBodies, bool children,
								b4_Array<b4_cuInt2>& bodies)
{
	DeterminismOrder d;
	d.contacts = contacts;
	d.n = n;
	d.numBodies = numBodies;
	d.children = children;
	bodies.resize((size_t)std::max(n, 1));
	d.bodies = bodies.data();
	mmp_cpu::parallelFor((size_t)(n + kOrderChunk - 1) / kOrderChunk, checkDeterminismOrder, &d);
	return !d.unsorted.load();
}
}  // namespace
#endif

///	Reorders the contacts so the solve order does not depend on the order the
///	narrowphase happened to emit them in.
///
///	With gNumContacts (the count on the device, at most numContacts) the launches
///	cover numContacts, a capacity, and the sorts the count, so nothing depends on
///	the count on the host (see b4_RadixSort32CUDA's execute with a device count).
///	Without, everything is sized by numContacts.
void b4_GpuPgsContactSolverCUDA::sortContactsForDeterminism(int numBodies, b4_RigidBodyData* bodyBuf,
														   b4_InertiaData* inertiaBuf, int numContacts,
														   b4_Contact4* contactBuf, const int* gNumContacts)
{
	m_data->m_bodyBufferGPU->setFromDeviceBuffer(bodyBuf, numBodies);
	m_data->m_inertiaBufferGPU->setFromDeviceBuffer(inertiaBuf, numBodies);
	m_data->m_pBufContactOutGPU->setFromDeviceBuffer(contactBuf, numContacts);

	//	optionalSortContactsDeterminism: sort the contacts so the solve order does
	//	not depend on the order the narrowphase happened to emit them in.
	if (numContacts && m_data->m_sortContactsForDeterminism)
	{
		B4_PROFILE("GPU Sort contact constraints (determinism)");
#ifdef B4_CPU
		//	The CPU backend: contacts in order already - as its narrowphase writes them, in the order of its broadphase's
		//	sorted pairs - stay as they are (the sorts are stable, so they would anyway).
		//	(and their bodies, for colouring them, while they are at hand)
		b4_cuContact4Data* in = reinterpret_cast<b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer());
		const int count = gNumContacts ? std::min(*gNumContacts, numContacts) : numContacts;
		m_data->m_contactBodiesOf = nullptr;
		//	(or as the CPU narrowphase reports them: in order, stamped, their bodies at hand)
		if (m_data->m_writtenContacts == in && m_data->m_writtenCount == count && m_data->m_writtenBodies)
		{
			m_data->m_contactBodiesOf = in;
			m_data->m_contactBodiesCount = count;
			m_data->m_contactBodiesData = m_data->m_writtenBodies;
			m_data->m_writtenContacts = nullptr;
			return;
		}
		m_data->m_writtenContacts = nullptr;
		if (contactsInDeterminismOrder(in, count, numBodies, m_data->m_contactsHaveChildIndices, m_data->m_contactBodies))
		{
			m_data->m_contactBodiesOf = in;
			m_data->m_contactBodiesCount = count;
			m_data->m_contactBodiesData = m_data->m_contactBodies.data();
			return;
		}
		//	(natively: B4_CPU_NATIVE_DETERMINISM_SORT=0 for the radix sorts below, as kernels)
		static const bool nativeSort =
			!getenv("B4_CPU_NATIVE_DETERMINISM_SORT") || atoi(getenv("B4_CPU_NATIVE_DETERMINISM_SORT")) != 0;
		if (nativeSort)
		{
			sortContactsNative(in, count, numBodies, m_data->m_contactsHaveChildIndices, m_data->m_nativeSortInts,
							   m_data->m_nativeSortCopy);
			return;
		}
#endif
		//	(its buffers sized first, so that none grows - and moves - after the sort used it: a no-op when the
		//	caller reserved, as the pipeline does)
		reserveForContacts(numContacts, numBodies);
		const int* gCount = gNumContacts;

		m_data->m_pBufContactOutGPUCopy->resize(numContacts);
		//	The sort key is a body index, and a static body's is negative, i.e.
		//	0xffffffff as unsigned, the same as the padding of the sorts with a count
		//	on the device: the padding comes after the real entries, and the sort is
		//	stable, so it stays after them.
		m_data->m_contactKeyValues->resize(gCount ? B4_NEXTMULTIPLEOF(numContacts, b4_RadixSort32CUDA::DATA_ALIGNMENT)
												  : numContacts);

		b4_cuContact4Data* copy = reinterpret_cast<b4_cuContact4Data*>(m_data->m_pBufContactOutGPUCopy->getDeviceBuffer());
		b4_cuContact4Data* contacts = reinterpret_cast<b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer());
		b4_cuInt2* keyValues = reinterpret_cast<b4_cuInt2*>(m_data->m_contactKeyValues->getDeviceBuffer());
		const int contactBlocks = b4_PgsBlocks(numContacts);
		b4_cuInt4 cdata;
		cdata.x = numContacts;
		cdata.y = 0;
		cdata.z = 0;
		cdata.w = 0;
		if (gCount)
			b4_cuda::CopyConstraintKernel(contactBlocks, B4_PGS_WG_SIZE, contacts, copy, cdata, m_data->m_stream, gCount);
		else
			m_data->m_pBufContactOutGPU->copyToDevice(m_data->m_pBufContactOutGPUCopy->getDeviceBuffer(), numContacts, 0, 0);
		const auto sort = [&](int bits) {
			if (gCount)
				m_data->m_solverGPU->m_sort32->execute(*m_data->m_contactKeyValues, gCount, bits);
			else
				m_data->m_solverGPU->m_sort32->execute(*m_data->m_contactKeyValues, bits);
		};

		//	Stable sorts by (bodyA, bodyB, childA, childB), the raw fields as unsigned,
		//	least significant first.
		const bool children = m_data->m_contactsHaveChildIndices;
		int bodyBits = 1;
		while (bodyBits < 32 && (1ll << bodyBits) < 2ll * numBodies)
			++bodyBits;
		//	By CUB's radix sort (onesweep, 8 bits a pass) on 64-bit keys: the same order in two sorts instead of up to
		//	four (B4_DETERMINISM_CUB=0: b4_RadixSort32CUDA's 4-bit passes, 28 of them with children and 360,000 bodies).
		static const bool cubSort = !getenv("B4_DETERMINISM_CUB") || atoi(getenv("B4_DETERMINISM_CUB")) != 0;
		if (cubSort)
		{
			b4_GpuBatchingPgsSolverInternalDataCUDA& d = *m_data;
			d.m_determinismKeys0.resize(numContacts, false);
			d.m_determinismKeys1.resize(numContacts, false);
			d.m_determinismValues0.resize(numContacts, false);
			d.m_determinismValues1.resize(numContacts, false);
			unsigned long long* const keys[2] = {d.m_determinismKeys0.getDeviceBuffer(), d.m_determinismKeys1.getDeviceBuffer()};
			int* const values[2] = {d.m_determinismValues0.getDeviceBuffer(), d.m_determinismValues1.getDeviceBuffer()};
			const size_t tempBytes = b4_cuda::DeterminismSortCub(copy, keys, values, numContacts, numBodies, bodyBits,
																  children, nullptr, 0, d.m_stream, gCount);
			d.m_determinismTemp.resize(tempBytes, false);
			b4_cuda::DeterminismSortCub(copy, keys, values, numContacts, numBodies, bodyBits, children,
										 d.m_determinismTemp.getDeviceBuffer(), tempBytes, d.m_stream, gCount);
			B4_PROFILE("gpu reorderContactKernel (determinism)");
			b4_cuda::ReorderContacts(copy, contacts, values[1], numContacts, d.m_stream, gCount);
			return;
		}
		if (children)
		{
			b4_cuda::SetDeterminismSortDataChildShapeB(contactBlocks, B4_PGS_WG_SIZE, copy, keyValues, numContacts, m_data->m_stream, gCount);
			sort(32);

			b4_cuda::SetDeterminismSortDataChildShapeA(contactBlocks, B4_PGS_WG_SIZE, copy, keyValues, numContacts, m_data->m_stream, gCount);
			sort(32);
		}
		//	(Without compound shapes every child index is -1: those sorts would sort a
		//	constant key.) The body fields' keys, in their order, need fewer bits (see
		//	SetDeterminismSortDataBodies): both in one key, if they fit, and sorts of
		//	whole bytes.
		const auto bytes = [](int bits) { return std::min(32, (bits + 7) / 8 * 8); };
		if (2 * bodyBits <= 32)
		{
			b4_cuda::SetDeterminismSortDataBodies(contactBlocks, B4_PGS_WG_SIZE, copy, keyValues, numContacts, numBodies,
												   true, true, bodyBits, !children, m_data->m_stream, gCount);
			sort(bytes(2 * bodyBits));
		}
		else
		{
			b4_cuda::SetDeterminismSortDataBodies(contactBlocks, B4_PGS_WG_SIZE, copy, keyValues, numContacts, numBodies,
												   true, false, 0, !children, m_data->m_stream, gCount);
			sort(bytes(bodyBits));
			b4_cuda::SetDeterminismSortDataBodies(contactBlocks, B4_PGS_WG_SIZE, copy, keyValues, numContacts, numBodies,
												   false, true, 0, false, m_data->m_stream, gCount);
			sort(bytes(bodyBits));
		}

		{
			B4_PROFILE("gpu reorderContactKernel (determinism)");
			b4_cuda::ReorderContactKernel(contactBlocks, B4_PGS_WG_SIZE, copy, contacts, keyValues, cdata,
										   m_data->m_stream, gCount);
		}
	}

}

#ifdef B4_CPU
namespace
{
//	The manifolds in colours, as Box3D's constraint graph (src/constraint_graph.c): no two manifolds of a colour share a
//	dynamic body, so a colour is solved in parallel. A manifold of two dynamic bodies takes the first of
//	kDynamicColours colours that has neither; one against a static body the last colour, counting down, that does not
//	have its dynamic body (so those fill the colours the others leave); what finds none goes to the overflow, solved
//	in order. Every step, over the determinism-sorted contacts, so they get the same colours every run. On the CPU
//	backend this replaces the cells - the sort by cell, the bound search and the batching - which keep thousands of
//	GPU threads busy but are mostly empty cells and waiting lanes on a few CPU threads.
const int kColours = 24, kOverflow = kColours - 1, kDynamicColours = kColours - 4;
const int kColourChunk = 2048;

void colourContacts(const b4_cuInt2* fields, int n, int numBodies, int staticIdx, b4_Array<uint32_t>& bodies,
					b4_Array<unsigned char>& colourOf, b4_Array<int>& offsets, b4_Array<int>& order)
{
	static_assert(kColours <= 32, "a colour a bit of a body's mask");
	//	per body the colours it has
	bodies.assign((size_t)numBodies, 0u);
	colourOf.resize((size_t)n);
	const uint32_t dynamicColours = (1u << kDynamicColours) - 1;
	const uint32_t staticColours = ((1u << kOverflow) - 1) & ~1u;  //	1 .. kOverflow - 1
	//	(per chunk of contacts, its count of each colour, for copying the chunks in parallel)
	const int chunks = (n + kColourChunk - 1) / kColourChunk;
	b4_Array<int> chunkCounts((size_t)chunks * kColours, 0);
	for (int i = 0; i < n; i++)
	{
		const int aS = fields[i].x, bS = fields[i].y;
		const int a = std::abs(aS), b = std::abs(bS);
		const bool aStatic = aS < 0 || aS == staticIdx, bStatic = bS < 0 || bS == staticIdx;
		int colour = kOverflow;
		if (!aStatic && !bStatic)
		{
			//	the first colour neither has
			const uint32_t free = ~(bodies[(size_t)a] | bodies[(size_t)b]) & dynamicColours;
			if (free)
			{
				colour = b4_Ctz32(free);
				bodies[(size_t)a] |= 1u << colour;
				bodies[(size_t)b] |= 1u << colour;
			}
		}
		else if (!aStatic || !bStatic)
		{
			//	the last colour (counting down from kOverflow - 1 to 1) the dynamic body does not have
			const int d = aStatic ? b : a;
			const uint32_t free = ~bodies[(size_t)d] & staticColours;
			if (free)
			{
				colour = 31 - b4_Clz32(free);
				bodies[(size_t)d] |= 1u << colour;
			}
		}
		colourOf[(size_t)i] = (unsigned char)colour;
		chunkCounts[(size_t)(i / kColourChunk) * kColours + colour]++;
	}
	offsets.assign(kColours + 1, 0);
	b4_Array<int>& cursors = chunkCounts;  //	(becomes each chunk's first place in each colour)
	for (int c = 0; c < kColours; c++)
	{
		int at = offsets[(size_t)c];
		for (int k = 0; k < chunks; k++)
		{
			const int count = cursors[(size_t)k * kColours + c];
			cursors[(size_t)k * kColours + c] = at;
			at += count;
		}
		offsets[(size_t)c + 1] = at;
	}
	order.resize((size_t)std::max(n, 1));
	struct Order
	{
		int n;
		const unsigned char* colourOf;
		const int* cursors;
		int* order;
	} o{n, colourOf.data(), cursors.data(), order.data()};
	mmp_cpu::parallelFor((size_t)chunks, [](void* context, size_t chunk) {
		const Order& o = *static_cast<const Order*>(context);
		int cursor[kColours];
		for (int k = 0; k < kColours; k++)
			cursor[k] = o.cursors[chunk * kColours + (size_t)k];
		const int last = std::min(o.n, ((int)chunk + 1) * kColourChunk);
		for (int i = (int)chunk * kColourChunk; i < last; i++)
			o.order[cursor[o.colourOf[i]]++] = i;
	}, &o);
}

//	The contacts in colour order, for the kernels: out[k] = in[order[k]].
void gatherColoured(const b4_cuContact4Data* in, b4_cuContact4Data* out, const b4_Array<int>& order, int n)
{
	struct Gather
	{
		const b4_cuContact4Data* in;
		b4_cuContact4Data* out;
		const int* order;
		int n;
	} g{in, out, order.data(), n};
	mmp_cpu::parallelFor((size_t)(n + kColourChunk - 1) / kColourChunk, [](void* context, size_t chunk) {
		const Gather& g = *static_cast<const Gather*>(context);
		const int last = std::min(g.n, ((int)chunk + 1) * kColourChunk);
		for (int k = (int)chunk * kColourChunk; k < last; k++)
			g.out[k] = g.in[g.order[k]];
	}, &g);
}
}  // namespace
#endif

///	Sorts, reorders and batches the contacts, leaving them ready to solve. Split
///	out of solveContacts so a caller can drive the stages separately - see
///	b4_GpuRigidBodyPipelineCUDA's stage API.
bool b4_GpuPgsContactSolverCUDA::robotsOnly() const
{
	return m_options.manifoldModel && m_articulations && !m_articulations->empty() &&
		   m_articulations->onlyLinksAreDynamic() &&
		   m_articulations->getColouring() != b4_GpuArticulationsCUDA::COLOURING_CELLS;
}

void b4_GpuPgsContactSolverCUDA::prepareContacts(int numBodies, b4_RigidBodyData* bodyBuf, b4_InertiaData* inertiaBuf,
												int numContacts, b4_Contact4* contactBuf, const b4_Config& config,
												int static0Index, const int* gNumContacts, const int* collidableFlags)
{
	(void)config;
	B4_PROFILE("prepareContacts");
	if (m_numGroups && !m_options.manifoldModel)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "Independent solver groups require PGS manifold contacts");
		return;
	}

	//	Manifold reduction: the solver takes a pair's manifolds reduced to one per normal direction; the narrowphase's
	//	contacts stay as they are. (The contacts are sorted by body pair, and numContacts is a capacity, or with a
	//	count from the host the count, which then goes to the device first: the reduced count is the device's.)
	if (m_options.manifoldModel && m_options.maxManifoldsPerPair > 0 && numContacts > 0 &&
		m_data->m_sortContactsForDeterminism && !robotsOnly())
	{
		B4_PROFILE("reduce manifolds");
		const int cap = numContacts;
		m_data->m_reduceOut.resize(cap, false);
		m_data->m_reduceScratch.resize(cap, false);
		m_data->m_reduceInts.resize(4 * cap + 3, false);
		int* ints = m_data->m_reduceInts.getDeviceBuffer();
		if (!gNumContacts)
		{
			gNumContacts = ints + 4 * cap + 2;
			b4_cuda::pgsmanifold::setCount(ints + 4 * cap + 2, numContacts, m_data->m_stream);
		}
		b4_cuContact4Data* scratch = reinterpret_cast<b4_cuContact4Data*>(m_data->m_reduceScratch.getDeviceBuffer());
		b4_cuContact4Data* out = reinterpret_cast<b4_cuContact4Data*>(m_data->m_reduceOut.getDeviceBuffer());
		const auto reduce = [&](void* temp, size_t bytes) {
			return b4_cuda::pgsmanifold::reduceManifolds(
				cap, reinterpret_cast<const b4_cuContact4Data*>(contactBuf), gNumContacts,
				reinterpret_cast<const b4_cuRigidBodyData*>(bodyBuf), collidableFlags, m_options.maxManifoldsPerPair,
				m_options.reductionCells, m_timeStep, ints,
				ints + cap, ints + 2 * cap, ints + 3 * cap, ints + 4 * cap, scratch, out, ints + 4 * cap + 1, temp, bytes,
				m_data->m_stream);
		};
		const size_t bytes = reduce(nullptr, 0);
		m_data->m_reduceTemp.resize((int)std::max<size_t>(bytes, 1), false);
		reduce(m_data->m_reduceTemp.getDeviceBuffer(), bytes);
		contactBuf = m_data->m_reduceOut.getDeviceBuffer();
		gNumContacts = ints + 4 * cap + 1;
	}

	//	Contact-indexed launches cover this many contacts. With gNumContacts the
	//	width comes from the reserved capacity (or numContacts, if that is a
	//	capacity already), so the grids stay identical from step to step and each
	//	thread compares its own index against the count in device memory - which is
	//	what lets the whole region be captured into a CUDA graph once and replayed.
	//	Without it, everything is sized exactly as before.
	const int launchContacts = (gNumContacts && m_data->m_reservedContacts > 0 && !m_contactsAreCapacity)
								   ? m_data->m_reservedContacts
								   : numContacts;
	m_data->m_bodyBufferGPU->setFromDeviceBuffer(bodyBuf, numBodies);
	m_data->m_inertiaBufferGPU->setFromDeviceBuffer(inertiaBuf, numBodies);
	m_data->m_pBufContactOutGPU->setFromDeviceBuffer(contactBuf, numContacts);

	int nContactOut = (int)m_data->m_pBufContactOutGPU->size();
	m_data->m_coloured = false;
	m_data->m_gpuColoured = false;

	//	The manifold model caches each manifold at its position in the determinism-sorted order. (The CPU backend's
	//	check that the contacts are in that order already stamped them.)
	bool stamped = false;
#ifdef B4_CPU
	stamped = m_data->m_contactBodiesOf ==
				  reinterpret_cast<const b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()) &&
			  m_data->m_contactBodiesCount == (gNumContacts ? std::min(*gNumContacts, nContactOut) : nContactOut);
#endif
	if (m_options.manifoldModel && m_data->m_sortContactsForDeterminism && nContactOut > 0 && !stamped)
		b4_cuda::pgsmanifold::stampSlots(
			nContactOut, reinterpret_cast<b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()),
			m_data->m_stream, gNumContacts);

	float dt = 1.f / 60.f;
	b4_ConstraintCfgCUDA csCfg(dt);
	csCfg.m_enableParallelSolve = true;
	csCfg.m_batchCellSize = m_data->m_batchCellSize;
	csCfg.m_staticIdx = static0Index;

	b4_CudaArray<b4_RigidBodyData>* bodies = m_data->m_bodyBufferGPU;
	int nContacts = nContactOut;

	int maxNumBatches = 0;

	//	When every dynamic body is a robot link, the manifolds are all the robots' and nothing solves them by
	//	cells (no rigid passes, robots coloured by robot): the manifold model takes them as they are, in the
	//	determinism-sorted order (each robot's by body), instead of sorted into cells and batched for passes
	//	that do not run. B4_ROBOT_BATCHING=1 batches them anyway.
	static const bool batchRobots = getenv("B4_ROBOT_BATCHING") && atoi(getenv("B4_ROBOT_BATCHING")) != 0;
	if (!batchRobots && robotsOnly() && nContacts > 0)
	{
		B4_PROFILE("robot contacts, unbatched");
		m_data->m_solverGPU->m_contactBuffer2->resize(nContacts);
		b4_cuInt4 cdata;
		cdata.x = nContacts;
		cdata.y = cdata.z = cdata.w = 0;
		b4_cuda::CopyConstraintKernel(b4_PgsBlocks(launchContacts), B4_PGS_WG_SIZE,
									   reinterpret_cast<b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()),
									   reinterpret_cast<b4_cuContact4Data*>(
										   m_data->m_solverGPU->m_contactBuffer2->getDeviceBuffer()),
									   cdata, m_data->m_stream, gNumContacts);
	}
#ifdef B4_CPU
	//	The CPU backend colours the manifolds instead (B4_COLOUR_CONTACTS=0: by cells, as on a GPU).
	else if (m_options.manifoldModel && nContacts > 0 &&
			 (!getenv("B4_COLOUR_CONTACTS") || atoi(getenv("B4_COLOUR_CONTACTS")) != 0))
	{
		B4_PROFILE("colour contacts");
		//	(the count on the device is host memory on the CPU backend)
		const int count = gNumContacts ? std::min(*gNumContacts, nContacts) : nContacts;
		const b4_cuContact4Data* in = reinterpret_cast<const b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer());
		if (m_data->m_contactBodiesOf != in || m_data->m_contactBodiesCount != count)
		{
			//	(the bodies, unless the determinism sort's check found them just now)
			m_data->m_contactBodies.resize((size_t)std::max(count, 1));
			for (int i = 0; i < count; i++)
				m_data->m_contactBodies[(size_t)i] = b4_cuMakeInt2(in[i].m_bodyAPtrAndSignBit, in[i].m_bodyBPtrAndSignBit);
			m_data->m_contactBodiesData = m_data->m_contactBodies.data();
		}
		m_data->m_contactBodiesOf = nullptr;
		colourContacts(m_data->m_contactBodiesData, count, numBodies, static0Index, m_data->m_colourBodies,
					   m_data->m_contactColour, m_data->m_colourOffsets, m_data->m_colourOrder);
		m_data->m_coloured = true;
		m_data->m_colouredCopy = false;
	}
#else
	//	Opt-in via B4_GPU_COLOUR_CONTACTS=1: global GPU graph colouring uses up to 16 colours +
	//	a serial overflow pass, which incurs more kernel launches and overflow risk than 4/8-colour
	//	spatial cell batching on dense terrain meshes.
	else if (m_options.manifoldModel && !m_numGroups && !m_articulations && nContacts > 0 && numBodies > 0 &&
			 (getenv("B4_GPU_COLOUR_CONTACTS") && atoi(getenv("B4_GPU_COLOUR_CONTACTS")) != 0))
	{
		B4_PROFILE("gpu colour contacts");
		m_data->m_gpuColourCounts.poll([this](const b4_GpuBatchingPgsSolverInternalDataCUDA::GpuColourStats& st) {
			if (st.maxUsed > m_data->m_gpuActiveColours)
				m_data->m_gpuActiveColours = std::min(b4_cuda::pgsmanifold::kGpuMaxColours, st.maxUsed + 1);
		});
		const int numColours = m_data->m_gpuActiveColours;
		m_data->m_solverGPU->m_contactBuffer2->resize(nContacts);
		if ((int)m_data->m_gpuColourWinner.size() < numBodies)
			m_data->m_gpuColourWinner.resize(numBodies, false);
		if ((int)m_data->m_gpuColourKeys0.size() < nContacts)
		{
			m_data->m_gpuColourKeys0.resize(nContacts, false);
			m_data->m_gpuColourKeys1.resize(nContacts, false);
			m_data->m_gpuColourVals0.resize(nContacts, false);
			m_data->m_gpuColourVals1.resize(nContacts, false);
		}
		if ((int)m_data->m_gpuColourOffsets.size() < b4_cuda::pgsmanifold::kGpuMaxColours + 2)
			m_data->m_gpuColourOffsets.resize(b4_cuda::pgsmanifold::kGpuMaxColours + 2, false);
		if ((int)m_data->m_gpuColourMaxUsed.size() < 1)
			m_data->m_gpuColourMaxUsed.resize(1, false);
		const size_t need = b4_cuda::pgsmanifold::colourContactsGpu(
			nContacts,
			reinterpret_cast<const b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()),
			reinterpret_cast<b4_cuContact4Data*>(m_data->m_solverGPU->m_contactBuffer2->getDeviceBuffer()),
			gNumContacts, numBodies, static0Index, numColours,
			m_data->m_gpuColourWinner.getDeviceBuffer(),
			m_data->m_gpuColourKeys0.getDeviceBuffer(), m_data->m_gpuColourKeys1.getDeviceBuffer(),
			m_data->m_gpuColourVals0.getDeviceBuffer(), m_data->m_gpuColourVals1.getDeviceBuffer(),
			m_data->m_gpuColourOffsets.getDeviceBuffer(), m_data->m_gpuColourMaxUsed.getDeviceBuffer(),
			nullptr, 0, m_data->m_stream);
		if (m_data->m_gpuColourTemp.size() < need)
			m_data->m_gpuColourTemp.resize(need, false);
		b4_cuda::pgsmanifold::colourContactsGpu(
			nContacts,
			reinterpret_cast<const b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()),
			reinterpret_cast<b4_cuContact4Data*>(m_data->m_solverGPU->m_contactBuffer2->getDeviceBuffer()),
			gNumContacts, numBodies, static0Index, numColours,
			m_data->m_gpuColourWinner.getDeviceBuffer(),
			m_data->m_gpuColourKeys0.getDeviceBuffer(), m_data->m_gpuColourKeys1.getDeviceBuffer(),
			m_data->m_gpuColourVals0.getDeviceBuffer(), m_data->m_gpuColourVals1.getDeviceBuffer(),
			m_data->m_gpuColourOffsets.getDeviceBuffer(), m_data->m_gpuColourMaxUsed.getDeviceBuffer(),
			m_data->m_gpuColourTemp.getDeviceBuffer(), m_data->m_gpuColourTemp.size(), m_data->m_stream);
		m_data->m_gpuColourCounts.issue(
			m_data->m_stream,
			{{m_data->m_gpuColourMaxUsed.getDeviceBuffer(), 0,
			  (int)offsetof(b4_GpuBatchingPgsSolverInternalDataCUDA::GpuColourStats, maxUsed), (int)sizeof(int)}});
		m_data->m_gpuColoured = true;
	}
#endif
	else
	{
		m_data->m_solverGPU->m_contactBuffer2->resize(nContacts);

		B4_PROFILE("batching");

		const int sortAlignment = 512;  // todo. get this out of sort
		int sortSize = B4_NEXTMULTIPLEOF(launchContacts, sortAlignment);

		{  //	2. set cell idx
			B4_PROFILE("GPU set cell idx");
			b4_Assert(sortSize % 64 == 0);

			b4_cuInt4 nSplit = getGridDimensions();

			//	Sized to the launch width so the sort, and the padding the kernel
			//	writes past the real count, are the same size every step.
			m_data->m_solverGPU->m_sortDataBuffer->resize(sortSize);

			b4_cuda::SetSortDataKernel(sortSize / B4_PGS_WG_SIZE, B4_PGS_WG_SIZE,
									  reinterpret_cast<b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()),
									  reinterpret_cast<b4_cuda::Body*>(bodies->getDeviceBuffer()),
									  reinterpret_cast<b4_cuInt2*>(m_data->m_solverGPU->m_sortDataBuffer->getDeviceBuffer()),
									  nContacts, 1.f / csCfg.m_batchCellSize, nSplit, csCfg.m_staticIdx, m_data->m_stream,
									  gNumContacts, m_bodyGroups, m_numGroups);
		}

		maxNumBatches = 250;
		m_data->m_solverGPU->sortAndBatch(m_data->m_pBufContactOutGPU, nContacts,
		                                csCfg.m_staticIdx, gNumContacts, launchContacts);
	}

	m_data->m_preparedContacts = nContacts;
	m_data->m_preparedNumContactsGpu = gNumContacts;
	m_data->m_preparedMaxNumBatches = maxNumBatches;
	m_data->m_preparedStaticIdx = static0Index;
}

///	Converts the batched contacts into constraints and runs the solver iterations.
///	prepareContacts() must have been called for this step.
void b4_GpuPgsContactSolverCUDA::solvePreparedContacts(int substep)
{
	B4_PROFILE("solvePreparedContacts");

	const int nContacts = m_data->m_preparedContacts;
	const int substeps = std::max(m_options.substeps, 1);
	const float h = m_timeStep / substeps;

	b4_ConstraintCfgCUDA csCfg(substeps > 1 ? h : 1.f / 60.f);
	csCfg.m_enableParallelSolve = true;
	csCfg.m_batchCellSize = m_data->m_batchCellSize;
	csCfg.m_staticIdx = m_data->m_preparedStaticIdx;

	if (nContacts && substep == 0)
	{
		B4_PROFILE("gpu convertToConstraints");
		b4_ReserveKeepingSize(*m_data->m_contactCGPU,
							   std::max(nContacts, m_data->m_preparedNumContactsGpu ? m_data->m_reservedContacts : 0));
		m_data->m_solverGPU->convertToConstraints(m_data->m_bodyBufferGPU, m_data->m_inertiaBufferGPU,
												  m_data->m_solverGPU->m_contactBuffer2, m_data->m_contactCGPU, 0,
												  nContacts, (b4_SolverBaseCUDA::ConstraintCfg&)csCfg,
												  m_data->m_preparedNumContactsGpu,
												  m_data->m_preparedNumContactsGpu ? m_data->m_reservedContacts : 0);
	}

	//	Optional sequential-impulse features. Everything below is skipped with the default options.
	const bool split = m_options.splitImpulse && nContacts > 0;
	const bool warm = m_options.warmStarting;
	const int numBodies = (int)m_data->m_bodyBufferGPU->size();
	const int* gNumContacts = m_data->m_preparedNumContactsGpu;
	const int launchContacts = (gNumContacts && m_data->m_reservedContacts > 0 && !m_contactsAreCapacity)
								   ? m_data->m_reservedContacts
								   : nContacts;
	const int capacity = std::max(launchContacts, nContacts);
	b4_cuda::PgsSiParams si;
	si.dt = h;
	si.invDt = 1.f / h;
	si.baumgarte = m_options.baumgarte;
	si.slop = m_options.slop;
	si.maxCorrection = m_options.maxCorrection;
	si.warmTolerance2 = m_options.warmStartTolerance * m_options.warmStartTolerance;

	b4_cuda::Body* bodies = reinterpret_cast<b4_cuda::Body*>(m_data->m_bodyBufferGPU->getDeviceBuffer());
	b4_cuda::Shape* shapes = reinterpret_cast<b4_cuda::Shape*>(m_data->m_inertiaBufferGPU->getDeviceBuffer());
	b4_cuda::Constraint4* constraints =
		reinterpret_cast<b4_cuda::Constraint4*>(m_data->m_contactCGPU->getDeviceBuffer());
	const b4_cuContact4Data* batched =
		reinterpret_cast<const b4_cuContact4Data*>(m_data->m_solverGPU->m_contactBuffer2->getDeviceBuffer());
	int* cellCounts = (int*)m_data->m_solverGPU->m_numConstraints->getDeviceBuffer();
	int* cellOffsets = (int*)m_data->m_solverGPU->m_offsets->getDeviceBuffer();
	int* batchSizes = m_data->m_solverGPU->m_batchSizes.getDeviceBuffer();
	const b4_cuInt4 nSplit = getGridDimensions();
	const int cellBlocks = m_data->m_solverGPU->getNumCells() / B4_SOLVER_N_BATCHES;
	b4_cuda::PgsExtra* extras = nullptr;
	b4_cuda::PgsPseudoVelocity* pseudo = nullptr;

	const b4_cuRigidBodyData_t* rawBodies =
		reinterpret_cast<const b4_cuRigidBodyData_t*>(m_data->m_bodyBufferGPU->getDeviceBuffer());
	if (split)
	{
		m_data->m_extras.resize((size_t)capacity * sizeof(b4_cuda::PgsExtra), false);
		m_data->m_pseudo.resize((size_t)std::max(numBodies, 1) * sizeof(b4_cuda::PgsPseudoVelocity), false);
		extras = reinterpret_cast<b4_cuda::PgsExtra*>(m_data->m_extras.getDeviceBuffer());
		pseudo = reinterpret_cast<b4_cuda::PgsPseudoVelocity*>(m_data->m_pseudo.getDeviceBuffer());
		B4_CUDA_CHECK(cudaMemsetAsync(pseudo, 0, (size_t)numBodies * sizeof(b4_cuda::PgsPseudoVelocity),
									   m_data->m_stream));
	}
	if (substep == 0)
	{
		if (split)
			b4_cuda::PgsPrepareSplit(launchContacts, nContacts, gNumContacts, batched, constraints, extras, si,
									  m_data->m_stream);
		if (warm && nContacts > 0 && m_data->m_numWarm > 0)
		{
			b4_cuda::PgsWarmLookup(launchContacts, nContacts, gNumContacts, batched, constraints,
									reinterpret_cast<const b4_cuda::PgsWarmEntry*>(m_data->m_warmCache.getDeviceBuffer()),
									m_data->m_warmTable.getDeviceBuffer(), m_data->m_warmMask, si, m_data->m_stream);
			for (int ib = 0; ib < B4_SOLVER_N_BATCHES; ib++)
				b4_cuda::PgsWarmStartApply(cellBlocks, bodies, shapes, constraints, cellCounts, cellOffsets, batchSizes,
											ib, nSplit, m_data->m_stream);
		}
		if (substeps > 1 && nContacts > 0)
		{
			m_data->m_start.resize((size_t)std::max(numBodies, 1) * sizeof(b4_cuda::PgsStartBody), false);
			m_data->m_sub.resize((size_t)capacity * sizeof(b4_cuda::PgsSubData), false);
			b4_cuda::PgsSaveStart(numBodies, rawBodies,
								   reinterpret_cast<b4_cuda::PgsStartBody*>(m_data->m_start.getDeviceBuffer()),
								   m_data->m_stream);
			b4_cuda::PgsSaveSub(launchContacts, nContacts, gNumContacts, batched, constraints, rawBodies,
								 reinterpret_cast<b4_cuda::PgsSubData*>(m_data->m_sub.getDeviceBuffer()),
								 m_data->m_stream);
		}
	}
	else if (nContacts > 0)
	{
		//	Later sub-steps: the constraints follow the bodies, and last sub-step's accumulated impulses are
		//	the warm start (or are dropped, without warm starting).
		b4_cuda::PgsSubParams sp;
		sp.invDt = si.invDt;
		sp.baumgarte = si.baumgarte;
		sp.slop = si.slop;
		sp.maxCorrection = si.maxCorrection;
		sp.drift = 0.005f;
		sp.coeff = 0.2f;
		sp.split = split ? 1 : 0;
		sp.warm = warm ? 1 : 0;
		b4_cuda::PgsUpdateSub(launchContacts, nContacts, gNumContacts, constraints, extras,
							   reinterpret_cast<const b4_cuda::PgsSubData*>(m_data->m_sub.getDeviceBuffer()),
							   reinterpret_cast<const b4_cuda::PgsStartBody*>(m_data->m_start.getDeviceBuffer()),
							   rawBodies, sp, m_data->m_stream);
		if (warm)
			for (int ib = 0; ib < B4_SOLVER_N_BATCHES; ib++)
				b4_cuda::PgsWarmStartApply(cellBlocks, bodies, shapes, constraints, cellCounts, cellOffsets, batchSizes,
											ib, nSplit, m_data->m_stream);
	}

	{
		const int numIter = m_data->m_nIterations;

		B4_PROFILE("GPU solveContactConstraint");
		solveContactConstraint(m_data->m_bodyBufferGPU, m_data->m_inertiaBufferGPU, m_data->m_contactCGPU, 0,
							   nContacts, m_data->m_preparedMaxNumBatches, numIter, &m_data->m_batchSizes);
	}

	if (warm && substep == substeps - 1)
	{
		//	The accumulated impulses are final here; the pseudo sweeps below never touch them.
		if (nContacts > 0)
		{
			int tableSize = 16;
			while (tableSize < 2 * capacity)
				tableSize <<= 1;
			m_data->m_warmTable.resize((size_t)tableSize, false);
			m_data->m_warmCache.resize((size_t)capacity * sizeof(b4_cuda::PgsWarmEntry), false);
			B4_CUDA_CHECK(cudaMemsetAsync(m_data->m_warmTable.getDeviceBuffer(), 0xff, (size_t)tableSize * sizeof(int),
										   m_data->m_stream));
			b4_cuda::PgsStoreWarm(launchContacts, nContacts, gNumContacts, batched, constraints,
								   reinterpret_cast<b4_cuda::PgsWarmEntry*>(m_data->m_warmCache.getDeviceBuffer()),
								   m_data->m_warmTable.getDeviceBuffer(), tableSize - 1, m_data->m_stream);
			m_data->m_warmMask = tableSize - 1;
		}
		m_data->m_numWarm = nContacts;
	}

	if (split)
	{
		B4_PROFILE("GPU pseudo velocity sweeps");
		for (int iter = 0; iter < m_data->m_nIterations; iter++)
			for (int ib = 0; ib < B4_SOLVER_N_BATCHES; ib++)
				b4_cuda::PgsSolvePseudo(cellBlocks, bodies, shapes, constraints, extras, pseudo, cellCounts, cellOffsets,
										 batchSizes, ib, nSplit, m_data->m_stream);
		m_data->m_pseudoValid = true;
	}
}

namespace
{
const float kPi = 3.14159265359f;
const float kMaxRotation = 0.25f * kPi;  // per full step

//	A damped spring of `hertz` and damping ratio `zeta`, for sub-step h.
b4_cuda::pgsmanifold::Softness makeSoft(float hertz, float zeta, float h)
{
	b4_cuda::pgsmanifold::Softness s = {0.f, 0.f, 0.f, 0.f};
	if (hertz == 0.f)
		return s;
	float omega = 2.f * kPi * hertz;
	float a1 = 2.f * zeta + h * omega;
	float a2 = h * omega * a1;
	float a3 = 1.f / (1.f + a2);
	s.biasRate = omega / a1;
	s.massScale = a2 * a3;
	s.impulseScale = a3;
	return s;
}

template <class T>
T* growBytes(b4_CudaArray<unsigned char>& bytes, int count)
{
	bytes.resize((size_t)count * sizeof(T), false);
	return reinterpret_cast<T*>(bytes.getDeviceBuffer());
}
}  // namespace

const b4_CudaGraphRegionCUDA& b4_GpuPgsContactSolverCUDA::jointIterationGraph() const
{
	return m_data->m_mJointIterationGraph;
}

const void* b4_GpuPgsContactSolverCUDA::getWarmContactsGpu() const
{
	return m_data->mWarm(m_data->m_mCurrentWarm).getDeviceBuffer();
}

const void* b4_GpuPgsContactSolverCUDA::getWarmImpulsesGpu() const
{
	return m_data->mImpulses(m_data->m_mCurrentWarm).getDeviceBuffer();
}

int b4_GpuPgsContactSolverCUDA::getNumWarm() const { return m_data->m_mNumWarm; }

void b4_GpuPgsContactSolverCUDA::advanceWarmBufferParity()
{
	m_data->m_mCurrentWarm = 1 - m_data->m_mCurrentWarm;
}

bool b4_GpuPgsContactSolverCUDA::isGpuColoured() const
{
	return m_data->m_gpuColoured;
}

void b4_GpuPgsContactSolverCUDA::clearBodyWarm(const int* bodyFlags, int numBodies)
{
	const int n = m_data->m_mNumWarm;
	if (n <= 0 || !bodyFlags || numBodies <= 0)
		return;
	const int* gCount = m_data->m_mNumWarmOnDevice ? m_data->m_mNumWarmGpu.getDeviceBuffer() : nullptr;
	b4_cuda::pgsmanifold::clearBodyWarm(
		n, gCount, reinterpret_cast<b4_cuda::pgsmanifold::WarmContact*>(m_data->mWarm(m_data->m_mCurrentWarm).getDeviceBuffer()),
		reinterpret_cast<b4_cuda::pgsmanifold::WarmImpulse*>(m_data->mImpulses(m_data->m_mCurrentWarm).getDeviceBuffer()),
		numBodies, bodyFlags, m_data->m_stream);
}

void b4_GpuPgsContactSolverCUDA::clearRobotWarm(const void* bodyLinks, int numBodies, int firstInstance, int numCopies,
												 const int* copyFlags)
{
	if (!bodyLinks || !copyFlags || numBodies <= 0)
		return;
	if ((int)m_data->m_clearBodyFlags.size() < numBodies)
		m_data->m_clearBodyFlags.resize(numBodies);   // (grows once; outside graph capture, like the other buffers)
	int* flags = m_data->m_clearBodyFlags.getDeviceBuffer();
	b4_cuda::pgsmanifold::robotFlagsToBodies(numBodies, static_cast<const b4_cuInt2*>(bodyLinks), firstInstance, numCopies,
											  copyFlags, flags, m_data->m_stream);
	clearBodyWarm(flags, numBodies);
}

const int* b4_GpuPgsContactSolverCUDA::getNumWarmGpu() const
{
	return m_data->m_mNumWarmOnDevice && m_data->m_mNumWarm > 0 ? m_data->m_mNumWarmGpu.getDeviceBuffer() : nullptr;
}

#ifdef B4_CPU
namespace
{
int recycledCpu(void* context, b4_cuContact4Data& contact, const b4_cuRigidBodyData* bodies, int* cursor)
{
	b4_GpuBatchingPgsSolverInternalDataCUDA& d = *static_cast<b4_GpuBatchingPgsSolverInternalDataCUDA*>(context);
	if (std::abs(contact.m_bodyAPtrAndSignBit) >= d.m_recycleBodies || std::abs(contact.m_bodyBPtrAndSignBit) >= d.m_recycleBodies)
		return 0;
	//	(the counts on the device are host memory on the CPU backend)
	const int numPrev = d.m_mNumWarmOnDevice ? std::min(*d.m_mNumWarmGpu.getDeviceBuffer(), d.m_mNumWarm) : d.m_mNumWarm;
	using namespace b4_cuda::pgsmanifold;
	return cpu::recycledContact(contact, bodies, d.m_recycleMasses,
								reinterpret_cast<const WarmContact*>(d.mWarm(d.m_mCurrentWarm).getDeviceBuffer()),
								reinterpret_cast<const unsigned long long*>(d.mKeys(d.m_mCurrentWarm).getDeviceBuffer()),
								nullptr, numPrev, d.m_recycleParams, cursor);
}

void contactsWrittenCpu(void* context, const b4_cuContact4Data* contacts, int count, const b4_cuInt2* bodies)
{
	b4_GpuBatchingPgsSolverInternalDataCUDA& d = *static_cast<b4_GpuBatchingPgsSolverInternalDataCUDA*>(context);
	d.m_writtenContacts = contacts;
	d.m_writtenCount = count;
	d.m_writtenBodies = bodies;
}
}  // namespace

b4_cpu::RecycleTest b4_GpuPgsContactSolverCUDA::getRecycleTest()
{
	const bool recycle = m_options.manifoldModel && m_data->m_recycleValid && m_data->m_mWarmInKeyOrder &&
						 !m_data->m_mWarmPersistent && m_data->m_mNumWarm > 0 && m_options.contactRecycling;
	return b4_cpu::RecycleTest{recycle ? recycledCpu : nullptr, contactsWrittenCpu, m_data};
}
#endif

void b4_GpuPgsContactSolverCUDA::setRecordStepImpulses(bool record) { m_data->m_recordStepImpulses = record; }

bool b4_GpuPgsContactSolverCUDA::getRecordStepImpulses() const { return m_data->m_recordStepImpulses; }

const void* b4_GpuPgsContactSolverCUDA::getStepImpulsesGpu() const
{
	return m_data->m_recordStepImpulses ? m_data->m_stepImpulses.getDeviceBuffer() : nullptr;
}

const b4_CudaGraphRegionCUDA& b4_GpuPgsContactSolverCUDA::substepGraph() const
{
	return m_data->m_mSubstepGraph;
}

void b4_GpuPgsContactSolverCUDA::stepManifold(const b4_GpuStepSolverArgsCUDA& args, const JointSweep& joints,
											   int couplingIterations, int pgsIterations,
											   const JointGraphKey& jointGraphKey, int singleBodyA, int singleBodyB,
											   bool singlePointAnchor)
{
	using namespace b4_cuda::pgsmanifold;
	B4_PROFILE("manifoldStep");
	const Options& s = m_options;
	const int numBodies = args.numBodies;
	const int numContacts = args.numContacts;
	//	the count on the device, with numContacts a capacity (see b4_GpuStepSolverArgsCUDA)
	const int* gCount = args.gNumContacts;
	cudaStream_t stream = args.stream;
	if (numBodies <= 0 || args.timeStep <= 0.f)
		return;

	//	Step parameters, as b3World_Step sets up its b3StepContext.
	Params p{};
	p.dt = args.timeStep;
	p.invDt = 1.f / p.dt;
	const int subSteps = s.substeps < 1 ? 1 : s.substeps;
	p.h = p.dt / subSteps;
	p.invH = subSteps * p.invDt;
	const float contactHertz = fminf(s.contactHertz, 0.125f * p.invH);  // reduced for large steps
	p.contactSoftness = makeSoft(contactHertz, s.contactDampingRatio, p.h);
	p.staticSoftness = makeSoft(2.f * contactHertz, 0.5f * s.contactDampingRatio, p.h);
	p.contactSpeed = s.contactSpeed;
	p.maxLinearSpeed = s.maxLinearSpeed;
	p.maxAngularSpeed = kMaxRotation * p.invDt;
	p.linearDamping = s.linearDamping;
	p.angularDamping = s.angularDamping;
	p.restitutionThreshold = s.restitutionThreshold;
	p.warmStartScale = s.warmStarting ? 1.f : 0.f;
	p.warmStartTolerance2 = s.warmStartTolerance * s.warmStartTolerance;
	p.speculativeDistance = 4.f * s.linearSlop;
	p.enableGyroscopic = s.gyroscopic ? 1 : 0;
	p.deferNormalImpulseAccumulation = joints ? 1 : 0;
	p.pushPassFriction = s.pushPassFriction ? 1 : 0;
	p.splitPush = s.splitPush ? 1 : 0;
	p.frictionAnchors = s.frictionAnchors ? 1 : 0;
	p.restitutionPropagation = s.restitutionPropagation ? 1 : 0;
	p.anchorMaxSlip = 4.f * s.linearSlop;
	p.anchorMaxTwist = 0.25f;
	p.twistFriction = s.twistFriction;
	p.robotContactErp = s.robotContactErp;
	p.staticContactErp = s.staticContactErp;
	p.restOffset = s.restOffset;
	//	Contact recycling, as Box3D's (10 linear slops, 10 degrees), but for manifolds of two or
	//	more points smaller tolerances, about those of Jolt's body pair cache (1 mm, 2 degrees).
	p.recycleDistance = s.contactRecycling ? 10.f * s.linearSlop : 0.f;  // B4_CONTACT_RECYCLE_DISTANCE
	p.recycleAngularDistance = 0.99240388f;                              // B4_CONTACT_RECYCLE_ANGULAR_DISTANCE
	p.recycleDistanceMulti = s.contactRecycling ? s.recycleMultiSlops * s.linearSlop : 0.f;
	{
		const float c = b4_Cos(0.5f * s.recycleMultiDegrees * 3.14159265f / 180.f);
		p.recycleAngularDistanceMulti = c * c;  // cos(degrees / 2)^2: 3 degrees 0.99931477
	}
	p.persistentContacts = s.persistentContacts ? 1 : 0;
	p.collidableFlags = args.collidableFlags;
	p.bodyProps = m_bodyPropsGpu;
	p.triTangentVels = m_triTangentVelsGpu;
	p.bodyTriTangentOffsets = m_bodyTriTangentOffsetsGpu;
	p.bodyTriTangentCounts = m_bodyTriTangentCountsGpu;
	p.gravity = b4_cuMakeFloat4(args.gravity[0], args.gravity[1], args.gravity[2], 0.f);

	b4_cuRigidBodyData* bodies = reinterpret_cast<b4_cuRigidBodyData*>(args.bodies);
	b4_cuInertiaData* inertias = reinterpret_cast<b4_cuInertiaData*>(args.inertias);
	BodyState* states = growBytes<BodyState>(m_data->m_mStates, numBodies);
	BodyMass* masses = growBytes<BodyMass>(m_data->m_mMasses, numBodies);
	//	(a split push: per body its push velocities, which the sub-steps zero before use)
	p.pushVelocities = s.splitPush ? growBytes<b4_cuFloat4>(m_data->m_mPushVelocities, 2 * numBodies) : nullptr;
	b4_cuRigidBodyData* jointBodies = nullptr;
	if (joints)
		jointBodies = reinterpret_cast<b4_cuRigidBodyData*>(growBytes<b4_RigidBodyData>(m_data->m_mJointBodies, numBodies));
	const Softness jointSoftness = s.jointHertz == 0.f ? Softness{0.f,1.f,0.f,0.f} :
		makeSoft(fminf(s.jointHertz, .25f*p.invH), s.jointDampingRatio, p.h);
	const int sweeps = joints ? (couplingIterations > 0 ? couplingIterations : 1) : 1;
	auto solveJoints = [&](bool beginSubstep, bool bias, int iteration = 0, int iterationCount = 0, bool sameGeometry = false) {
		if (!joints) return;
		// Relax the velocity response using the same Jacobians as the push
		// phase. Re-linearizing after advancing poses while replacing DVI's
		// saved response destabilizes tensioned chains, even if the PGS joint
		// that selects this iteration path belongs to an unrelated body.
		// Preparing (iteration -1) batches the joints by this step's poses, exported here. (Batched instead from the
		// joint bodies as the last step left them, the first step read memory nothing had written: on a GPU zeros
		// or a freed buffer's bytes; zeros made every body static, so all joints fell in one batch, whose joints
		// sharing a body a GPU then solved at once, racing - which is how a chain that started threaded through its
		// static anchor box, test_split_world's, got yanked through the box on a GPU but not on the CPU.)
		b4_cuda::pgsmanifold::exportJointBodies(numBodies, bodies, states, jointBodies, beginSubstep || (bias && iterationCount > 0), stream,
			singleBodyA, singleBodyB);
		auto jointArgs = args;
		jointArgs.bodies = reinterpret_cast<b4_RigidBodyData*>(jointBodies);
		jointArgs.numContacts = 0;
		jointArgs.contacts = nullptr;
		jointArgs.timeStep = p.h;
		jointArgs.jointBiasScale = bias ? 1.f : 0.f;
		jointArgs.jointIteration = iteration;
		jointArgs.jointGeometryUnchanged = sameGeometry || iteration > 0;
		jointArgs.jointIterationCount = iterationCount;
		jointArgs.jointWarmStarting = s.warmStarting && m_data->m_mJointWarmValid;
		jointArgs.jointBiasRate = bias ? jointSoftness.biasRate : 0.f;
		jointArgs.jointMassScale = bias ? jointSoftness.massScale : 1.f;
		jointArgs.jointImpulseScale = bias ? jointSoftness.impulseScale : 0.f;
		joints(jointArgs, beginSubstep);
		if (iteration != -1)
			b4_cuda::pgsmanifold::importJointVelocities(numBodies, jointBodies, states, stream, singleBodyA, singleBodyB);
	};

	//	The passes over bodies go over those that can move (args.bodyList), but with robots or
	//	joints, which go over all. Their count stays on the device; the launches stride over it,
	//	sized by the number of bodies, so the captured sub-steps stay as they are whatever it is.
	const bool hasArticulations = m_articulations && !m_articulations->empty();
	// The robot warm pass also reapplies picks and coupling rows. Until their
	// deltas are represented, keep these steps on the ordinary solver.
	b4_cuda::pgsmomentum::History* history = nullptr;
	if (s.nesterov && numContacts > 0 && (s.pushIterations >= 3 || s.relaxIterations >= 3) &&
		!(hasArticulations && m_articulations->solvesWithoutContacts()))
	{
		m_data->m_manifoldHistory.resize(numContacts, false);
		history = m_data->m_manifoldHistory.getDeviceBuffer();
	}
	const int* list = args.bodyList && !joints && !hasArticulations && !m_bodyPropsGpu ? args.bodyList : nullptr;
	const int* gListed = list ? args.gNumListed : nullptr;
	const bool prepareAll = !list || args.prepareAll || states != m_data->m_mPreparedStates ||
							masses != m_data->m_mPreparedMasses || numBodies != m_data->m_mPreparedBodies;
	if (prepareAll)
	{
		m_data->m_mPreparedStates = states;
		m_data->m_mPreparedMasses = masses;
		m_data->m_mPreparedBodies = numBodies;
	}
	//	The CPU backend: coloured manifolds, without robots, are prepared, solved and stored, and the bodies prepared and
	//	finalized, by the stages of cpu/b4_CpuContactSolver.h, as Box3D's solver stages, eight manifolds at a time; soft
	//	joints, which the pipeline then describes (setCpuJoints), are solved in them too (B4_CPU_SOLVER_KERNELS=1: by
	//	the kernels, as on a GPU). With joints the bodies are prepared here, before the joints are.
	bool cpuStages = false;
#ifdef B4_CPU
	b4_cpu::ContactSolver::Step cpuStep{};
	{
		static const bool kernels = getenv("B4_CPU_SOLVER_KERNELS") && atoi(getenv("B4_CPU_SOLVER_KERNELS")) != 0;
		const bool cpuJoints = joints && pgsIterations > 0 && m_cpuJoints && m_cpuJoints(nullptr);
		//	Settings the eight-lane path leaves out (per-body properties - kinematic bodies, rolling resistance, tangent
		//	velocity, flags -, split push, friction anchors, restitution propagation) are still stages, solved one
		//	manifold at a time by the kernels' own solveManifold (ContactSolver::Step::scalar): the kernels' results,
		//	without running the kernels on the CPU - 17x faster on Jolt's Kinematic Rig. B4_CPU_SCALAR_STAGES=0: the
		//	kernels, as before.
		static const bool scalarStages = !getenv("B4_CPU_SCALAR_STAGES") || atoi(getenv("B4_CPU_SCALAR_STAGES")) != 0;
		const bool lanes = b4_cpu::ContactSolver::supports(p);
		//	(Nesterov momentum - history - as stages too, without joints: the kernels interleave it with theirs)
		cpuStages = (!history || !joints) && (!history || scalarStages) && !kernels &&
					(numContacts > 0 ? m_data->m_coloured : cpuJoints) && (!joints || cpuJoints) &&
					!(m_articulations && !m_articulations->empty()) && !m_data->m_recordStepImpulses &&
					m_data->m_sortContactsForDeterminism && (lanes || scalarStages);
		cpuStep.scalar = !lanes;
		cpuStep.history = history;
	}
#endif
	if (cpuStages && !joints)
	{
#ifdef B4_CPU
		//	(in the stages; the counts on the device are host memory on the CPU backend)
		cpuStep.inertias = inertias;
		cpuStep.localAabbs = reinterpret_cast<const b4_cuFloat4*>(args.localAabbs);
		cpuStep.prepareList = prepareAll ? nullptr : list;
		cpuStep.numPrepare = prepareAll || !list ? numBodies : std::min(numBodies, *gListed);
#endif
	}
	else
	{
		B4_PROFILE("prepareBodies");
		b4_cuda::pgsmanifold::prepareBodies(numBodies, bodies, inertias, states, masses,
											 reinterpret_cast<const b4_cuFloat4*>(args.localAabbs), stream,
											 prepareAll ? nullptr : list, prepareAll ? nullptr : gListed,
											 m_bodyPropsGpu);
	}
	//	Robots (b4_GpuArticulationsCUDA): their dynamics at the step's start.
	b4_GpuArticulationsCUDA* articulations = m_articulations && !m_articulations->empty() ? m_articulations : nullptr;
	if (articulations)
	{
		B4_PROFILE("articulations");
		articulations->beginStep(p, stream);
	}

	//	The contacts were batched by b4_cuda::pgsmanifold::prepareContacts(), in m_solverGPU's cells, with each one's position in the
	//	determinism-sorted order stamped for the manifold cache.
	ContactConstraint* constraints = 0;
	b4_cuContact4Data* batched = 0;
	const bool sortedSlots = m_data->m_sortContactsForDeterminism;
	if (numContacts > 0)
		batched = reinterpret_cast<b4_cuContact4Data*>(m_data->m_solverGPU->m_contactBuffer2->getDeviceBuffer());
#ifdef B4_CPU
	//	(the kernels take the coloured contacts in colour order, copied; the stages read them through the order)
	if (numContacts > 0 && m_data->m_coloured && !cpuStages && !m_data->m_colouredCopy)
	{
		const int count = m_data->m_colourOffsets.empty() ? 0 : m_data->m_colourOffsets.back();
		m_data->m_solverGPU->m_contactBuffer2->resize(std::max(numContacts, count));
		batched = reinterpret_cast<b4_cuContact4Data*>(m_data->m_solverGPU->m_contactBuffer2->getDeviceBuffer());
		gatherColoured(reinterpret_cast<const b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer()), batched,
					   m_data->m_colourOrder, count);
		m_data->m_colouredCopy = true;
	}
#endif
	if (numContacts > 0)
	{
		B4_PROFILE("prepareContacts");
		constraints = growBytes<ContactConstraint>(m_data->m_mConstraints, numContacts);
		//	Last step's manifolds are read while this step's are written, so the
		//	cache is double buffered.
		WarmContact* nextWarm = growBytes<WarmContact>(m_data->mWarm(1 - m_data->m_mCurrentWarm), numContacts);
		growBytes<WarmImpulse>(m_data->mImpulses(1 - m_data->m_mCurrentWarm), numContacts);
		unsigned long long* nextKeys = growBytes<unsigned long long>(m_data->mKeys(1 - m_data->m_mCurrentWarm), numContacts);
		//	A cache built the other way has keys of the other kind (raw vs abs body
		//	fields), so after switching the determinism sort it starts cold once.
		//	(and a cache of the other kind of manifold, recycled or persistent, too)
		const int numPrev = (m_data->m_mWarmInKeyOrder == sortedSlots && m_data->m_mWarmPersistent == s.persistentContacts)
								? m_data->m_mNumWarm
								: 0;
		const int* gNumPrev = numPrev > 0 && m_data->m_mNumWarmOnDevice ? m_data->m_mNumWarmGpu.getDeviceBuffer() : nullptr;
#ifdef B4_CPU
		if (cpuStages)
		{
			//	(the counts on the device are host memory on the CPU backend)
			cpuStep.contacts = reinterpret_cast<const b4_cuContact4Data*>(m_data->m_pBufContactOutGPU->getDeviceBuffer());
			cpuStep.order = m_data->m_colourOrder.data();
			cpuStep.prevWarm = reinterpret_cast<const WarmContact*>(m_data->mWarm(m_data->m_mCurrentWarm).getDeviceBuffer());
			cpuStep.prevKeys = reinterpret_cast<const unsigned long long*>(m_data->mKeys(m_data->m_mCurrentWarm).getDeviceBuffer());
			cpuStep.prevOrder = m_data->m_mWarmInKeyOrder ? 0 : m_data->m_mWarmOrder.getDeviceBuffer();
			cpuStep.prevImpulses = reinterpret_cast<const WarmImpulse*>(m_data->mImpulses(m_data->m_mCurrentWarm).getDeviceBuffer());
			cpuStep.numPrev = gNumPrev ? *gNumPrev : numPrev;
			cpuStep.nextWarm = nextWarm;
			cpuStep.nextKeys = nextKeys;
			cpuStep.impulses = reinterpret_cast<WarmImpulse*>(m_data->mImpulses(1 - m_data->m_mCurrentWarm).getDeviceBuffer());
		}
		else
#endif
		b4_cuda::pgsmanifold::prepareContacts(numContacts, batched, bodies, states, masses, constraints,
						reinterpret_cast<const WarmContact*>(m_data->mWarm(m_data->m_mCurrentWarm).getDeviceBuffer()),
						reinterpret_cast<const unsigned long long*>(m_data->mKeys(m_data->m_mCurrentWarm).getDeviceBuffer()),
						m_data->m_mWarmInKeyOrder ? 0 : m_data->m_mWarmOrder.getDeviceBuffer(),
						reinterpret_cast<const WarmImpulse*>(m_data->mImpulses(m_data->m_mCurrentWarm).getDeviceBuffer()), numPrev,
						nextWarm, nextKeys, sortedSlots, p, stream, gCount, gNumPrev);
	}

	if (articulations)
	{
		B4_PROFILE("prepareArticulations");
		//	The push passes one after the other with nothing between them that touches a robot but its own passes (no
		//	joints, one sweep): the robots that share no manifold with anything that moves take their warm start and
		//	all the push passes in one launch, their rows read once, and those of an external engine solve in factor
		//	coordinates (b4_GpuArticulationsCUDA::setFusedPushes). Before the robots' rows: they are built for it.
		articulations->setFusedPushes((numContacts || articulations->solvesWithoutContacts()) && !joints && sweeps == 1
										  ? s.pushIterations
										  : 0,
									  !s.splitPush);
		articulations->prepareContacts(numContacts, gCount, constraints, args.bodies, masses, stream, batched);
	}

	//	The step's impulses (opt-in, setRecordStepImpulses): zeroed here, summed after every sub-step.
	WarmImpulse* stepImpulses = nullptr;
	if (m_data->m_recordStepImpulses && numContacts > 0)
	{
		stepImpulses = growBytes<WarmImpulse>(m_data->m_stepImpulses, numContacts);
		B4_CUDA_CHECK(cudaMemsetAsync(stepImpulses, 0, (size_t)numContacts * sizeof(WarmImpulse), stream));
	}

	const unsigned int* cellCounts = numContacts ? m_data->m_solverGPU->m_numConstraints->getDeviceBuffer() : 0;
	const unsigned int* cellOffsets = numContacts ? m_data->m_solverGPU->m_offsets->getDeviceBuffer() : 0;
	const int* batchSizes = numContacts ? m_data->m_solverGPU->m_batchSizes.getDeviceBuffer() : 0;
	const b4_cuInt4 grid = getGridDimensions();
	//	A contact pass: the rigid manifolds by cells (which skip the robots'), then the robots'
	//	manifolds by robots. When all dynamic bodies are robot links, all manifolds are the
	//	robots'.
	const bool rigidPasses = !articulations || !articulations->onlyLinksAreDynamic();
	//	(robots with rows beside their contacts - coupling constraints, the pick - have passes without contacts too)
	const bool robotRows = articulations && articulations->solvesWithoutContacts();
	const bool passes = numContacts || robotRows;
	auto contactPass = [&](Pass pass) {
		if (rigidPasses && numContacts && m_data->m_coloured)
			b4_cuda::pgsmanifold::solvePassColoured(pass, masses, states, constraints, m_data->m_colourOffsets.data(),
													 (int)m_data->m_colourOffsets.size() - 1, p, stream);
		else if (rigidPasses && numContacts && m_data->m_gpuColoured)
			b4_cuda::pgsmanifold::solvePassColouredDevice(pass, masses, states, constraints,
														  m_data->m_gpuColourOffsets.getDeviceBuffer(),
														  m_data->m_gpuActiveColours, m_data->m_gpuActiveColours,
														  numContacts, numBodies, p, stream);
		else if (rigidPasses && numContacts)
			b4_cuda::pgsmanifold::solvePass(pass, masses, states, constraints, cellCounts, cellOffsets, batchSizes, grid, p, stream, m_numGroups);
		if (articulations)
			articulations->solvePass(pass, constraints, masses, states, p, stream);
	};

	// Each phase has fixed Jacobians and bias. Restart from scratch when the
	// phase or substep changes. Only the impulse delta goes through warm start.
	auto sweepContact = [&](Pass pass, int iteration) {
		const bool push = pass != PASS_RELAX;
		if (history && iteration > 0 && (push ? s.pushIterations : s.relaxIterations) >= 3)
		{
			const bool friction = !push || s.pushPassFriction || s.frictionAnchors;
			b4_cuda::pgsmomentum::prepare(numContacts, gCount, constraints, history, iteration, true, friction, stream);
			if (iteration >= 2)
			{
				contactPass(PASS_WARM_START);
				b4_cuda::pgsmomentum::restore(numContacts, gCount, constraints, history, stream);
			}
		}
		contactPass(pass);
	};

	// Joint structures are prepared before the substep loop. No generic PGS
	// row build is used by this path; the device block solver updates geometry.
	if (joints && pgsIterations > 0) solveJoints(true, true, -1, std::max(sweeps, pgsIterations));
	m_data->m_mJointWarmValid = true;
	//	Only robots, no joints, one colour pass: the warm start goes with the first push
	//	pass in one launch (PASS_WARM_PUSH, see b4_GpuArticulationsCUDA::canFuseWarmStart).
	const bool fuseWarmStart = numContacts && !rigidPasses && articulations && !joints && s.pushIterations > 0 &&
							   articulations->canFuseWarmStart();
	bool coopSolvedRestitution = false;
#ifdef B4_CPU
	if (cpuStages)
	{
		B4_PROFILE("sub-steps");
		b4_cpu::ContactSolver::Step& step = cpuStep;
		step.params = p;
		step.subSteps = subSteps;
		step.pushIterations = s.pushIterations;
		step.relaxIterations = s.relaxIterations;
		step.restitutionIterations = s.restitution ? s.restitutionIterations : 0;
		step.numBodies = numBodies;
		step.list = list;
		step.numListed = list ? std::min(numBodies, *gListed) : numBodies;  //	(host memory on the CPU backend)
		step.bodies = bodies;
		step.masses = masses;
		step.states = states;
		step.constraints = constraints;
		step.colourOffsets = m_data->m_colourOffsets.data();
		step.numColours = numContacts > 0 ? (int)m_data->m_colourOffsets.size() - 1 : 0;
		step.singleBodyA = step.singleBodyB = -1;
		if (joints)
		{
			//	(prepared above; as the sub-steps below interleave them with the contacts)
			m_cpuJoints(&m_data->m_cpuJointBatches);
			step.jointBatches = m_data->m_cpuJointBatches.data();
			step.numJointBatches = (int)m_data->m_cpuJointBatches.size();
			step.jointBodies = jointBodies;
			step.jointInertias = reinterpret_cast<const b4_cuda::joint::BodyInertia*>(args.inertias);
			step.pushCount = std::max(std::max(sweeps, pgsIterations), s.pushIterations);
			step.relaxCount = std::max(std::max(sweeps, pgsIterations), s.relaxIterations);
			step.contactPushCount = singlePointAnchor ? s.pushIterations : step.pushCount;
			step.contactRelaxCount = singlePointAnchor ? s.relaxIterations : step.relaxCount;
			step.sweeps = sweeps;
			step.jointBiasRate = jointSoftness.biasRate;
			step.jointMassScale = jointSoftness.massScale;
			step.jointImpulseScale = jointSoftness.impulseScale;
			step.singleBodyA = singleBodyA;
			step.singleBodyB = singleBodyB;
		}
		m_data->m_cpuSolver.solve(step);
	}
	else
#endif
	{
		B4_PROFILE("sub-steps");
		const bool tryCoop = !joints && !articulations && !history && !stepImpulses && !p.splitPush &&
							 !m_data->m_gpuColoured && numContacts > 0 && rigidPasses && passes && !fuseWarmStart;
		//	The warm start by bodies: for the rigid manifolds by cells alone (no robots, joints, split push, momentum
		//	history, colours, body list or solver groups), each body's cached impulses applied as its velocity is
		//	integrated, instead of the warm start pass's eight colour launches a sub-step - the same arithmetic, each
		//	body's manifolds in constraint order (pgsmanifold::buildWarmRefs). B4_GPU_WARM_BY_BODIES=0: the pass.
		bool warmByBodies = false;
#ifndef B4_CPU
		static const bool warmByBodiesEnv = !getenv("B4_GPU_WARM_BY_BODIES") || atoi(getenv("B4_GPU_WARM_BY_BODIES")) != 0;
		warmByBodies = warmByBodiesEnv && numContacts > 0 && numBodies > 0 && rigidPasses && !articulations && !joints &&
					   !history && !p.splitPush && !m_data->m_coloured && !m_data->m_gpuColoured && !list &&
					   m_numGroups == 0 && !fuseWarmStart;
#endif
		const int* warmRefs = nullptr;
		const b4_cuInt2* warmRanges = nullptr;
		if (warmByBodies)
		{
			B4_PROFILE("warm refs");
			const int total = 2 * numContacts;
			unsigned int* keys0 = growBytes<unsigned int>(m_data->m_warmKeys0, total);
			unsigned int* keys1 = growBytes<unsigned int>(m_data->m_warmKeys1, total);
			int* refs0 = growBytes<int>(m_data->m_warmRefs0, total);
			int* refs1 = growBytes<int>(m_data->m_warmRefs1, total);
			b4_cuInt2* ranges = growBytes<b4_cuInt2>(m_data->m_warmRanges, numBodies);
			const size_t bytes = b4_cuda::pgsmanifold::buildWarmRefs(numContacts, constraints, gCount, masses, numBodies,
																	  keys0, keys1, refs0, refs1, ranges, nullptr, 0,
																	  stream);
			void* temp = growBytes<unsigned char>(m_data->m_warmTemp, (int)std::max<size_t>(bytes, 1));
			b4_cuda::pgsmanifold::buildWarmRefs(numContacts, constraints, gCount, masses, numBodies, keys0, keys1, refs0,
												 refs1, ranges, temp, bytes, stream);
			warmRefs = refs1;
			warmRanges = ranges;
		}
		const int coopRestIters = (s.restitution && rigidPasses) ? s.restitutionIterations : 0;
		if (tryCoop &&
			b4_cuda::pgsmanifold::solveAllSubStepsCoop(numBodies, bodies, masses, states, constraints, cellCounts,
													   cellOffsets, batchSizes, grid, p, list, gListed, subSteps,
													   s.pushIterations, s.relaxIterations, coopRestIters, stream,
													   m_numGroups))
		{
			coopSolvedRestitution = true;
		}
		else
		{
		auto runSubSteps = [&]() {
			for (int subStep = 0; subStep < subSteps; ++subStep)
			{
				if (warmByBodies)
					b4_cuda::pgsmanifold::integrateVelocitiesWarm(numBodies, bodies, masses, states, p, stream, constraints,
																	warmRefs, warmRanges);
				else
					b4_cuda::pgsmanifold::integrateVelocities(numBodies, bodies, masses, states, p, stream, list, gListed);
				if (articulations)
					articulations->predict(subStep, p, stream);
				if (passes && !fuseWarmStart && !warmByBodies)
				{
					contactPass(PASS_WARM_START);
				}
				if (joints && pgsIterations > 0)
				{
					// Warm start every substep; cached impulses then evolve in place
					// through the interleaved biased and relaxation passes.
					const int pushCount = std::max(std::max(sweeps, pgsIterations), s.pushIterations);
					const int relaxCount = std::max(std::max(sweeps, pgsIterations), s.relaxIterations);
					// One grab must not multiply contact work for the entire world.
					// Keep its joint iteration budget, and interleave the configured
					// contact budget. Joint coupling iterations stay local to the grab;
					// contact iterations are controlled by the manifold model settings.
					const int contactPushCount = singlePointAnchor ? s.pushIterations : pushCount;
					const int contactRelaxCount = singlePointAnchor ? s.relaxIterations : relaxCount;
					solveJoints(true, true, -2, pushCount);
					auto iterations = [&]() {
						int push = 0, relax = 0;
						for (int i = 0; i < pushCount; ++i)
						{
							solveJoints(false, true, i, pushCount);
							if (passes && s.pushIterations > 0 &&
								((i + 1) * contactPushCount) / pushCount != (i * contactPushCount) / pushCount)
								sweepContact(PASS_PUSH, push++);
						}
						b4_cuda::pgsmanifold::integratePositions(numBodies, masses, states, p, stream);
						if (articulations)
							articulations->advance(subStep, p, args.bodies, states, stream);
						for (int i = 0; i < relaxCount; ++i)
						{
							if (passes && s.relaxIterations > 0 &&
								(i == 0 || (i * contactRelaxCount) / relaxCount != ((i - 1) * contactRelaxCount) / relaxCount))
								sweepContact(PASS_RELAX, relax++);
							// Only structural bias is removed; motor RHS and the shared
							// substep impulse bounds remain intact.
							solveJoints(false, false, i, relaxCount, true);
						}
					};
					unsigned long long key = jointGraphKey ? jointGraphKey() : 0;
					const auto mix = [&](unsigned long long v) { key = (key ^ v) * 1099511628211ULL; };
					for (const void* ptr : {static_cast<const void*>(bodies), static_cast<const void*>(inertias),
						static_cast<const void*>(states), static_cast<const void*>(masses), static_cast<const void*>(jointBodies),
						static_cast<const void*>(constraints), static_cast<const void*>(cellCounts),
						static_cast<const void*>(cellOffsets), static_cast<const void*>(batchSizes)}) mix((uintptr_t)ptr);
					// Iteration kernels consume the device cell counts, not the host
					// contact count. Only the presence of the contact passes varies;
					// hashing the exact count needlessly evicts otherwise identical graphs.
					mix(numBodies); mix(numContacts > 0); mix(pushCount); mix(relaxCount);
					mix(singleBodyA); mix(singleBodyB); mix(contactPushCount); mix(contactRelaxCount);
					mix(s.pushIterations > 0); mix(s.relaxIterations > 0);
					if (history)
					{
						mix((uintptr_t)history); mix(numContacts); mix((uintptr_t)gCount);
						mix(s.pushIterations); mix(s.relaxIterations);
					}
					mix(grid.x); mix(grid.y); mix(grid.z); mix(m_numGroups);
			mix(m_data->m_gpuColoured ? 1 : 0);
			if (m_data->m_gpuColoured)
			{
				mix(m_data->m_gpuActiveColours);
				mix((uintptr_t)m_data->m_gpuColourOffsets.getDeviceBuffer());
				mix(numContacts);
			}
					for (size_t i = 0; i < sizeof(p); ++i) mix(reinterpret_cast<const unsigned char*>(&p)[i]);
					for (size_t i = 0; i < sizeof(jointSoftness); ++i) mix(reinterpret_cast<const unsigned char*>(&jointSoftness)[i]);
					cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
					B4_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
					//	(not with robots: their engine's kernels are launched from host callbacks)
					m_data->m_mJointIterationGraph.runCached(stream, jointGraphKey && !articulations && capture == cudaStreamCaptureStatusNone &&
						!getenv("B4_DISABLE_SOLVER_GRAPHS"), key, iterations);
					if (numContacts && s.relaxIterations > 0)
						b4_cuda::pgsmanifold::accumulateNormalImpulses(numContacts, constraints, stream, gCount);
					if (stepImpulses)
						b4_cuda::pgsmanifold::accumulateStepImpulses(numContacts, constraints, batched, sortedSlots,
																	  stepImpulses, stream, gCount);
					if (articulations)
						articulations->endSubstep(subStep);
					continue;
				}
				for (int sweep = 0; sweep < sweeps; ++sweep)
				{
					solveJoints(sweep == 0, true, 0, 0, sweep > 0);   // poses move only after the push sweeps
					for (int i = 0; passes && i < s.pushIterations; ++i)
						sweepContact(fuseWarmStart && sweep == 0 && i == 0 ? PASS_WARM_PUSH : PASS_PUSH, i);
				}
				b4_cuda::pgsmanifold::integratePositions(numBodies, masses, states, p, stream, list, gListed);
				if (articulations)
					articulations->advance(subStep, p, args.bodies, states, stream);
				for (int sweep = 0; sweep < sweeps; ++sweep)
				{
					for (int i = 0; passes && i < s.relaxIterations; ++i)
						sweepContact(PASS_RELAX, i);
					// Replace the biased joint response, retaining this substep's
					// motor budget. Use the same Jacobians as before pose integration.
					solveJoints(false, false, 0, 0, sweep > 0);       // the first relax solve follows the pose update
				}
				// Restitution's compression budget counts physical substeps, not
				// repeated solves of the same accumulated contact impulse.
				if (joints && numContacts && s.relaxIterations > 0)
					b4_cuda::pgsmanifold::accumulateNormalImpulses(numContacts, constraints, stream, gCount);
				if (stepImpulses)
					b4_cuda::pgsmanifold::accumulateStepImpulses(numContacts, constraints, batched, sortedSlots,
																  stepImpulses, stream, gCount);
				if (articulations)
					articulations->endSubstep(subStep);
			}
		};
		// Capture the full sub-step loop, including prepared PGS/DVI joints.
		// Kernels consume device counts within fixed capacities; backend keys
		// invalidate replay when topology, settings or buffer addresses change.
		cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
		B4_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
		const bool graph = (!joints || jointGraphKey) && (!articulations || articulations->capturable()) &&
						   capture == cudaStreamCaptureStatusNone && !getenv("B4_DISABLE_SOLVER_GRAPHS");
		if (graph)
		{
			unsigned long long key = 1469598103934665603ULL;
			const auto mix = [&](unsigned long long v) { key = (key ^ v) * 1099511628211ULL; };
			for (const void* ptr : {static_cast<const void*>(bodies), static_cast<const void*>(inertias),
									static_cast<const void*>(states), static_cast<const void*>(masses),
				static_cast<const void*>(jointBodies),
				static_cast<const void*>(gCount),
									static_cast<const void*>(constraints), static_cast<const void*>(cellCounts),
									static_cast<const void*>(cellOffsets), static_cast<const void*>(batchSizes)})
				mix((uintptr_t)ptr);
			mix(numBodies); mix(numContacts > 0); mix(subSteps); mix(sweeps);
			mix((uintptr_t)list); mix((uintptr_t)gListed);
			if (joints)
			{
				mix(jointGraphKey()); mix(pgsIterations); mix(numContacts);
				mix(singleBodyA); mix(singleBodyB); mix(singlePointAnchor);
				for (size_t i = 0; i < sizeof(jointSoftness); ++i) mix(reinterpret_cast<const unsigned char*>(&jointSoftness)[i]);
			}
			mix(s.pushIterations); mix(s.relaxIterations);
			if (history) { mix((uintptr_t)history); mix(numContacts); }
			mix(grid.x); mix(grid.y); mix(grid.z); mix(m_numGroups);
			mix(warmByBodies ? 1 : 0);
			if (warmByBodies)
			{
				mix((uintptr_t)warmRefs);
				mix((uintptr_t)warmRanges);
			}
			mix(m_data->m_gpuColoured ? 1 : 0);
			if (m_data->m_gpuColoured)
			{
				mix(m_data->m_gpuActiveColours);
				mix((uintptr_t)m_data->m_gpuColourOffsets.getDeviceBuffer());
				mix(numContacts);
			}
			for (size_t i = 0; i < sizeof(p); ++i) mix(reinterpret_cast<const unsigned char*>(&p)[i]);
			if (articulations)
				mix(articulations->captureKey());
			if (stepImpulses)
			{
				mix((uintptr_t)stepImpulses);
				mix((uintptr_t)batched);
			}
			m_data->m_mSubstepGraph.runCached(stream, true, key, runSubSteps);
		}
		else
		{
			runSubSteps();
		}
		}
	}

	if (numContacts && s.restitution && rigidPasses && !cpuStages && !coopSolvedRestitution)
	{
		B4_PROFILE("restitution");
		for (int sweep = 0; sweep < sweeps; ++sweep)
		{
			for (int i = 0; i < s.restitutionIterations; ++i)
				contactPass(PASS_RESTITUTION);
			solveJoints(false, false, sweep, pgsIterations > 0 ? sweeps : 0);
		}
	}

	//	Keep the impulses, keyed by body pair, for the next step's warm start.
	//	With sortedSlots the cache is in key order already; otherwise the lookup
	//	array is sorted by (bodyA, bodyB) with two stable radix sorts.
	if (numContacts)
	{
		B4_PROFILE("storeImpulses");
		m_data->m_mCurrentWarm = 1 - m_data->m_mCurrentWarm;
		WarmContact* warm = reinterpret_cast<WarmContact*>(m_data->mWarm(m_data->m_mCurrentWarm).getDeviceBuffer());
		WarmImpulse* impulses = reinterpret_cast<WarmImpulse*>(m_data->mImpulses(m_data->m_mCurrentWarm).getDeviceBuffer());
		b4_cuInt2* sortData = 0;
		if (!sortedSlots)
		{
			m_data->m_mWarmSort.resize(gCount ? B4_NEXTMULTIPLEOF(numContacts, b4_RadixSort32CUDA::DATA_ALIGNMENT)
											  : numContacts);
			sortData = reinterpret_cast<b4_cuInt2*>(m_data->m_mWarmSort.getDeviceBuffer());
		}
		if (!cpuStages)  //	(the CPU backend's stages stored them)
			b4_cuda::pgsmanifold::storeImpulses(numContacts, constraints, batched, impulses, sortData, sortedSlots, stream,
												 gCount, p.frictionAnchors ? bodies : nullptr, states, warm,
												 p.anchorMaxSlip, p.anchorMaxTwist);

		if (!sortedSlots)
		{
			int bits = 8;
			while (bits < 32 && (1u << bits) <= (unsigned)numBodies)
				bits += 8;
			if (!m_data->m_mSorter) m_data->m_mSorter = new b4_RadixSort32CUDA(stream);
			const auto sort = [&]() {
				if (gCount)
					m_data->m_mSorter->execute(m_data->m_mWarmSort, gCount, bits);
				else
					m_data->m_mSorter->execute(m_data->m_mWarmSort, bits);
			};
			sort();
			b4_cuda::pgsmanifold::rekeyByBodyA(numContacts, warm, sortData, stream, gCount);
			sort();

			unsigned long long* keys = growBytes<unsigned long long>(m_data->mKeys(m_data->m_mCurrentWarm), numContacts);
			m_data->m_mWarmOrder.resize(numContacts);
			b4_cuda::pgsmanifold::gatherWarmKeys(numContacts, warm, sortData, keys, m_data->m_mWarmOrder.getDeviceBuffer(),
												  stream, gCount);
		}
		m_data->m_mWarmInKeyOrder = sortedSlots;
		m_data->m_mWarmPersistent = s.persistentContacts;
		m_data->m_mNumWarm = numContacts;
#ifdef B4_CPU
		m_data->m_recycleValid = sortedSlots && !s.persistentContacts;
		m_data->m_recycleParams = p;
		m_data->m_recycleMasses = masses;
		m_data->m_recycleBodies = numBodies;
#endif
		//	(with the count on the device, numContacts is a capacity, and the next
		//	step's lookups take the count from here)
		m_data->m_mNumWarmOnDevice = gCount != nullptr;
		if (gCount)
		{
			if (m_data->m_mNumWarmGpu.size() < 1)
				m_data->m_mNumWarmGpu.resize(1);
			B4_CUDA_CHECK(cudaMemcpyAsync(m_data->m_mNumWarmGpu.getDeviceBuffer(), gCount, sizeof(int),
										   cudaMemcpyDeviceToDevice, stream));
		}
	}
	else
	{
		m_data->m_mNumWarm = 0;
		m_data->m_mNumWarmOnDevice = false;
#ifdef B4_CPU
		m_data->m_recycleValid = false;
#endif
	}

	if (articulations)
		articulations->endStep(p, args.bodies, states, stream);
	if (!cpuStages)  //	(the CPU backend's stages finalized them)
		b4_cuda::pgsmanifold::finalizeBodies(numBodies, bodies, states, stream, list, gListed, m_bodyPropsGpu);
}

//	World.to's warm starts (b4_SolverWarmStateCUDA.h): the buffers the next step reads, as they are.
namespace
{
//	The first `bytes` bytes of a buffer (whole elements), into state.bytes[name].
template <class T>
void exportBytes(b4_SolverWarmStateCUDA& state, const char* name, const b4_CudaArray<T>& buffer, size_t bytes)
{
	b4_Array<unsigned char>& out = state.bytes[b4_String(name)];
	const size_t count = std::min(bytes / sizeof(T), buffer.size());
	out.resize(count * sizeof(T));
	if (count)
		buffer.copyToHostPointer(reinterpret_cast<T*>(out.data()), count, 0, true);
}

//	state.bytes[name] into a buffer, resized to it; false if there is none.
template <class T>
bool importBytes(const b4_SolverWarmStateCUDA& state, const char* name, b4_CudaArray<T>& buffer)
{
	const b4_Array<unsigned char>* in = state.find(b4_String(name));
	if (!in)
		return false;
	const size_t count = in->size() / sizeof(T);
	buffer.resize(count, false);
	if (count)
		buffer.copyFromHostPointer(reinterpret_cast<const T*>(in->data()), count, 0, true);
	return true;
}

bool checkSize(const b4_SolverWarmStateCUDA& state, const char* name, size_t size)
{
	const long long given = state.value(b4_String("size.") + name, -1);
	if (given != -1 && given != (long long)size)
	{
		b4_ReportErrorf(B4_ERR_INVALID_ARG, "warm starts of another layout: %s has %lld bytes there, %zu here", name,
						given, size);
		return false;
	}
	return true;
}
}  // namespace

void b4_GpuPgsContactSolverCUDA::exportWarmState(b4_SolverWarmStateCUDA& state) const
{
	using namespace b4_cuda::pgsmanifold;
	auto& d = *m_data;
	B4_CUDA_CHECK(cudaStreamSynchronize(d.m_stream));
	state.values["size.WarmContact"] = sizeof(WarmContact);
	state.values["size.WarmImpulse"] = sizeof(WarmImpulse);
	state.values["size.BodyMass"] = sizeof(BodyMass);
	state.values["size.Params"] = sizeof(Params);
	state.values["size.PgsWarmEntry"] = sizeof(b4_cuda::PgsWarmEntry);
	//	The manifold model's cache: the double buffer's current half, m_mNumWarm manifolds (a capacity when the count
	//	stayed on the device, which goes with it).
	const int n = d.m_mNumWarm;
	const int current = d.m_mCurrentWarm;
	state.values["contact.num_warm"] = n;
	state.values["contact.in_key_order"] = d.m_mWarmInKeyOrder;
	state.values["contact.persistent"] = d.m_mWarmPersistent;
	state.values["contact.joint_warm_valid"] = d.m_mJointWarmValid;
	state.values["contact.num_on_device"] = d.m_mNumWarmOnDevice && n > 0;
	if (d.m_mNumWarmOnDevice && n > 0)
		state.values["contact.device_count"] = d.m_mNumWarmGpu.at(0);
	exportBytes(state, "contact.warm", current == 0 ? d.m_mWarm0 : d.m_mWarm1, (size_t)n * sizeof(WarmContact));
	exportBytes(state, "contact.impulses", current == 0 ? d.m_mImpulses0 : d.m_mImpulses1,
				(size_t)n * sizeof(WarmImpulse));
	exportBytes(state, "contact.keys", current == 0 ? d.m_mKeys0 : d.m_mKeys1, (size_t)n * sizeof(unsigned long long));
	if (!d.m_mWarmInKeyOrder)
		exportBytes(state, "contact.order", d.m_mWarmOrder, (size_t)n * sizeof(int));
	//	The bodies' masses of the last step (the CPU backend's recycling test reads them before the next step's) and the
	//	joint bodies (which the soft joints are batched from).
	exportBytes(state, "contact.masses", d.m_mMasses, d.m_mMasses.size());
	exportBytes(state, "contact.joint_bodies", d.m_mJointBodies, d.m_mJointBodies.size());
#ifdef B4_CPU
	if (d.m_recycleValid && d.m_recycleMasses == reinterpret_cast<const BodyMass*>(d.m_mMasses.getDeviceBuffer()))
	{
		state.values["contact.recycle_bodies"] = d.m_recycleBodies;
		b4_Array<unsigned char>& params = state.bytes["contact.recycle_params"];
		params.resize(sizeof(Params));
		memcpy(params.data(), &d.m_recycleParams, sizeof(Params));
	}
#endif
	//	The classic solver's cache: entries and their hash table.
	state.values["classic.num_warm"] = d.m_numWarm;
	state.values["classic.mask"] = d.m_warmMask;
	if (d.m_numWarm > 0)
	{
		exportBytes(state, "classic.cache", d.m_warmCache, d.m_warmCache.size());
		exportBytes(state, "classic.table", d.m_warmTable, d.m_warmTable.size() * sizeof(int));
	}
}

void b4_GpuPgsContactSolverCUDA::importWarmState(const b4_SolverWarmStateCUDA& state)
{
	using namespace b4_cuda::pgsmanifold;
	auto& d = *m_data;
	if (!checkSize(state, "WarmContact", sizeof(WarmContact)) ||
		!checkSize(state, "WarmImpulse", sizeof(WarmImpulse)) ||
		!checkSize(state, "BodyMass", sizeof(BodyMass)) ||
		!checkSize(state, "Params", sizeof(Params)) ||
		!checkSize(state, "PgsWarmEntry", sizeof(b4_cuda::PgsWarmEntry)))
		return;
	B4_CUDA_CHECK(cudaStreamSynchronize(d.m_stream));
	const int current = d.m_mCurrentWarm;
	const int n = (int)state.value("contact.num_warm");
	importBytes(state, "contact.warm", current == 0 ? d.m_mWarm0 : d.m_mWarm1);
	importBytes(state, "contact.impulses", current == 0 ? d.m_mImpulses0 : d.m_mImpulses1);
	importBytes(state, "contact.keys", current == 0 ? d.m_mKeys0 : d.m_mKeys1);
	importBytes(state, "contact.order", d.m_mWarmOrder);
	importBytes(state, "contact.masses", d.m_mMasses);
	importBytes(state, "contact.joint_bodies", d.m_mJointBodies);
	d.m_mNumWarm = n;
	d.m_mWarmInKeyOrder = state.value("contact.in_key_order") != 0;
	d.m_mWarmPersistent = state.value("contact.persistent") != 0;
	d.m_mJointWarmValid = state.value("contact.joint_warm_valid") != 0;
	d.m_mNumWarmOnDevice = state.value("contact.num_on_device") != 0;
	if (d.m_mNumWarmOnDevice)
	{
		const int count = (int)state.value("contact.device_count");
		d.m_mNumWarmGpu.resize(1);
		d.m_mNumWarmGpu.copyFromHostPointer(&count, 1, 0, true);
	}
	//	(the solver bodies are prepared anew, all of them, in the next step)
	d.m_mPreparedStates = nullptr;
	d.m_mPreparedMasses = nullptr;
	d.m_mPreparedBodies = -1;
#ifdef B4_CPU
	//	The recycling test of the CPU backend's narrowphase (with the cache in key order): from a CPU world as it was;
	//	from a CUDA world, which keeps none, no recycling in the first step.
	const b4_Array<unsigned char>* params = state.find("contact.recycle_params");
	d.m_recycleValid = params && params->size() == sizeof(Params) && n > 0 && d.m_mWarmInKeyOrder &&
					   !d.m_mWarmPersistent;
	if (d.m_recycleValid)
	{
		memcpy(&d.m_recycleParams, params->data(), sizeof(Params));
		d.m_recycleMasses = reinterpret_cast<const BodyMass*>(d.m_mMasses.getDeviceBuffer());
		d.m_recycleBodies = (int)state.value("contact.recycle_bodies");
	}
#endif
	d.m_numWarm = (int)state.value("classic.num_warm");
	d.m_warmMask = (int)state.value("classic.mask");
	if (d.m_numWarm > 0 && !(importBytes(state, "classic.cache", d.m_warmCache) &&
							 importBytes(state, "classic.table", d.m_warmTable)))
		d.m_numWarm = 0;
}
