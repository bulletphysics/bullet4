// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_Solver.h
Originally written by Takahiro Harada.

b4_SolverCUDA owns the shared GPU spatial sort and batching path used by the
contact and joint solvers. Contact records also carry joint body pairs and
original indices through this path; row generation and solving stay separate.
The unused members of the original -
`solveContactConstraint`, `solveContactConstraintHost` and the host mirror of
the contact/friction solvers behind them - are not carried over; the PGS solver
runs those stages through its own kernels.
*/
#ifndef B4_SOLVER_CUDA_H
#define B4_SOLVER_CUDA_H

#include "bullet4/parallel/cuda_array.h"
#include "bullet4/shared/cuda_math.h"
#include "bullet4/parallel/sort_data.h"

#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/rigidbody/gpu_constraint4.h"

#define B4_NEXTMULTIPLEOF(num, alignment) (((num) / (alignment) + (((num) % (alignment) == 0) ? 0 : 1)) * (alignment))

/// The spatial grid used to batch constraints. The eight checkerboard colours
/// are solved in order, with one work group per cell of the current colour. A larger
/// grid reduces aliasing of distant bodies into the same cell: 16 x 8 x 16 gives
/// 256 independent cells per solve launch, versus 32 with the OpenCL 8 x 4 x 8
/// grid. This matters for large piles even when the cell width stays at 6.
///
/// Each dimension must be a power of two and at least 2. Keep the cell width
/// large enough that constraints in same-colour cells cannot update the same
/// dynamic body.
/// Changing the grid changes batching (and thus floating-point trajectories),
/// but does not change the number or ordering of the contact/friction iterations.
///
/// The default was 16 x 8 x 16 (2048 cells, after b4_OpenCL's 8 x 4 x 8). A
/// solve pass launches one 32-lane group per cell of a colour, so that is 256
/// groups whatever the scene's size; a 60^3 box pile then has ~400 contacts per
/// group to walk in sequence. 32 x 16 x 32 (16384 cells) takes that pile from
/// 18.1 to 14.0 ms/step with an identical result, and costs nothing on small
/// scenes (8^3 and 20^3 unchanged); finer grids gain no more there.
enum
{
	B4_SOLVER_N_SPLIT_X = 32,
	B4_SOLVER_N_SPLIT_Y = 16,
	B4_SOLVER_N_SPLIT_Z = 32,
	B4_SOLVER_N_CELLS = B4_SOLVER_N_SPLIT_X * B4_SOLVER_N_SPLIT_Y * B4_SOLVER_N_SPLIT_Z,
	B4_SOLVER_N_BATCHES = 8,
	B4_MAX_NUM_BATCHES = 128,
};

///	Which constraint-batching kernel b4_SolverCUDA uses. The underlying type is
///	fixed so headers that only need the name can forward-declare it.
enum b4_BatchingModeCUDA : int
{
	///	Parallel replacement for both of Bullet's kernels, and the default here.
	///	See kernels/b4_BatchingKernelsFastCUDA.h.
	B4_BATCHING_PARALLEL = 0,
	///	Faithful port of CreateBatchesNew, the kernel Bullet's solver selects
	///	(`useNewBatchingKernel = true` in b4_Solver.cpp). Correct, but its whole
	///	body runs on one thread per work group.
	B4_BATCHING_SERIAL_PORT,
	///	Faithful port of CreateBatches, the kernel Bullet compiles but never
	///	launches. Parallel, but racy and lossy: it drops and duplicates
	///	constraints. Provided only so the difference can be reproduced.
	B4_BATCHING_LEGACY_RACY,
};

class b4_SolverBaseCUDA
{
public:
	struct ConstraintCfg
	{
		ConstraintCfg(float dt = 0.f) : m_positionDrift(0.005f), m_positionConstraintCoeff(0.2f), m_dt(dt), m_staticIdx(-1) {}

		float m_positionDrift;
		float m_positionConstraintCoeff;
		float m_dt;
		bool m_enableParallelSolve;
		float m_batchCellSize;
		int m_staticIdx;
	};
};

class b4_SolverCUDA : public b4_SolverBaseCUDA
{
public:
	cudaStream_t m_stream;
	b4_cuInt4 m_gridDimensions;
	int m_independentGroups = 0;
	int getNumCells() const { return m_independentGroups ? m_independentGroups : m_gridDimensions.x * m_gridDimensions.y * m_gridDimensions.z; }
	void setGridDimensions(int x, int y, int z);
	void setIndependentGroups(int count);

	b4_CudaArray<unsigned int>* m_numConstraints;
	b4_CudaArray<unsigned int>* m_offsets;
	b4_CudaArray<int> m_batchSizes;

	int m_nIterations;

	class b4_RadixSort32CUDA* m_sort32;
	class b4_BoundSearchCUDA* m_search;
	class b4_PrefixScanCUDA* m_scan;

	b4_CudaArray<b4_SortData>* m_sortDataBuffer;
	b4_CudaArray<b4_Contact4>* m_contactBuffer2;

	///	Scratch for the parallel batcher, which cannot reorder in place.
	b4_CudaArray<b4_Contact4> m_batchScratch;
	///	Packed (bodySlotA, bodySlotB, batch) per constraint, so the batcher's
	///	inner loops do not have to walk the 96-byte contact structs.
	b4_CudaArray<int4> m_batchWork;

	///	Grows every buffer batchContacts() and the sorts would otherwise grow, so a
	///	captured CUDA graph does not hit an allocation. See b4_CudaGraphRegionCUDA.
	void reserveForContacts(int maxContacts);

	b4_BatchingModeCUDA m_batchingMode;
	///	Records carry two more bodies in m_unused1/m_unused2 (see CreateBatchesFast);
	///	requires B4_BATCHING_PARALLEL.
	bool m_extraBodies = false;

	enum
	{
		DYNAMIC_CONTACT_ALLOCATION_THRESHOLD = 2000000,
	};

	b4_SolverCUDA(int pairCapacity, cudaStream_t stream = 0);

	virtual ~b4_SolverCUDA();

	void convertToConstraints(const b4_CudaArray<b4_RigidBodyData>* bodyBuf,
							  const b4_CudaArray<b4_InertiaData>* shapeBuf,
							  b4_CudaArray<b4_Contact4>* contactsIn, b4_CudaArray<b4_GpuConstraint4>* contactCOut,
							  void* additionalData, int nContacts, const ConstraintCfg& cfg,
							  const int* gNumContacts = 0, int launchContacts = 0);

	void batchContacts(b4_CudaArray<b4_Contact4>* contacts, int nContacts, b4_CudaArray<unsigned int>* n,
					   b4_CudaArray<unsigned int>* offsets, int staticIdx);

	/// Shared GPU cell sort, prefix scan, reorder and graph colouring for contacts
	/// and joints. Caller fills m_sortDataBuffer (512-aligned, sentinel padded).
	/// Joints use contact records as body-pair scheduling records, with the original
	/// joint index in m_childIndexA, and reserve one extra cell for long joints.
	void sortAndBatch(b4_CudaArray<b4_Contact4>* records, int count, int staticIdx,
	                  const int* deviceCount = 0, int launchCount = 0);
};

#endif  //B4_SOLVER_CUDA_H
