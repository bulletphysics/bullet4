// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/b4_Solver.cpp
Originally written by Takahiro Harada.

Shared GPU spatial sorting and batching for contacts and joints, plus contact
row conversion. See b4_SolverCUDA.h.
*/
#include "bullet4/rigidbody/solver_cuda.h"

#include "bullet4/parallel/bound_search_cuda.h"
#include "bullet4/parallel/prefix_scan_cuda.h"
#include "bullet4/parallel/radix_sort32_cuda.h"
#include "bullet4/rigidbody/kernels/batching_kernels_cuda.h"
#include "bullet4/rigidbody/kernels/batching_kernels_fast_cuda.h"
#include "bullet4/rigidbody/kernels/batching_kernels_new_cuda.h"
#include "bullet4/rigidbody/kernels/solver_setup_cuda.h"
#include "bullet4/rigidbody/kernels/solver_setup2_cuda.h"
#include "bullet4/common/logging.h"
#include "bullet4/common/status.h"

#define B4_SOLVER_WG_SIZE 64

static int b4_SolverBlocks(int n) { return (n + B4_SOLVER_WG_SIZE - 1) / B4_SOLVER_WG_SIZE; }

b4_SolverCUDA::b4_SolverCUDA(int pairCapacity, cudaStream_t stream)
	: m_stream(stream), m_batchSizes(stream), m_nIterations(4), m_batchScratch(stream),
	  m_batchWork(stream),
	  m_batchingMode(B4_BATCHING_PARALLEL)
{
	m_gridDimensions = {B4_SOLVER_N_SPLIT_X, B4_SOLVER_N_SPLIT_Y, B4_SOLVER_N_SPLIT_Z, 0};
	m_sort32 = new b4_RadixSort32CUDA(stream);
	m_scan = new b4_PrefixScanCUDA(stream, B4_SOLVER_N_CELLS + 1);
	m_search = new b4_BoundSearchCUDA(stream, B4_SOLVER_N_CELLS + 1);

	const int sortSize = B4_NEXTMULTIPLEOF(pairCapacity, 512);

	m_sortDataBuffer = new b4_CudaArray<b4_SortData>(stream, sortSize);
	m_contactBuffer2 = new b4_CudaArray<b4_Contact4>(stream);

	m_numConstraints = new b4_CudaArray<unsigned int>(stream, B4_SOLVER_N_CELLS);
	m_numConstraints->resize(B4_SOLVER_N_CELLS);

	m_offsets = new b4_CudaArray<unsigned int>(stream, B4_SOLVER_N_CELLS);
	m_offsets->resize(B4_SOLVER_N_CELLS);
}

void b4_SolverCUDA::setIndependentGroups(int count)
{
	if (count < 0 || count > 65536)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "independent group count must be in [0,65536]");
		return;
	}
	if (count == m_independentGroups) return;
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	m_independentGroups = count;
	const int cells = getNumCells();
	m_numConstraints->resize(cells);
	m_offsets->resize(cells);
	m_batchSizes.resize(cells);
	delete m_search;
	m_search = new b4_BoundSearchCUDA(m_stream, cells + 1);
	delete m_scan;
	m_scan = new b4_PrefixScanCUDA(m_stream, cells + 1);
}

void b4_SolverCUDA::setGridDimensions(int x, int y, int z)
{
	//	X and Z must be powers of two >= 2; Y may be 1 (2D 4-colour checkerboard) or a power of two >= 2 (3D 8-colour).
	if (x < 2 || x > 65536 || (x & (x - 1)) || z < 2 || z > 65536 || (z & (z - 1)) ||
		y < 1 || y > 65536 || (y & (y - 1)))
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "solver grid dimensions must be powers of two (x,z >= 2; y >= 1)");
		return;
	}
	if ((long long)x * y * z > 65536)
	{
		b4_ReportError(B4_ERR_INVALID_ARG, "solver grid must contain at most 65536 cells");
		return;
	}
	if (x == m_gridDimensions.x && y == m_gridDimensions.y && z == m_gridDimensions.z)
		return;
	B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	m_gridDimensions = {x, y, z, 0};
	const int cells = getNumCells();
	m_numConstraints->resize(cells);
	m_offsets->resize(cells);
	m_batchSizes.resize(cells);
	delete m_search;
	m_search = new b4_BoundSearchCUDA(m_stream, cells + 1);
	// Reserve the scan scratch here too; growing it during graph capture
	// would invalidate the first capture after a grid expansion.
	delete m_scan;
	m_scan = new b4_PrefixScanCUDA(m_stream, cells + 1);
}

b4_SolverCUDA::~b4_SolverCUDA()
{
	delete m_offsets;
	delete m_numConstraints;
	delete m_sortDataBuffer;
	delete m_contactBuffer2;

	delete m_sort32;
	delete m_scan;
	delete m_search;
}

void b4_SolverCUDA::convertToConstraints(const b4_CudaArray<b4_RigidBodyData>* bodyBuf,
										const b4_CudaArray<b4_InertiaData>* shapeBuf,
										b4_CudaArray<b4_Contact4>* contactsIn, b4_CudaArray<b4_GpuConstraint4>* contactCOut,
										void* additionalData, int nContacts, const ConstraintCfg& cfg, const int* gNumContacts, int launchContacts)
{
	(void)additionalData;
	contactCOut->resize(nContacts);

	B4_PROFILE("gpu m_contactToConstraintKernel");

	b4_cuda::ContactToConstraintKernel(
		b4_SolverBlocks(launchContacts > 0 ? launchContacts : nContacts), B4_SOLVER_WG_SIZE,
		reinterpret_cast<b4_cuContact4Data*>(contactsIn->getDeviceBuffer()),
		reinterpret_cast<b4_cuRigidBodyData_t*>(bodyBuf->getDeviceBuffer()),
		reinterpret_cast<b4_cuInertiaData_t*>(shapeBuf->getDeviceBuffer()),
		reinterpret_cast<b4_cuContactConstraint4_t*>(contactCOut->getDeviceBuffer()),
		nContacts, cfg.m_dt, cfg.m_positionDrift, cfg.m_positionConstraintCoeff, m_stream, gNumContacts);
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

void b4_SolverCUDA::reserveForContacts(int maxContacts)
{
	if (maxContacts <= 0)
		return;

	b4_ReserveKeepingSize(*m_sortDataBuffer, maxContacts);
	b4_ReserveKeepingSize(*m_contactBuffer2, maxContacts);
	b4_ReserveKeepingSize(m_batchScratch, maxContacts);
	b4_ReserveKeepingSize(m_batchWork, maxContacts);
	b4_ReserveKeepingSize(m_batchSizes, getNumCells());
	m_sort32->reserveForSize(maxContacts);
}

void b4_SolverCUDA::batchContacts(b4_CudaArray<b4_Contact4>* contacts, int nContacts, b4_CudaArray<unsigned int>* nNative,
								 b4_CudaArray<unsigned int>* offsetsNative, int staticIdx)
{
	(void)nContacts;
	int numWorkItems = 64 * nNative->size();

	B4_PROFILE("batch generation");

	m_batchSizes.resize(nNative->size());

	//	launch1D(numWorkItems, 64) in the original: one work group per cell.
	const int blocks = numWorkItems / B4_SOLVER_WG_SIZE;

	if (m_batchingMode == B4_BATCHING_PARALLEL)
	{
		m_batchScratch.resize(m_contactBuffer2->size());
		m_batchWork.resize(m_contactBuffer2->size());
		b4_cuda::CreateBatchesFast(blocks,
								  reinterpret_cast<b4_cuContact4Data*>(m_contactBuffer2->getDeviceBuffer()),
								  reinterpret_cast<b4_cuContact4Data*>(m_batchScratch.getDeviceBuffer()),
								  m_batchWork.getDeviceBuffer(),
								  nNative->getDeviceBuffer(), offsetsNative->getDeviceBuffer(),
								  m_batchSizes.getDeviceBuffer(), staticIdx, m_stream, m_extraBodies);
	}
	else if (m_batchingMode == B4_BATCHING_SERIAL_PORT)
	{
		b4_cuda::CreateBatchesNew(blocks, B4_SOLVER_WG_SIZE,
								 reinterpret_cast<b4_cuContact4Data*>(m_contactBuffer2->getDeviceBuffer()),
								 nNative->getDeviceBuffer(), offsetsNative->getDeviceBuffer(),
								 m_batchSizes.getDeviceBuffer(), staticIdx, m_stream);
	}
	else
	{
		b4_cuda::CreateBatches(blocks, B4_SOLVER_WG_SIZE,
							  reinterpret_cast<const b4_cuContact4Data*>(contacts->getDeviceBuffer()),
							  reinterpret_cast<b4_cuContact4Data*>(m_contactBuffer2->getDeviceBuffer()),
							  nNative->getDeviceBuffer(), offsetsNative->getDeviceBuffer(),
							  m_batchSizes.getDeviceBuffer(), staticIdx, m_stream);
	}
}

void b4_SolverCUDA::sortAndBatch(b4_CudaArray<b4_Contact4>* contacts, int nContacts,
							  int staticIdx, const int* gNumContacts, int launchContacts)
{
	if (!launchContacts) launchContacts = nContacts;
	const int launchBlocks = b4_SolverBlocks(launchContacts);
	const int numCells = m_numConstraints->size();
	m_contactBuffer2->resize(nContacts);
	{  //	3. sort by cell idx
		B4_PROFILE("gpuRadixSort");
		//	The key here is a cell index, so it needs far fewer than 32 bits and
		//	the sort needs far fewer passes - each pass is three kernel launches.
		//	The padding setSortDataKernel writes past the real count uses
		//	0xffffffff, which still masks to more than any cell index, so it goes
		//	on sorting to the tail.
		// The radix sorter leaves its result in the input only after an
		// even number of four-bit passes. Include the padding sentinel.
		int cellKeyBits = 8;
		while ((1 << cellKeyBits) <= numCells)
			cellKeyBits += 8;
		//	(with the count on the device, only that many, padded to 256: the rest
		//	is padding already)
		if (gNumContacts)
			m_sort32->execute(*m_sortDataBuffer, gNumContacts, getenv("B4_FULL_SORT") ? 32 : cellKeyBits);
		else
			m_sort32->execute(*m_sortDataBuffer, getenv("B4_FULL_SORT") ? 32 : cellKeyBits);
	}

	{  //	4. find entries
		B4_PROFILE("gpuBoundSearch");
		//	nSrc is the launch width, gNumContacts the count the kernels actually
		//	compare against, so this grid stays the same size across steps too.
		m_search->execute(*m_sortDataBuffer, launchContacts,
											   *m_numConstraints, numCells, b4_BoundSearchCUDA::COUNT,
											   gNumContacts);
		m_scan->execute(*m_numConstraints, *m_offsets, numCells);
	}

	if (nContacts)
	{  //	5. sort constraints by cellIdx
		B4_PROFILE("gpu m_reorderContactKernel");

		b4_cuInt4 cdata;
		cdata.x = nContacts;
		cdata.y = 0;
		cdata.z = 0;
		cdata.w = 0;

		b4_cuda::ReorderContactKernel(launchBlocks, B4_SOLVER_WG_SIZE,
									 reinterpret_cast<b4_cuContact4Data*>(contacts->getDeviceBuffer()),
									 reinterpret_cast<b4_cuContact4Data*>(m_contactBuffer2->getDeviceBuffer()),
									 reinterpret_cast<b4_cuInt2*>(m_sortDataBuffer->getDeviceBuffer()),
									 cdata, m_stream, gNumContacts);
	}

	if (nContacts)
	{
		B4_PROFILE("gpu m_copyConstraintKernel");
		b4_cuInt4 cdata;
		cdata.x = nContacts;
		cdata.y = 0;
		cdata.z = 0;
		cdata.w = 0;

		b4_cuda::CopyConstraintKernel(launchBlocks, B4_SOLVER_WG_SIZE,
									 reinterpret_cast<b4_cuContact4Data*>(m_contactBuffer2->getDeviceBuffer()),
									 reinterpret_cast<b4_cuContact4Data*>(contacts->getDeviceBuffer()),
									 cdata, m_stream, gNumContacts);
	}

	if (nContacts)
	{
		B4_PROFILE("gpu batchContacts");

		batchContacts(contacts, nContacts,
										   m_numConstraints, m_offsets,
										   staticIdx);
	}
}
