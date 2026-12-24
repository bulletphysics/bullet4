// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Parallel constraint batching. See b4_BatchingKernelsFastCUDA.h for why this
exists and what contract it has to satisfy.
*/
#include "batching_kernels_fast_cuda.h"
#include "bullet4/shared/launch.h"
#ifdef B4_CPU
#include "bullet4/common/array.h"
#include <cstdlib>
#include <cstring>
#endif

namespace b4_cuda
{
namespace
{
const int kBlockSize = B4_BATCHING_FAST_BLOCK_SIZE;

//	Occupancy table, one slot per hashed body index. A collision between two
//	distinct bodies costs an extra batch but never produces a wrong batching, so
//	the table only has to be big enough to keep collisions rare: dense cells
//	carry upwards of a thousand constraints, and at 2048 slots the resulting
//	~45% load factor measurably inflated the batch count.
const int kTableBits = 13;
const int kTableSize = 1 << kTableBits;  //	8192 slots, 32 KiB
const int kUsedWords = kTableSize / 32;  //	one bit per slot

//	Contention slots hold (generation << kIndexBits) | constraintIndex rather
//	than a bare index, so the table does not have to be cleared between
//	sub-rounds: a token from an older generation is numerically smaller, loses
//	the atomicMax, and never compares equal to the current sub-round's token.
const int kIndexBits = 24;
const int kMaxGeneration = 120;

__device__ __forceinline__ int hashBody(int body)
{
	//	Fibonacci hashing: cheap, and spreads the near-consecutive body indices
	//	the broadphase produces much better than a plain modulo.
	unsigned int h = (unsigned int)body * 2654435761u;
	return (int)((h >> (32 - kTableBits)) & (kTableSize - 1));
}

///	Exclusive prefix sum of `value` across the block, returning this thread's sum
///	in `outPrefix` and the block total in `outTotal`.
__device__ __forceinline__ void blockExclusiveScan(int value, int* scratch, int& outPrefix, int& outTotal)
{
	const int tid = threadIdx.x;
	scratch[tid] = value;
	__syncthreads();

	for (int offset = 1; offset < kBlockSize; offset <<= 1)
	{
		int add = (tid >= offset) ? scratch[tid - offset] : 0;
		__syncthreads();
		scratch[tid] += add;
		__syncthreads();
	}

	outTotal = scratch[kBlockSize - 1];
	outPrefix = scratch[tid] - value;  //	inclusive -> exclusive
	__syncthreads();
}

//	Up to four hashed body slots of a packed work entry: x, y, and with extra
//	bodies the two 16-bit halves of w (stored + 1, so 0 means "none").
__device__ __forceinline__ int slotsOf(const int4& w, int* slot)
{
	int n = 0;
	if (w.x >= 0) slot[n++] = w.x;
	if (w.y >= 0) slot[n++] = w.y;
	if (w.w & 0xffff) slot[n++] = (w.w & 0xffff) - 1;
	if (w.w >> 16) slot[n++] = (w.w >> 16) - 1;
	return n;
}

__global__ void createBatchesFastImpl(b4_cuContact4Data* gConstraints, b4_cuContact4Data* gScratch, int4* gWork,
									  const unsigned int* gN, const unsigned int* gStart, int* batchSizes,
									  int staticIdx, int extraBodies)
{
	const int cell = blockIdx.x;
	const int tid = threadIdx.x;

	const int numConstraints = (int)gN[cell];
	//	Constraint indices share an int with the generation counter.
	if (numConstraints == 0 || numConstraints >= (1 << kIndexBits))
	{
		if (tid == 0)
			batchSizes[cell] = 0;
		return;
	}

	const int start = (int)gStart[cell];
	b4_cuContact4Data* cs = gConstraints + start;
	b4_cuContact4Data* out = gScratch + start;
	int4* work = gWork + start;

	__shared__ int sTable[kTableSize];  //	per sub-round contention
	__shared__ int sUsed[kUsedWords];   //	bodies already taken by this batch
	__shared__ int sScan[kBlockSize];
	__shared__ int sOutCursor;
	__shared__ int sAccepted;
	__shared__ int sMultiRemaining;
	__shared__ int sMaxBatch;

	if (tid == 0)
	{
		sOutCursor = 0;
		sMultiRemaining = 0;
	}
	__syncthreads();

	//	Pull the two body slots out of the 96-byte contact struct once. The round
	//	loop below touches every constraint several times, and reading 16 packed
	//	bytes instead of three fields scattered across a 96-byte stride is what
	//	keeps it off the memory system.
	//	  work[i] = (slotA, slotB, batch, unused), slot == -1 meaning "static".
	int localMulti = 0;
	for (int i = tid; i < numConstraints; i += kBlockSize)
	{
		const int bodyAS = cs[i].m_bodyAPtrAndSignBit;
		const int bodyBS = cs[i].m_bodyBPtrAndSignBit;
		const bool aStatic = (bodyAS < 0) || (bodyAS == staticIdx);
		const bool bStatic = (bodyBS < 0) || (bodyBS == staticIdx);

		int4 w;
		w.x = aStatic ? -1 : hashBody(bodyAS < 0 ? -bodyAS : bodyAS);
		w.y = bStatic ? -1 : hashBody(bodyBS < 0 ? -bodyBS : bodyBS);
		w.z = -1;  //	unassigned
		w.w = 0;
		//	Records of constraints between more than two bodies (cloth.py's sphere-triangle
		//	contacts) carry two more non-negative body indices in m_unused1/m_unused2;
		//	negative means static or none. Ordinary contacts leave these fields undefined,
		//	so they are read only when the caller asks for it.
		if (extraBodies)
		{
			const int c = cs[i].m_unused1, d = cs[i].m_unused2;
			if (c >= 0 && c != staticIdx) w.w |= hashBody(c) + 1;
			if (d >= 0 && d != staticIdx) w.w |= (hashBody(d) + 1) << 16;
		}
		work[i] = w;
		int slot[4];
		if (slotsOf(w, slot) >= 2)
			localMulti++;
	}
	if (localMulti)
		atomicAdd(&sMultiRemaining, localMulti);
	for (int i = tid; i < kTableSize; i += kBlockSize)
		sTable[i] = 0;

	__syncthreads();

	int batchIdx = 0;
	int numAssigned = 0;
	int generation = 0;
	while (numAssigned < numConstraints)
	{
		//	Fast path once no remaining unassigned constraint touches 2+ dynamic bodies:
		//	every remaining constraint touches at most 1 hashed body slot, so slots never
		//	contend across bodies and descending-index greedy assignment produces the exact
		//	same batch assignment in O(N) instead of O(N * maxDegree) MIS rounds.
		if (sMultiRemaining == 0)
		{
			for (int k = tid; k < kTableSize; k += kBlockSize)
				sTable[k] = batchIdx;
			__syncthreads();

			if (tid == 0)
			{
				int maxBatch = batchIdx;
				for (int i = numConstraints - 1; i >= 0; --i)
				{
					if (work[i].z != -1)
						continue;
					int slot[4];
					const int ns = slotsOf(work[i], slot);
					const int b = (ns == 0) ? batchIdx : sTable[slot[0]]++;
					work[i].z = b;
					if (b + 1 > maxBatch)
						maxBatch = b + 1;
				}
				sMaxBatch = maxBatch;
			}
			__syncthreads();

			const int maxBatch = sMaxBatch;
			const int span = maxBatch - batchIdx;
			if (span <= kTableSize)
			{
				for (int k = tid; k < span; k += kBlockSize)
					sTable[k] = 0;
				__syncthreads();

				for (int i = tid; i < numConstraints; i += kBlockSize)
				{
					const int b = work[i].z;
					if (b >= batchIdx)
						atomicAdd(&sTable[b - batchIdx], 1);
				}
				__syncthreads();

				if (tid == 0)
				{
					int cur = sOutCursor;
					for (int k = 0; k < span; ++k)
					{
						const int cnt = sTable[k];
						sTable[k] = cur;
						cur += cnt;
					}
					for (int i = 0; i < numConstraints; ++i)
					{
						const int b = work[i].z;
						if (b >= batchIdx)
							work[i].w = sTable[b - batchIdx]++;
					}
					sOutCursor = cur;
				}
				__syncthreads();

				for (int i = tid; i < numConstraints; i += kBlockSize)
				{
					const int b = work[i].z;
					if (b >= batchIdx)
					{
						b4_cuContact4Data c = cs[i];
						c.m_batchIdx = b;
						out[work[i].w] = c;
					}
				}
				__syncthreads();
			}
			else
			{
				for (int b = batchIdx; b < maxBatch; ++b)
				{
					for (int tileStart = 0; tileStart < numConstraints; tileStart += kBlockSize)
					{
						const int i = tileStart + tid;
						const int take = (i < numConstraints && work[i].z == b) ? 1 : 0;

						int prefix = 0;
						int total = 0;
						blockExclusiveScan(take, sScan, prefix, total);

						if (take)
						{
							b4_cuContact4Data c = cs[i];
							c.m_batchIdx = b;
							out[sOutCursor + prefix] = c;
						}
						__syncthreads();

						if (tid == 0)
							sOutCursor += total;
						__syncthreads();
					}
				}
			}

			batchIdx = maxBatch;
			numAssigned = numConstraints;
			break;
		}

		for (int i = tid; i < kUsedWords; i += kBlockSize)
			sUsed[i] = 0;
		__syncthreads();

		//	Fill the batch until nothing more can be added, so it is a maximal
		//	independent set. A single claim/accept pass only accepts constraints
		//	that are a local maximum among their neighbours - for a chain of
		//	contacts, about a third of them - which produced two to three times
		//	more batches than necessary, and the solver's cost is proportional to
		//	the batch count.
		int acceptedInBatch = 0;
		for (;;)
		{
			//	--- claim ------------------------------------------------------
			generation++;
			if (generation > kMaxGeneration)
			{
				for (int i = tid; i < kTableSize; i += kBlockSize)
					sTable[i] = 0;
				generation = 1;
				__syncthreads();
			}
			const int token = generation << kIndexBits;

			for (int i = tid; i < numConstraints; i += kBlockSize)
			{
				const int4 w = work[i];
				if (w.z != -1)
					continue;
				int slot[4];
				const int ns = slotsOf(w, slot);
				//	Already taken by this batch: wait for the next one.
				bool taken = false;
				for (int s = 0; s < ns; ++s)
					taken |= (sUsed[slot[s] >> 5] & (1 << (slot[s] & 31))) != 0;
				if (taken)
					continue;

				//	Highest constraint index wins, so the winner does not depend
				//	on the order the threads happen to run in. The highest still
				//	eligible index wins every slot it contends for, so a sub-round
				//	either accepts something or ends the batch.
				for (int s = 0; s < ns; ++s)
					atomicMax(&sTable[slot[s]], token | i);
			}
			__syncthreads();

			if (tid == 0)
				sAccepted = 0;
			__syncthreads();

			//	--- accept -----------------------------------------------------
			//	A constraint joins the batch only if it holds both of its bodies'
			//	slots. Losing a slot to a hash collision is harmless: it waits.
			int localMultiAccepted = 0;
			for (int i = tid; i < numConstraints; i += kBlockSize)
			{
				int4 w = work[i];
				if (w.z != -1)
					continue;
				int slot[4];
				const int ns = slotsOf(w, slot);
				bool taken = false, won = true;
				for (int s = 0; s < ns; ++s)
				{
					taken |= (sUsed[slot[s] >> 5] & (1 << (slot[s] & 31))) != 0;
					won &= sTable[slot[s]] == (token | i);
				}
				if (taken || !won)
					continue;

				w.z = batchIdx;
				work[i] = w;
				for (int s = 0; s < ns; ++s)
					atomicOr(&sUsed[slot[s] >> 5], 1 << (slot[s] & 31));
				atomicAdd(&sAccepted, 1);
				if (ns >= 2)
					localMultiAccepted++;
			}
			if (localMultiAccepted)
				atomicSub(&sMultiRemaining, localMultiAccepted);
			__syncthreads();

			if (sAccepted == 0)
				break;
			acceptedInBatch += sAccepted;
			__syncthreads();
		}

		//	--- compact --------------------------------------------------------
		//	Append this batch's constraints to the output in ascending index
		//	order, so the layout is a deterministic function of the input.
		for (int tileStart = 0; tileStart < numConstraints; tileStart += kBlockSize)
		{
			const int i = tileStart + tid;
			const int take = (i < numConstraints && work[i].z == batchIdx) ? 1 : 0;

			int prefix = 0;
			int total = 0;
			blockExclusiveScan(take, sScan, prefix, total);

			if (take)
			{
				b4_cuContact4Data c = cs[i];
				c.m_batchIdx = batchIdx;
				out[sOutCursor + prefix] = c;
			}
			__syncthreads();

			if (tid == 0)
				sOutCursor += total;
			__syncthreads();
		}

		numAssigned += acceptedInBatch;
		batchIdx++;
	}

	//	Copy the reordered cell back over the input.
	for (int i = tid; i < numConstraints; i += kBlockSize)
		cs[i] = out[i];

	if (tid == 0)
		batchSizes[cell] = batchIdx;
}

#ifdef B4_CPU
//	The CPU backend's batching: the same batches, a cell to a thread. A sub-round above accepts every eligible
//	constraint that holds the highest index on each of its slots, and repeats until none is eligible, so a batch is
//	the greedy maximal set taken in descending index - what this takes, constraint by constraint. Its constraints
//	then follow in ascending index, as above. (On a CPU the block's 256 threads are fibers, switching at each of the
//	sub-rounds' barriers.)
__global__ void createBatchesSerialImpl(b4_cuContact4Data* gConstraints, b4_cuContact4Data* gScratch, int4* gWork,
										const unsigned int* gN, const unsigned int* gStart, int* batchSizes,
										int staticIdx, int extraBodies, int numCells)
{
	const int cell = blockIdx.x * blockDim.x + threadIdx.x;
	if (cell >= numCells)
		return;
	const int numConstraints = (int)gN[cell];
	if (numConstraints == 0 || numConstraints >= (1 << kIndexBits))
	{
		batchSizes[cell] = 0;
		return;
	}
	const int start = (int)gStart[cell];
	b4_cuContact4Data* cs = gConstraints + start;
	b4_cuContact4Data* out = gScratch + start;
	int4* work = gWork + start;

	//	The unassigned constraints, in descending index.
	static thread_local b4_Array<int> pending;
	pending.resizeNoInit((size_t)numConstraints);
	for (int i = 0; i < numConstraints; ++i)
	{
		const int bodyAS = cs[i].m_bodyAPtrAndSignBit;
		const int bodyBS = cs[i].m_bodyBPtrAndSignBit;
		const bool aStatic = (bodyAS < 0) || (bodyAS == staticIdx);
		const bool bStatic = (bodyBS < 0) || (bodyBS == staticIdx);
		int4 w;
		w.x = aStatic ? -1 : hashBody(bodyAS < 0 ? -bodyAS : bodyAS);
		w.y = bStatic ? -1 : hashBody(bodyBS < 0 ? -bodyBS : bodyBS);
		w.z = -1;
		w.w = 0;
		if (extraBodies)
		{
			const int c = cs[i].m_unused1, d = cs[i].m_unused2;
			if (c >= 0 && c != staticIdx) w.w |= hashBody(c) + 1;
			if (d >= 0 && d != staticIdx) w.w |= (hashBody(d) + 1) << 16;
		}
		work[i] = w;
		pending[numConstraints - 1 - i] = i;
	}

	unsigned int used[kUsedWords];
	int numPending = numConstraints, batchIdx = 0;
	while (numPending)
	{
		memset(used, 0, sizeof(used));
		int kept = 0;
		for (int k = 0; k < numPending; ++k)
		{
			const int i = pending[k];
			int slot[4];
			const int ns = slotsOf(work[i], slot);
			bool taken = false;
			for (int s = 0; s < ns; ++s)
				taken |= (used[slot[s] >> 5] & (1u << (slot[s] & 31))) != 0;
			if (taken)
			{
				pending[kept++] = i;
				continue;
			}
			work[i].z = batchIdx;
			for (int s = 0; s < ns; ++s)
				used[slot[s] >> 5] |= 1u << (slot[s] & 31);
		}
		numPending = kept;
		batchIdx++;
	}

	//	By batch, each in ascending index.
	static thread_local b4_Array<int> offsets;
	offsets.assign((size_t)(batchIdx + 1), 0);
	for (int i = 0; i < numConstraints; ++i)
		offsets[work[i].z + 1]++;
	for (int b = 0; b < batchIdx; ++b)
		offsets[b + 1] += offsets[b];
	for (int i = 0; i < numConstraints; ++i)
	{
		b4_cuContact4Data& c = out[offsets[work[i].z]++];
		c = cs[i];
		c.m_batchIdx = work[i].z;
	}
	memcpy(cs, out, sizeof(b4_cuContact4Data) * numConstraints);
	batchSizes[cell] = batchIdx;
}
#endif

}  // namespace

void CreateBatchesFast(int numCells, b4_cuContact4Data* gConstraints, b4_cuContact4Data* gScratch, int4* gWork,
					   const unsigned int* gN, const unsigned int* gStart, int* batchSizes, int staticIdx,
					   cudaStream_t stream, bool extraBodies)
{
	if (numCells <= 0)
		return;
#ifdef B4_CPU
	//	(B4_CPU_CELL_KERNELS=1: the kernel above, as on a GPU)
	static const bool kernel = getenv("B4_CPU_CELL_KERNELS") && atoi(getenv("B4_CPU_CELL_KERNELS")) != 0;
	if (!kernel)
	{
		B4_LAUNCH(createBatchesSerialImpl, (numCells + 15) / 16, 16, 0, stream)(
			gConstraints, gScratch, gWork, gN, gStart, batchSizes, staticIdx, extraBodies ? 1 : 0, numCells);
		return;
	}
#endif
	B4_LAUNCH_COOP(createBatchesFastImpl, numCells, kBlockSize, 0, stream)(gConstraints, gScratch, gWork, gN, gStart, batchSizes,
															   staticIdx, extraBodies ? 1 : 0);
}

}  // namespace b4_cuda
