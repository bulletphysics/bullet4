// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
A parallel replacement for Bullet3's constraint batching.

NOT A PORT. The two batching kernels b4_OpenCL ships are both unsatisfactory:

  * `CreateBatches` (batchingKernels.cl) uses all 64 lanes, but fills a ring
    buffer with LDS atomics and no barrier before the consume step. Measured on
    the unmodified OpenCL kernel, 256 constraints in produced 175 output entries
    of which 173 were distinct - it both drops and duplicates constraints.
  * `CreateBatchesNew` (batchingKernelsNew.cl) is correct and is what the solver
    actually selects, but its entire body sits inside `if (lIdx == 0)`: one
    thread per work group does a serial greedy sweep while the other 63 idle.

This kernel does the same job - greedy graph colouring of the contacts in each
solver cell - using the whole block, losing nothing and duplicating nothing.

WHAT THE SOLVER REQUIRES
------------------------
`BatchSolveKernelContact` walks a cell with a persistent per-lane cursor:

    int idx = start + lIdx;                     // lIdx in [0,32)
    while (curBatch < maxBatch) {
        for (; idx < end; ) {
            if (gConstraints[idx].m_batchIdx == curBatch) { solve(idx); idx += 32; }
            else break;
        }
        __syncwarp(); curBatch++;
    }

So the constraints of a cell must be laid out contiguously and in ascending
batch order, and within one batch every position runs concurrently except
positions exactly 32 apart, which land on the same lane and are therefore
serialised. The original 64-lane solver also allowed this.
`CreateBatchesNew` attempts to exploit it by clearing its occupancy bitfield
every 64 constraints *within a batch* - but those windows are aligned to the
batch start, not to the lane index, so for batches longer than 64 it can place
two constraints sharing a body in different lanes of the same batch.

This kernel uses the stricter and unambiguously safe rule: **a non-static body
appears at most once per batch**. Static bodies never conflict. A record names
two bodies, or four with `extraBodies` (cloth.py's sphere-triangle contacts).

DETERMINISM
-----------
Winners are chosen with atomicMax over the constraint index, and the output is
compacted with an ordered block scan, so the result does not depend on thread
scheduling: the same input always produces the same batches in the same order.
`CreateBatchesNew` is deterministic too (being serial); `CreateBatches` is not.
*/
#ifndef B4_BATCHING_KERNELS_FAST_CUDA_H
#define B4_BATCHING_KERNELS_FAST_CUDA_H

#include "bullet4/shared/contact4_data.h"

namespace b4_cuda
{
//	One block per solver cell; this is the block size, unrelated to the solver's
//	32-wide lane structure.
const int B4_BATCHING_FAST_BLOCK_SIZE = 256;

///	Batches the constraints of each cell in place.
///
///	@param gConstraints  cell-major contact array, reordered in place
///	@param gScratch      scratch of the same size as gConstraints
///	@param gWork         scratch of one int4 per constraint
///	@param gN            per-cell constraint count
///	@param gStart        per-cell offset into gConstraints
///	@param batchSizes    out: number of batches produced for each cell
///	@param staticIdx     body index treated as static (never conflicts)
///	@param extraBodies   records carry up to two more bodies in m_unused1/m_unused2
///	                     (>= 0: a dynamic body; < 0: static or none), for constraints
///	                     between more than two bodies
void CreateBatchesFast(int numCells, b4_cuContact4Data* gConstraints, b4_cuContact4Data* gScratch, int4* gWork,
					   const unsigned int* gN, const unsigned int* gStart, int* batchSizes, int staticIdx,
					   cudaStream_t stream = 0, bool extraBodies = false);

}  // namespace b4_cuda

#endif  //B4_BATCHING_KERNELS_FAST_CUDA_H
