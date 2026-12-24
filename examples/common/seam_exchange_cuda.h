// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The seam exchange of a scene split across GPUs (world_split.py, split_step.inc): the bodies in the band of a
cut exist in both neighbouring worlds, and the world that owns a body - the side of the cut it started the
step on - is authoritative. The merge runs on the GPUs: each side copies in the other's band, over NVLink
when the two GPUs have peer access and staged by the driver otherwise, and this kernel keeps each record
from its owner and works out the owners for the next step - on both sides alike, so both end with the same
records and agree on the owners.
*/
#ifndef B4_SEAM_EXCHANGE_CUDA_H
#define B4_SEAM_EXCHANGE_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
///	`a` holds the band of the world on the current device, `b` the neighbour's band already copied to this
///	device; both are `n` records of `recordSize` bytes. Bit 0 of `ownsA[i]` says whether the world of `a`
///	owns body i: where it does `a`'s record is kept, otherwise `b`'s replaces it. Bit 1 pins the owner (a
///	body of a jointed group stays with the world that has its joints); otherwise afterwards bit 0 is whether
///	the merged record's x (a float at `posOffset` bytes) is on this world's side of `cut`, the owner for the
///	next step: below it for the world left of the cut (ownerBelowCut), at or above it for the one right of it.
void SeamMerge(unsigned char* a, const unsigned char* b, unsigned char* ownsA, int n, int recordSize, int posOffset,
			   double cut, cudaStream_t stream, bool ownerBelowCut = true);

///	Scenes split across GPUs render from several worlds. Packs the transforms of the bodies a world is
///	responsible for: body i goes to slot slots[i] (negative: not at all) of the output arrays, at
///	`base + slot`. The outputs are float4 positions and orientations, like the render instance buffer.
void PackTransforms(const void* bodies, const int* slots, void* positions, void* orientations, int numBodies, int base,
					cudaStream_t stream);

///	positions/orientations[base + ids[k]] = packed[k], for k in [0, n).
void ScatterTransforms(const void* packedPositions, const void* packedOrientations, const int* ids,
					   void* positions, void* orientations, int n, int base, cudaStream_t stream);
}  // namespace b4_cuda

#endif
