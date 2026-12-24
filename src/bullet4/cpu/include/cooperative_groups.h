// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's stand-in for <cooperative_groups.h>: the thread block and its tiles of up to a warp, on the fiber
scheduler's barrier and warp collectives (a tile is a group of lanes within one warp).
*/
#ifndef B4_CPU_COOPERATIVE_GROUPS_H
#define B4_CPU_COOPERATIVE_GROUPS_H

#include <cuda_runtime.h>

namespace cooperative_groups
{
struct thread_block
{
	void sync() const { __syncthreads(); }
	unsigned int thread_rank() const { return (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x; }
	unsigned int size() const { return blockDim.x * blockDim.y * blockDim.z; }
};
inline thread_block this_thread_block() { return thread_block(); }

template <unsigned int G>
struct thread_block_tile
{
	static_assert(G > 0 && G <= 32 && (G & (G - 1)) == 0, "tiles of a power of two up to a warp");
	unsigned int rank() const { return this_thread_block().thread_rank(); }
	unsigned int lane() const { return rank() & 31u; }
	//	the tile's lanes within the warp
	unsigned int mask() const { return G == 32 ? 0xffffffffu : ((1u << G) - 1u) << (lane() & ~(G - 1u)); }
	unsigned int thread_rank() const { return rank() & (G - 1u); }
	unsigned int size() const { return G; }
	unsigned int meta_group_rank() const { return rank() / G; }
	void sync() const { __syncwarp(mask()); }
	template <class T>
	T shfl(T v, int source) const { return __shfl_sync(mask(), v, source, (int)G); }
	template <class T>
	T shfl_up(T v, unsigned int delta) const { return __shfl_up_sync(mask(), v, delta, (int)G); }
	template <class T>
	T shfl_down(T v, unsigned int delta) const { return __shfl_down_sync(mask(), v, delta, (int)G); }
	template <class T>
	T shfl_xor(T v, int laneMask) const { return __shfl_xor_sync(mask(), v, laneMask, (int)G); }
	//	bit i: the tile's lane i
	unsigned int ballot(int p) const { return (__ballot_sync(mask(), p) >> (lane() & ~(G - 1u))) & (G == 32 ? 0xffffffffu : (1u << G) - 1u); }
	int any(int p) const { return __any_sync(mask(), p); }
	int all(int p) const { return __all_sync(mask(), p); }
};
template <unsigned int G>
inline thread_block_tile<G> tiled_partition(const thread_block&)
{
	return thread_block_tile<G>();
}
}  // namespace cooperative_groups

#endif  //B4_CPU_COOPERATIVE_GROUPS_H
