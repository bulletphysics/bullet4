// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of bullet4/rigidbody/kernels/solverSetup2.cl
Originally written by Takahiro Harada (AMD) / Erwin Coumans.
*/
#ifndef B4_SOLVER_SETUP2_CUDA_H
#define B4_SOLVER_SETUP2_CUDA_H

#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/solver_prelude.h"

namespace b4_cuda
{
void ReorderContactKernel(int blocks, int blockSize, struct b4_cuContact4Data* in, struct b4_cuContact4Data* out,
						  b4_cuInt2* sortData, b4_cuInt4 cb, cudaStream_t stream = 0, const int* gCount = 0);

void SetDeterminismSortDataChildShapeB(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
									   b4_cuInt2* sortDataOut, int nContacts, cudaStream_t stream = 0, const int* gCount = 0);
void SetDeterminismSortDataChildShapeA(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
									   b4_cuInt2* sortDataInOut, int nContacts, cudaStream_t stream = 0, const int* gCount = 0);
void SetDeterminismSortDataBodyA(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
								 b4_cuInt2* sortDataInOut, int nContacts, cudaStream_t stream = 0, const int* gCount = 0);
//	Keys of the body fields, in their unsigned order but in [0, 2 numBodies): bodyB's,
//	bodyA's << shiftA, or both; seed: the values are the contacts' indices (else
//	sortDataInOut's values, from an earlier sort).
void SetDeterminismSortDataBodies(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
								  b4_cuInt2* sortDataInOut, int nContacts, int numBodies, bool bodyB, bool bodyA,
								  int shiftA, bool seed, cudaStream_t stream = 0, const int* gCount = 0);
void SetDeterminismSortDataBodyB(int blocks, int blockSize, struct b4_cuContact4Data* contactsIn,
								 b4_cuInt2* sortDataInOut, int nContacts, cudaStream_t stream = 0, const int* gCount = 0);

void SetSortDataKernel(int blocks, int blockSize, struct b4_cuContact4Data* gContact, Body* gBodies,
					   b4_cuInt2* gSortDataOut, int nContacts, float scale, b4_cuInt4 nSplit, int staticIdx,
					   cudaStream_t stream = 0, const int* gCount = 0, const int* bodyGroups = nullptr, int numGroups = 0);

void CopyConstraintKernel(int blocks, int blockSize, struct b4_cuContact4Data* gIn, struct b4_cuContact4Data* gOut,
						  b4_cuInt4 cb, cudaStream_t stream = 0, const int* gCount = 0);

//	The determinism sort by CUB's radix sort (8 bits a pass) on 64-bit keys, in two stable sorts: by (childA,
//	childB) if children, then by the bodies' keys (bodyA's << bodyBits | bodyB's, see SetDeterminismSortDataBodies),
//	so the contacts end in the order of the four 32-bit sorts. n: the capacity the launches cover (past the count,
//	keys of all ones sort last); keys and values: two arrays of n each; temp: CUB's storage of tempBytes. With
//	temp null, only returns the bytes it needs. Leaves the sorted contacts' indices in values[1].
size_t DeterminismSortCub(const struct b4_cuContact4Data* contacts, unsigned long long* const keys[2],
						  int* const values[2], int n, int numBodies, int bodyBits, bool children, void* temp,
						  size_t tempBytes, cudaStream_t stream, const int* gCount);
//	out[i] = in[order[i]] for i below the count.
void ReorderContacts(const struct b4_cuContact4Data* in, struct b4_cuContact4Data* out, const int* order, int n,
					 cudaStream_t stream, const int* gCount);

}  // namespace b4_cuda

#endif  //B4_SOLVER_SETUP2_CUDA_H
