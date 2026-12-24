// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's contact recycling before the narrowphase, as Box3D's collide step does it: the manifold solver
(b4_GpuPgsContactSolverCUDA) reuses a manifold as it stands while its pair has barely moved since it was built - the
test in prepareContacts - and on the CPU the narrowphase asks that same test first, so such a pair skips its
separating axes and clipping (b4_cuda::hullHullContactsCpu). recycled() fills the contact with the manifold the solver
will reuse (its points where the bodies have carried the anchors), or leaves it as it was. The pipeline passes the solver's test to the narrowphase each step (b4_GpuRigidBodyPipelineCUDA::computeContacts).
*/
#ifndef B4_CPU_RECYCLE_H
#define B4_CPU_RECYCLE_H

struct b4_cuContact4Data;
struct b4_cuRigidBodyData;
struct b4_cuInt2;

namespace b4_cpu
{
struct RecycleTest
{
	//	contact: its bodies' fields and children set. Returns the manifold's entry in the solver's cache plus one (0: not
	//	recycled), which the narrowphase leaves in the contact's m_unused2 for prepareContacts, so it does not look the
	//	pair up and test it again; the narrowphase clears m_unused2 of every other contact. cursor: the caller's, from one
	//	pair to the next in their order (-1 to start), where the search of the cache starts.
	int (*recycled)(void* context, b4_cuContact4Data& contact, const b4_cuRigidBodyData* bodies, int* cursor);
	//	The narrowphase's contacts, all of them, as the determinism sort orders them, with their slots stamped (m_unused1:
	//	the index) and their bodies' fields in bodies (null: none such this step - said before the narrowphase writes),
	//	so the sort neither checks them nor reads them again for colouring.
	void (*written)(void* context, const b4_cuContact4Data* contacts, int count, const b4_cuInt2* bodies);
	void* context;
};
}  // namespace b4_cpu

#endif  //B4_CPU_RECYCLE_H
