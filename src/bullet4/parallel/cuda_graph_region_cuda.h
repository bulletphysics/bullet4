// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_CUDA_GRAPH_REGION_CUDA_H
#define B4_CUDA_GRAPH_REGION_CUDA_H

#include <cuda_runtime.h>

#include "cuda_array.h"  //	MMP_CapturedStreamRef

#include <cstring>

///	Replays a fixed sequence of kernel launches as a CUDA graph instead of
///	launching them one at a time.
///
///	The pipeline issues ~253 kernel launches per step, most of them tiny. On an
///	RTX 5090 that costs about 0.6 ms of pure launch overhead against 0.97 ms of
///	actual kernel time, so the launches are roughly a third of a step. Replaying
///	them from a graph removes almost all of that.
///
///	The catch is that a graph bakes in its launch dimensions, and this pipeline
///	sizes most launches from counts that change every step. So rather than capture
///	once, this captures every time and feeds the result to cudaGraphExecUpdate,
///	which re-uses the existing executable graph when only the parameters changed.
///	Measured on 250 launches: 0.60 ms streamed, 0.39 ms captured + updated, 0.11 ms
///	for a pure replay. Updating gives up about half of what a static graph would
///	win, and in exchange nothing in the captured region has to become
///	device-driven.
///
///	Requirements on the captured region, all of which the solver and integrate
///	stages already meet:
///	  - no device-to-host copies and no stream synchronisation,
///	  - no cudaMalloc, so every buffer it touches must already be reserved,
///	  - the same sequence of launches every time; only parameters may change.
///	    A different sequence is handled, just more slowly - the update fails and
///	    the graph is instantiated again.
///
///	Capture needs a real stream: the legacy default stream cannot be captured, so
///	this falls back to plain launching when the stream is 0.
class b4_CudaGraphRegionCUDA
{
public:
	b4_CudaGraphRegionCUDA() : m_exec(0), m_captures(0), m_instantiations(0), m_fallbacks(0), m_replays(0), m_nextSlot(0)
	{
		for (int i = 0; i < kNumSlots; i++)
		{
			m_slots[i].key = 0;
			m_slots[i].exec = 0;
		}
	}

	~b4_CudaGraphRegionCUDA() { reset(); }

	void reset()
	{
		if (m_exec)
		{
			cudaGraphExecDestroy(m_exec);
			m_exec = 0;
		}
		for (int i = 0; i < kNumSlots; i++)
		{
			if (m_slots[i].exec)
				cudaGraphExecDestroy(m_slots[i].exec);
			m_slots[i].exec = 0;
			m_slots[i].key = 0;
		}
	}

	///	Replays a previously captured graph when `key` matches one already held,
	///	and captures a new one otherwise.
	///
	///	This is where the win is: capturing costs as much as launching, because a
	///	capture still issues every launch. Only replaying a graph that was captured
	///	on an earlier step actually removes the launch cost, and that is sound only
	///	while nothing baked into the graph has changed - every buffer pointer, every
	///	launch dimension and every by-value kernel argument. `key` is the caller's
	///	assertion that none of them have; it must fold in everything that varies.
	///
	///	Several keys are kept, because some things alternate rather than settle -
	///	the narrowphase flips between two contact buffers on consecutive steps, so a
	///	single slot would never hit.
	template <class Body>
	void runCached(cudaStream_t stream, bool enabled, unsigned long long key, Body body)
	{
		if (!B4_HAS_CUDA_GRAPHS || !enabled || stream == 0)
		{
			body();
			return;
		}

		for (int i = 0; i < kNumSlots; i++)
		{
			if (m_slots[i].exec && m_slots[i].key == key)
			{
				m_replays++;
				cudaGraphLaunch(m_slots[i].exec, stream);
				return;
			}
		}

		cudaGraph_t graph = 0;
		if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
		{
			cudaGetLastError();
			body();
			return;
		}
		captured(stream, body);
		if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph)
		{
			cudaGetLastError();
			m_fallbacks++;
			body();
			return;
		}
		m_captures++;

		//	Round-robin over the slots; the alternating pattern only needs a couple.
		Slot& slot = m_slots[m_nextSlot];
		m_nextSlot = (m_nextSlot + 1) % kNumSlots;
		if (slot.exec)
		{
			cudaGraphExecDestroy(slot.exec);
			slot.exec = 0;
		}
		if (cudaGraphInstantiate(&slot.exec, graph, 0, 0, 0) != cudaSuccess)
		{
			cudaGetLastError();
			slot.exec = 0;
		}
		else
		{
			slot.key = key;
			m_instantiations++;
		}
		cudaGraphDestroy(graph);

		if (slot.exec)
			cudaGraphLaunch(slot.exec, stream);
		else
		{
			m_fallbacks++;
			body();
		}
	}

	///	Runs `body` on `stream`, through a graph when that is possible and
	///	directly otherwise. `body` must only enqueue work on `stream`.
	template <class Body>
	void run(cudaStream_t stream, bool enabled, Body body)
	{
		//	Stream 0 is the legacy default stream, which cannot be captured.
		if (!B4_HAS_CUDA_GRAPHS || !enabled || stream == 0)
		{
			body();
			return;
		}

		cudaGraph_t graph = 0;
		if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
		{
			cudaGetLastError();
			body();
			return;
		}

		captured(stream, body);

		if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph)
		{
			//	Something in `body` invalidated the capture - most likely an
			//	allocation or a synchronisation. Nothing ran, so run it for real.
			cudaGetLastError();
			reset();
			m_fallbacks++;
			body();
			return;
		}
		m_captures++;

		if (m_exec)
		{
#if CUDART_VERSION >= 12000
			cudaGraphExecUpdateResultInfo info;
			memset(&info, 0, sizeof(info));
			const cudaError_t err = cudaGraphExecUpdate(m_exec, graph, &info);
			const bool updated = (err == cudaSuccess) && (info.result == cudaGraphExecUpdateSuccess);
#else
			cudaGraphNode_t errorNode;
			cudaGraphExecUpdateResult result;
			const cudaError_t err = cudaGraphExecUpdate(m_exec, graph, &errorNode, &result);
			const bool updated = (err == cudaSuccess) && (result == cudaGraphExecUpdateSuccess);
#endif
			if (!updated)
			{
				//	Topology changed: throw the executable graph away and build a
				//	new one below.
				cudaGetLastError();
				reset();
			}
		}

		if (!m_exec)
		{
			if (cudaGraphInstantiate(&m_exec, graph, 0, 0, 0) != cudaSuccess)
			{
				cudaGetLastError();
				m_exec = 0;
			}
			else
			{
				m_instantiations++;
			}
		}

		cudaGraphDestroy(graph);

		if (m_exec)
		{
			cudaGraphLaunch(m_exec, stream);
		}
		else
		{
			//	Could not build a graph at all; the captured work never ran.
			m_fallbacks++;
			body();
		}
	}

	unsigned long long getNumCaptures() const { return m_captures; }
	unsigned long long getNumInstantiations() const { return m_instantiations; }
	unsigned long long getNumFallbacks() const { return m_fallbacks; }
	///	Steps that replayed a cached graph instead of capturing one. This is the
	///	number that has to dominate for graphs to be worth anything.
	unsigned long long getNumReplays() const { return m_replays; }

private:
	///	Runs a capture's body with b4_CapturedStreamRef set, as the step's capture: nothing in it may wait for a
	///	stream (a buffer freed is freed after the graph's launch; the synchronized profile does not wait).
	template <class Body>
	static void captured(cudaStream_t stream, Body& body)
	{
		cudaStream_t& current = b4_CapturedStreamRef();
		const cudaStream_t was = current;
		current = stream;
		body();
		current = was;
	}

	b4_CudaGraphRegionCUDA(const b4_CudaGraphRegionCUDA&);
	b4_CudaGraphRegionCUDA& operator=(const b4_CudaGraphRegionCUDA&);

	enum { kNumSlots = 4 };
	struct Slot
	{
		unsigned long long key;
		cudaGraphExec_t exec;
	};
	Slot m_slots[kNumSlots];

	cudaGraphExec_t m_exec;
	unsigned long long m_captures;
	unsigned long long m_instantiations;
	unsigned long long m_fallbacks;
	unsigned long long m_replays;
	int m_nextSlot;
};

#endif  //B4_CUDA_GRAPH_REGION_CUDA_H
