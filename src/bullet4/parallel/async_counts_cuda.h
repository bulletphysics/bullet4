// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Counts read back from the device without waiting for it, for the capacities that
follow them (the broadphase's pairs, the narrowphase's contacts, the robots'
manifolds): each step's issue() launches a kernel that writes its counts into the
next of a ring of slots in host memory mapped for the device, with the step's
sequence number, and poll() takes the slots of the steps at least
stepsInFlight() back, oldest first.

Exactly those, waiting for them if need be (b4_GpuRigidBodyPipelineCUDA keeps at
most that many steps in flight, so they are normally written): which counts a
step knows, and so its capacities and what does not fit them, then do not depend
on how far the host is ahead of the device, and a simulation is deterministic.

A kernel, rather than copies and an event: it captures into a step's CUDA graph
(an event recorded in a capture is no node of the graph), and polling reads host
memory, without a call into CUDA.

The kernel takes its step's sequence number from a counter of its own on the device
(in the same mapped memory) and its slot from that, rather than from launch
parameters: so that a step captured into a CUDA graph is the same graph from one step
to the next, as far as the counts go. The host knows which number each step gets, as
every such kernel runs exactly once: a plain launch, or MMP's own step capture
(b4_OwnStepCaptureRef), whose graph is launched once - or, if the capture fails, not
at all, and its issues are taken back (b4_RollBackOwnCaptureIssues). A step captured
by MMP's caller may run any number of times: its issues carry their sequence numbers
and slots as parameters, as before, into slots of their own.
*/
#ifndef B4_ASYNC_COUNTS_CUDA_H
#define B4_ASYNC_COUNTS_CUDA_H

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <thread>

#include "bullet4/common/array.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/parallel/kernels/copy_kernels_cuda.h"

///	Whether this thread is capturing MMP's own step (b4_GpuRigidBodyPipelineCUDA::captureStep), whose graph is
///	launched exactly once (or, if the capture fails, not at all).
inline bool& b4_OwnStepCaptureRef()
{
	static thread_local bool on = false;
	return on;
}

///	The counts issued into MMP's own step capture, newest last, to take back if the capture fails.
struct b4_AsyncCountsIssues
{
	virtual void rollBackIssue() = 0;
	virtual void recordReplayIssue() = 0;

protected:
	~b4_AsyncCountsIssues() = default;
};
inline b4_Array<b4_AsyncCountsIssues*>& b4_OwnCaptureIssues()
{
	static thread_local b4_Array<b4_AsyncCountsIssues*> issues;
	return issues;
}
///	A failed capture of MMP's own step: its issues never run.
inline void b4_RollBackOwnCaptureIssues()
{
	b4_Array<b4_AsyncCountsIssues*>& issues = b4_OwnCaptureIssues();
	for (size_t i = issues.size(); i > 0; --i)
		issues[i - 1]->rollBackIssue();
	issues.clear();
}

template <class T, int N = 8>
class b4_AsyncCountsCUDA : public b4_AsyncCountsIssues
{
public:
	///	Steps that may be in flight: B4_STEPS_IN_FLIGHT, 1 to 8, default 2.
	static int stepsInFlight()
	{
		static const int steps = getenv("B4_STEPS_IN_FLIGHT")
									 ? std::max(1, std::min(atoi(getenv("B4_STEPS_IN_FLIGHT")), 8))
									 : 2;
		return steps;
	}

	///	A field of T (at offsetof): a count on the device, or a value of the host's.
	static b4_cuda::CountField field(size_t offset, const int* src) { return {src, 0, (int)offset, 4}; }
	static b4_cuda::CountField field(size_t offset, const long long* src) { return {src, 0, (int)offset, 8}; }
	static b4_cuda::CountField value(size_t offset, int v) { return {nullptr, v, (int)offset, 4}; }

	b4_AsyncCountsCUDA()
	{
		//	(two rings of N slots: the device-numbered issues', then those of the caller's captures; then the counter)
		const size_t bytes = 2 * N * sizeof(Slot) + sizeof(long long);
		B4_CUDA_CHECK(cudaHostAlloc((void**)&m_slots, bytes, cudaHostAllocMapped));
		memset((void*)m_slots, 0, bytes);
		B4_CUDA_CHECK(cudaHostGetDevicePointer((void**)&m_deviceSlots, (void*)m_slots, 0));
	}
	~b4_AsyncCountsCUDA() { cudaFreeHost((void*)m_slots); }
	b4_AsyncCountsCUDA(const b4_AsyncCountsCUDA&) = delete;
	b4_AsyncCountsCUDA& operator=(const b4_AsyncCountsCUDA&) = delete;

	///	This step's counts (fields of T), written when the stream gets there.
	void issue(cudaStream_t stream, std::initializer_list<b4_cuda::CountField> fields)
	{
		b4_cuda::CountFields f;
		f.numFields = 0;
		for (const b4_cuda::CountField& c : fields)
		{
			f.field[f.numFields] = c;
			f.field[f.numFields].offset += (int)offsetof(Slot, values);
			++f.numFields;
		}
		//	(a step captured into a CUDA graph, by MMP or by its caller, writes its counts only when the graph is
		//	launched: poll does not wait for them)
		cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
		B4_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
		const bool captured = capture != cudaStreamCaptureStatusNone;
		//	(poll leaves fewer than N in flight, so this entry and its slot were taken)
		Pending& p = m_pending[m_issued % N];
		p.captured = captured;
		p.device = !captured || b4_OwnStepCaptureRef();
		if (p.device)
		{
			//	(numbered by the device: the kernel's parameters are the same at every step)
			p.seq = ++m_deviceIssued;
			f.seq = 0;
			b4_cuda::WriteCountsRing((void*)m_deviceSlots, (int)sizeof(Slot), N, deviceCounter(), f, stream);
			if (captured)
				b4_OwnCaptureIssues().push_back(this);
		}
		else
		{
			p.seq = f.seq = ++m_callerIssued;
			b4_cuda::WriteCounts((void*)&m_deviceSlots[N + (p.seq - 1) % N], f, stream);
		}
		++m_issued;
	}

	///	The newest issue, captured into MMP's own step, whose capture failed: it never runs.
	void rollBackIssue() override
	{
		--m_issued;
		--m_deviceIssued;
	}

	///	Record an issue performed by replaying a previously captured step graph (whose
	///	WriteCountsRing kernel advances the device counter by one).
	void recordReplayIssue() override
	{
		Pending& p = m_pending[m_issued % N];
		p.captured = true;
		p.device = true;
		p.seq = ++m_deviceIssued;
		++m_issued;
	}

	///	f(counts) for the steps' but the newest stepsInFlight() - 1, oldest first,
	///	waiting for them.
	template <class F>
	void poll(F&& f)
	{
		const int keep = std::min(stepsInFlight() - 1, N - 2);
		while (m_issued - m_taken > keep)
		{
			const Pending& p = m_pending[m_taken % N];
			if (written(p) || (!p.captured && waitFor(p)))
				f(slot(p).values);
			++m_taken;
		}
	}

	///	f(counts) for the steps poll() has left, oldest first, without taking them
	///	(for statistics, after waiting for the stream).
	template <class F>
	void peek(F&& f) const
	{
		for (long long i = m_taken; i < m_issued; ++i)
			if (written(m_pending[i % N]))
				f(slot(m_pending[i % N]).values);
	}

private:
	struct Slot
	{
		long long seq;  // written last
		T values;
	};
	//	An issue not yet polled: its slot's ring (device-numbered or the caller's), its number there, and whether it
	//	was captured.
	struct Pending
	{
		long long seq;
		bool device;
		bool captured;
	};

	const Slot& slot(const Pending& p) const { return m_slots[(p.device ? 0 : N) + (p.seq - 1) % N]; }
	long long* deviceCounter() const { return (long long*)(m_deviceSlots + 2 * N); }

	bool written(const Pending& p) const
	{
		const bool done = *(volatile const long long*)&slot(p).seq == p.seq;
		std::atomic_thread_fence(std::memory_order_acquire);
		return done;
	}
	//	(only if the host has run ahead of the steps in flight: the step that writes
	//	it was launched; one whose work never ran is given up after a while)
	bool waitFor(const Pending& p) const
	{
		const auto start = std::chrono::steady_clock::now();
		while (!written(p))
		{
			if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10))
				return false;
			std::this_thread::yield();
		}
		return true;
	}

	Slot* m_slots = nullptr;        // host memory mapped for the device: 2 N slots, then the device's counter
	Slot* m_deviceSlots = nullptr;  // the same, for the device
	long long m_issued = 0;         // issues, of both kinds
	long long m_taken = 0;          // of them, polled
	long long m_deviceIssued = 0;   // the device-numbered ones: the device's counter, once they ran
	long long m_callerIssued = 0;   // those captured by MMP's caller
	Pending m_pending[N] = {};      // the issues not yet polled, at m_issued % N
};

///	Whether a count is still to be read back waiting for the stream, for the first
///	capacities: until it is not zero and stops growing (at most 32 times), as a
///	scene often starts without contacts and gets them all within a few steps. Not
///	in a step captured into a CUDA graph, which cannot wait (a stage that only now
///	runs for the first time starts with its capacity).
struct b4_FirstCountCUDA
{
	bool needed() const { return !m_done && !b4_Capturing(); }
	void read(long long count)
	{
		m_done = (count > 0 && count <= m_last) || ++m_reads >= 32;
		m_last = count;
	}

private:
	long long m_last = 0;
	int m_reads = 0;
	bool m_done = false;
};

#endif  //B4_ASYNC_COUNTS_CUDA_H
