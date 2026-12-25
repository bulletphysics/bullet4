// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The CPU backend's runtime: how a kernel launch runs on the host, and the host side of the CUDA runtime API that
cpu/include/cuda_runtime.h declares.

A launch runs every block, in parallel on a pool of threads (one block per OS thread at a time; B4_CPU_THREADS sets
how many; by default one per physical core, defaultThreads()). Within a block:
  * B4_LAUNCH: the threads one after another, each to completion. The kernel must not wait for another thread.
  * B4_LAUNCH_COOP: the threads are fibers, each on its own stack. A fiber runs until it reaches a
    __syncthreads(), a warp collective (__syncwarp, __shfl_*_sync, __ballot_sync, ...) or its end. A warp's lanes are
    run until every one of them waits at the same collective, which then completes (a shuffle reads the values its
    lanes posted) and they continue; once every warp of the block waits at __syncthreads() (or has finished), the
    barrier opens. That is what CUDA guarantees, so a kernel that is correct there is correct here.
Threads that have finished count as arrived, as on a GPU.
*/
#if defined(__APPLE__)
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <unistd.h>
#endif

#include <cuda_runtime.h>

#include "bullet4/common/array.h"
#include "bullet4/common/intrinsics.h"
#include "bullet4/common/job_system.h"
#include "bullet4/common/sort.h"
#include "bullet4/shared/kernel_switch.h"
#include "bullet4/shared/kernel_switch_context.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

// ---------------------------------------------------------------------------
// Context switching between fibers: a few instructions on x86-64 (the callee-saved registers of the System V ABI; not
// the floating-point control words, which the kernels never change), ucontext elsewhere - which also saves the signal
// mask, a system call each way.
// ---------------------------------------------------------------------------
#if defined(__x86_64__) && defined(__ELF__)
asm(R"(
	.text
	.globl mmp_cpu_switch
	.hidden mmp_cpu_switch
	.type mmp_cpu_switch, @function
mmp_cpu_switch:
	pushq %rbp
	pushq %rbx
	pushq %r12
	pushq %r13
	pushq %r14
	pushq %r15
	movq %rsp, (%rdi)
	movq %rsi, %rsp
	popq %r15
	popq %r14
	popq %r13
	popq %r12
	popq %rbx
	popq %rbp
	ret
	.size mmp_cpu_switch, .-mmp_cpu_switch
)");
//	Saves the running context's stack pointer in *save and continues the one whose stack pointer is resume.
extern "C" void mmp_cpu_switch(void** save, void* resume);

namespace
{
struct Context
{
	void* sp = nullptr;
};
inline void switchContext(Context& from, Context& to) { mmp_cpu_switch(&from.sp, to.sp); }
//	A context that starts entry() on the stack [base, base + bytes): the frame mmp_cpu_switch pops, returning to entry
//	with the stack aligned as a call leaves it.
void makeContext(Context& c, char* base, size_t bytes, void (*entry)())
{
	uintptr_t top = ((uintptr_t)(base + bytes) & ~(uintptr_t)15) - 16;
	void** frame = reinterpret_cast<void**>(top);
	frame[0] = reinterpret_cast<void*>(entry);  //	(the return address; entry starts with rsp = top + 8)
	for (int r = 1; r <= 6; r++)
		frame[-r] = nullptr;  //	rbp, rbx, r12..r15
	c.sp = &frame[-6];
}
}  // namespace
#elif defined(_WIN32)
namespace
{
struct Context
{
	void* fiber = nullptr;
};
inline void ensureThreadIsFiber(Context& scheduler)
{
	if (!IsThreadAFiber())
		scheduler.fiber = ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH);
	else
		scheduler.fiber = GetCurrentFiber();
}
inline void switchContext(Context& from, Context& to)
{
	from.fiber = GetCurrentFiber();
	SwitchToFiber(to.fiber);
}
}  // namespace
#elif defined(__EMSCRIPTEN__)
//	WebAssembly cannot switch stacks without Asyncify; standard Bullet 4 physics launches do not need fibers.
namespace
{
thread_local const char* t_emscriptenKernel = nullptr;
struct Context
{
};
[[noreturn]] void noFibers()
{
	std::fprintf(stderr, "bullet4 (CPU, WebAssembly): kernel '%s' waits at __syncthreads() or a warp collective, "
						 "which needs fibers: not in this build\n",
				 t_emscriptenKernel ? t_emscriptenKernel : "<unknown>");
	std::fflush(stderr);
	std::abort();
}
inline void switchContext(Context&, Context&) { noFibers(); }
void makeContext(Context&, char*, size_t, void (*)()) {}
}  // namespace
#else
#if defined(__APPLE__) && defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <ucontext.h>
namespace
{
struct Context
{
	ucontext_t uc;
};
inline void switchContext(Context& from, Context& to) { swapcontext(&from.uc, &to.uc); }
void makeContext(Context& c, char* base, size_t bytes, void (*entry)())
{
	getcontext(&c.uc);
	c.uc.uc_stack.ss_sp = base;
	c.uc.uc_stack.ss_size = bytes;
	c.uc.uc_link = nullptr;
	makecontext(&c.uc, entry, 0);
}
}  // namespace
#if defined(__APPLE__) && defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

namespace
{
inline void* b4AlignedAlloc(size_t alignment, size_t size)
{
#if defined(_WIN32)
	return _aligned_malloc(size, alignment);
#else
	return std::aligned_alloc(alignment, (size + alignment - 1) & ~(alignment - 1));
#endif
}
inline void b4AlignedFree(void* p)
{
#if defined(_WIN32)
	_aligned_free(p);
#else
	std::free(p);
#endif
}
}  // namespace

thread_local uint3 threadIdx B4_CPU_FAST_TLS;
thread_local uint3 blockIdx B4_CPU_FAST_TLS;
thread_local dim3 blockDim;
thread_local dim3 gridDim;

namespace mmp_cpu
{

namespace
{
[[noreturn]] void fail(const char* what)
{
	std::fprintf(stderr, "metamorphysics (CPU): %s\n", what);
	std::fflush(stderr);
	std::abort();
}

enum class State : unsigned char
{
	NotStarted,
	Ready,  //	to resume
	Running,
	AtBarrier,
	AtWarpOp,
	Done,
};

//	A fiber runs the block's threads one after another until one of them waits (at a barrier or a warp collective);
//	it then stays with that thread, and another fiber starts the next ones. So a block whose threads never wait runs
//	in a single fiber without switching, and only the waiting threads each hold one. Fibers are kept for the next
//	blocks and launches of their OS thread.
struct Fiber
{
	Context context;
	char* stack = nullptr;  //	(the mapping, guard page first)
	size_t mapped = 0;
	~Fiber()
	{
#if defined(_WIN32)
		if (context.fiber)
			DeleteFiber(context.fiber);
#else
		if (stack)
			munmap(stack, mapped);
#endif
	}
};

//	One thread of the block, and the collective it waits at.
struct Thread
{
	State state = State::NotStarted;
	Fiber* fiber = nullptr;
	uint3 index{0, 0, 0};
	WarpOp op = kWarpSync;
	unsigned int mask = 0;
	int param = 0;
	int width = 32;
	unsigned long long value = 0;
	unsigned long long result = 0;
};

size_t fiberStackBytes()
{
	static const size_t bytes = []() {
		const char* kb = std::getenv("B4_CPU_FIBER_STACK_KB");
		size_t v = kb ? (size_t)std::strtoul(kb, nullptr, 10) : 256;
		return (v < 16 ? 16 : v) * 1024;
	}();
	return bytes;
}

//	What one OS thread runs: the current block, its threads and the fibers.
struct Executor
{
	b4_Array<Fiber*> fibers;   // owned
	b4_Array<Fiber*> idle;     // fibers without a thread
	b4_Array<Thread> threads;  // of the current cooperative block
	b4_Array<int> ready;       // threads to resume (the last first)
	Context scheduler;
	Fiber* currentFiber = nullptr;
	int currentThread = -1;  // the thread running in a fiber, -1 if none
	unsigned int blockThreads = 1;
	unsigned int nextThread = 0;  // the next thread of the block to start
	void (*body)(void*) = nullptr;
	void* context = nullptr;
	unsigned char* shared = nullptr;  // dynamic shared memory (128-byte aligned)
	size_t sharedCapacity = 0;

	~Executor()
	{
		for (Fiber* f : fibers)
			delete f;
		b4AlignedFree(shared);
	}
};

//	(a pointer, trivially initialized, so reading it needs no guard; ThreadExecutorGuard deletes it when its thread ends)
struct ThreadExecutorGuard
{
	Executor* ptr = nullptr;
	~ThreadExecutorGuard() { delete ptr; }
};
thread_local Executor* t_executorPointer B4_CPU_FAST_TLS = nullptr;
thread_local ThreadExecutorGuard t_executorOwner;
inline Executor& executor()
{
	Executor* e = t_executorPointer;
	if (B4_UNLIKELY(!e))
	{
		t_executorOwner.ptr = new Executor();
		e = t_executorPointer = t_executorOwner.ptr;
	}
	return *e;
}

[[noreturn]] void fiberEntry()
{
	for (;;)
	{
		Executor& e = executor();
		Fiber* f = e.currentFiber;
		while (e.nextThread < e.blockThreads)
		{
			const int t = (int)e.nextThread++;
			Thread& th = e.threads[(size_t)t];
			th.fiber = f;
			th.state = State::Running;
			e.currentThread = t;
			::threadIdx = th.index;
			e.body(e.context);
			//	(the thread may have waited meanwhile; it is back on this fiber either way)
			th.state = State::Done;
			th.fiber = nullptr;
		}
		e.idle.push_back(f);
		e.currentFiber = nullptr;
		e.currentThread = -1;
		switchContext(f->context, e.scheduler);  //	until the scheduler has threads to start again
	}
}

#if defined(_WIN32)
void WINAPI fiberEntryWin32(void*) { fiberEntry(); }
#endif

Fiber* idleFiber(Executor& e)
{
	if (!e.idle.empty())
	{
		Fiber* f = e.idle.back();
		e.idle.pop_back();
		return f;
	}
	Fiber* f = new Fiber();
#if defined(_WIN32)
	ensureThreadIsFiber(e.scheduler);
	f->context.fiber = CreateFiberEx(0, fiberStackBytes(), FIBER_FLAG_FLOAT_SWITCH, fiberEntryWin32, nullptr);
	if (!f->context.fiber)
		fail("could not create a Win32 fiber");
#else
	const size_t page = (size_t)sysconf(_SC_PAGESIZE);
	f->mapped = fiberStackBytes() + page;
#ifdef MAP_ANONYMOUS
	int mapFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#else
	int mapFlags = MAP_PRIVATE | MAP_ANON;
#endif
#ifdef MAP_NORESERVE
	mapFlags |= MAP_NORESERVE;
#endif
#ifdef MAP_STACK
	mapFlags |= MAP_STACK;
#endif
	void* p = mmap(nullptr, f->mapped, PROT_READ | PROT_WRITE, mapFlags, -1, 0);
	if (p == MAP_FAILED)
		fail("could not map a fiber stack");
	mprotect(p, page, PROT_NONE);  //	an overflow faults instead of corrupting the next stack
	f->stack = static_cast<char*>(p);
	makeContext(f->context, f->stack + page, f->mapped - page, fiberEntry);
#endif
	e.fibers.push_back(f);
	return f;
}

//	Completes the collective that the lanes in `group` (all waiting, with that mask) have reached.
void completeWarpOp(Thread* lanes, int count, unsigned int group, b4_Array<int>& ready, int firstThread)
{
	int first = b4_Ctz32(group);
	const WarpOp op = lanes[first].op;
	for (int l = 0; l < count; l++)
		if ((group >> l & 1) && lanes[l].op != op)
			fail("lanes of one group wait at different kinds of warp collective");
	unsigned int ballot = 0;
	for (int l = 0; l < count; l++)
		if ((group >> l & 1) && lanes[l].value)
			ballot |= 1u << l;
	for (int l = 0; l < count; l++)
	{
		if (!(group >> l & 1))
			continue;
		Thread& f = lanes[l];
		const int width = (f.width > 0 && f.width <= 32) ? f.width : 32;
		const int base = l & ~(width - 1);
		int source = l;
		switch (op)
		{
			case kWarpSync:
				continue;
			case kShflIdx:
				source = base + (f.param & (width - 1));
				break;
			case kShflUp:
				source = l - f.param >= base ? l - f.param : l;
				break;
			case kShflDown:
				source = l + f.param < base + width ? l + f.param : l;
				break;
			case kShflXor:
				source = (l ^ f.param) < base + width ? (l ^ f.param) : l;
				break;
			case kBallot:
				f.result = ballot;
				continue;
			case kAny:
				f.result = ballot != 0;
				continue;
			case kAll:
				f.result = ballot == group;
				continue;
			case kActiveMask:
				f.result = group;
				continue;
		}
		//	(a lane outside the group, or one that has exited: the caller's own value, as CUDA leaves it undefined)
		f.result = (source >= 0 && source < count && (group >> source & 1)) ? lanes[source].value : f.value;
	}
	for (int l = count - 1; l >= 0; l--)
		if (group >> l & 1)
		{
			lanes[l].state = State::Ready;
			ready.push_back(firstThread + l);
		}
}

//	Completes the warp collectives every lane of whose group waits there (the collective's mask, less the lanes that
//	have exited); tiles of a warp may be at different collectives at once. False if none could.
bool completeWarpOps(Executor& e)
{
	bool progressed = false;
	const unsigned int n = e.blockThreads;
	for (unsigned int first = 0; first < n; first += 32)
	{
		const unsigned int count = n - first < 32 ? n - first : 32;
		Thread* lanes = &e.threads[first];
		const unsigned int valid = count == 32 ? 0xffffffffu : (1u << count) - 1u;
		unsigned int waiting = 0, done = 0;
		for (unsigned int l = 0; l < count; l++)
		{
			if (lanes[l].state == State::AtWarpOp)
				waiting |= 1u << l;
			else if (lanes[l].state == State::Done)
				done |= 1u << l;
		}
		unsigned int pending = waiting;
		while (pending)
		{
			const int l = b4_Ctz32(pending);
			const unsigned int group = (lanes[l].mask & valid & ~done) | (1u << l);
			pending &= ~group;
			if ((group & waiting) != group)
				continue;  //	some lane of the group has not arrived
			for (unsigned int k = 0; k < count; k++)
				if ((group >> k & 1) && ((lanes[k].mask & valid & ~done) | (1u << k)) != group)
					fail("the lanes of a warp collective disagree on its mask");
			completeWarpOp(lanes, (int)count, group, e.ready, (int)first);
			progressed = true;
		}
	}
	return progressed;
}

void runBlockCooperative(Executor& e, dim3 block)
{
	const unsigned int n = e.blockThreads;
	if (e.threads.size() < n)
		e.threads.resize(n);
	for (unsigned int i = 0; i < n; i++)
	{
		Thread& t = e.threads[i];
		t.state = State::NotStarted;
		t.fiber = nullptr;
		t.index = uint3{i % block.x, (i / block.x) % block.y, i / (block.x * block.y)};
	}
	e.nextThread = 0;
	e.ready.clear();
	for (;;)
	{
		//	every thread that can run, runs: until each waits or has finished
		for (;;)
		{
			if (!e.ready.empty())
			{
				const int t = e.ready.back();
				e.ready.pop_back();
				Thread& th = e.threads[(size_t)t];
				e.currentFiber = th.fiber;
				e.currentThread = t;
				th.state = State::Running;
				::threadIdx = th.index;
				switchContext(e.scheduler, th.fiber->context);
			}
			else if (e.nextThread < n)
			{
				e.currentFiber = idleFiber(e);
				e.currentThread = -1;
				switchContext(e.scheduler, e.currentFiber->context);
			}
			else
				break;
		}
		e.currentFiber = nullptr;
		e.currentThread = -1;
		if (completeWarpOps(e))
			continue;
		//	the barrier opens when every thread waits there or has finished
		bool atBarrier = false, atWarpOp = false;
		for (unsigned int i = 0; i < n; i++)
		{
			atBarrier |= e.threads[i].state == State::AtBarrier;
			atWarpOp |= e.threads[i].state == State::AtWarpOp;
		}
		if (atWarpOp)
			fail("a warp collective waits for a lane that waits at __syncthreads() or has exited (divergent barrier)");
		if (!atBarrier)
			return;
		for (int i = (int)n - 1; i >= 0; i--)
			if (e.threads[(size_t)i].state == State::AtBarrier)
			{
				e.threads[(size_t)i].state = State::Ready;
				e.ready.push_back(i);
			}
	}
}

//	(ThreadLimit's: -1 for none)
thread_local long long t_threadLimit = -1;
//	(PoolFrom's: the threads of a launch from which the pool runs its blocks)
thread_local size_t t_poolFrom = 2048;

void runBlock(bool cooperative, dim3 grid, dim3 block, size_t sharedBytes, void (*body)(void*), void* context, size_t b,
			  unsigned int count = ~0u)
{
	Executor& e = executor();
	e.body = body;
	e.context = context;
	e.blockThreads = block.x * block.y * block.z;
	if (e.sharedCapacity < sharedBytes)
	{
		b4AlignedFree(e.shared);
		e.sharedCapacity = (sharedBytes + 127) & ~(size_t)127;
		e.shared = static_cast<unsigned char*>(b4AlignedAlloc(128, e.sharedCapacity));
		if (!e.shared)
			fail("could not allocate a block's shared memory");
	}
	::blockDim = block;
	::gridDim = grid;
	::blockIdx = uint3{(unsigned int)(b % grid.x), (unsigned int)((b / grid.x) % grid.y), (unsigned int)(b / ((size_t)grid.x * grid.y))};
	if (cooperative && e.blockThreads > 1)
		runBlockCooperative(e, block);
	else if (count < block.x && block.y == 1 && block.z == 1)
		for (unsigned int x = 0; x < count; x++)
		{
			::threadIdx = uint3{x, 0, 0};
			body(context);
		}
	else
		for (unsigned int z = 0; z < block.z; z++)
			for (unsigned int y = 0; y < block.y; y++)
				for (unsigned int x = 0; x < block.x; x++)
				{
					::threadIdx = uint3{x, y, z};
					body(context);
				}
}

//	The threads that run a launch's blocks with the thread that launched it. Between launches a worker spins a little
//	(the pipeline launches back to back, with a few microseconds of host work in between), then sleeps.
//
//	A launch is done when its blocks are, whoever ran them: a worker that wakes late (or was descheduled - other
//	programs share the cores) does not hold it up. The blocks are claimed in chunks from one atomic word holding the
//	launch's generation, its block count and the next block, so a claim covers only that launch's blocks: a late
//	worker's claim fails once a newer launch has started, and it never sees one launch's count with another's
//	generation.
thread_local bool t_inPool = false;

//	The threads a pool has by default: one per physical core. The SMT siblings of a core share its caches and its
//	execution units, so the second thread of a core adds little to the solver's and narrowphase's work, but every
//	stage's barrier waits for it - and the OS deschedules it more often: on a 32-core Threadripper, ConvexVsMesh runs
//	1,775 steps/s on 32 threads and 1,357 on 64, with steps jittering 1-5 ms at 64 (PEEL's 2,000 boxes).
//	B4_CPU_SMT=1: every hardware thread, as before; B4_CPU_THREADS or set_cpu_options(threads) set it exactly.
int defaultThreads()
{
	const int logical = std::max(1, (int)std::thread::hardware_concurrency());
	const char* smt = std::getenv("B4_CPU_SMT");
	if (smt && std::atoi(smt) != 0)
		return logical;
	int physical = 0;
#if defined(_WIN32)
	DWORD bytes = 0;
	GetLogicalProcessorInformation(nullptr, &bytes);
	if (bytes > 0)
	{
		SYSTEM_LOGICAL_PROCESSOR_INFORMATION* info = static_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION*>(std::malloc(bytes));
		if (info && GetLogicalProcessorInformation(info, &bytes))
			for (DWORD i = 0; i < bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION); i++)
				physical += info[i].Relationship == RelationProcessorCore;
		std::free(info);
	}
#elif defined(__linux__)
	//	(the siblings of cpu0, as "0,32" or "0-1": the hardware threads of a core, the same on every core here)
	if (FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r"))
	{
		char line[128] = {};
		if (std::fgets(line, sizeof(line), f))
		{
			int siblings = 0;
			for (const char* c = line; *c && *c != '\n';)
			{
				char* end = nullptr;
				const long first = std::strtol(c, &end, 10);
				if (end == c)
					break;
				long last = first;
				c = end;
				if (*c == '-')
				{
					last = std::strtol(c + 1, &end, 10);
					c = end;
				}
				siblings += (int)(last - first + 1);
				if (*c == ',')
					c++;
			}
			if (siblings > 1)
				physical = logical / siblings;
		}
		std::fclose(f);
	}
#endif
	return physical > 0 ? std::min(physical, logical) : logical;
}

class Pool
{
public:
	static Pool& get()
	{
		static Pool pool;
		return pool;
	}
	int threads() const { return m_threads.load(std::memory_order_relaxed); }
	static bool& inPool() { return t_inPool; }

	//	n threads in all (the launching one included): the workers stopped and started anew, between launches
	void resize(int n)
	{
		n = std::max(1, n);
		std::lock_guard<std::mutex> launch(m_launchMutex);  //	(no launch runs meanwhile)
		if (n == threads())
			return;
		stopWorkers();
		startWorkers(n);
	}
	void setSpin(long long microseconds) { m_spin.store(std::max(0ll, microseconds), std::memory_order_relaxed); }
	long long spin() const { return m_spin.load(std::memory_order_relaxed); }

	//	Runs task(context, i) for every i in [0, count), on the workers and the calling thread; false if the pool is
	//	busy (a launch from another host thread, or from inside a block), and nothing ran.
	bool run(size_t count, void (*task)(void*, size_t), void* context)
	{
		if (b4_JobSystem* ext = b4_GetJobSystem())
		{
			if (t_inPool || count <= 1 || ext->getWorkerCount() <= 1)
				return false;
			struct ExtCtx
			{
				void (*task)(void*, size_t);
				void* ctx;
			} extCtx{task, context};
			ext->parallelFor((int)count, 1,
							 [](int start, int end, int /*worker*/, void* raw) {
								 b4_FpControlGuard fpGuard;
								 t_inPool = true;
								 const ExtCtx* e = static_cast<const ExtCtx*>(raw);
								 for (int i = start; i < end; ++i)
									 e->task(e->ctx, (size_t)i);
								 t_inPool = false;
							 },
							 &extCtx);
			return true;
		}
		if (t_inPool || threads() <= 1 || count > kMaxIndex)
			return false;
		std::unique_lock<std::mutex> launch(m_launchMutex, std::try_to_lock);
		if (!launch.owns_lock() || m_workers.empty())
			return false;
		const uint64_t generation = ++m_generation & 0xffff;
		m_task.store(task, std::memory_order_relaxed);
		m_context.store(context, std::memory_order_relaxed);
		m_done.store(0, std::memory_order_relaxed);
		m_claim.store(pack(generation, count, 0), std::memory_order_seq_cst);  //	(publishes the fields above)
		if (m_sleeping.load(std::memory_order_seq_cst) > 0)
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			m_wake.notify_all();
		}
		work(generation);
		while (m_done.load(std::memory_order_acquire) < count)
			pause();
		return true;
	}

private:
	Pool()
	{
		//	(set_cpu_options changes them later; the environment's are the initial values)
		const char* env = std::getenv("B4_CPU_THREADS");
		const int n = env && std::atoi(env) > 0 ? std::atoi(env) : defaultThreads();
		const char* spin = std::getenv("B4_CPU_SPIN_US");
		m_spin.store(spin ? std::max(0, std::atoi(spin)) : 200, std::memory_order_relaxed);
		startWorkers(n);
	}
	~Pool() { stopWorkers(); }
	void startWorkers(int n)
	{
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
		n = 1;  //	WebAssembly without threads (no SharedArrayBuffer): the calling thread runs every block
#endif
		m_stop.store(false);
		for (int i = 1; i < n; i++)
			m_workers.emplace_back([this]() { loop(); });
		m_threads.store((int)m_workers.size() + 1, std::memory_order_relaxed);
	}
	void stopWorkers()
	{
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			m_stop.store(true);
		}
		m_wake.notify_all();
		for (std::thread& t : m_workers)
			t.join();
		m_workers.clear();
		m_threads.store(1, std::memory_order_relaxed);
	}
	static void pause() { b4_CpuPause(); }
	static const uint64_t kMaxIndex = (1ull << 24) - 1;
	//	generation (16 bits) | block count (24) | next block (24)
	static uint64_t pack(uint64_t generation, uint64_t count, uint64_t next) { return generation << 48 | count << 24 | next; }

	//	Claims chunks of the given launch until none is left (or a newer launch has started).
	void work(uint64_t generation)
	{
		b4_FpControlGuard fpGuard;
		t_inPool = true;
		uint64_t claim = m_claim.load(std::memory_order_acquire);
		for (;;)
		{
			if ((claim >> 48) != generation)
				break;
			const size_t count = (size_t)((claim >> 24) & kMaxIndex), first = (size_t)(claim & kMaxIndex);
			if (first >= count)
				break;
			const size_t last = std::min(count, first + std::max<size_t>(1, count / (4 * (size_t)threads())));
			if (!m_claim.compare_exchange_weak(claim, pack(generation, count, last), std::memory_order_acq_rel,
											   std::memory_order_acquire))
				continue;  //	(claim holds the word's value now)
			//	Claimed [first, last): the launch stays until they are done, and so do its task and context.
			void (*task)(void*, size_t) = m_task.load(std::memory_order_relaxed);
			void* context = m_context.load(std::memory_order_relaxed);
			for (size_t i = first; i < last; i++)
				task(context, i);
			m_done.fetch_add(last - first, std::memory_order_release);
			claim = m_claim.load(std::memory_order_acquire);
		}
		t_inPool = false;
	}
	void loop()
	{
		uint64_t seen = 0;
		for (;;)
		{
			const auto deadline =
				std::chrono::steady_clock::now() + std::chrono::microseconds(m_spin.load(std::memory_order_relaxed));
			unsigned int spins = 0;
			while ((m_claim.load(std::memory_order_acquire) >> 48) == seen)
			{
				if (m_stop.load(std::memory_order_relaxed))
					return;
				if (++spins < 256 || std::chrono::steady_clock::now() < deadline)
				{
					pause();
					continue;
				}
				std::unique_lock<std::mutex> lock(m_mutex);
				m_sleeping.fetch_add(1, std::memory_order_seq_cst);
				m_wake.wait(lock, [&]() { return m_stop || (m_claim.load(std::memory_order_seq_cst) >> 48) != seen; });
				//	(stopping: the workers are told while none is in a launch - resize holds the launch lock)
				m_sleeping.fetch_sub(1, std::memory_order_relaxed);
				if (m_stop)
					return;
			}
			seen = m_claim.load(std::memory_order_acquire) >> 48;
			work(seen);
		}
	}

	b4_Array<std::thread> m_workers;
	std::mutex m_launchMutex;  //	one launch at a time
	std::mutex m_mutex;        //	for sleeping and waking
	std::condition_variable m_wake;
	uint64_t m_generation = 0;                 //	(the launching thread's)
	std::atomic<uint64_t> m_claim{0};          //	pack(generation, block count, next block)
	std::atomic<size_t> m_done{0};             //	blocks finished
	std::atomic<void (*)(void*, size_t)> m_task{nullptr};
	std::atomic<void*> m_context{nullptr};
	std::atomic<int> m_sleeping{0};
	std::atomic<long long> m_spin{200};        //	microseconds
	std::atomic<int> m_threads{1};             //	the workers and the launching thread
	std::atomic<bool> m_stop{false};
};

struct LaunchState
{
	bool cooperative;
	dim3 grid, block;
	size_t sharedBytes;
	void (*body)(void*);
	void* context;
};
}  // namespace

int hardwareThreads()
{
	if (b4_JobSystem* ext = b4_GetJobSystem())
		return std::max(1, ext->getWorkerCount());
	return Pool::get().threads();
}

void setThreads(int threads)
{
	Pool::get().resize(threads > 0 ? threads : defaultThreads());
}
void setSpinMicroseconds(int microseconds) { Pool::get().setSpin(microseconds); }
int spinMicroseconds() { return (int)Pool::get().spin(); }

namespace
{
//	The stages' paths: the environment's at first use (1: the kernels, 0: serial; B4_CPU_ROBOT_KERNELS=0 is auto, as
//	it was before serial robots), then set_cpu_options'
struct Paths
{
	std::atomic<int> stage[kCpuStages];
	static int fromEnvironment(const char* name, bool zeroIsSerial)
	{
		const char* v = std::getenv(name);
		if (!v || !*v)
			return kCpuPathAuto;
		return std::atoi(v) != 0 ? kCpuPathKernels : (zeroIsSerial ? kCpuPathSerial : kCpuPathAuto);
	}
	Paths()
	{
		stage[kCpuBroadphase].store(fromEnvironment("B4_CPU_SAP_KERNELS", true));
		stage[kCpuMidphase].store(fromEnvironment("B4_CPU_MIDPHASE_KERNELS", true));
		stage[kCpuRobots].store(fromEnvironment("B4_CPU_ROBOT_KERNELS", false));
	}
};
Paths& paths()
{
	static Paths p;
	return p;
}
}  // namespace

void setPath(CpuStage stage, int path)
{
	if (stage >= 0 && stage < kCpuStages)
		paths().stage[stage].store(path < 0 ? kCpuPathAuto : path == 0 ? kCpuPathSerial : kCpuPathKernels,
								   std::memory_order_relaxed);
}
int path(CpuStage stage)
{
	return stage >= 0 && stage < kCpuStages ? paths().stage[stage].load(std::memory_order_relaxed) : kCpuPathAuto;
}

void parallelFor(size_t count, void (*task)(void*, size_t), void* context)
{
	b4_FpControlGuard fpGuard;
	if (count > 1 && Pool::get().run(count, task, context))
		return;
	for (size_t i = 0; i < count; i++)
		task(context, i);
}

namespace
{
//	runStages: the stage word holds the running stage's serial number (counting from 1 in a run) and index, as
//	serial << 16 | stage; a block's flag the serial of the stage that took it last. A thread that falls behind takes no
//	block of a later stage for an earlier one: a block is taken only from a flag older than the stage's serial.
//
//	A stage is done when the blocks the workers ran add up to its blocks: each worker counts the blocks it ran in the
//	run on its own cache line (it alone writes it), and the driver (worker 0) sums them. A shared counter that every
//	worker added to would take each stage as many cross-core (cross-CCD) read-modify-writes, one after another, as
//	there are workers: most of a small stage's time with 16-32 threads. When a stage has at most a block per worker,
//	worker w runs block w and the others go back to waiting; a block nobody took (its worker late, or descheduled), the
//	driver takes while it waits.
struct alignas(64) StageFlag
{
	std::atomic<uint64_t> v{0};
};

struct StageRun
{
	const Stages* stages;
	int workers;
	alignas(64) std::atomic<uint64_t> word{0};
	StageFlag* flags = nullptr;
	StageFlag* done = nullptr;  //	per worker, the blocks it ran in this run
	static const uint64_t kEnd = ~0ull;
};

struct StageFlagScratch
{
	std::mutex mutex;
	StageFlag* buf = nullptr;
	int cap = 0;
	~StageFlagScratch() { delete[] buf; }
	//	n flags, zeroed (the blocks' flags, then the workers' counts)
	StageFlag* acquire(int n)
	{
		if (n > cap)
		{
			delete[] buf;
			cap = std::max(n, cap * 2);
			buf = new StageFlag[(size_t)cap];
		}
		for (int b = 0; b < n; ++b)
			buf[(size_t)b].v.store(0, std::memory_order_relaxed);
		return buf;
	}
};

StageFlagScratch& stageFlagScratch()
{
	static StageFlagScratch s;
	return s;
}

void runStage(StageRun& r, uint64_t serial, int stage, int worker)
{
	const int n = r.stages->blocks[stage];
	const auto take = [&](int b) {
		uint64_t old = r.flags[(size_t)b].v.load(std::memory_order_relaxed);
		while (old < serial)
			if (r.flags[(size_t)b].v.compare_exchange_weak(old, serial, std::memory_order_acq_rel, std::memory_order_relaxed))
				return true;
		return false;
	};
	int done = 0;
	if (n <= r.workers)
	{
		//	(worker w's block is w: its flag's cache line is the one it took last time the stage had this many blocks)
		if (worker < n && take(worker))
		{
			r.stages->run(r.stages->context, stage, worker);
			done++;
		}
	}
	else
	{
		//	a range of the blocks each, then the others' that are left
		const int start = (int)((int64_t)worker * n / r.workers);
		for (int b = start; take(b);)
		{
			r.stages->run(r.stages->context, stage, b);
			done++;
			if (++b == n)
				b = 0;
		}
		for (int b = start - 1; b >= 0 && take(b); b--)
		{
			r.stages->run(r.stages->context, stage, b);
			done++;
		}
	}
	if (done)
	{
		//	(the worker alone writes its count: no read-modify-write; release: its blocks' writes before the count)
		std::atomic<uint64_t>& count = r.done[(size_t)worker].v;
		count.store(count.load(std::memory_order_relaxed) + (uint64_t)done, std::memory_order_release);
	}
}

//	The driver: until the workers' counts add up to `total` (the run's blocks so far), taking blocks nobody took after a
//	while (a worker late, or descheduled - other programs share the cores).
void awaitStage(StageRun& r, uint64_t serial, int stage, uint64_t total)
{
	const int n = r.stages->blocks[stage];
	for (unsigned int spins = 0;; spins++)
	{
		uint64_t sum = 0;
		for (int w = 0; w < r.workers; w++)
			sum += r.done[(size_t)w].v.load(std::memory_order_acquire);
		if (sum >= total)
			return;
		if (spins >= 64 && (spins & 15) == 0)
		{
			int stolen = 0;
			for (int b = 0; b < n; b++)
			{
				uint64_t old = r.flags[(size_t)b].v.load(std::memory_order_relaxed);
				while (old < serial)
					if (r.flags[(size_t)b].v.compare_exchange_weak(old, serial, std::memory_order_acq_rel,
																   std::memory_order_relaxed))
					{
						r.stages->run(r.stages->context, stage, b);
						stolen++;
						break;
					}
			}
			if (stolen)
			{
				std::atomic<uint64_t>& count = r.done[0].v;
				count.store(count.load(std::memory_order_relaxed) + (uint64_t)stolen, std::memory_order_release);
				continue;
			}
		}
		b4_CpuPause();
	}
}

void stageWorker(void* context, size_t worker)
{
	StageRun& r = *static_cast<StageRun*>(context);
	const auto pause = []() { b4_CpuPause(); };
	if (worker == 0)
	{
		//	(the stages' driver)
		uint64_t serial = 0, total = 0;
		for (int s = 0; s < r.stages->count; s++)
		{
			const int n = r.stages->blocks[s];
			if (n <= 0)
				continue;
			if (n == 1)
			{
				r.stages->run(r.stages->context, s, 0);
				continue;
			}
			serial++;
			total += (uint64_t)n;
			r.word.store(serial << 16 | (uint64_t)s, std::memory_order_release);
			runStage(r, serial, s, 0);
			awaitStage(r, serial, s, total);
		}
		r.word.store(StageRun::kEnd, std::memory_order_release);
		return;
	}
	uint64_t seen = 0;
	for (;;)
	{
		uint64_t w;
		while ((w = r.word.load(std::memory_order_acquire)) == seen)
			pause();
		if (w == StageRun::kEnd)
			return;
		seen = w;
		runStage(r, w >> 16, (int)(w & 0xffff), (int)worker);
	}
}
}  // namespace

void runStages(const Stages& stages)
{
	b4_FpControlGuard fpGuard;
	if (stages.count <= 0)
		return;
	if (stages.count > 0xffff)
		fail("runStages: more than 65535 stages");
	int maxBlocks = 0;
	for (int s = 0; s < stages.count; s++)
		maxBlocks = std::max(maxBlocks, stages.blocks[s]);
	if (b4_JobSystem* ext = b4_GetJobSystem())
	{
		if (!Pool::inPool() && maxBlocks > 1 && ext->getWorkerCount() > 1)
		{
			// Delegate to b4_JobSystem::runStages() (default loops parallelFor per multi-block stage)
			// so work-stealing / task-graph schedulers never deadlock on inter-worker spin barriers.
			ext->runStages(
				stages.count, stages.blocks,
				[](void* raw, int stageIndex, int blockIndex, int /*workerIndex*/) {
					b4_FpControlGuard guard;
					Pool::inPool() = true;
					const Stages* st = static_cast<const Stages*>(raw);
					st->run(st->context, stageIndex, blockIndex);
					Pool::inPool() = false;
				},
				const_cast<Stages*>(&stages));
			return;
		}
	}
	StageRun r;
	r.stages = &stages;
	r.workers = std::min(hardwareThreads(), std::max(maxBlocks, 1));
	std::lock_guard<std::mutex> scratchLock(stageFlagScratch().mutex);
	r.flags = stageFlagScratch().acquire(std::max(maxBlocks, 1) + r.workers);
	r.done = r.flags + std::max(maxBlocks, 1);
	if (r.workers > 1 && maxBlocks > 1 && Pool::get().run((size_t)r.workers, stageWorker, &r))
		return;
	//	(on this thread alone: one worker)
	r.workers = 1;
	r.word.store(0);
	stageWorker(&r, 0);
}

namespace
{
std::atomic<bool> s_profiling{false};
std::mutex s_profileMutex;
b4_Array<KernelStats> s_profile;  //	by launch site (its name's address)

void record(const char* name, const char* file, bool cooperative, size_t blocks, size_t threads, double seconds)
{
	std::lock_guard<std::mutex> lock(s_profileMutex);
	for (KernelStats& k : s_profile)
		if (k.name == name)
		{
			k.launches++;
			k.blocks += (long long)blocks;
			k.threads += (long long)(blocks * threads);
			k.seconds += seconds;
			return;
		}
	s_profile.push_back(KernelStats{name, file, cooperative, 1, (long long)blocks, (long long)(blocks * threads), seconds});
}

void launchBlocks(bool cooperative, dim3 grid, dim3 block, size_t sharedBytes, void (*body)(void*), void* context,
				  size_t blocks, size_t threads)
{
	b4_FpControlGuard fpGuard;
	if (t_threadLimit >= 0 && !cooperative && grid.y == 1 && grid.z == 1 && block.y == 1 && block.z == 1 &&
		(size_t)t_threadLimit < blocks * threads)
	{
		//	(ThreadLimit: the first limit threads of the 1-D grid - on the pool when there are as many as any launch
		//	it runs, else by the launching thread)
		struct Limited
		{
			LaunchState launch;
			size_t limit, threads;
		} limited{{cooperative, grid, block, sharedBytes, body, context}, (size_t)t_threadLimit, threads};
		const size_t used = (limited.limit + threads - 1) / threads;
		auto task = [](void* c, size_t b) {
			const Limited& l = *static_cast<const Limited*>(c);
			runBlock(l.launch.cooperative, l.launch.grid, l.launch.block, l.launch.sharedBytes, l.launch.body,
					 l.launch.context, b, (unsigned int)std::min<size_t>(l.threads, l.limit - b * l.threads));
		};
		if (used > 1 && limited.limit >= t_poolFrom && Pool::get().run(used, task, &limited))
			return;
		for (size_t b = 0; b < used; b++)
			task(&limited, b);
		return;
	}
	//	(small launches are not worth waking the pool for)
	if (blocks > 1 && blocks * threads >= t_poolFrom)
	{
		LaunchState launch{cooperative, grid, block, sharedBytes, body, context};
		auto task = [](void* c, size_t b) {
			const LaunchState& l = *static_cast<const LaunchState*>(c);
			runBlock(l.cooperative, l.grid, l.block, l.sharedBytes, l.body, l.context, b);
		};
		if (Pool::get().run(blocks, task, &launch))
			return;
	}
	for (size_t b = 0; b < blocks; b++)
		runBlock(cooperative, grid, block, sharedBytes, body, context, b);
}
}  // namespace

ThreadLimit::ThreadLimit(long long threads) : previous(t_threadLimit) { t_threadLimit = threads < 0 ? 0 : threads; }
ThreadLimit::~ThreadLimit() { t_threadLimit = previous; }

PoolFrom::PoolFrom(size_t threads) : previous(t_poolFrom) { t_poolFrom = threads < 2 ? 2 : threads; }
PoolFrom::~PoolFrom() { t_poolFrom = previous; }

void setKernelProfiling(bool on) { s_profiling.store(on); }

void resetKernelProfile()
{
	std::lock_guard<std::mutex> lock(s_profileMutex);
	s_profile.clear();
}

int kernelProfile(KernelStats* out, int capacity)
{
	std::lock_guard<std::mutex> lock(s_profileMutex);
	//	(one entry per kernel and file: the launch sites of the same kernel added up)
	b4_Array<KernelStats> merged;
	for (const KernelStats& k : s_profile)
	{
		bool found = false;
		for (KernelStats& m : merged)
			if (std::strcmp(m.name, k.name) == 0 && std::strcmp(m.file, k.file) == 0)
			{
				m.launches += k.launches;
				m.blocks += k.blocks;
				m.threads += k.threads;
				m.seconds += k.seconds;
				m.cooperative |= k.cooperative;
				found = true;
				break;
			}
		if (!found)
			merged.push_back(k);
	}
	b4_Sort(merged.begin(), merged.end(), [](const KernelStats& a, const KernelStats& b) { return a.seconds > b.seconds; });
	for (int i = 0; i < capacity && i < (int)merged.size(); i++)
		out[i] = merged[(size_t)i];
	return (int)merged.size();
}

void run(const char* name, const char* file, bool cooperative, dim3 grid, dim3 block, size_t sharedBytes, void (*body)(void*),
		 void* context)
{
	const size_t blocks = (size_t)grid.x * grid.y * grid.z;
	const size_t threads = (size_t)block.x * block.y * block.z;
	if (!blocks || !threads)
		return;
	if (threads > 1024)
		fail("a launch with more than 1024 threads per block");
#ifdef __EMSCRIPTEN__
	t_emscriptenKernel = name;
#endif
	if (s_profiling.load(std::memory_order_relaxed))
	{
		const auto start = std::chrono::steady_clock::now();
		launchBlocks(cooperative, grid, block, sharedBytes, body, context, blocks, threads);
		record(name, file, cooperative, blocks, threads, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		return;
	}
	launchBlocks(cooperative, grid, block, sharedBytes, body, context, blocks, threads);
}

void syncthreads()
{
	Executor& e = executor();
	if (e.currentThread < 0)
	{
		if (e.blockThreads <= 1)
			return;
		fail("__syncthreads() in a kernel launched with B4_LAUNCH: launch it with B4_LAUNCH_COOP");
	}
	Fiber* f = e.currentFiber;
	e.threads[(size_t)e.currentThread].state = State::AtBarrier;
	switchContext(f->context, e.scheduler);
}

unsigned long long warpCollective(WarpOp op, unsigned int mask, unsigned long long value, int param, int width)
{
	Executor& e = executor();
	if (e.currentThread < 0)
	{
		if (e.blockThreads <= 1)  //	a lone thread is its whole warp
			return op == kBallot || op == kActiveMask ? 1ull : op == kAny || op == kAll ? (value != 0) : value;
		fail("a warp collective in a kernel launched with B4_LAUNCH: launch it with B4_LAUNCH_COOP");
	}
	//	A collective of the calling lane alone (a group of one lane: the robot solve's CPU variant, G = 1) is its own:
	//	no other lane to wait for, so no switch to the scheduler and back.
	const unsigned int lane =
		(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31u;
	if (mask == (1u << lane))
		return op == kBallot ? (value != 0 ? (1ull << lane) : 0ull)
			 : op == kAny || op == kAll ? (unsigned long long)(value != 0)
			 : op == kWarpSync ? 0ull : value;
	Fiber* f = e.currentFiber;
	Thread& t = e.threads[(size_t)e.currentThread];
	t.op = op;
	t.mask = mask;
	t.value = value;
	t.param = param;
	t.width = width;
	t.state = State::AtWarpOp;
	switchContext(f->context, e.scheduler);
	return t.result;
}

void* dynamicShared() { return executor().shared; }
}  // namespace mmp_cpu

long long clock64()
{
	return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//	The device-side assert the kernels may call directly.
extern "C" void __assertfail(const char* message, const char* file, unsigned int line, const char* function, size_t)
{
	std::fprintf(stderr, "%s:%u: %s: Assertion `%s' failed.\n", file, line, function, message);
	std::abort();
}

// ---------------------------------------------------------------------------
// Runtime API on host memory
// ---------------------------------------------------------------------------

struct CUstream_st
{
	unsigned int flags;
};
struct CUevent_st
{
	std::chrono::steady_clock::time_point time;
};

namespace
{
thread_local cudaError_t t_lastError = cudaSuccess;

cudaError_t record(cudaError_t error)
{
	if (error != cudaSuccess)
		t_lastError = error;
	return error;
}

}  // namespace
using mmp_cpu::hardwareThreads;

const char* cudaGetErrorString(cudaError_t error)
{
	switch (error)
	{
		case cudaSuccess:
			return "no error";
		case cudaErrorInvalidValue:
			return "invalid argument";
		case cudaErrorMemoryAllocation:
			return "out of memory";
		case cudaErrorInvalidDevice:
			return "invalid device ordinal (the CPU backend has one device)";
		case cudaErrorNotReady:
			return "device not ready";
		case cudaErrorPeerAccessUnsupported:
		case cudaErrorPeerAccessAlreadyEnabled:
			return "peer access is not supported by the CPU backend";
		case cudaErrorNotSupported:
			return "operation not supported by the CPU backend";
		case cudaErrorStreamCaptureUnsupported:
			return "stream capture is not supported by the CPU backend";
		default:
			return "unknown error";
	}
}
const char* cudaGetErrorName(cudaError_t error) { return cudaGetErrorString(error); }
cudaError_t cudaGetLastError()
{
	cudaError_t e = t_lastError;
	t_lastError = cudaSuccess;
	return e;
}
cudaError_t cudaPeekAtLastError() { return t_lastError; }

cudaError_t cudaMalloc(void** p, size_t bytes)
{
	if (!p)
		return record(cudaErrorInvalidValue);
	*p = nullptr;
	if (!bytes)
		return cudaSuccess;
	*p = b4AlignedAlloc(256, (bytes + 255) & ~(size_t)255);
	return *p ? cudaSuccess : record(cudaErrorMemoryAllocation);
}
cudaError_t cudaMallocAsync(void** p, size_t bytes, cudaStream_t) { return cudaMalloc(p, bytes); }
cudaError_t cudaFree(void* p)
{
	b4AlignedFree(p);
	return cudaSuccess;
}
cudaError_t cudaFreeAsync(void* p, cudaStream_t) { return cudaFree(p); }
cudaError_t cudaMallocHost(void** p, size_t bytes) { return cudaMalloc(p, bytes); }
cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned int) { return cudaMalloc(p, bytes); }
cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned int)
{
	*device = host;  //	host and "device" memory are the same
	return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t* free, size_t* total)
{
#if defined(_WIN32)
	MEMORYSTATUSEX status;
	status.dwLength = sizeof(status);
	if (GlobalMemoryStatusEx(&status))
	{
		*total = (size_t)status.ullTotalPhys;
		*free = (size_t)status.ullAvailPhys;
	}
	else
	{
		*total = *free = 0;
	}
#elif defined(__APPLE__)
	unsigned long long mem = 0;
	size_t len = sizeof(mem);
	int mib[2] = {CTL_HW, HW_MEMSIZE};
	if (sysctl(mib, 2, &mem, &len, nullptr, 0) == 0)
	{
		*total = (size_t)mem;
		*free = *total;
	}
	else
	{
		*total = *free = 0;
	}
#else
	const size_t page = (size_t)sysconf(_SC_PAGESIZE);
	*total = (size_t)sysconf(_SC_PHYS_PAGES) * page;
#if defined(_SC_AVPHYS_PAGES)
	*free = (size_t)sysconf(_SC_AVPHYS_PAGES) * page;
#else
	*free = *total;
#endif
#endif
	return cudaSuccess;
}
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* a, const void* p)
{
	a->type = cudaMemoryTypeDevice;  //	every pointer is one the kernels can use
	a->device = 0;
	a->devicePointer = const_cast<void*>(p);
	a->hostPointer = const_cast<void*>(p);
	return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind)
{
	if (bytes && dst != src)
		std::memmove(dst, src, bytes);
	return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t)
{
	return cudaMemcpy(dst, src, bytes, kind);
}
cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
							  cudaMemcpyKind, cudaStream_t)
{
	for (size_t row = 0; row < height; row++)
		std::memmove(static_cast<char*>(dst) + row * dpitch, static_cast<const char*>(src) + row * spitch, width);
	return cudaSuccess;
}
cudaError_t cudaMemcpyPeerAsync(void* dst, int, const void* src, int, size_t bytes, cudaStream_t)
{
	return cudaMemcpy(dst, src, bytes, cudaMemcpyDefault);
}
cudaError_t cudaMemset(void* p, int value, size_t bytes)
{
	if (bytes)
		std::memset(p, value, bytes);
	return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* p, int value, size_t bytes, cudaStream_t) { return cudaMemset(p, value, bytes); }

//	Work is done when it is issued, so every stream is always idle and needs no state; a stream only has to be a
//	distinct non-null handle.
cudaError_t cudaStreamCreate(cudaStream_t* stream) { return cudaStreamCreateWithFlags(stream, 0); }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags)
{
	*stream = new CUstream_st{flags};
	return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream)
{
	if (stream != cudaStreamLegacy && stream != cudaStreamPerThread)
		delete stream;
	return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* status)
{
	*status = cudaStreamCaptureStatusNone;
	return cudaSuccess;
}
cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return record(cudaErrorStreamCaptureUnsupported); }
cudaError_t cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureMode*) { return cudaSuccess; }
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph)
{
	*graph = nullptr;
	return record(cudaErrorStreamCaptureUnsupported);
}

cudaError_t cudaEventCreate(cudaEvent_t* event) { return cudaEventCreateWithFlags(event, 0); }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int)
{
	*event = new CUevent_st{std::chrono::steady_clock::now()};
	return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event)
{
	delete event;
	return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t)
{
	event->time = std::chrono::steady_clock::now();
	return cudaSuccess;
}
cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int) { return cudaEventRecord(event, stream); }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end)
{
	*ms = std::chrono::duration<float, std::milli>(end->time - start->time).count();
	return cudaSuccess;
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t, unsigned long long)
{
	*exec = nullptr;
	return record(cudaErrorNotSupported);
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return record(cudaErrorNotSupported); }
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t, cudaGraph_t, cudaGraphExecUpdateResultInfo* info)
{
	if (info)
		info->result = cudaGraphExecUpdateError;
	return record(cudaErrorNotSupported);
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, cudaGraphNode_t*, char*, size_t)
{
	return cudaGraphInstantiate(exec, graph, 0ull);
}
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t, cudaGraph_t, cudaGraphNode_t* errorNode, cudaGraphExecUpdateResult* result)
{
	if (errorNode)
		*errorNode = nullptr;
	if (result)
		*result = cudaGraphExecUpdateError;
	return record(cudaErrorNotSupported);
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }

//	One device: the CPU.
cudaError_t cudaGetDeviceCount(int* count)
{
	*count = 1;
	return cudaSuccess;
}
cudaError_t cudaGetDevice(int* device)
{
	*device = 0;
	return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) { return device == 0 ? cudaSuccess : record(cudaErrorInvalidDevice); }
cudaError_t cudaGetDeviceFlags(unsigned int* flags)
{
	*flags = cudaDeviceMapHost;
	return cudaSuccess;
}
cudaError_t cudaSetDeviceFlags(unsigned int) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device)
{
	if (device != 0)
		return record(cudaErrorInvalidDevice);
	switch (attribute)
	{
		case cudaDevAttrMultiProcessorCount:
			*value = hardwareThreads();
			break;
		case cudaDevAttrMaxThreadsPerMultiProcessor:
			*value = 2048;
			break;
		case cudaDevAttrMaxThreadsPerBlock:
			*value = 1024;
			break;
		default:
			*value = 0;
	}
	return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int device)
{
	if (device != 0)
		return record(cudaErrorInvalidDevice);
	std::memset(p, 0, sizeof(*p));
	std::snprintf(p->name, sizeof(p->name), "CPU (%d threads)", hardwareThreads());
	size_t free = 0;
	cudaMemGetInfo(&free, &p->totalGlobalMem);
	p->sharedMemPerBlock = 48 * 1024;
	p->warpSize = 32;
	p->maxThreadsPerBlock = 1024;
	p->multiProcessorCount = hardwareThreads();
	p->maxThreadsPerMultiProcessor = 2048;
	p->canMapHostMemory = 1;
	p->unifiedAddressing = 1;
	return cudaSuccess;
}
cudaError_t cudaDeviceGetPCIBusId(char* id, int length, int)
{
	std::snprintf(id, (size_t)length, "cpu");
	return cudaSuccess;
}
cudaError_t cudaDeviceCanAccessPeer(int* canAccess, int, int)
{
	*canAccess = 0;
	return cudaSuccess;
}
cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int) { return record(cudaErrorPeerAccessUnsupported); }
cudaError_t cudaDeviceDisablePeerAccess(int) { return record(cudaErrorPeerAccessUnsupported); }
cudaError_t cudaDeviceGetP2PAttribute(int* value, cudaDeviceP2PAttr, int, int)
{
	*value = 0;
	return cudaSuccess;
}
cudaError_t cudaGetDriverEntryPoint(const char*, void** function, unsigned long long, cudaDriverEntryPointQueryResult* status)
{
	*function = nullptr;  //	no driver: its features (virtual memory, ...) are unavailable
	if (status)
		*status = cudaDriverEntryPointSymbolNotFound;
	return record(cudaErrorNotSupported);
}

// ---------------------------------------------------------------------------
// The kernels' CPU variants, for the CUDA engine's per-kernel switch (KERNEL_SWITCH.md, shared/b4_KernelSwitch.h):
// each launch site registers itself when the module loads; the CUDA module finds a launch's by its site and
// argument types.
// ---------------------------------------------------------------------------
namespace mmp_switch
{
namespace
{
struct Registry
{
	b4_Array<CpuSite> sites;
	bool sorted = false;
	std::mutex mutex;
};
Registry& registry()
{
	static Registry r;
	return r;
}
void sortSites()
{
	Registry& r = registry();
	std::lock_guard<std::mutex> lock(r.mutex);
	if (r.sorted)
		return;
	b4_StableSort(r.sites.begin(), r.sites.end(), [](const CpuSite& a, const CpuSite& b) {
		return a.key != b.key ? a.key < b.key : a.signature < b.signature;
	});
	r.sorted = true;
}
const CpuSite* find(unsigned long long key, unsigned long long signature, const char* context, int* status)
{
	sortSites();
	const b4_Array<CpuSite>& sites = registry().sites;
	auto first = std::lower_bound(sites.begin(), sites.end(), key, [](const CpuSite& s, unsigned long long k) { return s.key < k; });
	int withKey = 0;
	b4_Array<const CpuSite*> matching;
	for (auto it = first; it != sites.end() && it->key == key; ++it)
	{
		withKey++;
		if (it->signature == signature)
			matching.push_back(&*it);
	}
	//	(several: the instantiations of a template site - the one in the same instantiation of the function)
	if (matching.size() > 1 && context)
	{
		b4_Array<const CpuSite*> same;
		for (const CpuSite* s : matching)
			if (launchContext(s->context) == context)
				same.push_back(s);
		if (same.empty())
		{
			*status = kAmbiguous;
			return nullptr;
		}
		matching.swap(same);
	}
	*status = !withKey ? kNoVariant : matching.empty() ? kSignatureDiffers : matching.size() > 1 ? kAmbiguous : kFound;
	return *status == kFound ? matching[0] : nullptr;
}
int count()
{
	sortSites();
	return (int)registry().sites.size();
}
const CpuSite* site(int index)
{
	sortSites();
	const b4_Array<CpuSite>& sites = registry().sites;
	return index >= 0 && (size_t)index < sites.size() ? &sites[(size_t)index] : nullptr;
}
}  // namespace

int registerCpuSite(const CpuSite& s)
{
	Registry& r = registry();
	std::lock_guard<std::mutex> lock(r.mutex);
	r.sites.push_back(s);
	r.sorted = false;
	return (int)r.sites.size();
}

const CpuKernels* cpuKernels()
{
	static const CpuKernels table{kCpuKernelsVersion, (int)sizeof(CpuSite), &find, &count, &site};
	return &table;
}
}  // namespace mmp_switch
