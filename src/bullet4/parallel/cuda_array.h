// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
CUDA port of b4_OpenCL/ParallelPrimitives/b4_OpenCLArray.h

A growable device-memory array with the same interface the OpenCL host code
uses, so the ported pipeline classes read the same as their originals. The
cl_context / cl_command_queue parameters of the original become an optional
cudaStream_t.
*/
#ifndef B4_CUDA_ARRAY_H
#include <chrono>
#define B4_CUDA_ARRAY_H

#include <cuda.h>  //	(the types: the driver's calls are looked up at run time, see MMP_CudaVmm)
#ifdef __linux__
#include <dlfcn.h>
#include <execinfo.h>
#endif
#include <cuda_runtime.h>

#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "bullet4/shared/kernel_switch.h"  //	(mmp_switch::g_on)

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

#include "bullet4/common/aligned_object_array.h"

//	Aborts on failure: a CUDA error here means the pipeline is in an
//	unrecoverable state, and silently continuing would corrupt the simulation.
inline void b4_CudaCheck(cudaError_t err, const char* what, const char* file, int line)
{
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "CUDA error in %s at %s:%d: %s\n", what, file, line, cudaGetErrorString(err));
		std::abort();
	}
}
#define B4_CUDA_CHECK(call) b4_CudaCheck((call), #call, __FILE__, __LINE__)

///	Device-to-host traffic counter.
///
///	Every read-back in the CUDA tree goes through b4_CudaArray::copyToHostPointer,
///	so counting there accounts for all of it. Keeping the simulation resident on
///	the GPU is a property callers care about and cannot otherwise observe, so it
///	is made measurable rather than asserted: reset the counter, run a step, and
///	check what it reports.
inline unsigned long long& b4_CudaReadbackCallsRef()
{
	static unsigned long long s_calls = 0;
	return s_calls;
}
inline unsigned long long& b4_CudaReadbackBytesRef()
{
	static unsigned long long s_bytes = 0;
	return s_bytes;
}
inline unsigned long long& b4_CudaReadbackStallNsRef()
{
	static unsigned long long s_ns = 0;
	return s_ns;
}

///	Wall time the host spends blocked in a device-to-host read-back.
///
///	It covers the cudaMemcpyAsync as well as the synchronise, because that is where
///	the waiting actually happens: the destination is pageable host memory, so the
///	"async" copy of a 4-byte counter blocks until the stream reaches it. Measuring
///	only the synchronise reports ~0 and is thoroughly misleading.
inline unsigned long long b4_GetCudaReadbackStallNs() { return b4_CudaReadbackStallNsRef(); }

inline unsigned long long b4_GetCudaReadbackCalls() { return b4_CudaReadbackCallsRef(); }
inline unsigned long long b4_GetCudaReadbackBytes() { return b4_CudaReadbackBytesRef(); }
inline void b4_ResetCudaReadbackCounters()
{
	b4_CudaReadbackCallsRef() = 0;
	b4_CudaReadbackBytesRef() = 0;
	b4_CudaReadbackStallNsRef() = 0;
}

///	Waits for a stream on the host (read-backs and the like): a step that does not
///	wait can be captured into a CUDA graph (see b4_GpuRigidBodyPipelineCUDA). Per
///	thread, as the step that checks it.
inline unsigned long long& b4_HostSyncsRef()
{
	static thread_local unsigned long long s_syncs = 0;
	return s_syncs;
}

///	Whether CUDA graphs are captured: not on the CPU backend (B4_CPU), where a launch runs as it is issued, so
///	there is no launch cost for a graph to save; nor in CUDA builds while the per-kernel CPU/GPU switch is on
///	(cpu/KERNEL_SWITCH.md), whose launches may run on the host. A run-time value there: test it in if(), not #if.
#ifdef B4_CPU
#define B4_HAS_CUDA_GRAPHS 0
#else
#define B4_HAS_CUDA_GRAPHS (!::mmp_switch::g_on)
#endif

///	The stream this thread is capturing into a CUDA graph (b4_GpuRigidBodyPipelineCUDA's
///	step, a b4_CudaGraphRegionCUDA), 0 if none: buffers freed meanwhile (a resize) may
///	still be used by the graph, which runs later, so they are kept until that stream's
///	b4_FreeDeferredCUDA. Per thread, as the captures are: worlds stepped in threads of
///	their own each capture their own stream, and the others' frees are not deferred.
inline cudaStream_t& b4_CapturedStreamRef()
{
	static thread_local cudaStream_t s_stream = 0;
	return s_stream;
}
inline bool b4_Capturing() { return b4_CapturedStreamRef() != 0; }
struct b4_CudaVmm;

struct b4_VmmRange
{
	size_t offset;
	size_t size;
};

struct b4_DeferredVmmReleaseCUDA
{
	cudaStream_t stream = 0;
	const b4_CudaVmm* vmm = nullptr;
	CUdeviceptr base = 0;
	size_t reserved = 0;
	b4_Array<b4_VmmRange> mappings;
};

inline void b4_ExecuteVmmReleaseCUDA(const b4_CudaVmm* vmm, CUdeviceptr base, size_t reserved,
									 const b4_Array<b4_VmmRange>& mappings);

///	The buffers and address ranges (b4_CudaArray::reserveAddressSpace) freed while
///	capturing, with the captured stream (all threads').
struct b4_DeferredFreesCUDA
{
	std::mutex m_mutex;
	b4_Array<std::pair<cudaStream_t, void*> > m_frees;
	b4_Array<b4_DeferredVmmReleaseCUDA> m_releases;
};
inline b4_DeferredFreesCUDA& b4_DeferredFreesRef()
{
	static b4_DeferredFreesCUDA s_deferred;
	return s_deferred;
}
inline void b4_DeferFreeCUDA(void* p)
{
	b4_DeferredFreesCUDA& d = b4_DeferredFreesRef();
	std::lock_guard<std::mutex> lock(d.m_mutex);
	d.m_frees.push_back(std::make_pair(b4_CapturedStreamRef(), p));
}
inline void b4_DeferVmmReleaseCUDA(const b4_CudaVmm* vmm, CUdeviceptr base, size_t reserved,
								   b4_Array<b4_VmmRange>&& mappings)
{
	b4_DeferredFreesCUDA& d = b4_DeferredFreesRef();
	std::lock_guard<std::mutex> lock(d.m_mutex);
	b4_DeferredVmmReleaseCUDA item;
	item.stream = b4_CapturedStreamRef();
	item.vmm = vmm;
	item.base = base;
	item.reserved = reserved;
	item.mappings = static_cast<b4_Array<b4_VmmRange>&&>(mappings);
	d.m_releases.push_back(static_cast<b4_DeferredVmmReleaseCUDA&&>(item));
}
///	Frees the buffers freed while `stream` was captured, after the stream's work.
inline void b4_FreeDeferredCUDA(cudaStream_t stream)
{
	b4_DeferredFreesCUDA& d = b4_DeferredFreesRef();
	b4_Array<void*> frees;
	b4_Array<b4_DeferredVmmReleaseCUDA> releases;
	{
		std::lock_guard<std::mutex> lock(d.m_mutex);
		size_t kept = 0;
		for (size_t i = 0; i < d.m_frees.size(); i++)
			if (d.m_frees[i].first == stream)
				frees.push_back(d.m_frees[i].second);
			else
				d.m_frees[kept++] = d.m_frees[i];
		d.m_frees.resize(kept);
		kept = 0;
		for (size_t i = 0; i < d.m_releases.size(); i++)
			if (d.m_releases[i].stream == stream)
				releases.push_back(static_cast<b4_DeferredVmmReleaseCUDA&&>(d.m_releases[i]));
			else
				d.m_releases[kept++] = static_cast<b4_DeferredVmmReleaseCUDA&&>(d.m_releases[i]);
		d.m_releases.resize(kept);
	}
	if (frees.empty() && releases.empty())
		return;
	B4_CUDA_CHECK(cudaStreamSynchronize(stream));
	for (void* p : frees)
		B4_CUDA_CHECK(cudaFree(p));
	for (const b4_DeferredVmmReleaseCUDA& r : releases)
		b4_ExecuteVmmReleaseCUDA(r.vmm, r.base, r.reserved, r.mappings);
}

///	The memory mapped into the arrays' address ranges, and the ranges' size, in bytes (all devices).
///	B4_LOG_ALLOCS=<MB>: every device allocation of at least that many MB (cudaMalloc, or memory mapped into a
///	growable buffer) is printed to stderr with its element type and its callers, as offsets into the module, for
///	addr2line -f -C -e <module> (finding what takes the memory of a large scene).
inline void b4_LogAllocation(const char* kind, size_t bytes, const char* type)
{
	static const long long threshold = getenv("B4_LOG_ALLOCS") ? atoll(getenv("B4_LOG_ALLOCS")) << 20 : -1;
	if (threshold < 0 || (long long)bytes < threshold)
		return;
	fprintf(stderr, "B4_ALLOC %s %.1f MB %s", kind, bytes / 1048576.0, type);
#ifdef __linux__
	void* frames[8];
	const int n = backtrace(frames, 8);
	for (int i = 1; i < n; ++i)
	{
		Dl_info info;
		if (dladdr(frames[i], &info) && info.dli_fbase)
			fprintf(stderr, " 0x%lx", (unsigned long)((char*)frames[i] - (char*)info.dli_fbase));
	}
#endif
	fprintf(stderr, "\n");
}

inline std::atomic<long long>& b4_CudaVmmMappedBytesRef()
{
	static std::atomic<long long> s_bytes(0);
	return s_bytes;
}
inline std::atomic<long long>& b4_CudaVmmReservedBytesRef()
{
	static std::atomic<long long> s_bytes(0);
	return s_bytes;
}

///	The driver's virtual memory management, for b4_CudaArray::reserveAddressSpace: a
///	buffer reserves the address range of its largest size and has memory mapped into
///	it as it grows, in place. The calls are looked up at run time (nothing links against
///	libcuda); get() is null where the device or driver lacks them, or with B4_VMM=0.
struct b4_CudaVmm
{
	decltype(&cuMemAddressReserve) addressReserve = 0;
	decltype(&cuMemAddressFree) addressFree = 0;
	decltype(&cuMemCreate) create = 0;
	decltype(&cuMemRelease) release = 0;
	decltype(&cuMemMap) map = 0;
	decltype(&cuMemUnmap) unmap = 0;
	decltype(&cuMemSetAccess) setAccess = 0;
	size_t granularity = 0;
	int device = -1;
	///	The memory's access: the device's, and that of every device that can reach it as a
	///	peer (as cudaMalloc's memory, once cudaDeviceEnablePeerAccess).
	b4_Array<CUmemAccessDesc> access;

	static const b4_CudaVmm* get(int device)
	{
		//	(fixed: the arrays keep pointers to it)
		static const int maxDevices = 64;
		static std::mutex s_mutex;
		static std::pair<bool, b4_CudaVmm> s_devices[maxDevices];
		std::lock_guard<std::mutex> lock(s_mutex);
		if (device < 0 || device >= maxDevices)
			return 0;
#ifndef B4_CPU
		//	(while the kernel switch is on memory is managed, which cannot be mapped into a reserved range: the
		//	buffers grow by reallocation, as with B4_VMM=0)
		if (::mmp_switch::g_on)
			return 0;
#endif
		std::pair<bool, b4_CudaVmm>& entry = s_devices[device];
		if (!entry.first)
		{
			entry.first = true;
			entry.second.init(device);
		}
		return entry.second.granularity ? &entry.second : 0;
	}

	CUmemAllocationProp properties() const
	{
		CUmemAllocationProp prop;
		memset(&prop, 0, sizeof(prop));
		prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
		prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
		prop.location.id = device;
		return prop;
	}

private:
	template <class F>
	static bool entry(const char* name, F& fn)
	{
		void* p = 0;
		cudaDriverEntryPointQueryResult status;
#if !defined(B4_CPU) && CUDART_VERSION >= 13000
		// CUDA 13.4 can run on a 13.3 driver, but an unversioned lookup then
		// fails. All VMM calls below use the driver ABI introduced in 10.2.
		const cudaError_t result = cudaGetDriverEntryPointByVersion(name, &p, 10020, cudaEnableDefault, &status);
#else
		const cudaError_t result = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &status);
#endif
		if (result != cudaSuccess || status != cudaDriverEntryPointSuccess || !p)
		{
			cudaGetLastError();
			return false;
		}
		fn = reinterpret_cast<F>(p);
		return true;
	}

	void init(int dev)
	{
		const char* env = getenv("B4_VMM");
		if (env && atoi(env) == 0)
			return;
		decltype(&cuDeviceGetAttribute) attribute = 0;
		decltype(&cuMemGetAllocationGranularity) allocationGranularity = 0;
		if (!entry("cuDeviceGetAttribute", attribute) || !entry("cuMemGetAllocationGranularity", allocationGranularity) ||
			!entry("cuMemAddressReserve", addressReserve) || !entry("cuMemAddressFree", addressFree) ||
			!entry("cuMemCreate", create) || !entry("cuMemRelease", release) || !entry("cuMemMap", map) ||
			!entry("cuMemUnmap", unmap) || !entry("cuMemSetAccess", setAccess))
			return;
		int supported = 0;
		if (attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
			!supported)
			return;
		device = dev;
		int numDevices = 0;
		cudaGetDeviceCount(&numDevices);
		for (int other = 0; other < numDevices; ++other)
		{
			int canAccess = other == dev;
			if (other != dev && cudaDeviceCanAccessPeer(&canAccess, other, dev) != cudaSuccess)
				canAccess = 0;
			if (!canAccess)
				continue;
			CUmemAccessDesc desc;
			memset(&desc, 0, sizeof(desc));
			desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
			desc.location.id = other;
			desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
			access.push_back(desc);
		}
		cudaGetLastError();
		const CUmemAllocationProp prop = properties();
		size_t g = 0;
		if (allocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS)
			granularity = g;
	}
};

inline void b4_ExecuteVmmReleaseCUDA(const b4_CudaVmm* vmm, CUdeviceptr base, size_t reserved,
									 const b4_Array<b4_VmmRange>& mappings)
{
	for (const b4_VmmRange& m : mappings)
	{
		vmm->unmap(base + m.offset, m.size);
		b4_CudaVmmMappedBytesRef() -= (long long)m.size;
	}
	vmm->addressFree(base, reserved);
	b4_CudaVmmReservedBytesRef() -= (long long)reserved;
}

template <typename T>
class b4_CudaArray
{
	size_t m_size;
	size_t m_capacity;
	T* m_deviceBuffer;
	cudaStream_t m_stream;

	bool m_ownsMemory;
	bool m_allowGrowingCapacity;

	//	With an address range (reserveAddressSpace): its size, the memory mapped into
	//	it from its start, and the pieces mapped (offset, size), each a mapping of its own.
	const b4_CudaVmm* m_vmm = 0;
	size_t m_reservedBytes = 0;
	size_t m_mappedBytes = 0;
	b4_Array<b4_VmmRange> m_mappings;

	void deallocate()
	{
		if (m_vmm)
		{
			releaseAddressSpace();
			return;
		}
		if (m_deviceBuffer && m_ownsMemory)
		{
			if (b4_Capturing())
				b4_DeferFreeCUDA(m_deviceBuffer);
			else
				B4_CUDA_CHECK(cudaFree(m_deviceBuffer));
		}
		m_deviceBuffer = 0;
		m_capacity = 0;
	}

	///	Unmaps and frees the address range, after the device's work (as cudaFree): while
	///	capturing, after the captured work (b4_FreeDeferredCUDA).
	void releaseAddressSpace()
	{
		const b4_CudaVmm* vmm = m_vmm;
		const CUdeviceptr base = reinterpret_cast<CUdeviceptr>(m_deviceBuffer);
		const size_t reserved = m_reservedBytes;
		b4_Array<b4_VmmRange> mappings = static_cast<b4_Array<b4_VmmRange>&&>(m_mappings);
		if (b4_Capturing())
			b4_DeferVmmReleaseCUDA(vmm, base, reserved, static_cast<b4_Array<b4_VmmRange>&&>(mappings));
		else
		{
			B4_CUDA_CHECK(cudaDeviceSynchronize());
			b4_ExecuteVmmReleaseCUDA(vmm, base, reserved, mappings);
		}
		m_vmm = 0;
		m_deviceBuffer = 0;
		m_capacity = 0;
		m_reservedBytes = m_mappedBytes = 0;
		m_mappings.clear();
	}

	size_t roundToGranularity(size_t bytes) const
	{
		return (bytes + m_vmm->granularity - 1) / m_vmm->granularity * m_vmm->granularity;
	}

	///	Maps memory up to `bytes` (a multiple of the granularity, within the range).
	bool mapUpTo(size_t bytes)
	{
		if (bytes <= m_mappedBytes)
			return true;
		const size_t size = bytes - m_mappedBytes;
		const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(m_deviceBuffer) + m_mappedBytes;
		const CUmemAllocationProp prop = m_vmm->properties();
		CUmemGenericAllocationHandle handle;
		if (m_vmm->create(&handle, size, &prop, 0) != CUDA_SUCCESS)
			return false;
		//	(the mapping keeps the memory: it is freed with the unmap)
		const bool mapped = m_vmm->map(at, size, 0, handle, 0) == CUDA_SUCCESS;
		m_vmm->release(handle);
		if (!mapped)
			return false;
		if (m_vmm->setAccess(at, size, m_vmm->access.data(), m_vmm->access.size()) != CUDA_SUCCESS)
		{
			m_vmm->unmap(at, size);
			return false;
		}
		m_mappings.push_back(b4_VmmRange{m_mappedBytes, size});
		b4_CudaVmmMappedBytesRef() += (long long)size;
		b4_LogAllocation("map", size, "b4_CudaArray");
		m_mappedBytes = bytes;
		m_capacity = m_mappedBytes / sizeof(T);
		return true;
	}

	///	Elements to make room for when an array that has memory grows to count: a quarter more, so that an
	///	array sized by what a scene does (its pairs or contacts, which creep up for many steps) grows a few
	///	times rather than at each new high.
	static size_t withHeadroom(size_t count) { return count + count / 4; }

	///	Whether a growing array moves into an address range of its own (moveToAddressSpace); B4_GROW_IN_PLACE=0:
	///	no, it gets a larger allocation each time.
	static bool growInPlace()
	{
		static const bool on = !(getenv("B4_GROW_IN_PLACE") && atoi(getenv("B4_GROW_IN_PLACE")) == 0);
		return on;
	}

	///	A regrowth of an allocation: moves the contents into an address range of 4 count elements with memory
	///	for withHeadroom(count) mapped, so that the array grows in place from then on (reserveMapped): no more
	///	allocations to free, copies or new pointers (which would also change the CUDA graphs that use it). The
	///	old allocation is freed after the copy, the last time. False, with nothing changed, where the driver
	///	cannot map memory.
	bool moveToAddressSpace(size_t count, bool copyOldContents)
	{
		int device = -1;
		if (cudaGetDevice(&device) != cudaSuccess || !b4_CudaVmm::get(device))
			return false;
		b4_CudaArray<T> larger(m_stream);
		if (!larger.reserveAddressSpace(4 * count) || !larger.reserve(withHeadroom(count), false))
			return false;
		if (copyOldContents && m_deviceBuffer && size())
		{
			B4_CUDA_CHECK(cudaMemcpyAsync(larger.m_deviceBuffer, m_deviceBuffer, sizeof(T) * size(),
										  cudaMemcpyDeviceToDevice, m_stream));
			//	(the old buffer is freed after the copy: while capturing, later)
			if (!b4_Capturing())
			{
				B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
				++b4_HostSyncsRef();
			}
		}
		deallocate();
		m_ownsMemory = true;
		std::swap(m_vmm, larger.m_vmm);
		std::swap(m_deviceBuffer, larger.m_deviceBuffer);
		std::swap(m_capacity, larger.m_capacity);
		std::swap(m_reservedBytes, larger.m_reservedBytes);
		std::swap(m_mappedBytes, larger.m_mappedBytes);
		std::swap(m_mappings, larger.m_mappings);
		return true;
	}

	///	reserve() with an address range: maps memory in place, so the contents and the
	///	pointer stay (with withHeadroom once some is mapped); past the range, moves to
	///	one twice as large.
	bool reserveMapped(size_t count, bool copyOldContents)
	{
		const size_t bytes = roundToGranularity(count * sizeof(T));
		if (bytes <= m_reservedBytes)
		{
			const size_t roomy = std::min(m_reservedBytes, roundToGranularity(withHeadroom(count) * sizeof(T)));
			if (m_mappedBytes && roomy > bytes && mapUpTo(roomy))
				return true;
			return mapUpTo(bytes);
		}
		b4_CudaArray<T> larger(m_stream);
		if (!larger.reserveAddressSpace(std::max(count, 2 * m_reservedBytes / sizeof(T))) || !larger.reserve(count))
			return false;
		if (copyOldContents && size())
			B4_CUDA_CHECK(cudaMemcpyAsync(larger.m_deviceBuffer, m_deviceBuffer, sizeof(T) * size(),
										  cudaMemcpyDeviceToDevice, m_stream));
		releaseAddressSpace();
		std::swap(m_vmm, larger.m_vmm);
		std::swap(m_deviceBuffer, larger.m_deviceBuffer);
		std::swap(m_capacity, larger.m_capacity);
		std::swap(m_reservedBytes, larger.m_reservedBytes);
		std::swap(m_mappedBytes, larger.m_mappedBytes);
		std::swap(m_mappings, larger.m_mappings);
		return true;
	}

	b4_CudaArray<T>& operator=(const b4_CudaArray<T>& src);
	b4_CudaArray(const b4_CudaArray<T>& otherArray);

public:
	b4_CudaArray(cudaStream_t stream = 0, size_t initialCapacity = 0, bool allowGrowingCapacity = true)
		: m_size(0), m_capacity(0), m_deviceBuffer(0), m_stream(stream), m_ownsMemory(true),
		  m_allowGrowingCapacity(true)
	{
		if (initialCapacity)
		{
			reserve(initialCapacity);
		}
		m_allowGrowingCapacity = allowGrowingCapacity;
	}

	///this is an error-prone method with no error checking, be careful
	void setFromDeviceBuffer(T* buffer, size_t sizeInElements)
	{
		deallocate();
		m_ownsMemory = false;
		m_allowGrowingCapacity = false;
		m_deviceBuffer = buffer;
		m_size = sizeInElements;
		m_capacity = sizeInElements;
	}

	virtual ~b4_CudaArray() { deallocate(); }

	///	Reserves the address range of `maxElements` for the array, with no memory yet:
	///	reserve() and resize() then map memory into it, in place - the contents stay and
	///	the device pointer does not change (the memory taken follows the size the array
	///	is grown to, not the largest it may need). Past the range it moves, as without.
	///	Where the driver cannot (or with B4_VMM=0) it allocates maxElements instead and
	///	returns false. For an empty array.
	bool reserveAddressSpace(size_t maxElements)
	{
		b4_Assert(!m_deviceBuffer);
		int device = -1;
		cudaGetDevice(&device);
		const b4_CudaVmm* vmm = maxElements ? b4_CudaVmm::get(device) : 0;
		CUdeviceptr base = 0;
		if (vmm)
		{
			const size_t bytes = (maxElements * sizeof(T) + vmm->granularity - 1) / vmm->granularity * vmm->granularity;
			if (vmm->addressReserve(&base, bytes, 0, 0, 0) == CUDA_SUCCESS)
			{
				m_vmm = vmm;
				m_deviceBuffer = reinterpret_cast<T*>(base);
				m_reservedBytes = bytes;
				m_ownsMemory = true;
				b4_CudaVmmReservedBytesRef() += (long long)bytes;
				return true;
			}
		}
		reserve(maxElements);
		return false;
	}

	///	The array has an address range (reserveAddressSpace).
	bool hasAddressSpace() const { return m_vmm != 0; }

	T* getDeviceBuffer() const { return m_deviceBuffer; }

	///	(with an address range, the elements mapped)
	size_t capacity() const { return m_capacity; }
	size_t size() const { return m_size; }

	void setStream(cudaStream_t stream) { m_stream = stream; }
	cudaStream_t getStream() const { return m_stream; }

	B4_FORCE_INLINE bool push_back(const T& _Val, bool waitForCompletion = true)
	{
		bool result = true;
		size_t sz = size();
		if (sz == capacity())
		{
			result = reserve((capacity() == 0) ? 1 : sz * 2);
		}
		copyFromHostPointer(&_Val, 1, sz, waitForCompletion);
		m_size++;
		return result;
	}

	///	Zeroes elements on the device without touching the host.
	///
	///	push_back() is the obvious way to reset a counter, but it copies from a host
	///	pointer and waits for completion, i.e. it synchronises the stream. Doing that
	///	once per step per counter is several pipeline drains for no reason - the
	///	counters are only ever read by kernels later in the same stream.
	void fillZeroAsync(size_t numElem, size_t firstElem = 0)
	{
		if (numElem)
			B4_CUDA_CHECK(cudaMemsetAsync(m_deviceBuffer + firstElem, 0, sizeof(T) * numElem, m_stream));
	}

	///	resize(n) followed by fillZeroAsync(n), for the common "reset a counter"
	///	case. Only allocates the first time.
	void resizeAndZeroAsync(size_t n)
	{
		resize(n, false);
		fillZeroAsync(n);
	}

	B4_FORCE_INLINE T forcedAt(size_t n) const
	{
		b4_Assert(n >= 0);
		b4_Assert(n < capacity());
		T elem;
		copyToHostPointer(&elem, 1, n, true);
		return elem;
	}

	B4_FORCE_INLINE T at(size_t n) const
	{
		b4_Assert(n >= 0);
		b4_Assert(n < size());
		T elem;
		copyToHostPointer(&elem, 1, n, true);
		return elem;
	}

	B4_FORCE_INLINE bool resize(size_t newsize, bool copyOldContents = true)
	{
		bool result = true;
		size_t curSize = size();

		if (newsize < curSize)
		{
			//leave the with the original size
		}
		else if (newsize > curSize)
		{
			if (newsize > capacity())
			{
				result = reserve(newsize, copyOldContents);
			}
		}
		if (result)
		{
			m_size = newsize;
		}
		else
		{
			m_size = 0;
			char msg[160];
			std::snprintf(msg, sizeof(msg),
						  "b4_CudaArray::resize: out of device memory for %zu elements of %zu bytes (%zu MB)",
						  newsize, sizeof(T), (sizeof(T) * newsize) >> 20);
			b4_ReportError(B4_ERR_OUT_OF_MEMORY, msg);
			std::abort();
		}
		return result;
	}

	B4_FORCE_INLINE bool reserve(size_t _Count, bool copyOldContents = true)
	{
		bool result = true;
		// determine new minimum length of allocated storage
		if (capacity() < _Count)
		{  // not enough room, reallocate
			if (m_vmm)
			{
				result = reserveMapped(_Count, copyOldContents);
			}
			else if (m_allowGrowingCapacity)
			{
				//	a regrowth: from now on in place, or else with room to grow
				const bool regrowth = m_deviceBuffer && m_ownsMemory && capacity() > 0;
				if (regrowth && growInPlace() && moveToAddressSpace(_Count, copyOldContents))
					return true;
				if (regrowth)
					_Count = withHeadroom(_Count);
				T* buf = 0;
				const size_t memSizeInBytes = sizeof(T) * _Count;
				cudaError_t err = cudaMalloc((void**)&buf, memSizeInBytes);
				b4_LogAllocation("malloc", memSizeInBytes, "b4_CudaArray");
				if (err != cudaSuccess)
				{
					cudaGetLastError();
					char msg[160];
					std::snprintf(msg, sizeof(msg), "b4_CudaArray: cudaMalloc of %zu MB failed: %s",
								  memSizeInBytes >> 20, cudaGetErrorString(err));
					b4_ReportError(B4_ERR_OUT_OF_MEMORY, msg);
					std::abort();
				}
				else
				{
					if (copyOldContents && m_deviceBuffer && size())
					{
						B4_CUDA_CHECK(cudaMemcpyAsync(buf, m_deviceBuffer, sizeof(T) * size(),
													  cudaMemcpyDeviceToDevice, m_stream));
						//	(the old buffer is freed after the copy: while capturing, later)
						if (!b4_Capturing())
						{
							B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
							++b4_HostSyncsRef();
						}
					}
					deallocate();
					m_ownsMemory = true;
					m_deviceBuffer = buf;
					m_capacity = _Count;
				}
			}
			else
			{
				//fail: assert and
				b4_Assert(0);
				result = false;
			}
		}
		return result;
	}

	void copyToDevice(T* destination, size_t numElements, size_t firstElem = 0, size_t dstOffsetInElems = 0) const
	{
		if (numElements <= 0)
			return;

		b4_Assert(m_deviceBuffer);
		b4_Assert(destination);

		//likely some error, destination is same as source
		b4_Assert(m_deviceBuffer != destination);

		b4_Assert((firstElem + numElements) <= m_size);

		B4_CUDA_CHECK(cudaMemcpyAsync(destination + dstOffsetInElems, m_deviceBuffer + firstElem,
									  sizeof(T) * numElements, cudaMemcpyDeviceToDevice, m_stream));
	}

	void copyFromHost(const b4_AlignedObjectArray<T>& srcArray, bool waitForCompletion = true)
	{
		size_t newSize = srcArray.size();

		bool copyOldContents = false;
		resize(newSize, copyOldContents);
		if (newSize)
			copyFromHostPointer(&srcArray[0], newSize, 0, waitForCompletion);
	}

	void copyFromHostPointer(const T* src, size_t numElems, size_t destFirstElem = 0, bool waitForCompletion = true)
	{
		b4_Assert(numElems + destFirstElem <= capacity());

		if (numElems + destFirstElem)
		{
			B4_CUDA_CHECK(cudaMemcpyAsync(m_deviceBuffer + destFirstElem, src, sizeof(T) * numElems,
										  cudaMemcpyHostToDevice, m_stream));
			if (waitForCompletion)
			{
				B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
				++b4_HostSyncsRef();
			}
		}
		else
		{
			b4_Error("copyFromHostPointer invalid range\n");
		}
	}

	void copyToHost(b4_AlignedObjectArray<T>& destArray, bool waitForCompletion = true) const
	{
		destArray.resize(this->size());
		if (size())
			copyToHostPointer(&destArray[0], this->size(), 0, waitForCompletion);
	}

	void copyToHostPointer(T* destPtr, size_t numElem, size_t srcFirstElem = 0, bool waitForCompletion = true) const
	{
		b4_Assert(numElem + srcFirstElem <= capacity());

		if (numElem + srcFirstElem <= capacity())
		{
			b4_CudaReadbackCallsRef()++;
			b4_CudaReadbackBytesRef() += (unsigned long long)sizeof(T) * numElem;
			++b4_HostSyncsRef();
			const std::chrono::steady_clock::time_point tCopy = std::chrono::steady_clock::now();
			B4_CUDA_CHECK(cudaMemcpyAsync(destPtr, m_deviceBuffer + srcFirstElem, sizeof(T) * numElem,
										  cudaMemcpyDeviceToHost, m_stream));
			b4_CudaReadbackStallNsRef() +=
				(unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
					std::chrono::steady_clock::now() - tCopy).count();
			if (waitForCompletion)
			{
				const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
				B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
				b4_CudaReadbackStallNsRef() +=
					(unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
						std::chrono::steady_clock::now() - t0).count();
			}
		}
		else
		{
			b4_Error("copyToHostPointer invalid range\n");
		}
	}

	void copyFromCudaArray(const b4_CudaArray& src)
	{
		size_t newSize = src.size();
		resize(newSize);
		if (size())
			src.copyToDevice(m_deviceBuffer, size(), 0, 0);
	}
};

#endif  //B4_CUDA_ARRAY_H
