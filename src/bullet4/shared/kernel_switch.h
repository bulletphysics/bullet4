// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Per-kernel CPU/GPU switching (src/Metamorphysics/cpu/KERNEL_SWITCH.md): a launch of the CUDA engine can run its
kernel on the CPU - the CPU engine's build of the same kernel - chosen per kernel at run time, for debugging.

What B4_LAUNCH (b4_Launch.h) expands to in each build, and the C table between them:

  * A launch site is known by its file's base name, its line and its kernel as spelled (siteKey), and the types of the
    arguments it passes (signature): the same in both builds of a source.
  * The CPU engine (B4_CPU) registers each launch site's CPU variant when it loads (CpuVariant): a function that runs
    the kernel on arguments given as an array of pointers. The registry (b4_CpuRuntime.cpp) is handed to the CUDA
    module as a CpuKernels table.
  * The CUDA engine launches with kernel<<<...>>> unless the switch is on (g_on); then route()
    (ParallelPrimitives/kernels/b4_KernelSwitchCUDA.cu) decides per launch whether the kernel runs on the CPU, by its
    name, and runs it there through the table.
*/
#ifndef B4_KERNEL_SWITCH_H
#define B4_KERNEL_SWITCH_H

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace mmp_switch
{
struct SiteInfo
{
	const char* name;  //	the kernel as B4_LAUNCH spells it
	const char* file;  //	__FILE__ of the launch
	int line;
};

//	64-bit FNV-1a of the file's base name (the builds may see the path differently), the line and the kernel's text.
inline unsigned long long siteKey(const char* file, int line, const char* name)
{
	const char* base = file;
	for (const char* p = file; *p; ++p)
		if (*p == '/' || *p == '\\')
			base = p + 1;
	unsigned long long h = 1469598103934665603ull;
	const auto mix = [&h](unsigned long long v) { h = (h ^ v) * 1099511628211ull; };
	for (const char* p = base; *p; ++p)
		mix((unsigned char)*p);
	mix(0x100u + (unsigned long long)line);
	for (const char* p = name; *p; ++p)
		mix((unsigned char)*p);
	return h;
}

//	An argument's kind: 1 pointer, 2 floating point, 3 signed integer, 4 unsigned integer (and bool), 5 enum, 6 class,
//	7 anything else (void, nullptr_t).
template <class T>
constexpr unsigned long long kindOf()
{
	return std::is_pointer<T>::value          ? 1
		   : std::is_floating_point<T>::value ? 2
		   : std::is_integral<T>::value       ? (std::is_signed<T>::value ? 3 : 4)
		   : std::is_enum<T>::value           ? 5
		   : std::is_class<T>::value          ? 6
											  : 7;
}
template <class T>
constexpr unsigned long long typeCode()
{
	using Pointee = typename std::remove_pointer<T>::type;
	return (unsigned long long)sizeof(T) | (unsigned long long)alignof(T) << 16 | kindOf<T>() << 32 |
		   (std::is_pointer<T>::value
				? (kindOf<typename std::remove_cv<Pointee>::type>() << 40 | (unsigned long long)std::is_const<Pointee>::value << 48)
				: 0ull);
}
//	The arguments a launch passes (decayed), as both builds see them: their number and each one's size, alignment and
//	kind, and a pointer's pointee's kind and constness.
template <class... A>
constexpr unsigned long long signature()
{
	unsigned long long h = 1469598103934665603ull ^ sizeof...(A);
	const unsigned long long codes[] = {0ull, typeCode<A>()...};
	for (unsigned long long c : codes)
		h = (h ^ c) * 1099511628211ull;
	return h;
}

//	The C table between the engines (plain data and function pointers: the CPU engine's types never cross).
struct CpuSite
{
	unsigned long long key;        //	siteKey
	unsigned long long signature;  //	signature<the arguments>
	int cooperative;               //	B4_LAUNCH_COOP
	const char* name;
	const char* file;
	int line;
	//	typeid(the launch's lambda).name(): names the function the launch is in, with its template arguments, which
	//	tells apart the instantiations of a template launch site (b4_KernelSwitchContext.h)
	const char* context;
	//	Runs the kernel on the CPU engine's threads, the arguments given as pointers to their values (as
	//	cudaLaunchKernel takes them); returns when every block is done.
	void (*run)(const unsigned int* grid3, const unsigned int* block3, size_t sharedBytes, void* const* args);
};
enum CpuFind
{
	kFound = 0,
	kNoVariant = 1,          //	no launch site with that key
	kSignatureDiffers = 2,   //	the site, but other argument types
	kAmbiguous = 3,          //	several instantiations of the site with these argument types, in one function
};
const int kCpuKernelsVersion = 1;
struct CpuKernels
{
	int version;      //	kCpuKernelsVersion
	int sizeofSite;   //	sizeof(CpuSite)
	//	context: launchContext of the CUDA launch's lambda (b4_KernelSwitchContext.h), for a site with several
	//	instantiations
	const CpuSite* (*find)(unsigned long long key, unsigned long long signature, const char* context, int* status);
	int (*count)();
	const CpuSite* (*site)(int index);
};

#if defined(_MSC_VER)
#define B4_SWITCH_COLD __declspec(noinline)
#else
#define B4_SWITCH_COLD __attribute__((noinline, cold))
#endif

template <class T>
inline const char* typeNameOf()
{
#if defined(_MSC_VER)
	return __FUNCSIG__;
#else
	return __PRETTY_FUNCTION__;
#endif
}

#ifdef B4_CPU
// ---------------------------------------------------------------------------------------------------------------
// The CPU engine: each launch site registers its CPU variant when the module loads.
// ---------------------------------------------------------------------------------------------------------------

int registerCpuSite(const CpuSite& site);  //	(b4_CpuRuntime.cpp)
const CpuKernels* cpuKernels();            //	the registry, for the CUDA module

//	The one value of an empty closure type (a lambda that captures nothing), without an instance at hand: what the
//	registration, made before any launch, calls the kernel and the site's description through.
template <class C>
inline const C& stateless()
{
	static_assert(std::is_empty<C>::value && std::is_trivially_copyable<C>::value, "a stateless closure");
	alignas(C) static const unsigned char storage[sizeof(C)] = {};
	return *reinterpret_cast<const C*>(storage);
}

//	Info: a closure returning the site's SiteInfo. Kernel: one calling the kernel with the arguments it is given.
template <bool Cooperative, class Info, class Kernel, class... Args>
struct CpuVariant
{
	template <size_t... I>
	static void call(dim3 grid, dim3 block, size_t sharedBytes, void* const* args, std::index_sequence<I...>)
	{
		const SiteInfo info = stateless<Info>()();
		auto body = [&]() { stateless<Kernel>()(*static_cast<Args*>(args[I])...); };
		::mmp_cpu::run(info.name, info.file, Cooperative, grid, block, sharedBytes,
					   [](void* c) { (*static_cast<decltype(body)*>(c))(); }, &body);
	}
	static void run(const unsigned int* grid, const unsigned int* block, size_t sharedBytes, void* const* args)
	{
		call(dim3(grid[0], grid[1], grid[2]), dim3(block[0], block[1], block[2]), sharedBytes, args,
			 std::index_sequence_for<Args...>{});
	}
	static int registerSite()
	{
		const SiteInfo info = stateless<Info>()();
		return registerCpuSite(CpuSite{siteKey(info.file, info.line, info.name), signature<Args...>(), Cooperative,
									   info.name, info.file, info.line, typeNameOf<Kernel>(), &run});
	}
	static const int registered;
};
template <bool Cooperative, class Info, class Kernel, class... Args>
const int CpuVariant<Cooperative, Info, Kernel, Args...>::registered = CpuVariant<Cooperative, Info, Kernel, Args...>::registerSite();

//	B4_LAUNCH on the CPU engine: runs the kernel (as mmp_cpu::launch), and makes the site's CpuVariant, which
//	registers itself at load - for a kernel named by the site (its closure captures nothing), not one held in a
//	variable.
template <bool Cooperative, class Info, class Kernel>
struct CpuLaunch
{
	Kernel kernel;
	dim3 grid, block;
	size_t sharedBytes;
	template <class... Args>
	void operator()(Args&&... args) const
	{
		if constexpr (std::is_empty<Kernel>::value && std::is_empty<Info>::value)
			(void)&CpuVariant<Cooperative, Info, Kernel, typename std::decay<Args>::type...>::registered;
		const SiteInfo info = stateless<Info>()();
		auto call = [&]() { kernel(args...); };
		::mmp_cpu::run(info.name, info.file, Cooperative, grid, block, sharedBytes,
					   [](void* c) { (*static_cast<decltype(call)*>(c))(); }, &call);
	}
};
template <bool Cooperative, class Info, class Kernel>
inline CpuLaunch<Cooperative, Info, Kernel> cpuLaunch(Info, Kernel kernel, dim3 grid, dim3 block, size_t sharedBytes = 0,
													  cudaStream_t = 0)
{
	return CpuLaunch<Cooperative, Info, Kernel>{kernel, grid, block, sharedBytes};
}

#else
// ---------------------------------------------------------------------------------------------------------------
// The CUDA engine: kernel<<<...>>>, unless the switch is on and the kernel is to run on the CPU.
// ---------------------------------------------------------------------------------------------------------------

//	The switch is on: launches consult route(). Off (the default) a launch is kernel<<<...>>> behind this one test.
#if defined(_MSC_VER)
extern bool g_on;
#else
extern bool g_on __attribute__((visibility("hidden")));
#endif

struct Config
{
	dim3 grid, block;
	size_t shared;
	cudaStream_t stream;
};

//	The runtime's record of a launch site (kernels/b4_KernelSwitchCUDA.cu).
struct Site;
//	lambda: typeid(the launch's lambda).name(), for the function it is in
Site* findSite(const SiteInfo& info, bool cooperative, unsigned long long signature, const char* lambda);
//	Whether this launch of the site goes to the CPU (counts it either way).
bool wantsCpu(Site* site);
//	Runs it there: false (and the kernel goes to the GPU) where a pointer argument is device memory.
bool runOnCpu(Site* site, const Config& config, void* const* args, const void* const* pointers, int numPointers);

template <class T>
inline const void* pointerOf(const T& v, std::true_type)
{
	return (const void*)v;
}
template <class T>
inline const void* pointerOf(const T&, std::false_type)
{
	return 0;
}

template <class... V>
inline bool routeValues(Site* site, const Config& config, V... v)
{
	void* argv[] = {0, static_cast<void*>(&v)...};
	const void* pointers[] = {0, pointerOf(v, std::is_pointer<V>())...};
	return runOnCpu(site, config, argv + 1, pointers + 1, static_cast<int>(sizeof...(V)));
}

//	One per launch site (Gpu: the site's own lambda type): the site's record, found once. Out of line and cold, so the
//	launch it is called from stays as short as kernel<<<...>>>.
template <class Gpu, bool Cooperative, class... A>
B4_SWITCH_COLD bool route(const SiteInfo& info, const Config& config, A&... args)
{
	static Site* const site =
		findSite(info, Cooperative, signature<typename std::decay<A>::type...>(), typeNameOf<Gpu>());
	if (!wantsCpu(site))
		return false;
	return routeValues<typename std::decay<A>::type...>(site, config, args...);
}

template <bool Cooperative, class Gpu>
struct Launch
{
	SiteInfo info;
	Gpu gpu;
	Config config;
	template <class... A>
	void operator()(A&&... args) const
	{
#if defined(_MSC_VER)
		if (g_on && route<Gpu, Cooperative>(info, config, args...))
			return;
#else
		if (__builtin_expect(g_on, false) && route<Gpu, Cooperative>(info, config, args...))
			return;
#endif
		gpu(config, args...);
	}
};
template <bool Cooperative, class Gpu>
inline Launch<Cooperative, Gpu> launch(const char* name, const char* file, int line, Gpu gpu, dim3 grid, dim3 block,
									   size_t shared = 0, cudaStream_t stream = 0)
{
	return Launch<Cooperative, Gpu>{SiteInfo{name, file, line}, gpu, Config{grid, block, shared, stream}};
}
#endif
}  // namespace mmp_switch

#endif  //B4_KERNEL_SWITCH_H
