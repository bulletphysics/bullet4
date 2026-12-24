// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//	The per-kernel CPU/GPU switch of the CUDA engine (src/Metamorphysics/cpu/KERNEL_SWITCH.md): the launch sites'
//	records, the rules, and the launch of a kernel on the CPU through the CPU engine's table. CUDA builds only. Host
//	code, beside the kernels (a .cu of kernels/), so that whatever links the kernels links it: the GTest project's
//	kernel library too.
#ifndef B4_CPU

#include "bullet4/parallel/kernel_switch_cuda.h"
#include "bullet4/shared/kernel_switch_context.h"

#if !defined(_WIN32)
#include <fnmatch.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>

namespace mmp_switch
{
bool g_on = false;

struct Site
{
	SiteInfo info;
	bool cooperative;
	unsigned long long key, signature;
	b4_String name;     //	the kernel as written, without the parentheses around a template
	b4_String file;     //	the base name
	b4_String context;  //	the function the launch is in (launchContext)
	const CpuSite* cpu = 0;
	int find = kNoVariant;  //	CpuKernels::find's status
	//	The rules' decision, as of a generation of the rules.
	std::atomic<unsigned> generation{0};
	std::atomic<bool> wantsCpu{false}, toCpu{false};
	std::atomic<long long> gpuLaunches{0}, cpuLaunches{0}, cpuNanoseconds{0};
	b4_String refused;  //	why a launch it wanted on the CPU stayed on the GPU (a device pointer)
};

namespace
{
struct State
{
	std::mutex mutex;
	const CpuKernels* cpu = 0;
	b4_Array<Rule> rules;
	std::atomic<unsigned> generation{1};
	b4_Array<Site*> sites;  // owned
	~State()
	{
		for (Site* s : sites)
			delete s;
	}
};
State& state()
{
	static State s;
	return s;
}

b4_String baseName(const char* file)
{
	const char* base = file;
	for (const char* p = file; *p; ++p)
		if (*p == '/' || *p == '\\')
			base = p + 1;
	return b4_String(base);
}

//	"(solvePassKernel<PASS_RELAX>)" -> "solvePassKernel<PASS_RELAX>"
b4_String kernelName(const char* written)
{
	const char* b = written;
	size_t n = std::strlen(written);
	while (n >= 2 && b[0] == '(' && b[n - 1] == ')')
	{
		++b;
		n -= 2;
	}
	return b4_String(b, n);
}

void lookUp(State& st, Site& site)
{
	site.cpu = 0;
	site.find = kNoVariant;
	if (st.cpu)
		site.cpu = st.cpu->find(site.key, site.signature, site.context.c_str(), &site.find);
}

#if defined(_WIN32)
bool globMatch(const char* pat, const char* str)
{
	const char* star = 0;
	const char* ss = str;
	while (*str)
	{
		if (*pat == '?' || *pat == *str)
		{
			++pat;
			++str;
		}
		else if (*pat == '*')
		{
			star = pat++;
			ss = str;
		}
		else if (star)
		{
			pat = star + 1;
			str = ++ss;
		}
		else
		{
			return false;
		}
	}
	while (*pat == '*')
		++pat;
	return *pat == '\0';
}
#endif

bool matches(const Rule& rule, const Site& site)
{
	b4_String fileAndName(site.file);
	fileAndName += ":";
	fileAndName += site.name;
#if defined(_WIN32)
	return globMatch(rule.pattern.c_str(), site.name.c_str()) ||
		   globMatch(rule.pattern.c_str(), fileAndName.c_str());
#else
	return fnmatch(rule.pattern.c_str(), site.name.c_str(), 0) == 0 ||
		   fnmatch(rule.pattern.c_str(), fileAndName.c_str(), 0) == 0;
#endif
}

const char* findStatus(int find)
{
	switch (find)
	{
		case kFound:
			return "cpu";
		case kSignatureDiffers:
			return "no CPU variant with these argument types (the builds pass different arguments)";
		case kAmbiguous:
			return "ambiguous: several CPU variants of this launch site with the same argument types, in the same function";
		default:
			return "no CPU variant (not in the CPU engine, or the launch's kernel is a variable)";
	}
}
}  // namespace

Site* findSite(const SiteInfo& info, bool cooperative, unsigned long long signature, const char* lambda)
{
	const b4_String context = launchContext(lambda);
	State& st = state();
	std::lock_guard<std::mutex> lock(st.mutex);
	const unsigned long long key = siteKey(info.file, info.line, info.name);
	for (Site* s : st.sites)
		if (s->key == key && s->signature == signature && s->context == context)
			return s;
	Site* site = new Site;
	site->info = info;
	site->cooperative = cooperative;
	site->key = key;
	site->signature = signature;
	site->name = kernelName(info.name);
	site->file = baseName(info.file);
	site->context = context;
	lookUp(st, *site);
	st.sites.push_back(site);
	return site;
}

bool wantsCpu(Site* site)
{
	State& st = state();
	const unsigned generation = st.generation.load(std::memory_order_acquire);
	if (site->generation.load(std::memory_order_acquire) != generation)
	{
		std::lock_guard<std::mutex> lock(st.mutex);
		bool cpu = false;
		for (const Rule& r : st.rules)
			if (matches(r, *site))
				cpu = r.cpu;
		site->wantsCpu = cpu;
		site->toCpu = cpu && site->cpu && site->cooperative == (site->cpu->cooperative != 0);
		site->generation.store(generation, std::memory_order_release);
	}
	if (site->toCpu.load(std::memory_order_relaxed))
		return true;
	site->gpuLaunches.fetch_add(1, std::memory_order_relaxed);
	return false;
}

bool runOnCpu(Site* site, const Config& config, void* const* args, const void* const* pointers, int numPointers)
{
	//	Every pointer argument must be memory the host reaches: managed, pinned host memory, or plain host memory.
	for (int i = 0; i < numPointers; i++)
	{
		if (!pointers[i])
			continue;
		cudaPointerAttributes a;
		if (cudaPointerGetAttributes(&a, pointers[i]) != cudaSuccess)
		{
			cudaGetLastError();  //	(not the runtime's: host memory)
			continue;
		}
		if (a.type == cudaMemoryTypeDevice)
		{
			std::lock_guard<std::mutex> lock(state().mutex);
			if (site->refused.empty())
			{
				site->refused = b4_String::format(
					"argument %d is device memory (a world made before the switch was enabled, a GL buffer, a Warp array)",
					i);
				std::fprintf(stderr, "metamorphysics kernel switch: %s (%s:%d) runs on the GPU: %s\n", site->name.c_str(),
							 site->file.c_str(), site->info.line, site->refused.c_str());
			}
			site->gpuLaunches.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}
	//	Its inputs may come from any stream of the device; the work issued after it starts after it.
	cudaDeviceSynchronize();
	const unsigned int grid[3] = {config.grid.x, config.grid.y, config.grid.z};
	const unsigned int block[3] = {config.block.x, config.block.y, config.block.z};
	const auto start = std::chrono::steady_clock::now();
	site->cpu->run(grid, block, config.shared, args);
	const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
	site->cpuLaunches.fetch_add(1, std::memory_order_relaxed);
	site->cpuNanoseconds.fetch_add((long long)ns, std::memory_order_relaxed);
	return true;
}

bool enable(bool on, const CpuKernels* cpu, b4_String* why)
{
	State& st = state();
	if (on)
	{
		if (!cpu || cpu->version != kCpuKernelsVersion || cpu->sizeofSite != (int)sizeof(CpuSite))
		{
			if (why)
				*why = "the CPU engine's kernel table is missing or of another version (rebuild both engines together)";
			return false;
		}
		std::lock_guard<std::mutex> lock(st.mutex);
		if (st.cpu != cpu)
		{
			st.cpu = cpu;
			for (Site* s : st.sites)
				lookUp(st, *s);
			st.generation.fetch_add(1);
		}
	}
	//	(the device's work is done before memory and graphs change)
	cudaDeviceSynchronize();
	g_on = on;
	return true;
}

void setKernelDevice(const b4_String& pattern, bool cpu)
{
	State& st = state();
	std::lock_guard<std::mutex> lock(st.mutex);
	st.rules.push_back(Rule{pattern, cpu});
	st.generation.fetch_add(1);
}

void clearKernelDevices()
{
	State& st = state();
	std::lock_guard<std::mutex> lock(st.mutex);
	st.rules.clear();
	st.generation.fetch_add(1);
}

b4_Array<Rule> kernelDevices()
{
	State& st = state();
	std::lock_guard<std::mutex> lock(st.mutex);
	return st.rules;
}

b4_Array<SiteReport> report()
{
	State& st = state();
	std::lock_guard<std::mutex> lock(st.mutex);
	b4_Array<SiteReport> out;
	for (Site* s : st.sites)
	{
		SiteReport r;
		r.name = s->name;
		r.file = s->file;
		r.line = s->info.line;
		r.cooperative = s->cooperative;
		bool cpu = false;
		for (const Rule& rule : st.rules)
			if (matches(rule, *s))
				cpu = rule.cpu;
		r.wantsCpu = cpu;
		if (s->find == kFound && s->cooperative != (s->cpu->cooperative != 0))
			r.status = "launched cooperatively in one build only";
		else
			r.status = findStatus(s->find);
		if (s->find == kFound && !s->refused.empty())
			r.status = s->refused;
		r.gpuLaunches = s->gpuLaunches.load();
		r.cpuLaunches = s->cpuLaunches.load();
		r.cpuSeconds = (double)s->cpuNanoseconds.load() * 1e-9;
		out.push_back(r);
	}
	return out;
}

void resetReport()
{
	State& st = state();
	std::lock_guard<std::mutex> lock(st.mutex);
	for (Site* s : st.sites)
	{
		s->gpuLaunches = 0;
		s->cpuLaunches = 0;
		s->cpuNanoseconds = 0;
	}
}
}  // namespace mmp_switch

#endif  //	B4_CPU
