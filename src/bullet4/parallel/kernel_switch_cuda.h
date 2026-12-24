// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef B4_KERNEL_SWITCH_CUDA_H
#define B4_KERNEL_SWITCH_CUDA_H

///	The per-kernel CPU/GPU switch of the CUDA engine, for the bindings (src/Metamorphysics/cpu/KERNEL_SWITCH.md):
///	which kernels run on the CPU, and what each launch site did. The launches consult it through b4_KernelSwitch.h.

#include "bullet4/common/array.h"
#include "bullet4/common/string.h"
#include "bullet4/shared/kernel_switch.h"

namespace mmp_switch
{
///	Turns the switch on with the CPU engine's kernels (its registry), or off (cpu ignored). While it is on, launches
///	consult the rules, memory is allocated managed (the module's cudaMalloc wrapper), growable buffers reserve no
///	address space and nothing is captured into CUDA graphs. False, with why, where the table does not fit.
bool enable(bool on, const CpuKernels* cpu, b4_String* why);
inline bool enabled() { return g_on; }

///	Appends a rule: the kernels whose name - or file:name, the file's base name - matches the glob pattern run on the
///	CPU (cpu) or the GPU. The last matching rule decides; with none, a kernel runs on the GPU.
void setKernelDevice(const b4_String& pattern, bool cpu);
void clearKernelDevices();
struct Rule
{
	b4_String pattern;
	bool cpu;
};
b4_Array<Rule> kernelDevices();

///	A launch site the CUDA engine has launched since the switch was first enabled.
struct SiteReport
{
	b4_String name, file;
	int line;
	bool cooperative;
	bool wantsCpu;       //	a rule sends it to the CPU
	b4_String status;    //	"cpu" where it can run there, or why it cannot
	long long gpuLaunches, cpuLaunches;
	double cpuSeconds;  //	in the CPU kernel, not counting the wait for the device before it
};
b4_Array<SiteReport> report();
void resetReport();  //	the launch counts and times
}  // namespace mmp_switch

#endif  //B4_KERNEL_SWITCH_CUDA_H
