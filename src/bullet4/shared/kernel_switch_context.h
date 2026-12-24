// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
The per-kernel switch's (b4_KernelSwitch.h) way to tell apart the instantiations of a template launch site whose
argument types are the same (solvePassKernel<PassType> launched from a function template over PassType): the function
the launch is in, with its template arguments, as both builds name it. Each build's launch lambda is a local class of
that function, so its type's name (typeid) starts with the function's - demangled, the same in both builds but for
what each spells its own way:
  * the lambda itself (its parameters differ between the builds), cut off;
  * anonymous namespaces, which nvcc's front end gives names of its own (_GLOBAL__N__<hash>_<file>);
  * the numbers of the lambdas around it (#1, #2: the CPU build's B4_LAUNCH makes two lambdas where CUDA's makes one).
For the two runtimes only (b4_CpuRuntime.cpp, kernels/b4_KernelSwitchCUDA.cu).
*/
#ifndef B4_KERNEL_SWITCH_CONTEXT_H
#define B4_KERNEL_SWITCH_CONTEXT_H

#include "bullet4/common/string.h"

#if !defined(_MSC_VER)
#include <cxxabi.h>
#endif

#include <cctype>
#include <cstdlib>
#include <cstring>

namespace mmp_switch
{
//	mangled: typeNameOf(the launch's lambda)
inline b4_String launchContext(const char* mangled)
{
	b4_String s;
#if !defined(_MSC_VER)
	int status = 0;
	char* d = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
	s.assign(status == 0 && d ? d : mangled);
	std::free(d);
#else
	s.assign(mangled);
#endif
	const char* cs = s.c_str();
	const size_t len = s.size();
	size_t effectiveLen = len;
	const char* needle = "::{lambda(";
	const size_t needleLen = 10;
	if (len >= needleLen)
	{
		for (size_t i = len - needleLen + 1; i-- > 0;)
		{
			if (std::memcmp(cs + i, needle, needleLen) == 0)
			{
				effectiveLen = i;
				break;
			}
		}
	}
	b4_String out;
	for (size_t i = 0; i < effectiveLen;)
	{
		if (i + 11 <= effectiveLen && std::memcmp(cs + i, "_GLOBAL__N_", 11) == 0)
		{
			while (i < effectiveLen && (std::isalnum((unsigned char)cs[i]) || cs[i] == '_'))
				i++;
			out.append("(anonymous namespace)");
		}
		else if (cs[i] == '#' && i + 1 < effectiveLen && std::isdigit((unsigned char)cs[i + 1]))
		{
			i++;
			while (i < effectiveLen && std::isdigit((unsigned char)cs[i]))
				i++;
		}
		else
		{
			out.append(cs + i, 1);
			i++;
		}
	}
	return out;
}
}  // namespace mmp_switch

#endif  //B4_KERNEL_SWITCH_CONTEXT_H
