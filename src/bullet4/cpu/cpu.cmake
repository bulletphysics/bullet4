# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The CPU backend (B4_CPU=ON): the CUDA sources built with a plain C++ compiler and no CUDA toolkit.
# Every .cu is compiled as C++ (B4_CPU_CU_SOURCE marks it as a file with kernels, as nvcc's __CUDACC__ would),
# against cpu/include's stand-ins for the CUDA headers; the kernels run on the host (cpu/cpu_runtime.cpp).
# The CPU backend's own code: its manifold solver.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(B4_CPU_ARCH "x86-64-v3" CACHE STRING "-march for the CPU backend (empty: the compiler's default)")
else()
  set(B4_CPU_ARCH "" CACHE STRING "-march for the CPU backend (empty: the compiler's default)")
endif()
set(B4_CPU_HOST_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/cpu_contact_solver.cpp")

#	The given .cu files compile as C++.
function(mmp_cpu_compile_cu_as_cxx)
  if(MSVC)
    set_source_files_properties(${ARGN} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "/TP"
      COMPILE_DEFINITIONS "B4_CPU_CU_SOURCE=1")
  else()
    set_source_files_properties(${ARGN} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "-xc++"
      COMPILE_DEFINITIONS "B4_CPU_CU_SOURCE=1")
  endif()
endfunction()

#	The library's backend: the stand-in headers first on the include path (before any real CUDA headers a build
#	machine may have), B4_CPU for every user, and threads for running a launch's blocks in parallel.
function(mmp_cpu_configure_target target)
  target_include_directories(${target} BEFORE PUBLIC "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include")
  target_compile_definitions(${target} PUBLIC B4_CPU=1)
  find_package(Threads REQUIRED)
  target_link_libraries(${target} PUBLIC Threads::Threads)
  # The kernels read threadIdx & co. (thread-local) all the time: TLS descriptors make each such lookup in a shared
  # library (the Python module) a short call instead of __tls_get_addr (ELF/Linux GCC or Clang 19+).
  if(UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mtls-dialect=gnu2" B4_HAS_TLS_GNU2)
    if(B4_HAS_TLS_GNU2)
      target_compile_options(${target} PUBLIC -mtls-dialect=gnu2)
    endif()
  endif()
  # The instruction set the kernels are compiled for: by default AVX2 and FMA (x86-64-v3: Intel since Haswell, AMD
  # since Excavator/Zen), as Box3D's AVX2 build. B4_CPU_ARCH=native for this machine's, or empty for the compiler's
  # default (plain x86-64: SSE2 only).
  if(B4_CPU_DISABLE_SIMD)
    target_compile_definitions(${target} PUBLIC B4_CPU_DISABLE_SIMD=1)
  endif()
  if(B4_CPU_ARCH AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      if(B4_CPU_ARCH MATCHES "x86-64-v3|AVX2|avx2")
        target_compile_options(${target} PUBLIC /arch:AVX2)
      endif()
    else()
      target_compile_options(${target} PUBLIC -march=${B4_CPU_ARCH})
    endif()
  elseif(B4_CPU_ARCH AND MSVC)
    if(B4_CPU_ARCH MATCHES "x86-64-v3|AVX2|avx2")
      target_compile_options(${target} PUBLIC /arch:AVX2)
    endif()
  endif()
endfunction()
