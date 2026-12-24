# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
option(B4_CPU "Run on multi-threaded CPU without CUDA" OFF)

get_filename_component(B4_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../src/bullet4" ABSOLUTE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(B4_CPU)
    project(minimal_broadphase LANGUAGES CXX)
  else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    project(minimal_broadphase LANGUAGES CXX CUDA)
    include("${B4_SRC}/cuda_architectures.cmake")
    set(CMAKE_CUDA_STANDARD 17)
  endif()
  set(CMAKE_CXX_STANDARD 17)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
endif()

set(KERNELS
  "${B4_SRC}/broadphase/kernels/sap_kernels_cuda.cu"
  "${B4_SRC}/broadphase/kernels/parallel_linear_bvh_cuda.cu"
  "${B4_SRC}/parallel/kernels/bound_search_kernels_cuda.cu"
  "${B4_SRC}/parallel/kernels/copy_kernels_cuda.cu"
  "${B4_SRC}/parallel/kernels/fill_kernels_cuda.cu"
  "${B4_SRC}/parallel/kernels/kernel_switch_cuda.cu"
  "${B4_SRC}/parallel/kernels/prefix_scan_float4_kernels_cuda.cu"
  "${B4_SRC}/parallel/kernels/prefix_scan_kernels_cuda.cu"
  "${B4_SRC}/parallel/kernels/radix_sort32_kernels_cuda.cu")

set(SOURCES
  "${B4_SRC}/broadphase/gpu_sap_broadphase_cuda.cpp"
  "${B4_SRC}/broadphase/gpu_parallel_linear_bvh_cuda.cpp"
  "${B4_SRC}/parallel/bound_search_cuda.cpp"
  "${B4_SRC}/parallel/fill_cuda.cpp"
  "${B4_SRC}/parallel/prefix_scan_cuda.cpp"
  "${B4_SRC}/parallel/prefix_scan_float4_cuda.cpp"
  "${B4_SRC}/parallel/radix_sort32_cuda.cpp"
  "${B4_SRC}/common/aligned_allocator.cpp"
  "${B4_SRC}/common/job_system.cpp"
  "${B4_SRC}/common/logging.cpp"
  "${B4_SRC}/common/vector3.cpp")

if(B4_CPU)
  include("${B4_SRC}/cpu/cpu.cmake")
  mmp_cpu_compile_cu_as_cxx(${KERNELS} cd_broadphase_benchmark.cu)
  list(APPEND SOURCES
    "${B4_SRC}/broadphase/dynamic_aabb_tree.cpp"
    "${B4_SRC}/broadphase/dynamic_bvh_broadphase.cpp"
    "${B4_SRC}/cpu/cpu_runtime.cpp")
endif()

add_library(b4_broadphase_min STATIC ${SOURCES} ${KERNELS})
target_include_directories(b4_broadphase_min PUBLIC "${B4_SRC}/..")
if(B4_CPU)
  mmp_cpu_configure_target(b4_broadphase_min)
else()
  target_compile_options(b4_broadphase_min PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177,550,68>)
  if(MSVC)
    target_compile_options(b4_broadphase_min PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
  endif()
  target_include_directories(b4_broadphase_min PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

add_executable(minimal_broadphase minimal_broadphase.cpp)
target_link_libraries(minimal_broadphase PRIVATE b4_broadphase_min)

add_executable(cd_broadphase_benchmark cd_broadphase_benchmark.cu)
target_link_libraries(cd_broadphase_benchmark PRIVATE b4_broadphase_min)
if(NOT B4_CPU)
  target_compile_options(cd_broadphase_benchmark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177,550,68>)
endif()
