# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Unified C++/CUDA + CPU PPO learner (bullet4/extras/mmp_ppo).
# Keeps src/bullet4/ 100% pure zero-STL physics while giving Bullet 4 (and Metamorphysics)
# a single source of truth for live C++ RL training on CUDA, multi-threaded CPU, and WebAssembly.
cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  option(B4_CPU "Build CPU backend (zero CUDA dependency)" OFF)
  if(B4_CPU)
    project(mmp_ppo LANGUAGES CXX)
  else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    project(mmp_ppo LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
  endif()
  set(CMAKE_CXX_STANDARD 17)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MMP_PPO_SHARED "Build mmp_ppo libraries as SHARED (OFF -> STATIC for embedding in Bullet 4)" OFF)
option(MMP_PPO_BUILD_SIMBA "Build SimBa residual-block PPO library (CUDA only)" OFF)
option(MMP_PPO_BUILD_RELU "Build ReLU hidden-layer variant (mmp_ppo_relu)" OFF)

if(MMP_PPO_SHARED)
  set(_MMP_PPO_LIB_TYPE SHARED)
  set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)  # (Windows: the C API of a DLL, as on Linux; the targets of this folder only)
else()
  set(_MMP_PPO_LIB_TYPE STATIC)
endif()

if(B4_CPU OR EMSCRIPTEN)
  function(add_mmp_ppo_cpu name)
    add_library(${name} ${_MMP_PPO_LIB_TYPE} src/mmp_ppo_cpu.cpp)
    target_compile_definitions(${name} PRIVATE ${ARGN})
    target_compile_features(${name} PUBLIC cxx_std_17)
    target_include_directories(${name} PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
    )
    if(NOT MSVC)
      target_compile_options(${name} PRIVATE -O3)
    endif()
  endfunction()

  add_mmp_ppo_cpu(mmp_ppo)
  if(MMP_PPO_BUILD_RELU)
    add_mmp_ppo_cpu(mmp_ppo_relu MMP_PPO_RELU)
  endif()
else()
  set(MMP_PPO_CUTLASS "" CACHE PATH "Path to NVIDIA CUTLASS 4.x checkout (containing include/cutlass/cutlass.h)")
  if(NOT MMP_PPO_CUTLASS AND DEFINED ENV{MMP_PPO_CUTLASS})
    set(MMP_PPO_CUTLASS "$ENV{MMP_PPO_CUTLASS}")
  endif()
  if(NOT MMP_PPO_CUTLASS AND EXISTS "$ENV{HOME}/dev/metamorphysics_external/cutlass/include/cutlass/cutlass.h")
    set(MMP_PPO_CUTLASS "$ENV{HOME}/dev/metamorphysics_external/cutlass")
  endif()

  find_package(CUDAToolkit REQUIRED)

  function(add_mmp_ppo_cuda name)
    add_library(${name} ${_MMP_PPO_LIB_TYPE} src/MMP_PPO.cu)
    target_compile_definitions(${name} PRIVATE ${ARGN})
    target_include_directories(${name} PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(${name} PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS})
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --diag-suppress=20012>
    )
    if(MMP_PPO_CUTLASS AND EXISTS "${MMP_PPO_CUTLASS}/include/cutlass/cutlass.h")
      target_compile_definitions(${name} PRIVATE MMP_PPO_CUTLASS)
      target_include_directories(${name} PRIVATE "${MMP_PPO_CUTLASS}/include")
      target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    endif()
  endfunction()

  add_mmp_ppo_cuda(mmp_ppo)
  if(MMP_PPO_BUILD_RELU)
    add_mmp_ppo_cuda(mmp_ppo_relu MMP_PPO_RELU)
  endif()
  if(MMP_PPO_BUILD_SIMBA)
    add_library(mmp_ppo_simba ${_MMP_PPO_LIB_TYPE} src/MMP_PPO_SimBa.cu)
    target_link_libraries(mmp_ppo_simba PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS})
    target_compile_options(mmp_ppo_simba PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --diag-suppress=20012>)
    if(MMP_PPO_CUTLASS AND EXISTS "${MMP_PPO_CUTLASS}/include/cutlass/cutlass.h")
      target_compile_definitions(mmp_ppo_simba PRIVATE MMP_PPO_CUTLASS)
      target_include_directories(mmp_ppo_simba PRIVATE "${MMP_PPO_CUTLASS}/include")
      target_compile_options(mmp_ppo_simba PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    endif()
  endif()
endif()
