# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Bullet 4 — Pure C++/CUDA (and multi-threaded CPU) GPU-first Physics Engine
cmake_minimum_required(VERSION 3.24)

# Read canonical release version from root VERSION (SemVer 2.0, e.g. 4.0.0-alpha).
set(_B4_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_B4_VERSION_FILE}")
file(STRINGS "${_B4_VERSION_FILE}" B4_VERSION_STRING LIMIT_COUNT 1)
string(STRIP "${B4_VERSION_STRING}" B4_VERSION_STRING)
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" B4_VERSION_NUMERIC "${B4_VERSION_STRING}")
if(NOT B4_VERSION_NUMERIC)
  set(B4_VERSION_NUMERIC "4.0.0")
endif()

option(B4_CPU "Build the multi-threaded CPU backend (no CUDA toolkit required)" OFF)
option(B4_CROSS_PLATFORM_DETERMINISTIC "Bitwise deterministic CPU simulation across architectures and compilers" OFF)
option(B4_CPU_DISABLE_SIMD "Disable explicit CPU SIMD (use portable scalar fallback; for debugging/testing)" OFF)
option(BULLET4_BUILD_EXAMPLES "Build C++ examples (headless_boxes, viewers, example browser)" ON)
option(BULLET4_BUILD_PPO "Build unified C++/CUDA+CPU PPO learner (extras/mmp_ppo)" ON)
option(BULLET4_BUILD_TESTS "Build C++ tests (determinism hash suite)" ON)

if(EMSCRIPTEN OR CMAKE_TOOLCHAIN_FILE MATCHES "Emscripten")
  set(B4_CPU ON CACHE BOOL "" FORCE)
  set(B4_CPU_ARCH "" CACHE STRING "" FORCE)
  set(BULLET4_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  add_compile_options(-fwasm-exceptions)
  add_link_options(-fwasm-exceptions)
endif()

if(NOT B4_CPU)
  if(NOT DEFINED CMAKE_CUDA_COMPILER)
    find_program(CMAKE_CUDA_COMPILER nvcc
      HINTS ENV CUDACXX ENV CUDA_HOME ENV CUDA_PATH ENV CUDAToolkit_ROOT
      PATHS /usr/local/cuda
      PATH_SUFFIXES bin)
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  project(Bullet4 VERSION ${B4_VERSION_NUMERIC} LANGUAGES C CXX CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  include("${CMAKE_CURRENT_SOURCE_DIR}/src/bullet4/cuda_architectures.cmake")
else()
  project(Bullet4 VERSION ${B4_VERSION_NUMERIC} LANGUAGES C CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_subdirectory(src/bullet4)
add_subdirectory(src/bullet4_io)

if(BULLET4_BUILD_PPO AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extras/mmp_ppo/CMakeLists.txt")
  add_subdirectory(extras/mmp_ppo)
endif()

if(BULLET4_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(BULLET4_BUILD_TESTS)
  include(CTest)
  if(BUILD_TESTING)
    add_subdirectory(test)
  endif()
endif()
