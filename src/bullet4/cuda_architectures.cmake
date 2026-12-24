# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Included after project() enables CUDA, before any target is created, by every
# project that builds Metamorphysics (and by src/Metamorphysics itself).
#
# CMAKE_CUDA_ARCHITECTURES=native makes CMake pass nvcc -arch=native, and nvcc
# then looks for the GPU again on every compile. A compile that cannot see it
# (a sandbox without /dev/nvidia*, CUDA_VISIBLE_DEVICES="", a wedged driver)
# only warns "Cannot find valid GPU for '-arch=native', default arch is used"
# and emits sm_52, which pip's quiet build output hides. The driver then
# JIT-compiles that PTX at the first launch: minutes for the SDF collider, with
# a black window and an idle GPU, which looks like a hang.
#
# CMake detects the GPU once, when it first configures a build directory, and
# records it in CMAKE_CUDA_ARCHITECTURES_NATIVE (e.g. 120-real). Compiling for
# that list makes the compiles independent of whether they can see the GPU.
# Without a GPU, CMake 3.28 records the detector's message instead
# ("No CUDA devices found.-real"), and keeps it for that build directory.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
  if(NOT CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "^[0-9]+[a-z]?-real(;[0-9]+[a-z]?-real)*$")
    message(FATAL_ERROR
      "CMAKE_CUDA_ARCHITECTURES is native, but CMake found no GPU when it first configured this build directory "
      "(it detected \"${CMAKE_CUDA_ARCHITECTURES_NATIVE}\"). Configure a new build directory where the GPU is "
      "visible, or name its architecture: -DCMAKE_CUDA_ARCHITECTURES=120")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES} (native, as detected at configure time)")
endif()
