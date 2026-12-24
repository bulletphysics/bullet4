# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  project(PiperSponge LANGUAGES CXX CUDA)
endif()
if((SPONGE_BULLET_SOURCE AND NOT SPONGE_BULLET_BUILD) OR (SPONGE_BULLET_BUILD AND NOT SPONGE_BULLET_SOURCE))
  message(FATAL_ERROR "Set both SPONGE_BULLET_SOURCE and SPONGE_BULLET_BUILD for CPU verification")
endif()
find_package(CUDAToolkit REQUIRED)
option(MMP_SPONGE_SHARED "Build mmp_sponge as SHARED (OFF -> STATIC for static linking in Bullet 4)" OFF)
if(MMP_SPONGE_SHARED)
  set(_MMP_SPONGE_LIB_TYPE SHARED)
else()
  set(_MMP_SPONGE_LIB_TYPE STATIC)
endif()
add_library(mmp_sponge ${_MMP_SPONGE_LIB_TYPE} Sponge.cu)
set_target_properties(mmp_sponge PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mmp_sponge
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
target_compile_features(mmp_sponge PRIVATE cuda_std_17)
target_link_libraries(mmp_sponge PUBLIC CUDA::cublas CUDA::cuda_driver)

add_executable(sponge_check sponge_check.cpp)
target_compile_features(sponge_check PRIVATE cxx_std_17)
target_link_libraries(sponge_check PRIVATE mmp_sponge CUDA::cudart)

# Optional reference uses unmodified, single-precision Bullet static libraries.
if(SPONGE_BULLET_SOURCE AND SPONGE_BULLET_BUILD)
  target_sources(sponge_check PRIVATE reference.cpp)
  target_compile_definitions(sponge_check PRIVATE SPONGE_BULLET)
  target_include_directories(sponge_check PRIVATE "${SPONGE_BULLET_SOURCE}/src")
  foreach(lib BulletSoftBody BulletDynamics BulletCollision LinearMath)
    target_link_libraries(sponge_check PRIVATE "${SPONGE_BULLET_BUILD}/src/${lib}/lib${lib}.a")
  endforeach()
endif()
