# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Metamorphysics: the CUDA port of b4_OpenCL.
#
# Builds one static library containing the kernel ports (.cu) and the host-side
# pipeline classes (.cpp) that drive them. Standalone - the Bullet root build
# does not reference it.
#
# B4_CPU=ON builds the same sources for the CPU backend instead: no CUDA toolkit,
# every .cu compiled as C++ and its kernels run on the host (cpu/README.md).
#
cmake_minimum_required(VERSION 3.20)

option(B4_CPU "Build the CPU backend: no CUDA toolkit; the kernels run on the host, multi-threaded" OFF)
option(B4_CROSS_PLATFORM_DETERMINISTIC "Bitwise deterministic CPU simulation across architectures and compilers" OFF)
option(B4_CPU_DISABLE_SIMD "Disable explicit CPU SIMD (use portable scalar fallback)" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(B4_CPU)
    project(Metamorphysics LANGUAGES CXX)
  else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    project(Metamorphysics LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
  endif()

  set(CMAKE_CXX_STANDARD 17)
endif()

if(NOT B4_CPU)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  # native becomes the GPU CMake detected; the parent projects include this too, for their own targets.
  include("${CMAKE_CURRENT_LIST_DIR}/cuda_architectures.cmake")
endif()

get_filename_component(BULLET_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

file(GLOB_RECURSE METAMORPHYSICS_KERNEL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*/kernels/*.cu")
# The GJK ports (narrowphase/gjk) are their originals' float operations: without nvcc's fused multiply-adds
# the GPU gives the originals' answers bit for bit (test/gjk), at no measurable cost. With them, the
# rounding differs and can send GJK down another path (test/gjk/gjk_degenerate shows where): the mesh
# queries' GJK (gjk_within.h) took a cube centred in a cube for apart, its segment through the origin leaving a
# search direction of rounding alone.
if(B4_CPU)
  include("${CMAKE_CURRENT_LIST_DIR}/cpu/cpu.cmake")
  mmp_cpu_compile_cu_as_cxx(${METAMORPHYSICS_KERNEL_SOURCES})
  if(NOT MSVC)
    set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/convex_distance_cuda.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/convex_distance_mujoco_cuda.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/mesh_query_cuda.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/kernels/dat_kernels_cuda.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/kernels/dat_sdf_kernels_cuda.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/kernels/dat_hulls_kernels_cuda.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/support_contacts_cuda.cu"
                 APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  list(APPEND METAMORPHYSICS_KERNEL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cpu/cpu_runtime.cpp"
                                             ${B4_CPU_HOST_SOURCES})
else()
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/convex_distance_cuda.cu"
                              "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/convex_distance_mujoco_cuda.cu"
                              "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/mesh_query_cuda.cu"
                              "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/kernels/dat_kernels_cuda.cu"
                              "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/kernels/dat_sdf_kernels_cuda.cu"
                              "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/kernels/dat_hulls_kernels_cuda.cu"
                              # (Jolt's GJK / EPA port: bit-identical to Jolt only without fused multiply-adds)
                              "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/kernels/support_contacts_cuda.cu"
                              PROPERTIES COMPILE_OPTIONS "--fmad=false")
endif()
# The SDF DAT's shapes are numpy's arithmetic in its order (dat_sdf_shapes_cuda.cpp): no fused multiply-adds (the CPU
# engine's x86-64-v3 has them).
if(NOT MSVC)
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/dat_sdf_shapes_cuda.cpp"
                              PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
file(GLOB METAMORPHYSICS_HOST_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/parallel/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/broadphase/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/narrowphase/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/rigidbody/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/raycast/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/query/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/deformable/gpu_deformable_solver_cuda.cpp")
if(NOT B4_CPU)
  list(REMOVE_ITEM METAMORPHYSICS_HOST_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/broadphase/dynamic_aabb_tree.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/broadphase/dynamic_bvh_broadphase.cpp")
endif()

# CPU-side Bullet3 pieces the pipeline reuses verbatim (geometry helpers, the
# quantized BVH builder, convex hull utilities, aligned allocator).
set(B4_SUPPORT_SOURCES
  "${BULLET_SRC_DIR}/bullet4/common/aligned_allocator.cpp"
  "${BULLET_SRC_DIR}/bullet4/common/job_system.cpp"
  "${BULLET_SRC_DIR}/bullet4/common/logging.cpp"
  "${BULLET_SRC_DIR}/bullet4/common/vector3.cpp"
  "${BULLET_SRC_DIR}/bullet4/geometry/convex_hull_computer.cpp"
  "${BULLET_SRC_DIR}/bullet4/geometry/geometry_util.cpp"
  "${BULLET_SRC_DIR}/bullet4/geometry/mass_properties.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/convex_utility.cpp"
  "${BULLET_SRC_DIR}/bullet4/dynamics/constraint_solver/pgs_jacobi_solver.cpp"
  "${BULLET_SRC_DIR}/bullet4/dynamics/constraint_solver/typed_constraint.cpp"
  "${BULLET_SRC_DIR}/bullet4/dynamics/constraint_solver/point2_point_constraint.cpp"
  "${BULLET_SRC_DIR}/bullet4/dynamics/constraint_solver/fixed_constraint.cpp"
  "${BULLET_SRC_DIR}/bullet4/dynamics/constraint_solver/generic6_dof_constraint.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/quantized_bvh.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/optimized_bvh.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/triangle_index_vertex_array.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/striding_mesh_interface.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/triangle_callback.cpp"
  "${BULLET_SRC_DIR}/bullet4/collision/narrow_phase/contact_cache.cpp")

# Published so a parent project that also builds b4_OpenCL - which compiles
# several of the same files - can filter them out of its own source list instead
# of linking two copies. See examples/Metamorphysics/CMakeLists.txt.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(METAMORPHYSICS_SUPPORT_SOURCES "${B4_SUPPORT_SOURCES}" PARENT_SCOPE)
endif()

add_library(Bullet4 STATIC
  ${METAMORPHYSICS_KERNEL_SOURCES}
  ${METAMORPHYSICS_HOST_SOURCES}
  ${B4_SUPPORT_SOURCES})
add_library(Metamorphysics ALIAS Bullet4)

# Optional modular extras (forces, character mover, raycast vehicle, debug draw data) built purely on Bullet4 public APIs
file(GLOB B4_EXTRAS_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/extras/forces/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/extras/character/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/extras/vehicle/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/extras/debug/*.cpp")
add_library(Bullet4Extras STATIC ${B4_EXTRAS_SOURCES})
target_link_libraries(Bullet4Extras PUBLIC Bullet4)
set_target_properties(Bullet4Extras PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(Bullet4 PUBLIC "${BULLET_SRC_DIR}")
set_target_properties(Bullet4 PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON)

# Bullet 4 core uses zero RTTI and zero exceptions by default
# (override with -DB4_ENABLE_RTTI=ON / -DB4_ENABLE_EXCEPTIONS=ON if needed).
option(B4_ENABLE_RTTI "Enable C++ RTTI on Bullet4 (OFF by default)" OFF)
if(NOT B4_ENABLE_RTTI)
  if(MSVC)
    target_compile_options(Bullet4 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/GR->)
    target_compile_options(Bullet4Extras PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/GR->)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(Bullet4 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>)
    target_compile_options(Bullet4Extras PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>)
  endif()
endif()

option(B4_ENABLE_EXCEPTIONS "Enable C++ exceptions on Bullet4 (OFF by default)" OFF)
if(NOT B4_ENABLE_EXCEPTIONS)
  if(MSVC)
    target_compile_options(Bullet4 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/EHs-c->)
    target_compile_options(Bullet4Extras PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/EHs-c->)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(Bullet4 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
    target_compile_options(Bullet4Extras PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
  endif()
endif()

if(B4_CROSS_PLATFORM_DETERMINISTIC)
  target_compile_definitions(Bullet4 PUBLIC B4_CROSS_PLATFORM_DETERMINISTIC=1)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      target_compile_options(Bullet4 PUBLIC $<$<COMPILE_LANGUAGE:CXX,C>:/clang:-ffp-contract=off>)
    else()
      target_compile_options(Bullet4 PUBLIC $<$<COMPILE_LANGUAGE:CXX,C>:-ffp-contract=off;-fno-fast-math>)
    endif()
  elseif(MSVC)
    target_compile_options(Bullet4 PUBLIC $<$<COMPILE_LANGUAGE:CXX,C>:/fp:precise>)
  endif()
  if(NOT B4_CPU)
    target_compile_options(Bullet4 PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  endif()
endif()

if(B4_CPU)
  mmp_cpu_configure_target(Bullet4)
  return()
endif()

# The ports keep helper functions and locals the .cl sources declare but never
# use, and reproduce their signed/unsigned atomics.
target_compile_options(Bullet4 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177,550,68>)
if(MSVC)
  # CCCL (CUDA 13+) requires MSVC's standard conforming preprocessor.
  target_compile_options(Bullet4 PUBLIC
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

# The CUDA runtime comes with the CUDA language: CMake links it (static, per
# CMAKE_CUDA_RUNTIME_LIBRARY) from the directories nvcc reports, so the host .cpp
# files only need the toolkit headers. Not find_package(CUDAToolkit) and
# CUDA::cudart: building natively on aarch64 it searches <toolkit>/lib64 before
# nvcc's targets/sbsa-linux/lib and can pick up another architecture's
# libcudart.so, and it added the shared runtime next to the static one.
target_include_directories(Bullet4 PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
