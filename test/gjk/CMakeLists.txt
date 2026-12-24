# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# The GJK distance ports (src/bullet4/narrowphase/gjk): each checked against its original, and all three compared
# against a certified double-precision reference on the CPU and the GPU; and the port of Jolt's convex contact generation
# (convex_contact_jolt.h, convex_support.h, epa_jolt.h) against Jolt built from its sources.
#
#   cmake -S test/gjk -B build-gjk-tests -DCMAKE_BUILD_TYPE=Release [-DJOLT_DIR=<JoltPhysics checkout>]
#   cmake --build build-gjk-tests -j
#   ctest --test-dir build-gjk-tests --output-on-failure
#
# -DB4_GJK_TESTS_CUDA=OFF builds without CUDA (the CPU build): only test_convex_contact_jolt, its GPU part left out.
#
# The originals: Jolt from a checkout (JOLT_DIR, default ~/dev/JoltPhysics when it exists) or fetched at a pinned
# commit, Bullet from a bullet3 checkout (BULLET_DIR), MuJoCo Warp from the Python environment (test_gjk_mujoco_port.py,
# through libmmp_gjk_bridge.so).
#
cmake_minimum_required(VERSION 3.20)

option(B4_GJK_TESTS_CUDA "Build the CUDA tests and the GPU parts (OFF: the CPU build)" ON)

if(B4_GJK_TESTS_CUDA)
  # CMake hints the nvcc search with the C++ compiler's directory, so a distro
  # nvcc in /usr/bin wins over a newer toolkit even when the latter comes first on
  # PATH - and an old nvcc fails to parse the host gcc's headers. Resolve it here,
  # before project() enables C and CXX, so PATH order decides.
  if(NOT DEFINED CMAKE_CUDA_COMPILER)
    find_program(CMAKE_CUDA_COMPILER nvcc
      HINTS ENV CUDACXX ENV CUDA_HOME ENV CUDA_PATH ENV CUDAToolkit_ROOT
      PATHS /usr/local/cuda
      PATH_SUFFIXES bin)
  endif()

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()

  project(Bullet4GjkTests LANGUAGES C CXX CUDA)
else()
  project(Bullet4GjkTests LANGUAGES C CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

get_filename_component(B4_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include_directories("${B4_ROOT}/src" "${CMAKE_CURRENT_SOURCE_DIR}")
if(B4_GJK_TESTS_CUDA)
  include("${B4_ROOT}/src/bullet4/cuda_architectures.cmake")  # native -> the GPU detected now
  find_package(CUDAToolkit REQUIRED)
  # As Bullet 4 compiles the ports (src/bullet4/CMakeLists.txt): no fused multiply-adds, so the GPU gives the
  # originals' answers bit for bit.
  string(APPEND CMAKE_CUDA_FLAGS " --fmad=false")
endif()

enable_testing()

# A JoltPhysics checkout (empty: ~/dev/JoltPhysics when it exists, else fetched at JOLT_COMMIT / JOLT_CONTACT_COMMIT)
set(JOLT_DIR "" CACHE PATH "A JoltPhysics checkout")
if(NOT JOLT_DIR AND EXISTS "$ENV{HOME}/dev/JoltPhysics/Jolt/Jolt.h")
  set(JOLT_DIR "$ENV{HOME}/dev/JoltPhysics")
endif()

# Jolt's convex vs convex contacts (ProcessBodyPair, sCollideConvexVsConvex, EPA, ManifoldBetweenTwoFaces) against
# their port, CPU (and GPU against CPU). The original is the Jolt library built from its sources (its Build/ as a
# subdirectory: the library only), at the port's commit, with Jolt's default x86-64 instruction sets and JPH_USE_FMADD,
# and -ffp-contract=off so that only Jolt's explicit FMAs fuse, as in the port (Jolt's CMake uses -ffp-contract=fast).
set(JOLT_CONTACT_COMMIT db80c26d7d063594d6e6151f452a262afa468c58)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_convex_contact_jolt.cu")
  set(JOLT_CONTACT_DIR "${JOLT_DIR}")
  if(NOT JOLT_CONTACT_DIR)
    include(FetchContent)
    FetchContent_Declare(JoltPhysicsContact GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git GIT_TAG ${JOLT_CONTACT_COMMIT}
                         SOURCE_SUBDIR do-not-build)
    FetchContent_MakeAvailable(JoltPhysicsContact)
    set(JOLT_CONTACT_DIR "${joltphysicscontact_SOURCE_DIR}")
  endif()
  set(USE_ASSERTS ON CACHE BOOL "" FORCE)
  set(DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
  set(CROSS_PLATFORM_DETERMINISTIC OFF CACHE BOOL "" FORCE)
  set(USE_FMADD ON CACHE BOOL "" FORCE)
  set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
  set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
  set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
  set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
  set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
  set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
  set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
  set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
  set(JPH_USE_WGPU OFF CACHE BOOL "" FORCE)
  set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)
  add_subdirectory("${JOLT_CONTACT_DIR}/Build" jolt EXCLUDE_FROM_ALL)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(Jolt PRIVATE -ffp-contract=off)
  endif()

  add_library(convex_contact_jolt_reference STATIC convex_contact_jolt_reference.cpp)
  target_link_libraries(convex_contact_jolt_reference PRIVATE Jolt)
  if(B4_GJK_TESTS_CUDA)
    # The GPU runner a second time with nvcc's default fused multiply-adds (reported against the CPU, not judged)
    add_executable(test_convex_contact_jolt test_convex_contact_jolt.cu test_convex_contact_jolt_fmad.cu)
    set_source_files_properties(test_convex_contact_jolt_fmad.cu PROPERTIES COMPILE_OPTIONS "--fmad=true")
  else()
    add_executable(test_convex_contact_jolt test_convex_contact_jolt.cu)
    set_source_files_properties(test_convex_contact_jolt.cu PROPERTIES LANGUAGE CXX)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(convex_contact_jolt_reference PRIVATE -ffp-contract=off)
    target_compile_options(test_convex_contact_jolt PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
                                                            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
  endif()
  target_link_libraries(test_convex_contact_jolt PRIVATE convex_contact_jolt_reference)
  add_test(NAME test_convex_contact_jolt COMMAND test_convex_contact_jolt)
endif()

if(NOT B4_GJK_TESTS_CUDA)
  return()
endif()

# All three ports against the certified reference, CPU and GPU, with timings.
add_executable(gjk_compare gjk_compare.cu)
add_test(NAME gjk_compare COMMAND gjk_compare)

# Where the ports start failing on long thin triangles (a sweep, reported, not a pass/fail test).
add_executable(gjk_degenerate gjk_degenerate.cu)

# MMP's GJK as a yes/no question with an early exit (the mesh queries') against its distance.
add_executable(test_gjk_within test_gjk_within.cpp)
add_test(NAME test_gjk_within COMMAND test_gjk_within)

# C interface for the Python tests.
add_library(mmp_gjk_bridge SHARED gjk_bridge.cu)

# Jolt's GJKClosestPoint against its port.
set(JOLT_COMMIT a76f1d7a8dfafc56e57a9490c5d118abe9c82969)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_gjk_jolt_port.cu")
  if(NOT JOLT_DIR)
    include(FetchContent)
    FetchContent_Declare(JoltPhysics GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git GIT_TAG ${JOLT_COMMIT}
                         SOURCE_SUBDIR do-not-build)
    FetchContent_MakeAvailable(JoltPhysics)
    set(JOLT_DIR "${joltphysics_SOURCE_DIR}")
  endif()
  add_library(gjk_jolt_reference STATIC jolt_reference.cpp)
  target_include_directories(gjk_jolt_reference PRIVATE "${JOLT_DIR}")
  # Jolt's default x86-64 instruction sets (Build/CMakeLists.txt USE_SSE4_1 .. USE_AVX2, USE_LZCNT, USE_TZCNT, USE_F16C,
  # USE_FMADD; flags as Jolt/Jolt.cmake), with contraction off so that only Jolt's explicit FMAs fuse (as the port's CPU
  # build, which has no FMA instructions to contract into).
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gjk_jolt_reference PRIVATE -mavx2 -mbmi -mpopcnt -mlzcnt -mf16c -mfma -mfpmath=sse -ffp-contract=off)
  endif()
  add_executable(test_gjk_jolt_port test_gjk_jolt_port.cu)
  target_link_libraries(test_gjk_jolt_port PRIVATE gjk_jolt_reference)
  add_test(NAME test_gjk_jolt_port COMMAND test_gjk_jolt_port)
endif()

# Bullet's GJK and EPA, cleaned up (gjk_epa_bullet.h), against the certified references, on the CPU and through MMP's
# GPU kernels, beside the original Bullet from a bullet3 checkout (BULLET_DIR): built here twice, in float and in
# double (PyBullet's), as shared libraries with hidden symbols so that both link into one test.
set(BULLET_DIR "$ENV{HOME}/dev/bullet3" CACHE PATH "A bullet3 checkout (its src/LinearMath and src/BulletCollision)")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_gjk_bullet.cu")
  add_executable(test_gjk_bullet test_gjk_bullet.cu
                 "${B4_ROOT}/src/bullet4/narrowphase/kernels/convex_distance_cuda.cu"
                 "${B4_ROOT}/src/bullet4/parallel/kernels/kernel_switch_cuda.cu")
  if(EXISTS "${BULLET_DIR}/src/BulletCollision/NarrowPhaseCollision/btGjkEpa2.cpp")
    file(GLOB BULLET_SOURCES "${BULLET_DIR}/src/LinearMath/*.cpp" "${BULLET_DIR}/src/LinearMath/TaskScheduler/*.cpp"
         "${BULLET_DIR}/src/BulletCollision/*/*.cpp")
    foreach(precision float double)
      add_library(gjk_bullet_reference_${precision} SHARED bullet_reference.cpp ${BULLET_SOURCES})
      target_include_directories(gjk_bullet_reference_${precision} PRIVATE "${BULLET_DIR}/src")
      target_compile_definitions(gjk_bullet_reference_${precision} PRIVATE BULLET_REFERENCE=mmp_bullet_reference_${precision})
      target_compile_options(gjk_bullet_reference_${precision} PRIVATE -w)
      set_target_properties(gjk_bullet_reference_${precision} PROPERTIES CXX_VISIBILITY_PRESET hidden
                            VISIBILITY_INLINES_HIDDEN ON)
    endforeach()
    target_compile_definitions(gjk_bullet_reference_double PRIVATE BT_USE_DOUBLE_PRECISION)
    target_link_libraries(test_gjk_bullet PRIVATE gjk_bullet_reference_float gjk_bullet_reference_double)
    target_compile_definitions(test_gjk_bullet PRIVATE B4_BULLET_REFERENCE)
  endif()
  add_test(NAME test_gjk_bullet COMMAND test_gjk_bullet)
endif()

# MuJoCo Warp's gjk against its port (Python, through the bridge).
find_package(Python3 COMPONENTS Interpreter)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_gjk_mujoco_port.py" AND Python3_FOUND)
  add_test(NAME test_gjk_mujoco_port
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_gjk_mujoco_port.py"
                   --bridge "$<TARGET_FILE:mmp_gjk_bridge>")
endif()
