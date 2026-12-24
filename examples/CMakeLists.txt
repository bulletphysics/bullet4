# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../src/bullet4/CMakeLists.txt")
  get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
else()
  get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
endif()
set(B4_TDS_DIR "${ROOT}/third_party/tiny-differentiable-simulator" CACHE PATH
    "Optional TinyDifferentiableSimulator for TDS-only examples (tds_g1_boxes, tds_g1_newton, tds_bake)")
set(TDS "${B4_TDS_DIR}")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  option(B4_CPU "Run the native examples on the CPU without a CUDA toolkit" OFF)
  if(B4_CPU)
    project(RenderBoxes LANGUAGES C CXX)
  else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    find_program(CMAKE_CUDA_COMPILER nvcc HINTS ENV CUDA_HOME ENV CUDA_PATH PATHS /usr/local/cuda PATH_SUFFIXES bin)
    project(RenderBoxes LANGUAGES C CXX CUDA)
    include("${ROOT}/src/bullet4/cuda_architectures.cmake")
    set(CMAKE_CUDA_STANDARD 17)
  endif()
  set(CMAKE_CXX_STANDARD 17)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  add_subdirectory("${ROOT}/src/bullet4" Bullet4)
else()
  enable_language(C) # glad loader
endif()

# A complete headless physics example without OpenGL or Python.
if(EMSCRIPTEN)
  # WebAssembly build: build the Bullet 4 Example Browser webpage (.html/.js/.wasm).
  add_subdirectory(browser)
  return()
endif()

add_executable(headless_boxes render_boxes/headless_boxes.cpp)
target_include_directories(headless_boxes PRIVATE common)
target_link_libraries(headless_boxes PRIVATE Bullet4)
if(NOT B4_CPU)
  target_sources(headless_boxes PRIVATE common/seam_exchange_cuda.cu)
  if(NOT TARGET mmp_sponge)
    add_subdirectory(sponge EXCLUDE_FROM_ALL)
  endif()
endif()

# Minimal broadphase-only example (zero rendering, runs on CUDA or B4_CPU).
add_subdirectory(broadphase)

# Built-in Bullet 4 OpenGL3 + CUDA/Metal TinyPathTracer + Dear ImGui 1.92 visualizer (no TDS required).
add_subdirectory(visualizer EXCLUDE_FROM_ALL)

# Native CUDA trainers and optional policy evaluators. Build them by target.
if(NOT B4_CPU AND TARGET mmp_ppo)
  add_subdirectory(cpp_rl EXCLUDE_FROM_ALL)
endif()

# Reusable Dear ImGui Bullet 4 Example Browser (also compiles to WebAssembly via emcmake).
add_subdirectory(browser)

# The NIST board's nuts on their bolts (nist_nutbolt/): interactive OpenGL3/PathTracer viewer or --check headless.
add_executable(nist_nutbolt nist_nutbolt/nist_nutbolt.cpp)
target_include_directories(nist_nutbolt PRIVATE common)
target_link_libraries(nist_nutbolt PRIVATE Bullet4 opengl_window)

function(add_native_viewer name folder)
  add_executable(${name} ${folder}/${name}.cpp)
  target_include_directories(${name} PRIVATE common)
  target_link_libraries(${name} PRIVATE Bullet4 opengl_window)
  if(NOT B4_CPU)
    target_sources(${name} PRIVATE common/render_sync_cuda.cu)
  endif()
endfunction()

add_native_viewer(render_boxes render_boxes)
if(NOT B4_CPU)
  target_sources(render_boxes PRIVATE common/seam_exchange_cuda.cu)
endif()

add_native_viewer(sdf_gear_board sdf_gear)
# An NPZ is a ZIP of NPY arrays. Extract the original mesh, inertia, and
# distance field with CMake, keeping Python out of the build and the viewer.
set(GEAR_ARCHIVE "${CMAKE_CURRENT_SOURCE_DIR}/assets/sdf_dcd/gear.npz")
set(GEAR_DIR "${CMAKE_CURRENT_BINARY_DIR}/gear_asset")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GEAR_ARCHIVE}")
file(ARCHIVE_EXTRACT INPUT "${GEAR_ARCHIVE}" DESTINATION "${GEAR_DIR}")
target_compile_definitions(sdf_gear_board PRIVATE GEAR_ASSET_DIR="${GEAR_DIR}")

set(B4_TEST_EGL_DEVICE "" CACHE STRING "EGL device for the optional offscreen mouse tests")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(CTest)
  if(BUILD_TESTING)
    add_test(NAME headless_boxes COMMAND headless_boxes)
    add_test(NAME minimal_broadphase COMMAND minimal_broadphase)
    add_test(NAME cd_broadphase_benchmark COMMAND cd_broadphase_benchmark 2)
    add_test(NAME render_boxes_stack COMMAND render_boxes 4 4 4 --headless --warmup 2 --steps 10)
    add_test(NAME render_boxes_lbvh COMMAND render_boxes 3 2 5 --headless --warmup 1 --steps 5
             --broadphase lbvh --scale 0.5 --substeps 2 --solver-grid 8 8 8)
    add_test(NAME render_boxes_nesterov COMMAND render_boxes 2 6 2 --headless --warmup 1 --steps 4
             --nesterov --push-iterations 4 --relax-iterations 3)
    add_test(NAME render_boxes_classic_nesterov COMMAND render_boxes 2 6 2 --headless --warmup 1 --steps 4
             --pgs-classic --nesterov --solver-iterations 6)
    set_tests_properties(render_boxes_stack render_boxes_lbvh render_boxes_nesterov render_boxes_classic_nesterov PROPERTIES
                         FAIL_REGULAR_EXPRESSION "centres below floor: [1-9]")
    add_test(NAME render_boxes_short_nesterov COMMAND render_boxes --headless --nesterov --solver-substeps 8)
    add_test(NAME render_boxes_dvi_nesterov COMMAND render_boxes --headless --nesterov --solver dvi)
    set_tests_properties(render_boxes_short_nesterov render_boxes_dvi_nesterov PROPERTIES WILL_FAIL TRUE)
    add_test(NAME render_boxes_invalid_grid COMMAND render_boxes --headless --solver-grid 3 8 8)
    add_test(NAME sdf_gear_board_links COMMAND sdf_gear_board 4 1 1 --check)
    add_test(NAME sdf_gear_board_convex COMMAND sdf_gear_board 5 --collision convex --check)
    add_test(NAME sdf_gear_board_invalid_stack COMMAND sdf_gear_board 1 0 1 --headless)
    set_tests_properties(render_boxes_invalid_grid sdf_gear_board_invalid_stack PROPERTIES WILL_FAIL TRUE)

    if(NOT B4_TEST_EGL_DEVICE STREQUAL "")
      add_native_viewer(test_gear_mouse sdf_gear)
      target_compile_definitions(test_gear_mouse PRIVATE GEAR_ASSET_DIR="${GEAR_DIR}")
      add_test(NAME sdf_gear_board_mouse COMMAND test_gear_mouse)
      set_tests_properties(sdf_gear_board_mouse PROPERTIES
                           ENVIRONMENT "B4_VIEWER_EGL_DEVICE=${B4_TEST_EGL_DEVICE}")
    endif()
  endif()
endif()

# Optional TDS-coupled examples (G1 URDF/ABA/tds_bake/Newton).
if(NOT EXISTS "${TDS}/third_party/tinyxml2/CMakeLists.txt")
  message(STATUS "Building Bullet 4 examples with built-in visualizer (set B4_TDS_DIR for optional tds_g1_* / tds_bake examples).")
  return()
endif()

if(NOT TARGET tinyxml2)
  add_subdirectory("${TDS}/third_party/tinyxml2" tinyxml2 EXCLUDE_FROM_ALL)
endif()
function(add_g1_viewer name)
  add_native_viewer(${name} tds_g1_boxes)
  target_link_libraries(${name} PRIVATE tinyxml2)
  target_include_directories(${name} PRIVATE "${TDS}/examples" "${TDS}/src")
  target_compile_definitions(${name} PRIVATE G1_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/unitree_g1")
endfunction()
add_g1_viewer(tds_g1_boxes)

# tds_bake is also a standalone target. Keep its nested dependencies optional
# for builds that only use the built-in ABA dynamics.
option(B4_G1_TDS "Bake and compile TDS dynamics for tds_g1_boxes" OFF)
if(B4_G1_TDS OR (EXISTS "${TDS}/third_party/CppAD/include/cppad/cppad.hpp" AND
                  EXISTS "${TDS}/third_party/CppADCodeGen/include/cppad/cg.hpp"))
  add_subdirectory(tds_bake bake_tool EXCLUDE_FROM_ALL)
  set_target_properties(tds_bake PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()
if(B4_G1_TDS)
  set(G1_WORLD "${CMAKE_CURRENT_SOURCE_DIR}/tds_g1_boxes/g1_external.json")
  set(G1_URDF "${CMAKE_CURRENT_SOURCE_DIR}/assets/unitree_g1/g1_29dof_with_hand_rev_1_0.urdf")
  set(G1_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/g1_external")
  add_custom_command(
    OUTPUT "${G1_OUTPUT}/kernels.json" "${G1_OUTPUT}/kernels_cpu.cpp" "${G1_OUTPUT}/kernels_cuda.cu"
    COMMAND tds_bake bake "${G1_WORLD}" --sources-only --force --output "${G1_OUTPUT}"
    DEPENDS tds_bake "${G1_WORLD}" "${G1_URDF}"
    VERBATIM)
  if(B4_CPU)
    set_source_files_properties(tds_g1_boxes/TdsKernels.cu PROPERTIES LANGUAGE CXX)
  endif()
  target_sources(tds_g1_boxes PRIVATE tds_g1_boxes/TdsKernels.cu "${G1_OUTPUT}/kernels.json")
  target_include_directories(tds_g1_boxes PRIVATE "${G1_OUTPUT}" "${TDS}/third_party/nlohmann/include")
  target_compile_definitions(tds_g1_boxes PRIVATE G1_TDS_MANIFEST="${G1_OUTPUT}/kernels.json")
endif()

# TDS's Newton engine (src/newton): MuJoCo's Newton solver from one source on CPU threads and, through NVRTC at
# run time, on CUDA. It needs no CUDA toolkit to build, so the CPU configuration has both backends too.
if(EXISTS "${TDS}/src/newton/newton_kernel.h")
  find_package(Threads REQUIRED)
  add_native_viewer(tds_g1_newton tds_g1_newton)
  target_link_libraries(tds_g1_newton PRIVATE tinyxml2 Threads::Threads ${CMAKE_DL_LIBS})
  target_include_directories(tds_g1_newton PRIVATE "${TDS}/examples" "${TDS}/src")
  target_compile_definitions(tds_g1_newton PRIVATE G1_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/unitree_g1")
else()
  message(STATUS "tds_g1_newton: ${TDS} has no src/newton (update the submodule or set B4_TDS_DIR)")
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(BUILD_TESTING)
    add_test(NAME tds_g1_boxes_push COMMAND tds_g1_boxes --headless --num-worlds 2 --frames 180)
    set_tests_properties(tds_g1_boxes_push PROPERTIES
      PASS_REGULAR_EXPRESSION "t +3[.]0 s: pelvis height 0[.]79[^\n]*boxes knocked [1-8]")
    add_test(NAME tds_g1_boxes_fall COMMAND tds_g1_boxes --headless --num-worlds 1 --frames 360 --fall)
    set_tests_properties(tds_g1_boxes_fall PROPERTIES PASS_REGULAR_EXPRESSION "t +6[.]0 s: pelvis height 0[.][0-4]")
    add_test(NAME tds_g1_boxes_feet COMMAND tds_g1_boxes --headless --num-worlds 1 --frames 60
             --feet-only --no-ball --no-tower)
    set_tests_properties(tds_g1_boxes_feet PROPERTIES PASS_REGULAR_EXPRESSION "pelvis height 0[.]79")
    if(B4_G1_TDS)
      include(tds_bake/Tests.cmake)
      add_test(NAME tds_g1_boxes_tds_bake COMMAND tds_g1_boxes --headless --num-worlds 2 --frames 180 --backend tds_bake)
      set_tests_properties(tds_g1_boxes_tds_bake PROPERTIES
        PASS_REGULAR_EXPRESSION "t +3[.]0 s: pelvis height 0[.]79[^\n]*boxes knocked [1-8]")
    endif()

    if(TARGET tds_g1_newton)
      add_test(NAME tds_g1_newton_stand COMMAND tds_g1_newton --headless --backend cpu --num-worlds 4 --frames 180 --push-at -1)
      set_tests_properties(tds_g1_newton_stand PROPERTIES PASS_REGULAR_EXPRESSION "t +3[.]0 s: pelvis height 0[.]7[5-9]")
      add_test(NAME tds_g1_newton_fall COMMAND tds_g1_newton --headless --backend cpu --num-worlds 2 --frames 300
               --contacts body --fall-at 60)
      set_tests_properties(tds_g1_newton_fall PROPERTIES PASS_REGULAR_EXPRESSION "t +5[.]0 s: pelvis height 0[.][0-3]")
      if(NOT B4_CPU)
        add_test(NAME tds_g1_newton_check COMMAND tds_g1_newton --check --num-worlds 8 --push-at 20)
        set_tests_properties(tds_g1_newton_check PROPERTIES PASS_REGULAR_EXPRESSION "CPU and CUDA agree")
      endif()
    endif()

    if(NOT B4_TEST_EGL_DEVICE STREQUAL "")
      add_g1_viewer(test_g1_mouse)
      add_test(NAME tds_g1_boxes_mouse COMMAND test_g1_mouse)
      set_tests_properties(tds_g1_boxes_mouse PROPERTIES
                           ENVIRONMENT "B4_VIEWER_EGL_DEVICE=${B4_TEST_EGL_DEVICE}")
    endif()
  endif()
endif()
