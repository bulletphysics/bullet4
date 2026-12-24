# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)

get_filename_component(B4_BROWSER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" ABSOLUTE)
get_filename_component(B4_EXAMPLES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(B4_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party" ABSOLUTE)

if(EMSCRIPTEN)
  if(NOT TARGET dear_imgui)
    add_subdirectory("${B4_THIRD_PARTY}/dear_imgui" dear_imgui EXCLUDE_FROM_ALL)
    target_compile_definitions(dear_imgui PUBLIC IMGUI_IMPL_OPENGL_ES3)
  endif()
endif()

if(NOT TARGET bullet4_io)
  add_subdirectory("${B4_EXAMPLES_ROOT}/../src/bullet4_io" bullet4_io)
endif()

# Reusable Bullet 4 Example Browser library (C++17, zero Python; native OpenGL3/PathTracer + WebAssembly/WebGL2).
add_library(b4_example_browser STATIC
  b4_browser.cpp
  $<IF:$<BOOL:${EMSCRIPTEN}>,b4_host_web.cpp,b4_host_native.cpp>
)
set_target_properties(b4_example_browser PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(b4_example_browser PUBLIC cxx_std_17)
target_include_directories(b4_example_browser
  PUBLIC
    "${B4_BROWSER_ROOT}"
    "${B4_EXAMPLES_ROOT}"
)
if(EMSCRIPTEN)
  target_link_libraries(b4_example_browser PUBLIC dear_imgui bullet4_io)
else()
  target_link_libraries(b4_example_browser PUBLIC opengl_window dear_imgui bullet4_io)
  if(NOT B4_CPU)
    find_package(CUDAToolkit REQUIRED)
    target_sources(b4_example_browser PRIVATE "${B4_EXAMPLES_ROOT}/common/render_sync_cuda.cu")
    target_include_directories(b4_example_browser PRIVATE "${B4_EXAMPLES_ROOT}/common" "${B4_EXAMPLES_ROOT}/../src")
    target_link_libraries(b4_example_browser PRIVATE CUDA::cudart)
  else()
    target_compile_definitions(b4_example_browser PRIVATE B4_CPU=1)
  endif()
endif()

# Extract built-in SDF-DCD gear asset (249 KB, in bullet4/examples/assets/sdf_dcd/gear.npz) for SDF-DCD Connected Gears.
get_filename_component(_B4_GEAR_ARCHIVE "${B4_EXAMPLES_ROOT}/assets/sdf_dcd/gear.npz" ABSOLUTE)
set(_B4_GEAR_DIR "${CMAKE_CURRENT_BINARY_DIR}/gear_asset")
if(EXISTS "${_B4_GEAR_ARCHIVE}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_B4_GEAR_ARCHIVE}")
  file(ARCHIVE_EXTRACT INPUT "${_B4_GEAR_ARCHIVE}" DESTINATION "${_B4_GEAR_DIR}")
endif()

# Built-in Bullet 4 samples (separate library so external apps like Metamorphysics can optionally include them).
set(_B4_BUILTIN_SAMPLE_SOURCES
  samples/b4_builtin_samples.cpp
  samples/b4_sample_wuji_hand.cpp
  samples/b4_sample_nvidia_dex.cpp
  samples/b4_sample_piper_imgui.cpp
  samples/b4_sample_sponge_rub.cpp
  samples/b4_sample_deepmimic.cpp
  samples/b4_sample_piper_deformable_grasp.cpp
  samples/b4_sample_reduced_deformables.cpp
  samples/b4_sample_deformables.cpp
  samples/b4_sample_thin_plates.cpp
  samples/b4_sample_sdf_gears.cpp
  samples/b4_sample_nist.cpp
  samples/b4_sample_formula_terrain.cpp
  samples/b4_sample_dominoes_cairns.cpp
  samples/b4_sample_pathtracer.cpp
)
if(TARGET mmp_ppo)
  list(APPEND _B4_BUILTIN_SAMPLE_SOURCES samples/b4_sample_cartpole.cpp)
  if(NOT B4_CPU AND NOT EMSCRIPTEN)
    list(APPEND _B4_BUILTIN_SAMPLE_SOURCES samples/b4_sample_cartpole_kernels.cu)
  endif()
endif()

# Microduck downhill ski. Its core is compiled as the web game's is, or its runs would not be the same to the last bit
# (the server of the shared top 10 plays every run again and compares): options of its own, nothing of Bullet 4 in it.
if(NOT EMSCRIPTEN AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" OR MSVC))
  set(_B4_SKI "${CMAKE_CURRENT_SOURCE_DIR}/samples/microduck_ski")
  add_library(microduck_ski STATIC
    "${_B4_SKI}/core/ski_core.cpp" "${_B4_SKI}/core/kernels.cpp" "${_B4_SKI}/core/math.cpp" "${_B4_SKI}/ski_sim.cpp")
  set_target_properties(microduck_ski PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(microduck_ski PUBLIC cxx_std_17)
  if(MSVC)
    set_source_files_properties(
      "${_B4_SKI}/core/ski_core.cpp" "${_B4_SKI}/core/kernels.cpp" "${_B4_SKI}/core/math.cpp" PROPERTIES COMPILE_OPTIONS
      "/O2;/fp:strict;/X;/I${_B4_SKI}/core/shim;/I${_B4_SKI}/core;/EHs-c-;/GR-;/bigobj;/wd4068;/wd4100;/wd4189;/wd4244;/wd4305")
  else()
    set_source_files_properties(
      "${_B4_SKI}/core/ski_core.cpp" "${_B4_SKI}/core/kernels.cpp" "${_B4_SKI}/core/math.cpp" PROPERTIES COMPILE_OPTIONS
      "-O2;-ffreestanding;-nostdinc;-isystem;${_B4_SKI}/core/shim;-I${_B4_SKI}/core;-fno-exceptions;-fno-rtti;-fno-math-errno;-fno-fast-math;-ffp-contract=off;-fno-threadsafe-statics;-fvisibility=hidden")
  endif()
  list(APPEND _B4_BUILTIN_SAMPLE_SOURCES
    samples/b4_sample_microduck_ski.cpp samples/microduck_ski/ski_game.cpp samples/microduck_ski/ski_scene.cpp
    samples/microduck_ski/ski_page.cpp samples/microduck_ski/ski_board.cpp)
endif()

# Cross-platform Wuji Hand 2 CPU core (verbatim hand_task.cu + tds_bake + pre-trained policy from wuji_data.bin).
# Built on all platforms (Windows MSVC, macOS, Linux, Emscripten) so Wuji Hand 2 runs its real RL policy everywhere.
set(_B4_WUJI_CORE "${CMAKE_CURRENT_SOURCE_DIR}/samples/wuji_core")
add_library(wuji_cpu_core STATIC
  "${_B4_WUJI_CORE}/wuji_core.cpp"
  "${_B4_WUJI_CORE}/tds_kernels.cpp")
set_target_properties(wuji_cpu_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(wuji_cpu_core PUBLIC cxx_std_17)
target_include_directories(wuji_cpu_core PUBLIC "${_B4_WUJI_CORE}")
if(MSVC)
  target_compile_options(wuji_cpu_core PRIVATE /O2 /bigobj /wd4068 /wd4100 /wd4189 /wd4244 /wd4305)
else()
  target_compile_options(wuji_cpu_core PRIVATE -O2 -Wno-unused-function -Wno-unused-variable)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_source_files_properties("${_B4_WUJI_CORE}/tds_kernels.cpp" PROPERTIES COMPILE_OPTIONS "-Wno-self-assign-overloaded")
  endif()
endif()

add_library(b4_builtin_samples STATIC ${_B4_BUILTIN_SAMPLE_SOURCES})
target_link_libraries(b4_builtin_samples PUBLIC wuji_cpu_core)
if(TARGET microduck_ski)
  target_link_libraries(b4_builtin_samples PUBLIC microduck_ski)
  target_compile_definitions(b4_builtin_samples PRIVATE B4_HAVE_MICRODUCK_SKI=1 B4_MICRODUCK_SKI_DATA="${_B4_SKI}/data")
endif()
set_target_properties(b4_builtin_samples PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(b4_builtin_samples PUBLIC cxx_std_17)
target_link_libraries(b4_builtin_samples PUBLIC b4_example_browser Bullet4)
if(EMSCRIPTEN)
  # Piper and Sponge read images and compressed assets. Native builds get stb from opengl_window.
  target_include_directories(b4_builtin_samples PRIVATE "${B4_THIRD_PARTY}")
  target_sources(b4_builtin_samples PRIVATE "${B4_THIRD_PARTY}/stb_image/stb_image.cpp")
endif()
if(TARGET mmp_ppo)
  target_link_libraries(b4_builtin_samples PUBLIC mmp_ppo)
  target_compile_definitions(b4_builtin_samples PRIVATE B4_HAVE_MMP_PPO=1)
endif()
# Let the browser discover explicitly built evaluators even in a custom build directory.
if(TARGET wuji_eval)
  target_compile_definitions(b4_builtin_samples PRIVATE B4_WUJI_EVAL_PATH="$<TARGET_FILE:wuji_eval>")
endif()
if(TARGET dex_eval)
  target_compile_definitions(b4_builtin_samples PRIVATE B4_DEX_EVAL_PATH="$<TARGET_FILE:dex_eval>")
endif()
if(B4_CPU)
  target_compile_definitions(b4_builtin_samples PRIVATE B4_CPU=1)
endif()
if(EXISTS "${_B4_GEAR_ARCHIVE}" AND NOT EMSCRIPTEN)
  target_compile_definitions(b4_builtin_samples PRIVATE B4_GEAR_ASSET_DIR="${_B4_GEAR_DIR}")
endif()

# Standalone Bullet 4 Example Browser executable (native desktop or WebAssembly webpage).
add_executable(bullet4_example_browser main.cpp)
target_link_libraries(bullet4_example_browser PRIVATE b4_builtin_samples b4_example_browser Bullet4)

if(EMSCRIPTEN)
  set_target_properties(bullet4_example_browser PROPERTIES SUFFIX ".html")
  target_link_options(bullet4_example_browser PRIVATE
    --shell-file "${B4_BROWSER_ROOT}/web/index.html"
    -sUSE_WEBGL2=1
    -sFULL_ES3=1
    -sALLOW_MEMORY_GROWTH=1
    -sINITIAL_MEMORY=128MB
    -sSTACK_SIZE=4MB
    --preload-file "${B4_EXAMPLES_ROOT}/nist_nutbolt/data@/data/nist_nutbolt"
  )
endif()
