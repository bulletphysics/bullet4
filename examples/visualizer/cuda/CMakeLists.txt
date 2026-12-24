# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(cuda_tinypathtracer LANGUAGES CXX)
endif()

# Standalone C++ build with no window system or CUDA toolkit dependency.
find_package(Threads REQUIRED)
get_filename_component(B4_VIS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(B4_VIS_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party" ABSOLUTE)

add_library(cuda_tinypathtracer STATIC
  tiny_path_tracer.cpp
  tiny_headless_renderer.cpp
  ../tiny_camera.cpp
  ../tiny_obj_shapes.cpp
  "${B4_VIS_THIRD_PARTY}/tinyobjloader/tiny_obj_loader.cc"
  "${B4_VIS_THIRD_PARTY}/stb_image/stb_image.cpp")
set_target_properties(cuda_tinypathtracer PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(cuda_tinypathtracer PUBLIC cxx_std_17)
target_include_directories(cuda_tinypathtracer
  PUBLIC
    "${B4_VIS_ROOT}/.."
    "${B4_VIS_ROOT}"
  PRIVATE
    "${B4_VIS_THIRD_PARTY}"
    "${B4_VIS_THIRD_PARTY}/tinyobjloader")
target_link_libraries(cuda_tinypathtracer PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
