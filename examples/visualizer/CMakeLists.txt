# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Bullet 4 built-in visualizer: OpenGL3 instanced viewer + CUDA/Metal TinyPathTracer + Dear ImGui 1.92+.
# Can be added directly by bullet4/examples or by external projects (e.g. TDS via -DTDS_VISUALIZER_DIR=...).
cmake_minimum_required(VERSION 3.16)

get_filename_component(B4_VIS_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party" ABSOLUTE)

if(NOT TARGET dear_imgui)
  add_subdirectory("${B4_VIS_THIRD_PARTY}/dear_imgui" dear_imgui EXCLUDE_FROM_ALL)
endif()

if(NOT TARGET cuda_tinypathtracer)
  if(APPLE)
    enable_language(OBJC OBJCXX)
    add_subdirectory(metal)
    add_library(cuda_tinypathtracer ALIAS metal_tinypathtracer)
  else()
    add_subdirectory(cuda)
  endif()
endif()

if(NOT TARGET opengl_window)
  add_subdirectory(opengl)
endif()
