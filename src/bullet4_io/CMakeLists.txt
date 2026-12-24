# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Bullet 4 Native Binary I/O (.b4) — zero dependency on Bullet4 physics core, CUDA, or OpenGL.

if(NOT B4_VERSION_STRING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../VERSION")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../VERSION")
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/../../VERSION" _B4_IO_VER LIMIT_COUNT 1)
  string(STRIP "${_B4_IO_VER}" _B4_IO_VER)
elseif(B4_VERSION_STRING)
  set(_B4_IO_VER "${B4_VERSION_STRING}")
else()
  set(_B4_IO_VER "4.0.0-alpha")
endif()

add_library(bullet4_io STATIC
  b4_scene_io.cpp
)
set_target_properties(bullet4_io PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(bullet4_io PUBLIC B4_IO_ENGINE_VERSION="${_B4_IO_VER}")

target_include_directories(bullet4_io PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/flatbuffers/include"
)

target_compile_features(bullet4_io PUBLIC cxx_std_17)

if(NOT EMSCRIPTEN)
  add_executable(b4_inspect b4_inspect.cpp)
  target_link_libraries(b4_inspect PRIVATE bullet4_io)
endif()
