# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(tds_bake LANGUAGES CXX)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../src/bullet4/CMakeLists.txt")
    get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
  else()
    get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  endif()
  set(TDS "${ROOT}/third_party/tiny-differentiable-simulator")
endif()

set(TDS_DEPS "${TDS}/third_party")
if(NOT EXISTS "${TDS_DEPS}/CppAD/include/cppad/cppad.hpp" OR
   NOT EXISTS "${TDS_DEPS}/CppADCodeGen/include/cppad/cg.hpp")
  message(FATAL_ERROR "Initialize TDS and run git -C third_party/tiny-differentiable-simulator submodule update --init third_party/CppAD third_party/CppADCodeGen")
endif()
if(NOT TARGET tinyxml2)
  add_subdirectory("${TDS_DEPS}/tinyxml2" tinyxml2 EXCLUDE_FROM_ALL)
endif()
if(WIN32)
  set(AD_PLATFORM Windows)
elseif(APPLE)
  set(AD_PLATFORM OSXIntel)
else()
  set(AD_PLATFORM Linux)
endif()
add_executable(tds_bake tds_bake.cpp Generate.cpp)
target_compile_features(tds_bake PRIVATE cxx_std_17)
target_link_libraries(tds_bake PRIVATE tinyxml2 ${CMAKE_DL_LIBS})
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(tds_bake PRIVATE OpenMP::OpenMP_CXX)
endif()
target_compile_definitions(tds_bake PRIVATE TDS_DATA_DIR="${TDS}/data" B4_ASSETS="${ROOT}/assets"
  TDS_BAKE_CXX="${CMAKE_CXX_COMPILER}" TDS_BAKE_LIBRARY_SUFFIX="${CMAKE_SHARED_LIBRARY_SUFFIX}")
target_include_directories(tds_bake PRIVATE
  "${TDS}/src" "${TDS_DEPS}" "${TDS_DEPS}/eigen3" "${TDS_DEPS}/nlohmann/include"
  "${TDS_DEPS}/patches/CppADCodeGen${AD_PLATFORM}/include"
  "${TDS_DEPS}/CppADCodeGen/include" "${TDS_DEPS}/CppAD/include")
# The generator runs once per model. Skip optimizing its large autodiff templates.
set_source_files_properties(Generate.cpp PROPERTIES COMPILE_DEFINITIONS "USE_CPPAD;USE_CPPAD_CODEGEN")
if(NOT MSVC)
  set_source_files_properties(Generate.cpp PROPERTIES COMPILE_OPTIONS -O0)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(CTest)
  if(BUILD_TESTING)
    include(Tests.cmake)
  endif()
endif()
