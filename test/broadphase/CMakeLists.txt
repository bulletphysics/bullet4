# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Standalone broadphase unit tests (strictly broadphase headers only; zero narrowphase/solver dependency)
# and pipeline-level broadphase parity tests (SAP / LBVH / CPU DBVH).

add_executable(test_broadphase test_broadphase.cpp)
target_link_libraries(test_broadphase PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_broadphase PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_broadphase PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_broadphase COMMAND test_broadphase)

add_executable(test_broadphase_pipeline test_broadphase_pipeline.cpp)
target_link_libraries(test_broadphase_pipeline PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_broadphase_pipeline PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_broadphase_pipeline PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_broadphase_pipeline COMMAND test_broadphase_pipeline)
