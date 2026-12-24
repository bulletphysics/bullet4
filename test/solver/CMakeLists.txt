# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Standalone solver unit tests (strictly solver headers only; zero broadphase/narrowphase dependency)
# and pipeline-level multi-solver parity/switching tests.

add_executable(test_solver test_solver.cpp)
target_link_libraries(test_solver PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_solver PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_solver PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_solver COMMAND test_solver)

add_executable(test_solver_pipeline test_solver_pipeline.cpp)
target_link_libraries(test_solver_pipeline PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_solver_pipeline PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_solver_pipeline PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_solver_pipeline COMMAND test_solver_pipeline)
