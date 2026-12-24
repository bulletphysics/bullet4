# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Standalone narrowphase unit tests (strictly narrowphase headers only; zero broadphase/solver dependency).

add_executable(test_narrowphase test_narrowphase.cpp)
target_link_libraries(test_narrowphase PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_narrowphase PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_narrowphase PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_narrowphase COMMAND test_narrowphase)

add_executable(test_sdf_narrowphase test_sdf_narrowphase.cpp)
target_link_libraries(test_sdf_narrowphase PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_sdf_narrowphase PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_sdf_narrowphase PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_sdf_narrowphase COMMAND test_sdf_narrowphase)

# Zero-external-dependency GJK early-exit distance test (from test/gjk/).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../gjk/test_gjk_within.cpp")
  add_executable(test_gjk_within ../gjk/test_gjk_within.cpp)
  target_link_libraries(test_gjk_within PRIVATE Bullet4)
  add_test(NAME test_gjk_within COMMAND test_gjk_within)
endif()
