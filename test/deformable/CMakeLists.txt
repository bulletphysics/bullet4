# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Core Bullet 4 tetrahedral deformable solver unit & regression tests
# (Compiled with -fno-rtti -fno-exceptions on both CPU and CUDA backends).

add_executable(test_deformable test_deformable.cpp)
target_link_libraries(test_deformable PRIVATE Bullet4)
if(MSVC)
  target_compile_options(test_deformable PRIVATE /GR- /EHs-c-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_deformable PRIVATE -fno-rtti -fno-exceptions)
endif()
add_test(NAME test_deformable COMMAND test_deformable)
