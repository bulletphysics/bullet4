# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(TARGET mmp_ppo)
  add_executable(test_ppo test_ppo.cpp)
  target_link_libraries(test_ppo PRIVATE mmp_ppo)
  if(B4_CPU)
    target_compile_definitions(test_ppo PRIVATE B4_CPU=1)
  else()
    target_link_libraries(test_ppo PRIVATE CUDA::cudart)
  endif()
  add_test(NAME ppo_convergence COMMAND test_ppo)
endif()
