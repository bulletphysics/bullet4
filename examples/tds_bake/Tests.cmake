# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_test(NAME tds_bake_urdf COMMAND tds_bake bake "${ROOT}/assets/laikago/laikago_toes_zup.urdf"
         --sources-only --output "${CMAKE_CURRENT_BINARY_DIR}/test_laikago")
set_tests_properties(tds_bake_urdf PROPERTIES PASS_REGULAR_EXPRESSION "17 links")
add_test(NAME tds_bake_json COMMAND tds_bake bench "${CMAKE_CURRENT_LIST_DIR}/box_ball.json"
         --backend serial --num-worlds 4 --frames 10 --output "${CMAKE_CURRENT_BINARY_DIR}/test_box_ball")
set_tests_properties(tds_bake_json PROPERTIES PASS_REGULAR_EXPRESSION "serial float, 4 worlds")
add_test(NAME tds_bake_missing COMMAND tds_bake bake missing_robot.urdf --sources-only)
set_tests_properties(tds_bake_missing PROPERTIES WILL_FAIL TRUE)
add_test(NAME tds_bake_nesterov COMMAND tds_bake bench "${CMAKE_CURRENT_LIST_DIR}/box_ball.json"
         --nesterov --backend serial --num-worlds 4 --frames 10 --output "${CMAKE_CURRENT_BINARY_DIR}/test_momentum")
set_tests_properties(tds_bake_nesterov PROPERTIES PASS_REGULAR_EXPRESSION "tds . Nesterov")
add_test(NAME tds_bake_nesterov_external COMMAND tds_bake bake "${ROOT}/assets/laikago/laikago_toes_zup.urdf"
         --nesterov --sources-only --output "${CMAKE_CURRENT_BINARY_DIR}/test_external")
set_tests_properties(tds_bake_nesterov_external PROPERTIES WILL_FAIL TRUE)
