# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Bullet 4 C++ test suite (registered with CTest when BULLET4_BUILD_TESTS & BUILD_TESTING are ON).

add_subdirectory(determinism)
add_subdirectory(broadphase)
add_subdirectory(narrowphase)
add_subdirectory(solver)
add_subdirectory(deformable)
if(TARGET mmp_ppo)
  add_subdirectory(ppo)
endif()

# Headless Example Browser regression tests (verify every built-in marquee sample steps cleanly).
if(TARGET bullet4_example_browser)
  set(_B4_BROWSER_SAMPLES
    "Wuji Hand 2"
    "NVIDIA Dex"
    "Piper ImGui"
    "Sponge Rub"
    "MimicKit DeepMimic"
    "Piper Deformable Grasp"
    "Reduced Deformables"
    "Volumetric Deformables"
    "Deformable Cloth"
    "Thin Plates"
    "SDF-DCD Connected Gears"
    "NIST Nut & Bolt"
    "Formula Terrain"
    "PEEL Dominoes Ring Grid"
    "Convex Stone Cairns"
    "Stress Stack"
    "Marble Atrium"
    "Hotel Lobby"
    "Chess Set"
  )
  if(TARGET microduck_ski)
    list(INSERT _B4_BROWSER_SAMPLES 0 "Microduck Downhill Ski")
    # its runs have to stay those of the web page, to the last bit
    get_filename_component(_B4_SKI "${CMAKE_CURRENT_SOURCE_DIR}/../examples/browser/samples/microduck_ski" ABSOLUTE)
    add_executable(microduck_ski_check "${_B4_SKI}/ski_check.cpp" "${_B4_SKI}/ski_page.cpp")
    target_link_libraries(microduck_ski_check PRIVATE microduck_ski)
    add_test(NAME microduck_ski_replay COMMAND microduck_ski_check "${_B4_SKI}/data")
  endif()
  if(TARGET mmp_ppo)
    list(INSERT _B4_BROWSER_SAMPLES 1 "CartPole")
  endif()
  foreach(_sample IN LISTS _B4_BROWSER_SAMPLES)
    string(REGEX REPLACE "[^A-Za-z0-9]+" "_" _slug "${_sample}")
    string(TOLOWER "${_slug}" _slug)
    add_test(NAME "browser_${_slug}_sap"
      COMMAND bullet4_example_browser --headless --offline --steps 15 --sample "${_sample}" --broadphase sap)
    if(B4_CPU)
      add_test(NAME "browser_${_slug}_dbvh"
        COMMAND bullet4_example_browser --headless --offline --steps 15 --sample "${_sample}" --broadphase dbvh)
    else()
      add_test(NAME "browser_${_slug}_lbvh"
        COMMAND bullet4_example_browser --headless --offline --steps 15 --sample "${_sample}" --broadphase lbvh)
    endif()
  endforeach()
endif()
