# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)
project(opengl_window LANGUAGES C CXX)

get_filename_component(B4_VIS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(B4_VIS_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party" ABSOLUTE)

if(NOT TARGET dear_imgui)
  add_subdirectory("${B4_VIS_THIRD_PARTY}/dear_imgui" dear_imgui EXCLUDE_FROM_ALL)
endif()

if(NOT TARGET cuda_tinypathtracer)
  if(APPLE)
    enable_language(OBJC OBJCXX)
    add_subdirectory(../metal metal)
    add_library(cuda_tinypathtracer ALIAS metal_tinypathtracer)
  else()
    add_subdirectory(../cuda cuda)
  endif()
endif()

set(OpenGLWindow_SRCS
  tiny_gl_instancing_renderer.cpp
  tiny_gl_primitive_renderer.cpp
  tiny_gl_render_to_texture.cpp
  tiny_load_shader.cpp
  tiny_opengl3_app.cpp
  tiny_path_tracer_gl.cpp
  tiny_path_tracer_panel.cpp
  utils/tiny_clock.cpp
  utils/tiny_chrome_trace_util.cpp
  utils/tiny_logging.cpp
  "${B4_VIS_THIRD_PARTY}/glad/gl.c"
  "${B4_VIS_THIRD_PARTY}/stb_image/stb_image_write.cpp"
)

if(WIN32)
  list(APPEND OpenGLWindow_SRCS
    tiny_win32_opengl_window.cpp
    tiny_win32_window.cpp)
elseif(APPLE)
  enable_language(OBJC)
  list(APPEND OpenGLWindow_SRCS
    tiny_mac_opengl_window.cpp
    tiny_mac_opengl_window_objc.m)
else()
  list(APPEND OpenGLWindow_SRCS
    tiny_x11_opengl_window.cpp
    tiny_wayland_opengl_window.cpp
    "${B4_VIS_THIRD_PARTY}/glad/glx.c")
endif()

if(UNIX AND NOT APPLE)
  option(ENABLE_EGL "Allow the headless EGL renderer" ON)
else()
  option(ENABLE_EGL "Allow the headless EGL renderer" OFF)
endif()

if(ENABLE_EGL)
  list(APPEND OpenGLWindow_SRCS
    tiny_egl_opengl_window.cpp
    "${B4_VIS_THIRD_PARTY}/glad/egl.c")
endif()

add_library(opengl_window STATIC ${OpenGLWindow_SRCS})
set_target_properties(opengl_window PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(opengl_window PUBLIC cxx_std_17)

target_include_directories(opengl_window
  PUBLIC
    "${B4_VIS_ROOT}/.."
    "${B4_VIS_ROOT}"
    "${B4_VIS_THIRD_PARTY}"
    "${B4_VIS_THIRD_PARTY}/glad"
    "${B4_VIS_THIRD_PARTY}/tinyobjloader"
)

target_link_libraries(opengl_window PUBLIC dear_imgui cuda_tinypathtracer)

if(ENABLE_EGL)
  target_compile_definitions(opengl_window PUBLIC TINY_USE_EGL)
endif()

if(WIN32)
  target_compile_definitions(opengl_window PRIVATE GLEW_STATIC)
  target_link_libraries(opengl_window PUBLIC opengl32)
elseif(APPLE)
  find_package(OpenGL REQUIRED)
  find_library(COCOA_LIBRARY Cocoa REQUIRED)
  target_link_libraries(opengl_window PUBLIC ${COCOA_LIBRARY} ${OPENGL_gl_LIBRARY} ${OPENGL_glu_LIBRARY})
else()
  find_package(Threads REQUIRED)
  target_include_directories(opengl_window PRIVATE "${B4_VIS_THIRD_PARTY}/optionalX11")
  target_compile_definitions(opengl_window PUBLIC DYNAMIC_LOAD_X11_FUNCTIONS
    PRIVATE GLEW_STATIC GLEW_INIT_OPENGL11_FUNCTIONS=1 GLEW_DYNAMIC_LOAD_ALL_GLX_FUNCTIONS=1)
  target_link_libraries(opengl_window PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()
