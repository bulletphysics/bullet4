// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "../cuda/tiny_path_tracer.h"
#include "tiny_path_tracer_shared.h"

// Optional OpenGL <-> Metal viewer interop. Headless rendering needs none of it.
// On Apple Silicon unified memory, shared MTLBuffers expose a direct CPU pointer
// so OpenGL buffers/textures can be copied cleanly without extra staging.
struct TinyPathTracerInterop {
  // Composite callback: runs pt_composite. When color_surface / depth_surface (IOSurfaceRef
  // passed as void*) are provided, Metal blits directly into those GPU-shared IOSurface
  // textures (zero CPU upload) and sets used_iosurface = true; otherwise it fills CPU-readable
  // buffers and sets out_rgba / out_depth.
  using Composite = std::function<void(void* color_surface, void* depth_surface, bool& used_iosurface,
                                       const unsigned*& out_rgba, const float*& out_depth)>;

  virtual ~TinyPathTracerInterop() = default;
  virtual void read_indices(unsigned buffer, std::vector<int>& indices) = 0;
  virtual void texture_size(unsigned texture, int& width, int& height) = 0;
  virtual void copy_textures(const TinyPathTracerScene& sc, const std::vector<PtTexture>& table,
                             const std::vector<size_t>& read, void* destination_cpu) = 0;
  virtual void read_vbo_range(unsigned buffer, size_t offset, size_t bytes, void* destination_cpu) = 0;
  virtual void present(int width, int height, const Composite& composite) = 0;
  virtual void read_pixels(std::vector<unsigned char>& bottom_up) = 0;
};
