// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Procedural primitive shapes for TinyOpenGL3App (replaces the 1.1 MB baked tiny_shape_data.h).
#ifndef TINY_SHAPE_DATA_H
#define TINY_SHAPE_DATA_H

#include <cmath>
#include <vector>

// Unit cube with half-extents [-1, 1]^3; 9 floats/vertex: x, y, z, w, nx, ny, nz, u, v
static const float cube_vertices_textured[] = {
    -1.0f, -1.0f,  1.0f, 1.0f,  0,  0,  1, 0.75f, 0.25f,
     1.0f, -1.0f,  1.0f, 1.0f,  0,  0,  1, 1.00f, 0.25f,
     1.0f,  1.0f,  1.0f, 1.0f,  0,  0,  1, 1.00f, 0.00f,
    -1.0f,  1.0f,  1.0f, 1.0f,  0,  0,  1, 0.75f, 0.00f,

    -1.0f, -1.0f, -1.0f, 1.0f,  0,  0, -1, 0.50f, 0.25f,
     1.0f, -1.0f, -1.0f, 1.0f,  0,  0, -1, 0.25f, 0.25f,
     1.0f,  1.0f, -1.0f, 1.0f,  0,  0, -1, 0.25f, 0.00f,
    -1.0f,  1.0f, -1.0f, 1.0f,  0,  0, -1, 0.50f, 0.00f,

    -1.0f, -1.0f, -1.0f, 1.0f, -1,  0,  0, 0.50f, 0.00f,
    -1.0f,  1.0f, -1.0f, 1.0f, -1,  0,  0, 0.75f, 0.00f,
    -1.0f,  1.0f,  1.0f, 1.0f, -1,  0,  0, 0.75f, 0.25f,
    -1.0f, -1.0f,  1.0f, 1.0f, -1,  0,  0, 0.50f, 0.25f,

     1.0f, -1.0f, -1.0f, 1.0f,  1,  0,  0, 0.25f, 0.50f,
     1.0f,  1.0f, -1.0f, 1.0f,  1,  0,  0, 0.25f, 0.25f,
     1.0f,  1.0f,  1.0f, 1.0f,  1,  0,  0, 0.00f, 0.25f,
     1.0f, -1.0f,  1.0f, 1.0f,  1,  0,  0, 0.00f, 0.50f,

    -1.0f, -1.0f, -1.0f, 1.0f,  0, -1,  0, 0.25f, 0.50f,
    -1.0f, -1.0f,  1.0f, 1.0f,  0, -1,  0, 0.25f, 0.25f,
     1.0f, -1.0f,  1.0f, 1.0f,  0, -1,  0, 0.50f, 0.25f,
     1.0f, -1.0f, -1.0f, 1.0f,  0, -1,  0, 0.50f, 0.50f,

    -1.0f,  1.0f, -1.0f, 1.0f,  0,  1,  0, 0.00f, 0.00f,
    -1.0f,  1.0f,  1.0f, 1.0f,  0,  1,  0, 0.00f, 0.25f,
     1.0f,  1.0f,  1.0f, 1.0f,  0,  1,  0, 0.25f, 0.25f,
     1.0f,  1.0f, -1.0f, 1.0f,  0,  1,  0, 0.25f, 0.00f,
};

static const int cube_indices[] = {
     0,  1,  2,  0,  2,  3,
     6,  5,  4,  7,  6,  4,
    10,  9,  8, 11, 10,  8,
    12, 13, 14, 12, 14, 15,
    18, 17, 16, 19, 18, 16,
    20, 21, 22, 20, 22, 23,
};

static const float point_sphere_vertices[] = {
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.48f, 0.48f,
};
static const int point_sphere_indices[] = {0};

// Procedural UV sphere matching Bullet3's 9-float GfxVertexFormat1 layout.
// Note: Bullet3's low_sphere has radius 1.0; textured_detailed_sphere has radius 0.5 (unit diameter).
inline void tiny_build_uv_sphere(float radius, int rings, int sectors,
                                 std::vector<float>& verts,
                                 std::vector<int>& indices) {
  constexpr float kPi = 3.14159265358979323846f;
  verts.clear();
  indices.clear();
  verts.reserve(size_t(rings + 1) * size_t(sectors + 1) * 9);
  indices.reserve(size_t(rings) * size_t(sectors) * 6);

  for (int r = 0; r <= rings; ++r) {
    const float v = float(r) / float(rings);
    const float phi = v * kPi;  // 0 at +Y pole, pi at -Y pole
    const float sp = std::sin(phi);
    const float cp = std::cos(phi);
    for (int s = 0; s <= sectors; ++s) {
      const float u = float(s) / float(sectors);
      const float theta = u * 2.0f * kPi;
      const float nx = sp * std::cos(theta);
      const float ny = cp;
      const float nz = sp * std::sin(theta);
      verts.push_back(radius * nx);
      verts.push_back(radius * ny);
      verts.push_back(radius * nz);
      verts.push_back(0.0f);
      verts.push_back(nx);
      verts.push_back(ny);
      verts.push_back(nz);
      verts.push_back(u);
      verts.push_back(v);
    }
  }

  const int row = sectors + 1;
  for (int r = 0; r < rings; ++r) {
    for (int s = 0; s < sectors; ++s) {
      const int i0 = r * row + s;
      const int i1 = i0 + 1;
      const int i2 = i0 + row;
      const int i3 = i2 + 1;
      if (r > 0) {
        indices.push_back(i0);
        indices.push_back(i1);
        indices.push_back(i2);
      }
      if (r < rings - 1) {
        indices.push_back(i1);
        indices.push_back(i3);
        indices.push_back(i2);
      }
    }
  }
}

#endif  // TINY_SHAPE_DATA_H
