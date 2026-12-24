// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "constants.cuh"
#define D __device__ __forceinline__
using V = float3;
using Q = float4;
D V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
D float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
D float sq(V a) { return dot(a, a); }
D float len(V a) { return sqrtf(sq(a)); }
D float clamp(float v, float lo, float hi) { return fminf(hi, fmaxf(lo, v)); }
D V unit(V a) { return a * rsqrtf(fmaxf(1.e-18f, sq(a))); }
D V xyz(Q a) { return {a.x, a.y, a.z}; }
D Q conjq(Q a) { return {-a.x, -a.y, -a.z, a.w}; }
D Q mul(Q a, Q b) {
  V c = xyz(a) * b.w + xyz(b) * a.w + cross(xyz(a), xyz(b));
  return {c.x, c.y, c.z, a.w * b.w - dot(xyz(a), xyz(b))};
}
D V rot(Q a, V b) {
  V t = cross(xyz(a), b) * 2;
  return b + t * a.w + cross(xyz(a), t);
}
D Q axis(V a, float x) {
  float s, c;
  sincosf(.5f * x, &s, &c);
  return {a.x * s, a.y * s, a.z * s, c};
}
D V read3(const float* p) { return {p[0], p[1], p[2]}; }
D float segment(V v, V edge) { return sq(v - edge * clamp(dot(v, edge) / fmaxf(1e-20f, sq(edge)), 0, 1)); }

// One-time signed distance bake from the VisDex convex decomposition. Count
// oriented ray crossings so that overlapping convex parts form a union.
#ifdef PEG_FINE_CONTACT
constexpr int G = 80;
#else
constexpr int G = 40;
#endif
constexpr int CELLS = G * G * G, STRIDE = 197;
constexpr float midGrid = (G - 1) * .5f;
#ifdef __CUDACC__
__global__ void bake_grid(const V* tris, const int* starts, const float* models, float* sdf) {
  int k = blockIdx.x * blockDim.x + threadIdx.x, o = blockIdx.y;
  if (k >= CELLS) return;
  float dx = 2 * models[o * STRIDE + 4] / (G - 1);
  V x = V{float(k % G), float(k / G % G), float(k / (G * G))};
  V p = (x - V{midGrid, midGrid, midGrid}) * dx;
  float best = 10;
  int winding = 0;
  for (int j = starts[o]; j < starts[o + 1]; j++) {
    V a = tris[3 * j], b = tris[3 * j + 1], c = tris[3 * j + 2], ab = b - a, ac = c - a, d = p - a;
    V n = cross(ab, ac);
    float det = sq(n);
    if (det < 1e-26f) continue;
    float sd = dot(d, n);
    // Intersect with a ray pointing along +x.
    float u = d.y * ac.z - d.z * ac.y, v = ab.y * d.z - ab.z * d.y;
    if (sd * n.x < 0 && u * n.x >= 0 && v * n.x >= 0 && (n.x - u - v) * n.x >= 0) winding += n.x > 0 ? 1 : -1;
    if (sd * sd >= best * det) continue;
    V h = cross(d, n);
    float s = dot(h, ab), t = -dot(h, ac);
    float d2 = (s >= 0 && t >= 0 && s + t <= det)
                   ? sd * sd / det
                   : fminf(segment(d, ab), fminf(segment(d, ac), segment(p - b, c - b)));
    best = fminf(best, d2);
  }
  sdf[o * CELLS + k] = (winding ? -1 : 1) * sqrtf(best);
}
extern "C" void build_grid(void** ptr, int num, cudaStream_t st) {
  bake_grid<<<dim3((CELLS + 127) / 128, num), 128, 0, st>>>((V*)ptr[0], (int*)ptr[1], (float*)ptr[2],
                                                            (float*)ptr[3]);
}
#else
extern "C" void build_grid(void** ptr, int num, cudaStream_t) {
  const V* tris = static_cast<const V*>(ptr[0]);
  const int* starts = static_cast<const int*>(ptr[1]);
  const float* models = static_cast<const float*>(ptr[2]);
  float* sdf = static_cast<float*>(ptr[3]);
  auto runRange = [&](int o, int k0, int k1) {
    float dx = 2 * models[o * STRIDE + 4] / (G - 1);
    for (int k = k0; k < k1; ++k) {
      V x = V{float(k % G), float(k / G % G), float(k / (G * G))};
      V p = (x - V{midGrid, midGrid, midGrid}) * dx;
      float best = 10;
      int winding = 0;
      for (int j = starts[o]; j < starts[o + 1]; j++) {
        V a = tris[3 * j], b = tris[3 * j + 1], c = tris[3 * j + 2], ab = b - a, ac = c - a, d = p - a;
        V n = cross(ab, ac);
        float det = sq(n);
        if (det < 1e-26f) continue;
        float sd = dot(d, n);
        float u = d.y * ac.z - d.z * ac.y, v = ab.y * d.z - ab.z * d.y;
        if (sd * n.x < 0 && u * n.x >= 0 && v * n.x >= 0 && (n.x - u - v) * n.x >= 0) winding += n.x > 0 ? 1 : -1;
        if (sd * sd >= best * det) continue;
        V h = cross(d, n);
        float s = dot(h, ab), t = -dot(h, ac);
        float d2 = (s >= 0 && t >= 0 && s + t <= det)
                       ? sd * sd / det
                       : fminf(segment(d, ab), fminf(segment(d, ac), segment(p - b, c - b)));
        best = fminf(best, d2);
      }
      sdf[o * CELLS + k] = (winding ? -1.f : 1.f) * sqrtf(best);
    }
  };
  for (int o = 0; o < num; ++o) {
#if !defined(__EMSCRIPTEN__)
    unsigned nt = std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > 8) nt = 8;
    if (nt > 1 && CELLS >= 65536) {
      std::vector<std::thread> workers;
      workers.reserve(nt);
      const int chunk = (CELLS + int(nt) - 1) / int(nt);
      for (unsigned t = 0; t < nt; ++t) {
        const int k0 = int(t) * chunk;
        const int k1 = min(CELLS, k0 + chunk);
        if (k0 < k1) workers.emplace_back(runRange, o, k0, k1);
      }
      for (auto& w : workers) w.join();
      continue;
    }
#endif
    runRange(o, 0, CELLS);
  }
}
#endif

struct Shape {
  const float* grid;
  float half;
  // Trilinear value and analytic gradient. Extend outside the grid by
  // measuring distance to the approximate nearest boundary surface point.
  D float distance(V p, V& n) const {
    float scale = (G - 1) * .5f / half;
    V c = {clamp(p.x, -half, half), clamp(p.y, -half, half), clamp(p.z, -half, half)};
    V u = c * scale + V{midGrid, midGrid, midGrid};
    int x = min(G - 2, max(0, int(u.x))), y = min(G - 2, max(0, int(u.y))), z = min(G - 2, max(0, int(u.z)));
    const float* f = grid + (z * G + y) * G + x;
    float a = u.x - x, b = u.y - y, h = u.z - z;
    float v00 = f[0], v10 = f[G], v01 = f[G * G], v11 = f[G * G + G];
    float dx00 = f[1] - v00, dx10 = f[G + 1] - v10, dx01 = f[G * G + 1] - v01, dx11 = f[G * G + G + 1] - v11;
    float dx0 = dx00 + b * (dx10 - dx00), dx1 = dx01 + b * (dx11 - dx01);
    float s0 = v00 + a * dx00, s1 = v01 + a * dx01;
    float dy0 = v10 + a * dx10 - s0, dy1 = v11 + a * dx11 - s1;
    float l = s0 + b * dy0, r = s1 + b * dy1;
    n = unit({dx0 + h * (dx1 - dx0), dy0 + h * (dy1 - dy0), r - l});
    float d = l + h * (r - l);
    return sq(p - c) > 0 ? len(p - c + n * d) : d;
  }
};
