// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#line 1058 "ski.cu"
// the hill for the host, to draw it: p5 = slope, bump, kick, wind, hard
void ski_kicker(const float* p5, unsigned seed, int cell, float* out5) {   // a ramp's start (x, y), direction (cos, sin), height
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  Kicker k = snow_kicker(s, cell);
  float v[5] = {k.x, k.y, k.c, k.s, k.height};
  memcpy(out5, v, sizeof v);
}
void ski_course(const float* p5, unsigned seed, int n, const float* x, float* out3) {   // y, dy/dx, curvature
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  for (int i = 0; i < n; ++i) {
    float* o = out3 + 3 * i;
    snow_course(s, x[i], o, o + 1, o + 2);
    o[2] = snow_bend(o[1], o[2]);
  }
}
void ski_snow_grid(const float* p5, unsigned seed, int n, const float* xy, float* z) {
  float a, b;
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  Ramps r = snow_ramps(s, n ? xy[0] : 0.f);
  for (int i = 0; i < n; ++i) {
    if (snow_cell(xy[2 * i]) != r.here.cell) r = snow_ramps(s, xy[2 * i]);
    z[i] = snow_height(s, r, xy[2 * i], xy[2 * i + 1], &a, &b);
  }
}
int ski_pine(const float* p5, unsigned seed, int i, int side, float* out3) {   // x, y, size
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  return snow_pine(s, i, side, out3, out3 + 1, out3 + 2);
}
void ski_lane(const float* p5, unsigned seed, int n, const float* x, float* d) {      // the free line, from the middle line
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  for (int i = 0; i < n; ++i) d[i] = snow_lane(s, x[i]);
}
int ski_gate(const float* p5, unsigned seed, int i, float* out5) {         // x, y, direction (cos, sin), half its width
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  return snow_gate(s, i, out5, out5 + 1, out5 + 2, out5 + 3, out5 + 4);
}
int ski_stone(const float* p5, unsigned seed, int i, int j, float* out3) {   // x, y, radius
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  return snow_stone(s, i, j, out3, out3 + 1, out3 + 2);
}
int ski_bunny(const float* p5, unsigned seed, int i, int j, float t, float* out4) {   // x, y, height of its hop, which way it looks
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  return snow_bunny(s, i, j, t, out4, out4 + 1, out4 + 2, out4 + 3);
}
float ski_length() { return SNOW_LENGTH; }
int ski_offset(int what) {
  const size_t at[] = {offsetof(Env, phase), offsetof(Env, turn), offsetof(Env, contact), offsetof(Env, want), offsetof(Env, boosts), offsetof(Env, ball), offsetof(Env, tick)};
  return (int)at[what];
}
int ski_gift(const float* p5, unsigned seed, int i, float* out2) {   // x, y
  Snow s = {p5[0], p5[1], p5[2], p5[3], p5[4], seed};
  return snow_gift(s, i, out2, out2 + 1);
}
