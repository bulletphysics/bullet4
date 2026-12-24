// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The snow: one height function for the CUDA training, the browser's physics (compiled to WebAssembly later) and the
// mesh that is drawn, so they cannot disagree. The game's gates, stones and bunnies are here for the same reason. A winding course between two high banks: z up, downhill along +x on the
// whole, its middle line at y = snow_course(x), jump ramps where it is straight, pines on top of the banks. Endless.
// No dependencies.
#pragma once
#include <math.h>
#ifndef SNOW_FN
#ifdef __CUDACC__
#define SNOW_FN __host__ __device__ inline
#else
#define SNOW_FN static inline
#endif
#endif

struct Snow {
  float slope;     // how steep: down by this much a metre of x
  float bump;      // amplitude of the rolling bumps [m]
  float kick;      // size of the kickers (jump ramps), 0..1
  float wind;      // how much the course winds, 0..1
  float hard;      // the game: 0 a bare hill; 1 gates, stones and bunnies, and all of it harder down to the finish
  unsigned seed;
};
struct Kicker { float x, y, c, s, height; int cell; };     // where a ramp starts (its middle), its direction, its height
struct Ramps { Kicker here, next; };

SNOW_FN unsigned snow_hash(unsigned a, unsigned b) {
  unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  return h;
}
SNOW_FN float snow_rand(unsigned seed, int cell, unsigned k) {
  return (float)(snow_hash(seed + k * 7919u, (unsigned)cell) >> 8) * (1.f / 16777216.f);
}

#define SNOW_CELL 10.f          // at most one kicker every 10 m
#define SNOW_KICK_LENGTH 1.6f
#define SNOW_KICK_HEIGHT 0.42f
#define SNOW_KICK_HALF_WIDTH 0.85f
#define SNOW_KICK_BEND 0.16f    // only where the course bends less than this [1/m]
#define SNOW_FLOOR 1.0f         // half the width of its flat floor
#define SNOW_BANK_WIDTH 2.8f    // then the banks: this wide, this high, at most 40 degrees steep
#define SNOW_BANK_HEIGHT 1.55f
#define SNOW_PINE_CELL 0.9f     // a pine on each side at most every 0.9 m
#define SNOW_PINE_FROM 4.2f     // from the middle line
#define SNOW_PINE_TO 8.6f
#define SNOW_LENGTH 250.f       // the finish: here it is hardest
#define SNOW_STEEPER 0.12f      // so much steeper than at the start
#define SNOW_GATE_CELL 5.f      // gates at most every 5 m
#define SNOW_STONE_CELL 2.f     // up to two stones every 2 m
#define SNOW_STONE_SUNK 0.2f    // a stone is a ball of radius r, its middle 0.2 r over the snow
#define SNOW_BUNNY_CELL 10.f    // up to two bunnies every 10 m
#define SNOW_BUNNY_RADIUS 0.08f
#define SNOW_GIFT_CELL 12.f     // a present every 12 m, mostly

// The middle line: y, its slope dy/dx and the slope's slope
SNOW_FN void snow_course(const Snow& s, float x, float* y, float* d1, float* d2) {
  const float k1 = 0.2856f, k2 = 0.4833f, a1 = 2.63f, a2 = 0.72f;       // 22 m and 13 m long bends
  float p1 = 6.2831853f * snow_rand(s.seed, 0, 6), p2 = 6.2831853f * snow_rand(s.seed, 1, 6);
  float s1 = sinf(k1 * x + p1), c1 = cosf(k1 * x + p1), s2 = sinf(k2 * x + p2), c2 = cosf(k2 * x + p2);
  *y = s.wind * (a1 * s1 + a2 * s2);
  *d1 = s.wind * (a1 * k1 * c1 + a2 * k2 * c2);
  *d2 = -s.wind * (a1 * k1 * k1 * s1 + a2 * k2 * k2 * s2);
}
SNOW_FN float snow_bend(float d1, float d2) { float g = 1.f + d1 * d1; return d2 / (g * sqrtf(g)); }     // curvature, + to the left
SNOW_FN int snow_cell(float x) { return (int)floorf(x / SNOW_CELL); }

// The kicker of a cell (height 0 for none): at the straightest of five places
SNOW_FN Kicker snow_kicker(const Snow& s, int cell) {
  Kicker k = {0, 0, 1, 0, 0, cell};
  float bend = 1e9f, y = 0, d1 = 0;
  for (int i = 0; i < 5; ++i) {
    float x = cell * SNOW_CELL + 2.2f + 1.25f * i + 0.6f * snow_rand(s.seed, cell, 1), a, b, c;
    snow_course(s, x + 0.8f, &a, &b, &c);
    c = fabsf(snow_bend(b, c));
    if (c < bend) { bend = c; k.x = x; }
  }
  if (cell < 0 || s.kick <= 0.f || bend > SNOW_KICK_BEND || snow_rand(s.seed, cell, 3) > 0.9f) return k;
  float dd;
  snow_course(s, k.x, &y, &d1, &dd);
  float g = 1.f / sqrtf(1.f + d1 * d1);
  k.c = g; k.s = d1 * g;
  k.y = y + 0.7f * (snow_rand(s.seed, cell, 2) - 0.5f) / g;
  k.height = s.kick * SNOW_KICK_HEIGHT * (0.5f + 0.5f * snow_rand(s.seed, cell, 4));
  return k;
}
SNOW_FN Ramps snow_ramps(const Snow& s, float x) {
  int c = snow_cell(x);
  Ramps r = {snow_kicker(s, c), snow_kicker(s, c + 1)};
  return r;
}

// Height and its slopes along x and y. r: the ramps of x's cell or the one before (others are left out)
SNOW_FN float snow_height(const Snow& s, const Ramps& r, float x, float y, float* hx, float* hy) {
  float yc, d1, d2;
  snow_course(s, x, &yc, &d1, &d2);
  float g = 1.f / (1.f + d1 * d1), c = sqrtf(g), off = y - yc;
  // downhill along the course, level across it
  float t = d1 * g, dt = d2 * (1.f - d1 * d1) * g * g;
  float way = x + off * t, u1 = s.hard > 0.f ? s.hard * SNOW_STEEPER / SNOW_LENGTH : 0.f;
  float in = way < 0.f ? 0.f : way > SNOW_LENGTH ? SNOW_LENGTH : way, steep = s.slope + u1 * in;      // (steeper and steeper)
  float h = -s.slope * way - u1 * in * (way - 0.5f * in), dx = -steep * (1.f - d1 * t + off * dt), dy = -steep * t;
  // the banks
  float d = off * c, side = d > 0 ? 1.f : -1.f, u = (fabsf(d) - SNOW_FLOOR) / SNOW_BANK_WIDTH;
  if (u >= 1.f) h += SNOW_BANK_HEIGHT;
  else if (u > 0.f) {
    h += SNOW_BANK_HEIGHT * u * u * (3.f - 2.f * u);
    float e = SNOW_BANK_HEIGHT * 6.f * u * (1.f - u) / SNOW_BANK_WIDTH * side;
    dx += e * (-d1 * c - off * d1 * d2 * c * g);
    dy += e * c;
  }
  if (s.bump > 0.f) {
    const float kx[3] = {2.6f, 4.1f, 1.1f}, ky[3] = {1.9f, -2.7f, 0.9f}, a[3] = {0.35f, 0.15f, 1.f};
    for (int i = 0; i < 3; ++i) {
      float phase = kx[i] * x + ky[i] * y + 6.2831853f * snow_rand(s.seed, i, 5), w = cosf(phase) * s.bump * a[i];
      h += s.bump * a[i] * sinf(phase);
      dx += kx[i] * w;
      dy += ky[i] * w;
    }
  }
  int cell = snow_cell(x);
  const Kicker& k = cell == r.next.cell ? r.next : r.here;
  if (k.height > 0.f && k.cell == cell) {
    float px = x - k.x, py = y - k.y, v = (px * k.c + py * k.s) / SNOW_KICK_LENGTH, w = -px * k.s + py * k.c;
    float e = (fabsf(w) - SNOW_KICK_HALF_WIDTH) / 0.3f;                  // its sides fall off over 0.3 m
    if (v > 0.f && v < 1.f && e < 1.f) {
      float q = e <= 0.f ? 1.f : 1.f - e * e * (3.f - 2.f * e);
      float dv = k.height * 2.f * v / SNOW_KICK_LENGTH * q;
      float dw = e <= 0.f ? 0.f : k.height * v * v * -6.f * e * (1.f - e) / 0.3f * (w > 0.f ? 1.f : -1.f);
      h += k.height * v * v * q;
      dx += dv * k.c - dw * k.s;
      dy += dv * k.s + dw * k.c;
    }
  }
  *hx = dx;
  *hy = dy;
  return h;
}

// The pine at x = i * SNOW_PINE_CELL on the left (side 1) or right (-1): false for none. Its trunk is 0.07 * size thick
SNOW_FN bool snow_pine(const Snow& s, int i, int side, float* x, float* y, float* size) {
  unsigned k = side > 0 ? 7u : 11u;
  if (snow_rand(s.seed, i, k) > 0.75f) return false;
  float yc, d1, d2;
  *x = i * SNOW_PINE_CELL;
  snow_course(s, *x, &yc, &d1, &d2);
  float d = SNOW_PINE_FROM + (SNOW_PINE_TO - SNOW_PINE_FROM) * snow_rand(s.seed, i, k + 1);
  *y = yc + side * d * sqrtf(1.f + d1 * d1);
  *size = 0.6f + 0.9f * snow_rand(s.seed, i, k + 2);
  return true;
}

// ---- the game's challenge. A free line leads from gate to gate and over the ramps; stones stay off it, less and less far.
SNOW_FN float snow_level(const Snow& s, float x) { float l = x / SNOW_LENGTH; return s.hard * (l < 0.f ? 0.f : l > 1.f ? 1.f : l); }
SNOW_FN bool snow_at_ramp(const Snow& s, float x, float before, float after) {       // so far before a ramp's start, after its lip
  Kicker k = snow_kicker(s, snow_cell(x));
  return k.height > 0.f && x > k.x - before && x < k.x + SNOW_KICK_LENGTH * k.c + after;
}
// The free line's distance from the middle line [m, + left] at x = i * SNOW_GATE_CELL, and whether a gate stands there
SNOW_FN float snow_swing(const Snow& s, int i) {
  float l = snow_level(s, i * SNOW_GATE_CELL);
  if (i < 2) return 0.f;
  float side = l > 0.65f ? ((i & 1) ? 1.f : -1.f) : snow_rand(s.seed, i, 21) < 0.5f ? -1.f : 1.f;
  return side * (0.25f + 0.55f * l) * (0.5f + 0.5f * snow_rand(s.seed, i, 20));
}
SNOW_FN float snow_node(const Snow& s, int i, bool* gate) {
  *gate = false;
  if (i < 2 || s.hard <= 0.f) return 0.f;
  float x = i * SNOW_GATE_CELL;
  if (i & 1) {                                   // (halfway between the even ones: the ramp, if there is one; a gate later on)
    Kicker k = snow_kicker(s, snow_cell(x));
    if (k.height > 0.f) { float y, d1, d2; snow_course(s, k.x, &y, &d1, &d2); return (k.y - y) * k.c; }
    if (snow_level(s, x) < 0.4f) return 0.5f * (snow_swing(s, i - 1) + snow_swing(s, i + 1));
  }
  *gate = x < SNOW_LENGTH - 2.f;
  return snow_swing(s, i);
}
SNOW_FN float snow_lane(const Snow& s, float x) {
  int i = (int)floorf(x / SNOW_GATE_CELL);
  bool g;
  float u = x / SNOW_GATE_CELL - i, a = snow_node(s, i, &g), b = snow_node(s, i + 1, &g);
  return a + (b - a) * u * u * (3.f - 2.f * u);
}
// Gate i: its middle, the course's direction there, half its width. false for none
SNOW_FN bool snow_gate(const Snow& s, int i, float* x, float* y, float* c, float* sn, float* half) {
  bool gate;
  float d = snow_node(s, i, &gate), yc, d1, d2;
  if (!gate) return false;
  *x = i * SNOW_GATE_CELL;
  snow_course(s, *x, &yc, &d1, &d2);
  float g = 1.f / sqrtf(1.f + d1 * d1);
  *y = yc + d / g;
  *c = g; *sn = d1 * g;
  *half = 0.75f - 0.37f * snow_level(s, *x);
  return true;
}
// Stone j (0, 1) of cell i: where, and its radius
SNOW_FN bool snow_stone(const Snow& s, int i, int j, float* x, float* y, float* r) {
  unsigned k = 30u + 8u * (unsigned)j;
  if (s.hard <= 0.f) return false;
  *x = (i + snow_rand(s.seed, i, k)) * SNOW_STONE_CELL;
  float l = snow_level(s, *x);
  if (*x < 18.f || *x > SNOW_LENGTH - 2.f || snow_rand(s.seed, i, k + 1) > (j ? 1.1f * l * l : 0.20f + 0.75f * l)) return false;
  if (snow_at_ramp(s, *x, 1.2f, 3.5f)) return false;                     // (no stone on a ramp or where it lands)
  *r = 0.12f + (0.05f + 0.11f * l) * snow_rand(s.seed, i, k + 2);
  float far = snow_rand(s.seed, i, k + 3), side = snow_rand(s.seed, i, k + 4) < 0.5f ? -1.f : 1.f;
  float gap = 0.78f - 0.40f * l + *r + (1.4f - 0.9f * l) * far * far, lane = snow_lane(s, *x), d = lane + side * gap;
  if (fabsf(d) > 2.3f) d = lane - side * gap;
  float yc, d1, d2;
  snow_course(s, *x, &yc, &d1, &d2);
  *y = yc + d * sqrtf(1.f + d1 * d1);
  return true;
}
// Bunny j (0, 1) of cell i, t seconds into the run: it hops across the course and back, resting on either side.
// up: how high in its hop; to: which way it looks, + left
SNOW_FN bool snow_bunny(const Snow& s, int i, int j, float t, float* x, float* y, float* up, float* to) {
  unsigned k = 60u + 8u * (unsigned)j;
  if (s.hard <= 0.f) return false;
  *x = (i + 0.1f + 0.8f * snow_rand(s.seed, i, k)) * SNOW_BUNNY_CELL;
  float l = snow_level(s, *x);
  if (*x < 32.f || *x > SNOW_LENGTH - 4.f || snow_rand(s.seed, i, k + 1) > (j ? 2.f * l - 1.f : 0.35f + 0.65f * l)) return false;
  Kicker q = snow_kicker(s, i);
  if (q.height > 0.f && *x > q.x - 0.5f && *x < q.x + 2.2f) *x = q.x - 1.4f;            // (not on the ramp)
  float reach = 1.2f + 0.5f * snow_rand(s.seed, i, k + 2), v = (0.5f + 0.9f * l) * (0.8f + 0.4f * snow_rand(s.seed, i, k + 3));
  float rest = 0.4f + 0.8f * snow_rand(s.seed, i, k + 4), T = 2.f * reach / v + rest;
  float u = t / (2.f * T) + snow_rand(s.seed, i, k + 5);
  u = (u - floorf(u)) * 2.f * T;
  bool back = u >= T;
  float run = (back ? u - T : u) * v / (2.f * reach), hops = floorf(2.f * reach / 0.27f + 0.5f);
  if (run > 1.f) run = 1.f;
  float f = run * hops - floorf(run * hops), d = (2.f * run - 1.f) * reach;
  *up = run < 1.f ? 0.44f * f * (1.f - f) : 0.f;
  *to = back ? -1.f : 1.f;
  if (back) d = -d;
  float yc, d1, d2;
  snow_course(s, *x, &yc, &d1, &d2);
  *y = yc + d * sqrtf(1.f + d1 * d1);
  return true;
}

// The present of cell i (each is one boost): beside the free line, where no stone is
SNOW_FN bool snow_gift(const Snow& s, int i, float* x, float* y) {
  if (s.hard <= 0.f || i < 1 || snow_rand(s.seed, i, 80) > 0.8f) return false;
  *x = (i + 0.15f + 0.7f * snow_rand(s.seed, i, 81)) * SNOW_GIFT_CELL;
  if (*x > SNOW_LENGTH - 6.f || snow_at_ramp(s, *x, 0.3f, 0.5f)) return false;
  float yc, d1, d2, lane = snow_lane(s, *x);
  snow_course(s, *x, &yc, &d1, &d2);
  for (int k = 0; k < 6; ++k) {
    float side = snow_rand(s.seed, i, 82) < 0.5f ? -1.f : 1.f, d = lane + (k & 1 ? -side : side) * (0.45f + 0.7f * snow_rand(s.seed, i, 83u + k));
    if (fabsf(d) > 1.9f) continue;
    *y = yc + d * sqrtf(1.f + d1 * d1);
    bool free = true;
    for (int c = (int)floorf(*x / SNOW_STONE_CELL) - 1, m = 0; m < 6 && free; ++m) {
      float sx, sy, r;
      if (snow_stone(s, c + m / 2, m & 1, &sx, &sy, &r)) free = (sx - *x) * (sx - *x) + (sy - *y) * (sy - *y) > (r + 0.24f) * (r + 0.24f);
    }
    if (free) return true;
  }
  return false;
}
