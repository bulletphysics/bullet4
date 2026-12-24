// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A world's state in memory: SD floats, trunk first, then 16 floats a lane.
#pragma once
#include "mimic_phys.h"
constexpr int SD = 88;
// [0] root pos, phase bin (int) | root quat wxyz | root vel (anchor, world), step (int) | root ang vel (body), motion loops (int)
// [16] abdomen quat | abdomen vel, episode counter (int) | lane k at 24 + 16 k: q1 | w1, th | q3 | w3, thd
struct Meta { int phase, step, loops, episode; };
FN void load_state(const float* s, int k, Trunk& t, Limb& l, Meta& m) {
  const float4* p = reinterpret_cast<const float4*>(s);
  const float4 a = p[0], b = p[1], c = p[2], d = p[3], e = p[4], f = p[5];
  const float4* q = p + 6 + 4 * k;
  const float4 g = q[0], h = q[1], i = q[2], j = q[3];
  t = {{a.x, a.y, a.z}, {b.x, b.y, b.z, b.w}, {c.x, c.y, c.z}, {d.x, d.y, d.z}, {e.x, e.y, e.z, e.w}, {f.x, f.y, f.z}};
  l = {{g.x, g.y, g.z, g.w}, {h.x, h.y, h.z}, h.w, j.w, {i.x, i.y, i.z, i.w}, {j.x, j.y, j.z}};
  m = {__float_as_int(a.w), __float_as_int(c.w), __float_as_int(d.w), __float_as_int(f.w)};
}
FN void store_state(float* s, int k, const Trunk& t, const Limb& l, const Meta& m) {
  float4* p = reinterpret_cast<float4*>(s);
  if (k == 0) { p[0] = {t.pos.x, t.pos.y, t.pos.z, __int_as_float(m.phase)}; p[1] = {t.q.w, t.q.x, t.q.y, t.q.z}; }
  if (k == 1) { p[2] = {t.v.x, t.v.y, t.v.z, __int_as_float(m.step)}; p[3] = {t.w.x, t.w.y, t.w.z, __int_as_float(m.loops)}; }
  if (k == 2) { p[4] = {t.qa.w, t.qa.x, t.qa.y, t.qa.z}; p[5] = {t.wa.x, t.wa.y, t.wa.z, __int_as_float(m.episode)}; }
  float4* q = p + 6 + 4 * k;
  q[0] = {l.q1.w, l.q1.x, l.q1.y, l.q1.z};
  q[1] = {l.w1.x, l.w1.y, l.w1.z, l.th};
  q[2] = {l.q3.w, l.q3.x, l.q3.y, l.q3.z};
  q[3] = {l.w3.x, l.w3.y, l.w3.z, l.thd};
}
