// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FMB peg93 / board571. Positions use the board's fixed 180 degree world yaw.
// The grid represents all through-holes, with a 0.25 mm sample spacing.
// extra[76:79] = board origin, 79 = phase, 80 = minimum keypoint error,
// 81 = dwell, 82 = first seat, 83 = phase time, 84:106 = grasp reference.
D V board_location(B b, int i) { return b.get(b.x, 76, i); }
D V seat(B b, int i) { return board_location(b, i) + V{.07268f, -.07098f, .05f}; }
D Q upright() { return {0, 1, 0, 0}; }
D void reset_peg(B b, int i, RNG& r) {
  float a = b.level(), j = b.jitter >= 0 ? b.jitter : .005f + .020f * a;
  b.X(2, i) = .23f + j * r.noise();
  b.X(3, i) = .585f;
  b.X(4, i) = 0;
  b.X(5, i) = 1;
  b.X(6, i) = 0;
  b.X(7, i) = 1 - .2f * a * r.next();
  b.X(76, i) = .60f + j * r.noise();
  b.X(77, i) = -.2f + j * r.noise();
  b.X(78, i) = b.X(2, i) + .025f;
  for (int k = 79; k < 112; k++) b.X(k, i) = 0;
  b.X(80, i) = 2;
  for (int k = 0; k < 4; k++) b.S(29 + k, i) = float(k == 1);
  b.S(33, i) = .55f + j * r.noise();
  b.S(34, i) = .1f + j * r.noise();
  b.S(35, i) = b.X(2, i) + .10f;
}

// Signed distance to the extruded board outline. Normals point into free space.
D float board_distance(B b, V u, V& n) {
  float dx = fabsf(u.x) - .115f, dy = fabsf(u.y) - .115f;
  float d = fmaxf(dx, dy);
  V lateral = dx > dy ? V{copysignf(1.f, u.x), 0, 0} : V{0, copysignf(1.f, u.y), 0};
  if (d < .011f) {
    float x = 512 - 4000 * u.x, y = 512 - 4000 * u.y;
    int k = int(x), j = int(y);
    const float* f = b.models + STRIDE + j * 1025 + k;
    float a = x - k, c = y - j, lo = f[0] + a * (f[1] - f[0]), hi = f[1025] + a * (f[1026] - f[1025]);
    d = lo + c * (hi - lo);
    V grad = {(1 - c) * (f[0] - f[1]) + c * (f[1025] - f[1026]), lo - hi, 0};
    if (sq(grad) > 1e-14f) lateral = unit(grad);
  }
  float z = fabsf(u.z) - .025f;
  V up = {0, 0, copysignf(1.f, u.z)};
#ifdef PEG_FINE_CONTACT
  // Board571 has a 2 mm top fillet at the outer perimeter only. The through
  // holes have identical upper and lower outlines. Keep their edges sharp.
  if (fmaxf(fabsf(u.x), fabsf(u.y)) > .110f && u.z > .023f && d > -.002f) {
    V r = lateral * (d + .002f) + up * (z + .002f);
    n = unit(r);
    return len(r) - .002f;
  }
#endif
  if (d > 0 && z > 0) {
    V r = lateral * d + up * z;
    n = unit(r);
    return len(r);
  }
  n = d > z ? lateral : up;
  return fmaxf(d, z);
}
D void peg_board(B b, int i, int k, V p, Q q) {
  const int N = b.N;
  float *c = b.c + (BOARD_C + 12 * k) * N + i, *imp = b.imp + (BOARD_I + 4 * k) * N + i;
  V rel = p - board_location(b, i), normal = {0, 0, 1}, local = {};
  float gap = 1;
#ifdef PEG_SPECULATIVE
  V linear=b.get(b.s,68,i), omega=b.get(b.s,65,i);
  float reach=fminf(.040f,.003f+(len(linear)+.08f*len(omega))/120.f);
  float closest=1;
#else
  constexpr float reach=.006f;
#endif
  if (fabsf(rel.x) < .21f+reach && fabsf(rel.y) < .21f+reach && fabsf(rel.z) < .12f+reach) {
    for (int j = 0; j < 48; j++) {
      V a = read3(board_probes + 3 * (48 * k + j)), x = rel + rot(q, a), g;
      if (fabsf(x.z) > .025f+reach || fabsf(x.x) > .115f+reach || fabsf(x.y) > .115f+reach) continue;
      float d = board_distance(b, x, g);
#ifdef PEG_FINE_CONTACT
      // A tangent to the rim above a hole can block a straight, clear
      // descent. Outside the top face, d times the horizontal normal length
      // is the in-plane clearance. Skip the tangent only if the entire
      // lateral step fits, leaving one board-grid cell of margin.
      if (x.z > .025f && g.z > 0 && d > 0 && fmaxf(fabsf(x.x),fabsf(x.y)) < .110f) {
        float lateral = d * sqrtf(g.x*g.x + g.y*g.y);
        if (lateral > .00025f) {
          V v = b.get(b.s,68,i) + cross(b.get(b.s,65,i), x-rel);
          float travel = sqrtf(v.x*v.x + v.y*v.y) / 120.f;
          if (lateral > travel + .00025f) continue;
        }
      }
#endif
#ifdef PEG_SPECULATIVE
      // Rank by the gap at the end of this step, including tip rotation.
      // Pass the *current* distance to the solver so it only spends it once.
      float travel = fminf(0.f,dot(g,linear+cross(omega,x-rel)))/120.f;
      float predicted=d+travel;
      if(predicted<.003f && predicted<closest) {
        closest=predicted;
#else
      if (d < gap) {
#endif
        gap = d;
        local = a;
        normal = g;
      }
    }
  }
#ifdef PEG_SPECULATIVE
  bool active=gap<reach;
  gap -= .0001f;
  gap += 3.f*fminf(0.f,gap);
#else
  bool active = gap < .003f;
#endif
  if (!active || dot(normal, b.get(c, 0, 0)) < .97f || sq(local - b.get(c, 4, 0)) > 9e-6f)
    for (int j = 0; j < 4; j++) imp[j * N] = 0;
  V w = p + rot(q, local);
  c[0] = normal.x;
  c[N] = normal.y;
  c[2 * N] = normal.z;
#ifdef FULL_DR
  V m = (material(b, i, 16) + V{1, 1, 0}) * .5f;
  V velocity = b.get(b.s, 68, i) + cross(b.get(b.s, 65, i), w - p);
  c[3 * N] = contact_mu(m, velocity, normal);
  gap = impact(gap, m, velocity, normal, c[11 * N] == 0);
#else
  c[3 * N] = .45f;
#endif
  c[4 * N] = local.x;
  c[5 * N] = local.y;
  c[6 * N] = local.z;
  c[7 * N] = w.x;
  c[8 * N] = w.y;
  c[9 * N] = w.z;
  c[10 * N] = active ? gap : 1;
  c[11 * N] = float(active);
}
D V bounded(V x, float maxlen) { return x * fminf(1.f, maxlen * rsqrtf(fmaxf(sq(x), 1.e-16f))); }

// Residual Cartesian servo after pickup. Only reference targets are affected.
// A slipping peg is free to fall. There is no constraint between hand and peg.
D void carry(B b, int i, V& e, V& w, float* act) {
  if (!b.X(79, i)) return;
#ifdef RELEASE
  if (b.X(79, i) == 3) {
    e = {0, 0, clamp(b.X(106, i) - b.pos(PALM, i).z, 0, .028f)};
    if (b.X(83, i) < 24) e.z = 0;
    w = {0, 0, 0};
    return;
  }
#endif
  V p = b.get(b.s, 33, i), v = b.get(b.s, 68, i), dest = seat(b, i);
  bool descend = b.X(79, i) > 1;
  float gain = descend ? .005f : .025f;
  V error = dest - p;
  error.z += descend ? -.0005f : .106f;
  V correction = V{act[0], act[1], act[2]} * gain;
#ifdef FINE_ALIGNMENT
  if (descend) {
    // Slow the final approach while the free end is above the lip.
    // Position corrections track the shaft at the plane of entry.
    V tip = rot(b.quat(b.s, 29, i), {0, 0, .075f});
    float above = p.z - dest.z;
    float lateral = hypotf(error.x - tip.x, error.y - tip.y);
    if (above > .052f && (lateral > .0025f || fabsf(b.S(30, i)) < .9994f)) error.z += .062f;
    error.x -= .55f * tip.x + .00003f;
    error.y -= .55f * tip.y + .00040f;
    error.z = clamp(error.z, -.013f, .02f);
    correction = {.0008f * act[0], .0008f * act[1], .001f * act[2]};
    gain = .002f;
  }
#endif
  e = bounded(error + correction - v * .075f, descend ? .04f : .075f);
  Q dq = mul(upright(), conjq(b.quat(b.s, 29, i)));
  w = bounded(xyz(dq) * (dq.w >= 0 ? .5f : -.5f) - b.get(b.s, 65, i) * .012f +
                  V{act[3], act[4], act[5]} * (gain * .4f),
              .07f);
}

D float keypoint_error(V delta, Q q) {
  float err = 0;
  for (int k = 0; k < 8; k++) {
    V pt = {k & 1 ? .05f : -.05f, k & 2 ? .03f : -.03f, k & 4 ? .20f : -.20f};
    err += len(delta + rot(q, pt) - rot(upright(), pt));
  }
  return err * .125f;
}

D bool seated(B b, int i, V delta, Q q) {
  // Both prong centers must reach their own apertures at the top and
  // bottom of the board. A part lying on the surface cannot pass.
  if (fabsf(delta.z) > .004f || fabsf(q.y) < .999f) return false;
  for (int j = 0; j < 4; j++) {
    V a = {j & 1 ? .0165f : -.0165f, 0, j & 2 ? .075f : .025f};
    V d = delta + rot(q, a) - rot(upright(), a) + V{.00003f, .00040f, 0};
    if (d.x * d.x + d.y * d.y > .002f * .002f) return false;
  }
  return true;
}

D void score_peg(B b, int i, V p, float near) {
  int n = b.N;
  float* l = b.logs + i;
  V error = p - seat(b, i);
  Q q = b.quat(b.s, 29, i);
  float height = p.z - b.X(2, i), a = b.level();
  float angle = 1 - q.y * q.y;
  float kp_err = keypoint_error(error, q);
  float gap = hypotf(error.x, error.y);
  float grasp = 0;
  V center = p + rot(q, {0, 0, -.04f});
  for (int j = 0; j < 15; j++) grasp = fmaxf(grasp, len(b.pos(point_ids[j], i) - center));
  if (b.X(79, i) == 0 && height > .155f && near < .012f) {
    b.X(79, i) = 1;
    l[14 * n] += 1;
    for (int j = 0; j < 22; j++) b.X(84 + j, i) = b.U(7 + j, i);
  }
  if (b.X(79, i) == 1 && gap < .018f && angle < .012f && error.z > .055f) {
    b.X(79, i) = 2;
    b.X(83, i) = 0;
    l[15 * n] += 1;
  }
  b.X(83, i)++;
  b.X(80, i) = fminf(b.X(80, i), kp_err);
  bool hit = kp_err < .030f - .01f * a;
  bool inserted = b.X(79, i) > 0 && seated(b, i, error, q);
#ifdef RELEASE
  if (inserted && b.X(79, i) == 2) {
    b.X(79, i) = 3;
    b.X(83, i) = 0;
    b.X(106, i) = b.pos(PALM, i).z + .14f;
  }
#endif
  if (inserted && !b.X(82, i)) {
    l[16 * n] += 1;
    b.X(82, i) = 1;
  }
  b.X(8, i) = hit ? b.X(8, i) + 1 : 0;
  b.X(81, i) = inserted ? b.X(81, i) + 1 : 0;
  b.X(63, i) = inserted;
  bool success = b.X(81, i) >= 120;
  float reach = expf(-10 * grasp);
  float target = 5 * expf(-15 * kp_err);
  float shaping = b.X(79, i) == 0 ? 3 * clamp((height - .075f) * 12.5f, 0, 1)
                                  : 2 * expf(-4 * angle - 4 * gap) + 2 * expf(-80 * gap - 40 * angle) +
                                        float(inserted) * 3;
  if (b.X(79, i) > 0 && near > .04f && !inserted) shaping = 0;
#ifdef RELEASE
  // Give the agent credit for the remainder of the episode on success.
  // An early terminal transition otherwise discards its discounted reward.
  if (success) shaping += 600;
  if (success && near > .025f) {
    bool clear = true;
    for (int k = 0; k < 16; k++) clear &= b.c[(12 * k + 11) * n + i] == 0;
    l[19 * n] += clear;
  }
#endif
  float total = target + reach + shaping;
  bool bad = !isfinite(total);
  for (int j = 0; j < 71; j++) bad |= !isfinite(b.S(j, i));
  bool oob = p.z < .15f || p.x < .085733445f || p.x > 1.08426655f || fabsf(p.y) > .7197085f;
  b.X(1, i)++;
  bool lost = !inserted && b.X(79, i) > 0 && height < .14f && gap > .06f && near > .055f;
  b.timeout[i] = !bad && !oob && !lost && !success && b.X(1, i) >= b.limit - 1;
  b.done[i] = bad || oob || lost || success || b.timeout[i];
  b.rew[i] = bad ? 0 : .01f * total;
  l[0] += total;
  l[n] += target;
  l[2 * n] += shaping;
  l[3 * n] += reach;
  l[5 * n] += hit;
  l[6 * n] += float(b.X(8, i) == 120);
  l[7 * n] += float(oob || lost);
  l[8 * n] += b.timeout[i];
  l[9 * n] += bad;
  l[10 * n] += kp_err;
  l[11 * n] = fmaxf(l[11 * n], p.z);
  l[12 * n] += float(near < .015f);
  l[17 * n] += success;
  l[18 * n] += lost;
}
