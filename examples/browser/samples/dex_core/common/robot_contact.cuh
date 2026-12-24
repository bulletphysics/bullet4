// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The two anchors in a slot coincide before integration. After integration,
// their tangential separation measures actual material motion, including
// both the finger and peg rotations. Weight by compressive normal impulse.
#ifdef __CUDACC__
D float warp_sum(float v) {
  for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
  return v;
}
__global__ void grip_motion(B b) {
  int i = blockIdx.x, lane = threadIdx.x;
  float w = 0, dist = 0;
  bool thumb = false;
  if (lane < 15 + PAD_SLOTS) {
    int k = lane < 15 ? lane + 1 : 3 * (lane - 14), s = lane < 15 ? k : 32 + lane - 15;
    thumb = k <= 3;
    w = b.imp[4 * s * b.N + i];
    if (w > 1.e-6f) {
      int id = lids[k], c = 12 * s;
      V a = b.pos(id, i) + rot(b.rotq(id, i), b.get(b.c, c + 4, i));
      V p = b.get(b.s, 33, i) + rot(b.quat(b.s, 29, i), b.get(b.c, c + 7, i));
      V n = b.get(b.c, c, i), delta = a - p;
      dist = len(delta - n * dot(n, delta));
    } else
      w = 0;
  }
  float f = warp_sum(w), travel = warp_sum(w * dist), t = warp_sum(thumb ? w : 0.f);
  if (!lane) {
    bool pinch = t > 1.e-6f && f - t > 1.e-6f;
    float slip = pinch ? 120.f * travel / f : 0;
    b.X(238, i) += slip;
    b.X(239, i) += float(pinch);
    b.X(240, i) = pinch ? slip : -1.f;  // diagnostic for this substep
  }
}
#else
__global__ void grip_motion(B b) {
  int i = blockIdx.x;
  float f = 0.f, travel = 0.f, t = 0.f;
  for (int lane = 0; lane < 15 + PAD_SLOTS; ++lane) {
    int k = lane < 15 ? lane + 1 : 3 * (lane - 14), s = lane < 15 ? k : 32 + lane - 15;
    bool thumb = k <= 3;
    float w = b.imp[4 * s * b.N + i];
    float dist = 0.f;
    if (w > 1.e-6f) {
      int id = lids[k], c = 12 * s;
      V a = b.pos(id, i) + rot(b.rotq(id, i), b.get(b.c, c + 4, i));
      V p = b.get(b.s, 33, i) + rot(b.quat(b.s, 29, i), b.get(b.c, c + 7, i));
      V n = b.get(b.c, c, i), delta = a - p;
      dist = len(delta - n * dot(n, delta));
    } else {
      w = 0.f;
    }
    f += w;
    travel += w * dist;
    if (thumb) t += w;
  }
  bool pinch = t > 1.e-6f && f - t > 1.e-6f;
  float slip = pinch ? 120.f * travel / f : 0.f;
  b.X(238, i) += slip;
  b.X(239, i) += float(pinch);
  b.X(240, i) = pinch ? slip : -1.f;
}
#endif

#ifdef ROBOT_CONTACT
D V contact_velocity(B b, int i, int k, V p) {
  V v = {};
  for (int j = 0; j < 7; j++) v = v + finger_jac(b, i, j, p) * b.S(36 + j, i);
  if (k > 0) v = v + finger_speed(b, i, (k - 1) / 3, (k - 1) % 3, p);
  return v;
}

// Capsule centrelines in the pinned Sharpa link frames (metres), including
// fixed elastomers. Same-digit neighbours share a hinge and are excluded.
struct Capsule {
  V p, d;
  float r;
};
D Capsule digit_segment(B b, int i, int index, int side) {
  int id = lids[index + 1], k = index % 3;
  V a = {}, z = {};
  float r;
  // Two parallel capsules cover the flattened joint housings while fitting
  // the 20.3 mm lateral pitch of the four straight fingers at reset.
  float sign = side ? 1.f : -1.f;
  if (index == 0 && !side) {
    a = {.022f, -.011f, .0104f};
    z = {.052f, -.011f, .0104f};
    r = .0218f;
  } else if (index == 0) {
    a = {.017f, -.014f, .009f};
    z = {.061f, -.009f, .0104f};
    r = .0165f;
  } else if (index == 1) {
    a = {.009f, 0, -.001f};
    z = {.039f, 0, -.001f};
    r = .0126f;
  } else if (index == 2) {
    a = {.002f, 0, 0};
    z = {.025f, -.0025f, 0};
    r = .0116f;
  } else if (k == 0) {
    a = {.013f, 0, sign * .0045f};
    z = {.051f, 0, sign * .0045f};
    r = .00975f;
  } else if (k == 1) {
    a = {0, sign * .004f, 0};
    z = {.0315f, sign * .004f, 0};
    r = .00925f;
  } else {
    a = {.002f, 0, 0};
    z = {.021f, -.002f, 0};
    r = .0097f;
  }
  Q q = b.rotq(id, i);
  return {b.pos(id, i) + rot(q, a), rot(q, z - a), r};
}

// Nearest points on two finite line segments, including parallel shafts.
D float separation(Capsule a, Capsule b, V& p, V& n) {
  V r = a.p - b.p;
  float aa = sq(a.d), bb = sq(b.d), ab = dot(a.d, b.d), ar = dot(a.d, r), br = dot(b.d, r);
  float det = aa * bb - ab * ab;
  float u = det > 1.e-6f * aa * bb ? clamp((ab * br - ar * bb) / det, 0, 1) : 0;
  float v = clamp((ab * u + br) / bb, 0, 1);
  u = clamp((ab * v - ar) / aa, 0, 1);
  V x = a.p + a.d * u, y = b.p + b.d * v;
  float l = len(x - y);
  n = l > 1.e-7f ? (x - y) * (1.f / l) : unit(r);
  p = x - n * (.5f * (l + a.r - b.r));
  return l - a.r - b.r;
}

struct FingerRow {
  V p, n;
  int a0, a1, b0, b1;
  float goal, impulse;
};

// The fifth metacarpal moves independently of the palm. Cover it up to the
// knuckle and apply its reactions to the pinky CMC joint alone.
D Capsule pinky_base(B b, int i, int part) {
  int id = jlinks[24];
  Q q = b.rotq(id, i);
  V a = {.002f + .0105f * part, .007f, -.045f};
  V d = {0, 0, part == 0 ? .033f : .039f};
#ifdef KNUCKLE_CONTACT
  if (part > 0) d.z += .005f;
  return {b.pos(id, i) + rot(q, a), rot(q, d), .0139f};
#else
  return {b.pos(id, i) + rot(q, a), rot(q, d), .0128f};
#endif
}

// One warp/world. 10 digit pairs x 3 phalanges x 3 opposing segments.
// Project unilateral normal constraints in the hand's 22 joint coordinates.
// Use a diagonal approximation of the implicit drive + rotor inertia. Arm
// velocities cancel at the common contact point. The TDS step integrates
// before velocity relaxation, so constrain its position increment directly
// and apply the same impulse increment to the relaxed velocity.
template<bool split=false>
__global__ void solve_fingers(B b) {
  int i = blockIdx.x;
#ifdef __CUDACC__
  int lane = threadIdx.x, j = lane + 7;
  __shared__ Capsule caps[37];
  __shared__ FingerRow rows[30];
  if (lane < 30) caps[lane] = digit_segment(b, i, lane % 15, lane / 15);
  if (lane < 3) caps[30 + lane] = pinky_base(b, i, lane);
#ifdef KNUCKLE_CONTACT
  if (lane < 4) {
    int f = lane + 1, joint = first_joint(f) + (f == 4);
    V axis = joint_axis(b, joint, i);
    caps[33 + lane] = {b.pos(jlinks[joint], i) - axis * .0025f, axis * .005f, .0115f};
  }
#endif
  __syncwarp();
  float gap = 1.f;
  if (lane < 30) {
    int pair = lane / 3, seg = lane % 3;
    int a = pair < 4 ? 0 : pair < 7 ? 1 : pair < 9 ? 2 : 3;
    int c = pair + 1 - (a * (7 - a)) / 2;
    FingerRow row = {};
    for (int m = 0; m < (c == 4 ? 6 : 3); m++)
      for (int side = 0; side < (m >= 3 ? 2 : 4); side++) {
        V p, n;
        int dst = m >= 3 ? 30 + m - 3 : 3 * c + m + 15 * (side >> 1);
        float s = separation(caps[3 * a + seg + 15 * (side & 1)], caps[dst], p, n);
        if (s < gap) {
          gap = s;
          row.p = p;
          row.n = n;
          row.a0 = first_joint(a);
          row.a1 = end_joint(a, seg);
          row.b0 = first_joint(c);
          row.b1 = m >= 3 ? 25 : end_joint(c, m);
        }
      }
#ifdef KNUCKLE_CONTACT
    if (a == 0) {
      for (int side = 0; side < 2; side++) {
        V p, n;
        float s = separation(caps[seg + 15 * side], caps[32 + c], p, n);
        if (s < gap) {
          gap = s;
          row.p = p;
          row.n = n;
          row.a0 = first_joint(0);
          row.a1 = end_joint(0, seg);
          row.b0 = first_joint(c);
          row.b1 = row.b0 + 1 + (c == 4);
        }
      }
    }
#endif
    float depth = .00055f - gap;
    row.goal = fminf(.5f, depth * (depth > 0 ? 100.f : 120.f));
    rows[lane] = row;
  }
  unsigned active = __ballot_sync(0xffffffff, gap < .006f);
  if(split && !__any_sync(0xffffffff,gap<.00020f))return;
  float deep = -gap;
  for (int d = 16; d; d >>= 1) deep = fmaxf(deep, __shfl_down_sync(0xffffffff, deep, d));
  if (!lane) b.X(237, i) = fmaxf(b.X(237, i), deep);
  if (!active) return;
  V axis = {}, origin = {};
  float inv = 0, v = 0, lo = 0, hi = 0;
  if (j < 29) {
    axis = joint_axis(b, j, i);
    origin = b.pos(jlinks[j], i);
    inv = 1.f / (.00001f + rotor[j] + b.params[(4 + j) * b.N + i] +
                 (b.U(58 + j, i) + b.U(29 + j, i) / 120.f) / 120.f);
    if(!split)v = 120.f * (b.next[j * b.N + i] - b.S(j, i));
    lo = fminf(v, 120.f * (lower[j] - b.S(j, i)));
    hi = fmaxf(v, 120.f * (upper[j] - b.S(j, i)));
  }
  float before = v;
  __syncwarp();
  for (int pass = 0; pass < 8; pass++) {
    for (unsigned mask = active; mask; mask &= mask - 1) {
      int k = __ffs(mask) - 1;
      FingerRow& r = rows[k];
      float sign = float(j >= r.a0 && j < r.a1) - float(j >= r.b0 && j < r.b1);
      float g = sign * dot(cross(axis, r.p - origin), r.n);
      float speed = warp_sum(g * v), eff = warp_sum(g * g * inv);
      float impulse = 0;
      if (lane == 0 && eff > 1.e-6f) {
        impulse = clamp((r.goal - speed) / eff, -r.impulse, 3.f - r.impulse);
        r.impulse += impulse;
      }
      v = clamp(v + inv * g * __shfl_sync(0xffffffff, impulse, 0), lo, hi);
    }
  }
  if (j < 29 && v != before) {
    if(split){
      float q=b.S(j,i);
      b.S(j,i)=clamp(q+clamp(v/120.f,-.035f,.035f),fminf(q,lower[j]),fmaxf(q,upper[j]));
      return;
    }
    float change = clamp(v - before, -24.f, 24.f);
    float q = b.next[j * b.N + i];
    float q1 = clamp(q + change / 120.f, fminf(q, lower[j]), fmaxf(q, upper[j]));
    b.next[j * b.N + i] = q1;
    b.next[(36 + j) * b.N + i] += 120.f * (q1 - q);
  }
#else
  Capsule caps[37];
  FingerRow rows[30];
  for (int lane = 0; lane < 30; ++lane) caps[lane] = digit_segment(b, i, lane % 15, lane / 15);
  for (int lane = 0; lane < 3; ++lane) caps[30 + lane] = pinky_base(b, i, lane);
#ifdef KNUCKLE_CONTACT
  for (int lane = 0; lane < 4; ++lane) {
    int f = lane + 1, joint = first_joint(f) + (f == 4);
    V axis = joint_axis(b, joint, i);
    caps[33 + lane] = {b.pos(jlinks[joint], i) - axis * .0025f, axis * .005f, .0115f};
  }
#endif
  unsigned active = 0u;
  bool anyTight = false;
  float deep = -1.f;
  for (int lane = 0; lane < 30; ++lane) {
    float gap = 1.f;
    int pair = lane / 3, seg = lane % 3;
    int a = pair < 4 ? 0 : pair < 7 ? 1 : pair < 9 ? 2 : 3;
    int c = pair + 1 - (a * (7 - a)) / 2;
    FingerRow row = {};
    for (int m = 0; m < (c == 4 ? 6 : 3); m++)
      for (int side = 0; side < (m >= 3 ? 2 : 4); side++) {
        V p, n;
        int dst = m >= 3 ? 30 + m - 3 : 3 * c + m + 15 * (side >> 1);
        float s = separation(caps[3 * a + seg + 15 * (side & 1)], caps[dst], p, n);
        if (s < gap) {
          gap = s;
          row.p = p;
          row.n = n;
          row.a0 = first_joint(a);
          row.a1 = end_joint(a, seg);
          row.b0 = first_joint(c);
          row.b1 = m >= 3 ? 25 : end_joint(c, m);
        }
      }
#ifdef KNUCKLE_CONTACT
    if (a == 0) {
      for (int side = 0; side < 2; side++) {
        V p, n;
        float s = separation(caps[seg + 15 * side], caps[32 + c], p, n);
        if (s < gap) {
          gap = s;
          row.p = p;
          row.n = n;
          row.a0 = first_joint(0);
          row.a1 = end_joint(0, seg);
          row.b0 = first_joint(c);
          row.b1 = row.b0 + 1 + (c == 4);
        }
      }
    }
#endif
    float depth = .00055f - gap;
    row.goal = fminf(.5f, depth * (depth > 0 ? 100.f : 120.f));
    rows[lane] = row;
    if (gap < .006f) active |= (1u << lane);
    if (gap < .00020f) anyTight = true;
    deep = fmaxf(deep, -gap);
  }
  if (split && !anyTight) return;
  b.X(237, i) = fmaxf(b.X(237, i), deep);
  if (!active) return;
  V axis[22], origin[22];
  float inv[22], v[22], before[22], lo[22], hi[22];
  for (int lane = 0; lane < 22; ++lane) {
    int j = lane + 7;
    axis[lane] = joint_axis(b, j, i);
    origin[lane] = b.pos(jlinks[j], i);
    inv[lane] = 1.f / (.00001f + rotor[j] + b.params[(4 + j) * b.N + i] +
                       (b.U(58 + j, i) + b.U(29 + j, i) / 120.f) / 120.f);
    v[lane] = split ? 0.f : (120.f * (b.next[j * b.N + i] - b.S(j, i)));
    before[lane] = v[lane];
    lo[lane] = fminf(v[lane], 120.f * (lower[j] - b.S(j, i)));
    hi[lane] = fmaxf(v[lane], 120.f * (upper[j] - b.S(j, i)));
  }
  for (int pass = 0; pass < 8; ++pass) {
    for (unsigned mask = active; mask; mask &= mask - 1) {
      int k = __ffs(mask) - 1;
      FingerRow& r = rows[k];
      float g[22], speed = 0.f, eff = 0.f;
      for (int lane = 0; lane < 22; ++lane) {
        int j = lane + 7;
        float sign = float(j >= r.a0 && j < r.a1) - float(j >= r.b0 && j < r.b1);
        g[lane] = sign * dot(cross(axis[lane], r.p - origin[lane]), r.n);
        speed += g[lane] * v[lane];
        eff += g[lane] * g[lane] * inv[lane];
      }
      float impulse = 0.f;
      if (eff > 1.e-6f) {
        impulse = clamp((r.goal - speed) / eff, -r.impulse, 3.f - r.impulse);
        r.impulse += impulse;
      }
      for (int lane = 0; lane < 22; ++lane) {
        v[lane] = clamp(v[lane] + inv[lane] * g[lane] * impulse, lo[lane], hi[lane]);
      }
    }
  }
  for (int lane = 0; lane < 22; ++lane) {
    if (v[lane] == before[lane]) continue;
    int j = lane + 7;
    if (split) {
      float q = b.S(j, i);
      b.S(j, i) = clamp(q + clamp(v[lane] / 120.f, -.035f, .035f), fminf(q, lower[j]), fmaxf(q, upper[j]));
    } else {
      float change = clamp(v[lane] - before[lane], -24.f, 24.f);
      float q = b.next[j * b.N + i];
      float q1 = clamp(q + change / 120.f, fminf(q, lower[j]), fmaxf(q, upper[j]));
      b.next[j * b.N + i] = q1;
      b.next[(36 + j) * b.N + i] += 120.f * (q1 - q);
    }
  }
#endif
}
#endif

#ifdef ROBOT_CONTACT
// Signed distance to a finite axis-aligned box, including its edges and sides.
D float fixture_box(V x, V h, V& normal) {
  V d = {fabsf(x.x) - h.x, fabsf(x.y) - h.y, fabsf(x.z) - h.z};
  normal = {copysignf(fmaxf(d.x, 0.f), x.x), copysignf(fmaxf(d.y, 0.f), x.y),
            copysignf(fmaxf(d.z, 0.f), x.z)};
  float gap = len(normal);
  if (gap > 1.e-8f) {
    normal = normal * (1.f / gap);
    return gap;
  }
  gap = fmaxf(d.x, fmaxf(d.y, d.z));
  normal = gap == d.z   ? V{0, 0, copysignf(1.f, x.z)}
           : gap == d.y ? V{0, copysignf(1.f, x.y), 0}
                        : V{copysignf(1.f, x.x), 0, 0};
  return gap;
}

// One TDS static slot per moving arm link, including both fixed wrist attachments.
// The arm cannot enter the small board openings. Fingers retain the board SDF.
__global__ void arm_environment(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
  if (i >= b.N) return;
  int id = arm_lids[k], s = 32 + PAD_SLOTS + k;
  V p = b.pos(id, i), board = board_location(b, i);
  Q q = b.rotq(id, i);
  float co = b.X(5, i), si = b.X(6, i), hz = .5f * (b.X(2, i) + .037f);
  V center = {b.X(3, i), b.X(4, i), b.X(2, i) - hz};
  float gap = 1;
  V n = {0, 0, 1}, where = {};
  for (int j = 0; j < ARM_SAMPLES; j++) {
    const float* ball = arm_balls + 4 * (k * ARM_SAMPLES + j);
    V v = p + rot(q, read3(ball)), delta = v - center;
    if (delta.z - hz - ball[3] > .115f) continue;
    V nv;
    float dg = fixture_box({co * delta.x + si * delta.y, co * delta.y - si * delta.x, delta.z},
                           {.3675f, .61f, hz}, nv) -
               ball[3];
    if (dg < gap) {
      gap = dg;
      n = {co * nv.x - si * nv.y, si * nv.x + co * nv.y, nv.z};
      where = v - n * ball[3];
    }
    dg = fixture_box(v - board, {.115f, .115f, .025f}, nv) - ball[3];
    if (dg < gap) {
      gap = dg;
      n = nv;
      where = v - n * ball[3];
    }
  }
  // A small allowance protects covers and absorbs soft-contact compliance.
#ifdef CPLUS
  constexpr float skin = .008f;
#else
  constexpr float skin = .004f;
#endif
  where = where - n * skin;
  slot(b, i, s, n, rot(conjq(q), where - p), where, gap - skin);
  b.c[(12 * s + 3) * b.N + i] = .55f;
  b.X(228 + k, i) = fminf(b.X(228 + k, i), gap);
}

#endif
