// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "dex_cpu_shim.h"
#endif
#define build_grid dex_rand_build_grid
namespace dex_rand_ns {
// Rizon-Sharpa lift and insertion. The solver and this task share structure-of-arrays storage.
#include "geometry.cuh"
struct B {
  float *s, *u, *c, *imp, *params, *links, *obs, *rew;
  unsigned char *done, *timeout;
  float *act, *x, *logs, *adr, *models, *grids, *next, *warm;
  int N, num, seed, limit;
  float jitter;
  float *teacher, *labels;
  const unsigned char* textures;
  D int obj(int i) const { return i % num; }
  D float* model(int i) const { return models + STRIDE * obj(i); }
  D Shape shape(int i) const { return {grids + CELLS * obj(i), model(i)[4]}; }
  D float& X(int k, int i) const { return x[k * N + i]; }
  D float& S(int k, int i) const { return s[k * N + i]; }
  D float& U(int k, int i) const { return u[k * N + i]; }
  D V get(const float* a, int k, int i) const {
    a += k * N + i;
    return {a[0], a[N], a[2 * N]};
  }
  D Q quat(const float* a, int k, int i) const {
    a += k * N + i;
    return {a[0], a[N], a[2 * N], a[3 * N]};
  }
  D V pos(int l, int i) const { return get(links, 7 * l, i); }
  D Q rotq(int l, int i) const { return quat(links, 7 * l + 3, i); }
  D float level() const { return adr[0] * .02f; }
};
struct RNG {
  unsigned v;
  D float next() {
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    return float(v >> 8) * (1.f / 16777216.f);
  }
  D float noise() { return 2 * next() - 1; }
};
D RNG rng(B b, int i) { return {__float_as_uint(b.X(0, i))}; }
D void save(B b, int i, RNG r) { b.X(0, i) = __uint_as_float(r.v); }
D bool on_table(B b, int i, V p) {
  float dx = p.x - b.X(3, i), dy = p.y - b.X(4, i), c = b.X(5, i), s = b.X(6, i);
  return fabsf(dx * c + dy * s) <= .3675f && fabsf(dy * c - dx * s) <= .61f;
}
#ifdef FULL_DR
// The soft-slot ABI has one friction value and one signed separation.
// Approximate stick/slip with a continuous transition and apply Newton's
// normal rebound only to impacts on approach. Surface speeds are in m/s.
D V material(B b, int i, int k) { return b.get(b.x, 104 + 3 * k, i); }
D float contact_mu(V mat, V v, V n) {
  float slip2 = fmaxf(0.f, sq(v) - dot(v, n) * dot(v, n));
  return mat.y + (mat.x - mat.y) / (1.f + 1600.f * slip2);
}
D float impact(float gap, V mat, V v, V n, bool first) {
  float speed = dot(v, n);
  return first && speed < -.2f && gap < .003f ? gap + mat.z * fmaxf(speed, -1.f) / 120 : gap;
}
#endif
#ifdef PEG_FINE_CONTACT
constexpr int PAD_SLOTS = 5;
#else
constexpr int PAD_SLOTS = 0;
#endif
constexpr int TABLE_C = 384 + 12 * (PAD_SLOTS + ARM_SLOTS);
constexpr int TABLE_I = 128 + 4 * (PAD_SLOTS + ARM_SLOTS);
#ifdef FMB
constexpr int BOARD_C = TABLE_C + 36, BOARD_I = TABLE_I + 7;
#include "insertion.cuh"
#ifdef PEG_DAT
#include "peg_dat.cuh"
#endif
constexpr int IMPULSES = BOARD_I + 32, COLLISION_ROWS = 25;
#else
constexpr int IMPULSES = 135, COLLISION_ROWS = 17;
#endif
#ifdef ADEPT
#include "adept.cuh"
#endif
// x rows: RNG, age, tabletop height, xy, cos/sin yaw, friction, dwell,
// per-episode q bias [9,38), object bias [38,45), previous FK [45,63),
// goal flag, disturbance [64,70).
__global__ void reset(B b, bool init) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b.N || (!init && !b.done[i])) return;
  float a = b.level();
  RNG r = init ? RNG{(unsigned(i + 1) * 2654435761u ^ unsigned(b.seed) * 2246822519u) | 1u} : rng(b, i);
  for (int j = 0; j < 4; j++) r.next();
#ifdef ADEPT
  adept_reset(b, i, r, init);
  save(b, i, r);
  return;
#endif
  b.X(1, i) = 0;
  b.X(2, i) = .23f + .05f * r.noise();
  b.X(3, i) = .585f + .05f * r.noise();
  b.X(4, i) = .05f * r.noise();
  sincosf(.08726646f * r.noise(), &b.X(6, i), &b.X(5, i));
  b.X(7, i) = 1 - .7f * a * r.next();
  b.X(8, i) = 0;
  for (int j = 0; j < 29; j++) {
    float q = clamp(home_q[j] + .35f * a * r.noise(), lower[j], upper[j]);
    b.S(j, i) = q;
    b.S(36 + j, i) = a * r.noise();
    b.X(9 + j, i) = .08f * a * r.noise();
    b.U(j, i) = q;
    b.U(29 + j, i) = kp[j] * (1 + a * (1.5f * r.next() - .5f));
    b.U(58 + j, i) = kd[j] * (1 + a * (1.5f * r.next() - .5f));
    b.act[32 * i + j] = 0;
  }
  for (int j = 0; j < 7; j++) b.X(38 + j, i) = (j < 3 ? .02f : .08f) * a * r.noise();
  Q q = axis(unit({r.noise(), r.noise(), r.noise()}), a * 3.14159265f * r.noise());
  b.S(29, i) = q.x;
  b.S(30, i) = q.y;
  b.S(31, i) = q.z;
  b.S(32, i) = q.w;
  b.S(33, i) = .65f + .2f * a * r.noise();
  b.S(34, i) = .25f * a * r.noise();
  b.S(35, i) = b.X(2, i) + .1f;
  for (int j = 0; j < 6; j++) b.S(65 + j, i) = 0;
#ifdef FMB
  reset_peg(b, i, r);
#endif
  float mass_scale = 1 + a * (2.5f * r.next() - .5f);
  for (int j = 0; j < 4; j++) b.params[j * b.N + i] = mass_scale * b.model(i)[j];
  for (int j = 0; j < IMPULSES; j++) b.imp[j * b.N + i] = 0;
  save(b, i, r);
}

D V basis(int j) { return j == 0 ? V{1, 0, 0} : j == 1 ? V{0, 1, 0} : V{0, 0, 1}; }
D V joint_axis(B b, int j, int i) { return rot(b.rotq(jlinks[j], i), basis(j < 7 && (j & 1) ? 1 : 2)); }
#include "finger_contact.cuh"
#ifdef PEG_DAT
#include "peg_pads.cuh"
#endif
D float component(V v, int j) { return j == 0 ? v.x : j == 1 ? v.y : v.z; }

#ifdef ADEPT
#include "adept_observe.cuh"
#endif
// 6 x 7 geometric Jacobian with damped least squares. A bounded reference
// integrates joint velocities at 60 Hz. The baked implicit drives track it.
__global__ void command(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b.N) return;
  float* act = b.act + 32 * i;
#ifdef ADEPT
  adept_command(b, i, act);
  return;
#endif

  float a = b.level();
  for (int j = 0; j < 29; j++) act[j] = clamp(act[j], -1, 1);
  V p = b.pos(PALM, i);
  V target = {.475f + .375f * act[0], .01f + .41f * act[1], .575f + .425f * act[2]};
  Q goal = mul(axis(basis(2), 1.0437069f + .78539816f * act[3]),
               mul(axis(basis(1), -.16057029f + .78539816f * act[4]),
                   axis(basis(0), -3.0455995f + .78539816f * act[5])));
  Q dq = mul(goal, conjq(b.rotq(PALM, i)));
  V e = target - p, w = xyz(dq) * (dq.w >= 0 ? .5f : -.5f);
#ifdef FMB
  carry(b, i, e, w, act);
#endif
  float J[7][6], L[6][6], d[6] = {e.x, e.y, e.z, w.x, w.y, w.z};
#pragma unroll
  for (int j = 0; j < 7; j++) {
    V ax = joint_axis(b, j, i);
    V dp = cross(ax, p - b.pos(j + 1, i));
#pragma unroll
    for (int k = 0; k < 3; k++) {
      J[j][k] = component(dp, k);
      J[j][k + 3] = .25f * component(ax, k);
    }
  }
#pragma unroll
  for (int k = 0; k < 6; k++) {
#pragma unroll
    for (int l = 0; l <= k; l++) {
      float s = k == l ? .0064f : 0.f;
#pragma unroll
      for (int j = 0; j < 7; j++) s += J[j][k] * J[j][l];
#pragma unroll
      for (int j = 0; j < l; j++) s -= L[k][j] * L[l][j];
      L[k][l] = k == l ? rsqrtf(fmaxf(1e-8f, s)) : s * L[l][l];
      if (l < k) d[k] -= L[k][l] * d[l];
    }
    d[k] *= L[k][k];
  }
#pragma unroll
  for (int k = 5; k >= 0; k--) {
#pragma unroll
    for (int l = k + 1; l < 6; l++) d[k] -= L[l][k] * d[l];
    d[k] *= L[k][k];
  }
#pragma unroll
  for (int j = 0; j < 7; j++) {
    float delta = 0;
#pragma unroll
    for (int k = 0; k < 6; k++) delta += J[j][k] * d[k];
    float q = b.S(j, i), v = velocity[j] * (1 - .5f * a) / 60.f;
    float ref = b.U(j, i) + clamp(.105f * delta, -v, v);
    b.U(j, i) = clamp(clamp(ref, q - .25f, q + .25f), lower[j], upper[j]);
  }
  for (int j = 7; j < 29; j++) {
    float ref = home_q[j] + .26f * act[6 + j - 7] + .5f * (act[28] + 1) * curl[j - 7];
#ifdef FMB
    if (b.X(79, i) > 0) ref = b.X(84 + j - 7, i) + .018f * act[j - 1] + .018f * act[28] * curl[j - 7];
#endif
#ifdef RELEASE
    if (b.X(79, i) == 3) {
      float t = clamp(b.X(83, i) / 14.f, 0, 1);
      ref = b.X(84 + j - 7, i) * (1 - t) + home_q[j] * t;
    }
#endif
    float v = velocity[j] / 60.f;
    b.U(j, i) = clamp(b.U(j, i) + clamp(ref - b.U(j, i), -v, v), lower[j], upper[j]);
  }
  if (int(b.X(1, i)) % 60 == 0) {
    RNG r = rng(b, i);
    for (int k = 0; k < 6; k += 3) {
      V v = unit({r.noise(), r.noise(), r.noise()}) * (10 * a * r.next());
      for (int l = 0; l < 3; l++) b.X(64 + k + l, i) = component(v, l);
    }
    save(b, i, r);
  }
  float far = 0;
  for (int k = 0; k < 6; k++) far = fmaxf(far, sq(b.pos(point_ids[k], i) - b.get(b.s, 33, i)));
  if (far <= .09f) {
    for (int k = 0; k < 3; k++) {
      b.S(68 + k, i) += b.X(64 + k, i) / 60;
      b.S(65 + k, i) += .01f * b.params[i] * b.X(67 + k, i) / (60 * b.params[(k + 1) * b.N + i]);
    }
  }
}

// A slot holds a normal and friction, then pairs of local anchors, separation
// and activity. For a fixed table the second anchor is in world coordinates.
D void slot(B b, int i, int k, V n, V local, V other, float dist) {
  int N = b.N;
  float *c = b.c + 12 * k * N + i, *imp = b.imp + 4 * k * N + i;
  bool hit = dist < .006f;
  bool warm =
      hit && c[11 * N] > .5f && dot(b.get(c, 0, 0), n) > .95f && sq(local - b.get(c, 4, 0)) < .000025f;
  if (!warm)
    for (int j = 0; j < 4; j++) imp[j * N] = 0;
  if (!hit) {
    n = {0, 0, 1};
    local = other = {0, 0, 0};
    dist = 1;
  }
  c[0] = n.x;
  c[N] = n.y;
  c[2 * N] = n.z;
  c[3 * N] = b.X(7, i);
  c[4 * N] = local.x;
  c[5 * N] = local.y;
  c[6 * N] = local.z;
  c[7 * N] = other.x;
  c[8 * N] = other.y;
  c[9 * N] = other.z;
  c[10 * N] = dist;
  c[11 * N] = float(hit);
}
#if defined(PEG_TASK) && defined(FULL_DR)
#include "robot_contact.cuh"
#endif
__global__ void collide(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y, N = b.N;
  if (i >= N) return;
  V center = b.get(b.s, 33, i);
  Q obj = b.quat(b.s, 29, i);
  float height = b.X(2, i);
#ifdef PEG_LIFT
  // Only the free peg is lightened. Arm gravity compensation is unchanged.
  if (k == 16) b.S(70, i) += (1.f - b.adr[3]) * (9.81f / 120.f);
#endif
#ifdef REPOSE
  float scale = b.X(89, i);
  if (k == 16) b.S(70, i) += (1 - b.level()) * (9.81f / 120.f);
#else
  constexpr float scale = 1;
#endif
#ifdef FMB
  if (k > 16) {
    peg_board(b, i, k - 17, center, obj);
    return;
  }
#endif
  if (k < 16) {
    V p = b.pos(lids[k], i);
    Q q = b.rotq(lids[k], i);
    Shape shape = b.shape(i);
    float sep = 1, ground = 1;
    V normal = {0, 0, 1}, la = {}, lb = {}, ga = {}, gb = {};
#ifdef PEG_FINE_CONTACT
    // Give the distal pad its own independent constraint when both the shaft
    // and tip touch the peg. Keep the closest in the original slot.
    V pad_n = {0,0,1}, pad_a = {}, pad_b = {};
    float pad_sep = 1.f;
#endif
    V static_normal = {0, 0, 1};
    bool near = sq(p - center) < .25f * .25f;
#ifdef ROBOT_CONTACT
    constexpr int count = 12;
#pragma unroll 1
#else
    constexpr int count = 3;
#pragma unroll
#endif
    for (int j = 0; j < count; j++) {
#ifdef ROBOT_CONTACT
      const float* sph = contact_balls + (k * count + j) * 4;
#else
      const float* sph = spheres + (k * 3 + j) * 4;
#endif
      V t = read3(sph);
      float rad = sph[3];
      V x = p + rot(q, t);
      float d = x.z - rad - height;
      if (d < ground && on_table(b, i, x)) {
        ground = d;
        static_normal = {0, 0, 1};
        gb = x - V{0, 0, rad};
        ga = rot(conjq(q), gb - p);
      }
#ifdef FMB
      V rel = x - board_location(b, i);
      if (fabsf(rel.x) < .15f && fabsf(rel.y) < .15f && fabsf(rel.z) < .06f) {
        V g;
        float gap = board_distance(b, rel, g) - rad;
        if (gap < ground) {
          ground = gap;
          static_normal = g;
          gb = x - g * rad;
          ga = rot(conjq(q), gb - p);
        }
      }
#endif
      if (!near) continue;
      V y = rot(conjq(obj), x - center) * (1.f / scale), g;
      if (fmaxf(fabsf(y.x), fmaxf(fabsf(y.y), fabsf(y.z))) > shape.half) continue;
      float gap = scale * shape.distance(y, g) - rad;
#ifdef PEG_FINE_CONTACT
      if (k && !(k % 3) && j == count - 1 && sq(g) > .5f && sep < .006f && gap < .006f) {
        V gn = rot(obj, g), aa = t - rot(conjq(q), gn) * rad;
        if (sq(aa - la) > 36.e-6f) {
          bool use_tip = gap >= sep;
          pad_n = use_tip ? gn : normal;
          pad_a = use_tip ? aa : la;
          pad_b = use_tip ? y * scale - g * rad : lb;
          pad_sep = fmaxf(sep, gap);
        }
      }
#endif
      if (gap < sep && sq(g) > .5f) {
        normal = rot(obj, g);
        sep = gap;
        la = t - rot(conjq(q), normal) * rad;
        lb = y * scale - g * rad;
      }
    }
#ifdef FULL_DR
    V arm = b.X(204, i) ? (p - b.get(b.x, 156 + 3 * k, i)) * 120.f : V{};
    for (int c = 0; c < 3; c++) b.X(156 + 3 * k + c, i) = component(p, c);
    V relv = arm - b.get(b.s, 68, i) - cross(b.get(b.s, 65, i), rot(obj, lb));
    V part = material(b, i, k);
    V pair = (part + material(b, i, 16)) * .5f, table = (part + V{1, 1, 0}) * .5f;
#ifdef ROBOT_CONTACT
    // Bias only actual compression, retaining the original gap for speculative
    // contacts. TDS limits the correction speed to 1 m/s. The baked damping
    // gives a 4.5/s dynamic bias and 16.3/s static bias at this time step.
    // Target ~27/s at the grip and ~33/s against the work surface.
#ifdef FIRM_CONTACT
    // Allow for pad compression at the tabletop and the board. Retain the
    // measured gap for non-contact motion, with stronger recovery on overlap.
    ground -= .0025f;
    ground += 4.f * fminf(0.f, ground);
#ifdef PEG_DAT
    // Back the soft pads with a firmer response. Leave the geometry
    // unchanged for other contact modes and retain real material motion.
    sep -= .00125f;
    pad_sep -= .00125f;
    sep += 19.f*fminf(0.f,sep);
    pad_sep += 19.f*fminf(0.f,pad_sep);
#else
    sep += 13.f * fminf(0.f, sep);
    pad_sep += 13.f * fminf(0.f, pad_sep);
#endif
#else
    sep += 5.f * fminf(0.f, sep);
    ground += fminf(0.f, ground);
#ifdef PEG_FINE_CONTACT
    pad_sep += 5.f * fminf(0.f, pad_sep);
#endif
#endif
    // Use the velocity of each surface point. Link-origin speeds miss rolling
    // motion and spuriously break static friction as a finger rotates.
    if (sep < .006f)
      relv = contact_velocity(b, i, k, p + rot(q, la)) - b.get(b.s, 68, i) -
             cross(b.get(b.s, 65, i), rot(obj, lb));
    if (ground < .006f) arm = contact_velocity(b, i, k, gb);
    // Static friction must support at least the sliding force.
    pair.x = fmaxf(pair.x, pair.y);
    table.x = fmaxf(table.x, table.y);
#endif
#ifdef PEG_FINE_CONTACT
    if (k && !(k % 3)) {
      int id = 31 + k / 3;
      V v = arm - b.get(b.s, 68, i) - cross(b.get(b.s, 65, i), rot(obj, pad_b));
#ifdef ROBOT_CONTACT
      if (pad_sep < .006f)
        v = contact_velocity(b, i, k, p + rot(q, pad_a)) - b.get(b.s, 68, i) -
            cross(b.get(b.s, 65, i), rot(obj, pad_b));
#endif
      pad_sep = impact(pad_sep, pair, v, pad_n, b.c[(12 * id + 11) * N + i] == 0);
      slot(b, i, id, pad_n, pad_a, pad_b, pad_sep);
      b.c[(12 * id + 3) * N + i] = contact_mu(pair, v, pad_n);
    }
#endif
    sep = impact(sep, pair, relv, normal, b.c[(12 * k + 11) * N + i] == 0);
    ground = impact(ground, table, arm, static_normal, b.c[(12 * (k + 16) + 11) * N + i] == 0);
#endif
    slot(b, i, k, normal, la, lb, sep);
    slot(b, i, k + 16, static_normal, ga, gb, ground);
#ifdef FULL_DR
    b.c[(12 * k + 3) * N + i] = contact_mu(pair, relv, normal);
    b.c[(12 * (k + 16) + 3) * N + i] = contact_mu(table, arm, static_normal);
#endif
    return;
  }
#ifdef PEG_DAT
  // The table thread owns the start-of-step pose, before any body moves.
  for (int j=0;j<3;j++) b.X(256+j,i)=b.S(33+j,i);
  for (int j=0;j<4;j++) b.X(259+j,i)=b.S(29+j,i);
#endif
  // Four table supports, the lowest sampled hull vertex in each quadrant.
  float* c = b.c + TABLE_C * N + i;
  float* imp = b.imp + TABLE_I * N + i;
  c[0] = c[N] = 0;
  c[2 * N] = 1;
  c[3 * N] = b.X(7, i);
  float gap[4] = {1, 1, 1, 1};
  V local[4] = {};
  const float* v = b.model(i) + 5;
  if (center.z - height < b.model(i)[4] * 1.74f + .006f) {
    for (int j = 0; j < 64; j++) {
      V a = read3(v + 3 * j) * scale, t = rot(obj, a);
      int l = int(t.x > 0) + 2 * int(t.y > 0);
      float d = t.z + center.z - height;
      if (d < gap[l] && on_table(b, i, center + t)) {
        gap[l] = d;
        local[l] = a;
      }
    }
  }
  bool any = false;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float* pk = c + (4 + 8 * j) * N;
#ifdef PEG_SPECULATIVE
    V velocity = b.get(b.s,68,i) + cross(b.get(b.s,65,i),rot(obj,local[j]));
    bool hit = gap[j] < fminf(.04f, .006f+fmaxf(0.f,-velocity.z)/120.f);
    // Feed real positive gaps to TDS. The baked speculative row applies
    // s / dt and can close the gap without holding the peg in the air.
    gap[j] -= .0001f;
    gap[j] += 3.f*fminf(0.f,gap[j]);
#else
    bool hit = gap[j] < .006f;
#endif
    any |= hit;
    V a = local[j], w = center + rot(obj, a);
    if (!hit || sq(b.get(pk, 0, 0) - a) > 4e-6f) imp[j * N] = 0;
    pk[0] = a.x;
    pk[N] = a.y;
    pk[2 * N] = a.z;
    pk[3 * N] = w.x;
    pk[4 * N] = w.y;
    pk[5 * N] = w.z;
#ifdef FULL_DR
    V mat = (material(b, i, 16) + V{1, 1, 0}) * .5f;
    V v = b.get(b.s, 68, i) + cross(b.get(b.s, 65, i), w - center);
    if (!j) c[3 * N] = contact_mu(mat, b.get(b.s, 68, i), {0, 0, 1});
    gap[j] = impact(gap[j], mat, v, {0, 0, 1}, pk[7 * N] == 0);
#endif
    pk[6 * N] = gap[j];
    pk[7 * N] = float(hit);
  }
  if (!any) imp[4 * N] = imp[5 * N] = imp[6 * N] = 0;
}

// The baked solver uses explicit gyroscopic acceleration. For a free
// asymmetric body, that approximation can add energy on every substep.
// Solve Euler's torque-free equation in body coordinates at the midpoint.
// The matching Cayley update preserves world angular momentum as well.
D void free_rotation(Q& q, V& w, V inertia) {
  V w0 = rot(conjq(q), w), m = w0;
  const float h = 1.f / 240;
  V k = {(inertia.y - inertia.z) * h / inertia.x, (inertia.z - inertia.x) * h / inertia.y,
         (inertia.x - inertia.y) * h / inertia.z};
#pragma unroll
  for (int it = 0; it < 3; it++) {
    V a = {1, -k.x * m.z, -k.x * m.y}, b = {-k.y * m.z, 1, -k.y * m.x}, c = {-k.z * m.y, -k.z * m.x, 1};
    V r = w0 - m + V{k.x * m.y * m.z, k.y * m.z * m.x, k.z * m.x * m.y};
    V bc = cross(b, c);
    m = m + (bc * r.x + cross(c, a) * r.y + cross(a, b) * r.z) * (1.f / dot(a, bc));
  }
  Q t = mul(q, {h * m.x, h * m.y, h * m.z, 1});
  float s = rsqrtf(dot(xyz(t), xyz(t)) + t.w * t.w);
  q = {s * t.x, s * t.y, s * t.z, s * t.w};
  w = rot(q, m * 2 - w0);
}

// Copy back both step outputs in one launch. One block row owns the
// object's quaternion and spin. The other rows copy independent channels.
__global__ void commit_step(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y, n = b.N;
  if (i >= n) return;
  if (k) {
    for (int j = (k - 1) * 8; j < min(k * 8, 71 + IMPULSES); j++) {
      if (j >= 71) b.imp[(j - 71) * n + i] = b.warm[(j - 71) * n + i];
#ifdef ADEPT
      else if (j >= 68)
        continue;
#endif
      else if ((j < 29 || j >= 33) && (j < 65 || j >= 68))
        b.S(j, i) = b.next[j * n + i];
    }
    return;
  }
#ifdef FULL_DR
  b.X(204, i) = 1;
#endif
  Q q = b.quat(b.next, 29, i);
  V w = b.get(b.next, 65, i);
  bool free = true;
  for (int j = 0; j < 16; j++) free &= b.c[(12 * j + 11) * n + i] == 0;
  for (int j = 0; j < PAD_SLOTS; j++) free &= b.c[(384 + 12*j + 11) * n + i] == 0;
  for (int j = 0; j < 4; j++) free &= b.c[(TABLE_C + 4 + 8 * j + 7) * n + i] == 0;
#ifdef FMB
  for (int j = 0; j < 8; j++) free &= b.c[(BOARD_C + 12 * j + 11) * n + i] == 0;
#endif
  if (free) {
    q = b.quat(b.s, 29, i);
    w = b.get(b.s, 65, i);
    free_rotation(q, w, b.get(b.params, 1, i));
  }
  // Keep impulsive contacts below 2/3 rad per step. Log every intervention.
#ifdef ADEPT
  constexpr float cap = 100;
  V v = b.get(b.next, 68, i);
#ifdef FMB
  v = v * (1 - .1f / 120);
  w = w * (1 - .1f / 120);
#endif
  if (sq(v) > cap * cap) v = v * (cap * rsqrtf(sq(v)));
  b.S(68, i) = v.x;
  b.S(69, i) = v.y;
  b.S(70, i) = v.z;
#else
  constexpr float cap = 80;
#endif
  if (sq(w) > cap * cap) {
    w = w * (cap * rsqrtf(sq(w)));
    b.logs[13 * n + i] += 1;
  }
  b.S(29, i) = q.x;
  b.S(30, i) = q.y;
  b.S(31, i) = q.z;
  b.S(32, i) = q.w;
  b.S(65, i) = w.x;
  b.S(66, i) = w.y;
  b.S(67, i) = w.z;
}

D V goal() { return {.55f, 0, .75f}; }
D float hand_distance(B b, int i, int k) {
  V p = b.pos(point_ids[k], i) - b.get(b.s, 33, i), normal;
  return b.shape(i).distance(rot(conjq(b.quat(b.s, 29, i)), p), normal);
}
__global__ void measure(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b.N) return;

#ifdef ADEPT
  adept_measure(b, i);
  return;
#endif
  V p = b.get(b.s, 33, i), delta = p - goal();
  float a = b.level(), e = len(delta);
  float near = 2, far = -2;
  for (int k = 0; k < 15; k++) {
    float d = hand_distance(b, i, k);
    near = fminf(near, d);
    far = fmaxf(far, d);
    if (k < 6) b.X(70 + k, i) = d;
  }
#ifdef FMB
  score_peg(b, i, p, near);
#else
  float cost = 0;
  for (int j = 7; j < 29; j++) {
    float t = b.S(j, i) - home_q[j];
    cost += t * t;
  }
  float reach = expf(-10 * far);
  float curl_cost = near > .1f ? -(.01f - .005f * a) * cost : 0;
  float lift = 5 * (1 - a) * expf(-8.5f * fabsf(delta.z));
  float target = 5 * expf(-(15 + 5 * a) * e);
  float total = target + lift + reach + curl_cost;
  bool bad = !isfinite(total);
  for (int j = 0; j < 71; j++) bad |= !isfinite(b.S(j, i));
  bool hit = !bad && e < .1f;
  b.X(63, i) = hit;
  b.X(8, i) = hit ? b.X(8, i) + 1 : 0;
  bool oob = p.z < .15f || p.x < .085733445f || p.x > 1.08426655f || fabsf(p.y) > .7197085f;
  b.X(1, i) += 1;
  b.timeout[i] = !bad && !oob && b.X(1, i) >= b.limit - 1;
  b.done[i] = bad || oob || b.timeout[i];
  b.rew[i] = bad ? 0 : .01f * total;
  float* l = b.logs + i;
  int n = b.N;
  l[0] += total;
  l[n] += target;
  l[2 * n] += lift;
  l[3 * n] += reach;
  l[4 * n] += curl_cost;
  l[5 * n] += hit;
  l[6 * n] += float(b.X(8, i) == 120);
  l[7 * n] += oob;
  l[8 * n] += b.timeout[i];
  l[9 * n] += bad;
  l[10 * n] += e;
  l[11 * n] = fmaxf(l[11 * n], p.z);
  l[12 * n] += float(near < .015f);
#endif
}
// The current population snapshot is measured before reset. Advance only when
// the reset hook would run. Integer sums are independent of block scheduling.
__global__ void curriculum(B b) {
#ifdef __CUDACC__
  __shared__ int success[256], reset_count[256];
  int t = threadIdx.x, h = 0, d = 0;
  for (int i = t; i < b.N; i += 256) {
    h += int(b.X(63, i));
    d += int(b.done[i]);
  }
  success[t] = h;
  reset_count[t] = d;
  __syncthreads();
  for (int l = 128; l; l /= 2) {
    if (t < l) {
      success[t] += success[t + l];
      reset_count[t] += reset_count[t + l];
    }
    __syncthreads();
  }
  if (!t && reset_count[0] && b.adr[2]) {
#ifdef ADEPT
    constexpr int interval = 1000;
#else
    constexpr int interval = 3000;
#endif
    if (b.adr[1] >= interval && 5 * success[0] > 2 * b.N && b.adr[0] < 50) {
      b.adr[0] += 1;
      b.adr[1] = 0;
    } else
      b.adr[1] += 1;
  }
#else
  int h = 0, d = 0;
  for (int i = 0; i < b.N; ++i) {
    h += int(b.X(63, i));
    d += int(b.done[i]);
  }
  if (d && b.adr[2]) {
#ifdef ADEPT
    constexpr int interval = 1000;
#else
    constexpr int interval = 3000;
#endif
    if (b.adr[1] >= interval && 5 * h > 2 * b.N && b.adr[0] < 50) {
      b.adr[0] += 1;
      b.adr[1] = 0;
    } else
      b.adr[1] += 1;
  }
#endif
}

// Packed actor 168, critic 250, two alignment floats. The noisy FK uses the
// measured joint perturbation projected by the current point Jacobian.
__global__ void observe(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b.N) return;

#ifdef ADEPT
  adept_observe(b, i);
  return;
#endif
  float *o = b.obs + 420 * i, *v = o + 168;
  float a = b.level();
  RNG r = rng(b, i);
  for (int j = 0; j < 29; j++) {
    float q = b.S(j, i), qd = b.S(36 + j, i), ref = b.U(j, i);
    o[j] = q + b.X(9 + j, i) + a * .08f * r.noise();
    v[j] = q;
    v[29 + j] = qd;
    v[94 + j] = clamp(b.U(29 + j, i) * (ref - q) - b.U(58 + j, i) * qd, -effort[j], effort[j]);
    o[63 + j] = v[145 + j] = b.act[i * 32 + j];
    o[92 + j] = v[174 + j] = ref;
    o[121 + j] = home_q[j] - o[j];
    v[203 + j] = home_q[j] - q;
  }
  bool first = b.X(1, i) == 0;
  for (int k = 0; k < 6; k++) {
    V p = b.pos(point_ids[k], i), dn = {};
    int start = k == 0 ? 7 : k == 4 ? 24 : 8 + 4 * k;
    int width = k == 5 ? 0 : (k == 0 || k == 4 ? 5 : 4);
    for (int l = 0; l < 7 + width; l++) {
      int j = l < 7 ? l : start + l - 7;
      dn = dn + cross(joint_axis(b, j, i), p - b.pos(jlinks[j], i)) * (o[j] - v[j]);
    }
    for (int l = 0; l < 3; l++) {
      int u = 3 * k + l;
      float y = component(p, l);
      o[29 + u] = y + component(dn, l);
      v[58 + u] = y;
      v[76 + u] = first ? 0 : (y - b.X(45 + u, i)) * 60;
      b.X(45 + u, i) = y;
      o[150 + u] = home_fk[u] - o[29 + u];
      v[232 + u] = home_fk[u] - y;
    }
    o[57 + k] = v[139 + k] = first ? hand_distance(b, i, k) : b.X(70 + k, i);
  }
  for (int k = 0; k < 7; k++) {
    v[123 + k] = b.S(k < 3 ? 33 + k : 26 + k, i);
    o[47 + k] = v[123 + k] + b.X(38 + k, i) + a * (k < 3 ? .03f : .1f) * r.noise();
  }
  for (int k = 0; k < 3; k++) {
#ifdef FMB
    o[54 + k] = v[136 + k] = component(seat(b, i), k);
#else
    o[54 + k] = v[136 + k] = component(goal(), k);
#endif
    v[130 + k] = b.S(68 + k, i);
    v[133 + k] = b.S(65 + k, i);
  }
  o[418] = o[419] = 0;
  save(b, i, r);
}
extern "C" int dex_rand_task(int op, B* ptr, cudaStream_t st) {
  B b = *ptr;
#ifdef __CUDACC__
  int grid = (b.N + 127) / 128;
  switch (op) {
    case 0:
      reset<<<grid, 128, 0, st>>>(b, true);
      break;
    case 1:
      command<<<grid, 128, 0, st>>>(b);
      break;
    case 2:
      collide<<<dim3(grid, COLLISION_ROWS), 128, 0, st>>>(b);
#ifdef ROBOT_CONTACT
      arm_environment<<<dim3(grid,ARM_SLOTS),128,0,st>>>(b);
#elif defined(PEG_FINE_CONTACT)
      interdigit<<<dim3(grid,5),128,0,st>>>(b);
#endif
      break;
    case 3:
      measure<<<grid, 128, 0, st>>>(b);
      curriculum<<<1, 256, 0, st>>>(b);
      reset<<<grid, 128, 0, st>>>(b, false);
      break;
    case 4:
      observe<<<grid, 128, 0, st>>>(b);
#ifdef ADEPT
      adept_cloud<<<b.N, 64, 0, st>>>(b);
#ifdef VISION
      stereo<<<dim3(b.N, 12), 128, 0, st>>>(b);
#endif
#endif
      break;
#ifdef PEG_DAT
#ifdef GRIP_SPLIT
#ifdef PEG_GUARDED
    case 16:
      hand_clearance<false,true><<<dim3(b.N,21),32,0,st>>>(b);
      break;
    case 12:
      separate_palm<<<b.N,32,0,st>>>(b);
      break;
#endif
    case 11:
      solve_fingers<true><<<b.N,32,0,st>>>(b);
      break;
#endif
#ifdef HAND_DAT
    case 14:
      hand_clearance<false><<<dim3(b.N,21),32,0,st>>>(b);
      divide_hand<false><<<b.N,32,0,st>>>(b);
      break;
    case 15:
      hand_clearance<true><<<dim3(b.N,21),32,0,st>>>(b);
      divide_hand<true><<<b.N,32,0,st>>>(b);
      break;
#endif
    case 13:
      probe_peg_planes<<<b.N,32,0,st>>>(b);
      break;
    case 10:
      limit_pad_compression<<<dim3(b.N,5),32,0,st>>>(b);
      break;
#endif
    case 5:
      curriculum<<<1, 256, 0, st>>>(b);
      break;
    case 6:
#ifdef HAND_DAT
      capture_hand<<<b.N,32,0,st>>>(b);
#endif
      commit_step<<<dim3(grid, 1 + (71 + IMPULSES + 7) / 8), 128, 0, st>>>(b);
#ifdef PEG_DAT
      truncate_peg<<<b.N, 32, 0, st>>>(b);
#endif
      break;
    case 7:
      measure<<<grid, 128, 0, st>>>(b);
      break;
#ifdef ROBOT_CONTACT
    case 8:
      solve_fingers<false><<<b.N,32,0,st>>>(b);
      break;
#endif
#if defined(PEG_TASK) && defined(FULL_DR)
    case 9:
      grip_motion<<<b.N,32,0,st>>>(b);
      break;
#endif
    default:
      return -1;
  }
  return int(cudaGetLastError());
#else
  (void)st;
  auto run1 = [&](int ny, auto fn) {
    blockDim = dim3(1, 1, 1);
    threadIdx = dim3(0, 0, 0);
    for (int y = 0; y < ny; ++y) {
      for (int i = 0; i < b.N; ++i) {
        blockIdx = dim3(unsigned(i), unsigned(y), 0u);
        fn();
      }
    }
  };
  switch (op) {
    case 0:
      run1(1, [&] { reset(b, true); });
      break;
    case 1:
      run1(1, [&] { command(b); });
      break;
    case 2:
      run1(COLLISION_ROWS, [&] { collide(b); });
#ifdef ROBOT_CONTACT
      run1(ARM_SLOTS, [&] { arm_environment(b); });
#elif defined(PEG_FINE_CONTACT)
      run1(5, [&] { interdigit(b); });
#endif
      break;
    case 3:
      run1(1, [&] { measure(b); });
      curriculum(b);
      run1(1, [&] { reset(b, false); });
      break;
    case 4:
      run1(1, [&] { observe(b); });
#ifdef ADEPT
      run1(1, [&] { adept_cloud(b); });
#endif
      break;
#ifdef PEG_DAT
#ifdef GRIP_SPLIT
#ifdef PEG_GUARDED
    case 16:
      run1(21, [&] { hand_clearance<false, true>(b); });
      break;
    case 12:
      run1(1, [&] { separate_palm(b); });
      break;
#endif
    case 11:
      run1(1, [&] { solve_fingers<true>(b); });
      break;
#endif
#ifdef HAND_DAT
    case 14:
      run1(21, [&] { hand_clearance<false>(b); });
      run1(1, [&] { divide_hand<false>(b); });
      break;
    case 15:
      run1(21, [&] { hand_clearance<true>(b); });
      run1(1, [&] { divide_hand<true>(b); });
      break;
#endif
    case 13:
      run1(1, [&] { probe_peg_planes(b); });
      break;
    case 10:
      run1(5, [&] { limit_pad_compression(b); });
      break;
#endif
    case 5:
      curriculum(b);
      break;
    case 6:
#ifdef HAND_DAT
      run1(1, [&] { capture_hand(b); });
#endif
      run1(1 + (71 + IMPULSES + 7) / 8, [&] { commit_step(b); });
#ifdef PEG_DAT
      run1(1, [&] { truncate_peg(b); });
#endif
      break;
    case 7:
      run1(1, [&] { measure(b); });
      break;
#ifdef ROBOT_CONTACT
    case 8:
      run1(1, [&] { solve_fingers<false>(b); });
      break;
#endif
#if defined(PEG_TASK) && defined(FULL_DR)
    case 9:
      run1(1, [&] { grip_motion(b); });
      break;
#endif
    default:
      return -1;
  }
  return 0;
#endif
}

}  // namespace dex_rand_ns
#undef build_grid
