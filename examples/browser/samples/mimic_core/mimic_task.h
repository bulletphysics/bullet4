// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The task, whatever the physics: actions -> PD targets, reward terms, termination, resets, observations. On 4 lanes a world.
#pragma once
#include "mimic_state.h"
#include "mimic_env.h"

namespace {
FN V3 wrap(V3 a) {  // the rotation vector with its angle in (-pi, pi] (the target quaternion's, as MuJoCo's control)
  const float n = sqrtf(dot(a, a));
  if (n <= 3.14159265f) return a;
  return ((n - 6.28318531f * rintf(n * 0.159154943f)) / n) * a;
}
FN uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
FN float ang2(Q4 a, const float4& b) {  // (the angle between two rotations)^2
  const float w = fminf(fabsf(a.w * b.x + a.x * b.y + a.y * b.z + a.z * b.w), 1.0f), t = 2.0f * acosf(w);
  return t * t;
}
FN float sq(V3 a) { return dot(a, a); }
FN V3 xyz(const float4& a) { return {a.x, a.y, a.z}; }

// the lanes' joints in MimicKit's orders: first dofs; joint rows (6 floats) of the observation; key positions
__constant__ const int D_UP[4] = {14, 21, 6, 10}, D_LO[4] = {17, 24, 9, 13}, D_TIP[4] = {18, 25, 3, 0};
__constant__ const int J_UP[4] = {8, 11, 2, 5}, J_LO[4] = {9, 12, 3, 6}, J_TIP[4] = {10, 13, 1, 0}, KEY[4] = {3, 4, 1, 2};
__constant__ const float W_UP[4] = {1.0f, 1.0f, 0.6f, 0.6f}, W_LO[4] = {0.6f, 0.6f, 0.4f, 0.4f}, W_TIP[4] = {0.4f, 0.4f, 0.6f, 0.0f};
// action bounds per joint: mid and half range (mean and scale of the normalized action); clipped to mid +- half
__constant__ const float A_UP[4] = {2.9322f, 2.9322f, 3.351f, 3.351f}, A_TIP[4] = {1.15187973f, 1.15187973f, 1.2566371f, 0.0f};
__constant__ const float A_LOM[4] = {1.39625f, 1.39625f, 1.39625f, -1.39625f};
constexpr float A_ABD = 1.8849556f, A_LOH = 1.95475f;
constexpr int OBS = MIMIC_OBS;

FN float clip1(float x) { return fminf(fmaxf(x, -1.0f), 1.0f); }
FN V3 clip1(const float* p) { return {clip1(p[0]), clip1(p[1]), clip1(p[2])}; }
FN void put3(float* o, V3 v) { o[0] = v.x; o[1] = v.y; o[2] = v.z; }
FN void put6(float* o, const M3& R) { put3(o, R.a); put3(o + 3, R.c); }  // quat_to_tan_norm: the rotated x and z axes

FN V3 com_vel(const Trunk& t, const Kin& K, V3 w) { return t.v + cross(w, (K_PELVIS[3] / K_PELVIS[0]) * K.Rp.c); }

// the observation of the state (464 floats), each lane its part
FN void observe(float* __restrict__ o, const Trunk& t, const Limb& l, const Kin& K, const Meta& m, int k, const MimicTables& T) {
  const V3 wp = mul(K.Rp, t.w);
  const bool leg = k < 2;
  float* J = o + 13;
  float* D = o + 97;
  put6(J + 6 * J_UP[k], q2m(l.q1));
  float s, c;
  sincosf(l.th, &s, &c);
  put6(J + 6 * J_LO[k], leg ? M3{{c, 0, -s}, {0, 1, 0}, {s, 0, c}} : M3{{c, s, 0}, {-s, c, 0}, {0, 0, 1}});
  put3(D + D_UP[k], l.w1);
  D[D_LO[k]] = l.thd;
  const V3 end = (leg ? V3{0, 0, 0} : K.r_t) + K.r1 + K.r2 + (leg ? K.r3 : mul(K.R2, v3(K_RHAND[k])));
  put3(o + 125 + 3 * KEY[k], end);
  if (k < 3) { put6(J + 6 * J_TIP[k], q2m(l.q3)); put3(D + D_TIP[k], l.w3); }
  if (!leg) put6(J + 6 * (J_LO[k] + 1), M3{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});  // the hand is fixed
  if (k == 0) { o[0] = t.pos.z; put6(o + 1, K.Rp); }
  if (k == 1) { put3(o + 7, com_vel(t, K, wp)); put3(o + 10, wp); }
  if (k == 2) put3(o + 125, K.r_t + K.r3);
  if (k == 3) { put6(J, q2m(t.qa)); put3(D, t.wa); }
  // the targets one, two and three steps ahead: rows of the motion table; 27 float4 a step
  #pragma unroll
  for (int s = 0; s < 3; ++s) {
    int p = m.phase + (s + 1) * T.stride, lp = m.loops;
    if (p >= T.nbin) { p -= T.nbin; ++lp; }
    const float4* src = reinterpret_cast<const float4*>(T.tar) + size_t(p) * 27;
    float4* dst = reinterpret_cast<float4*>(o + 140) + 27 * s;
    #pragma unroll
    for (int q = 0; q < 7; ++q) {
      const int i = k + 4 * q;
      if (i >= 27) continue;
      float4 v = src[i];
      if (i == 0) { v.x += lp * T.delta[0] - t.pos.x; v.y += lp * T.delta[1] - t.pos.y; }
      dst[i] = v;
    }
  }
}

FN Target targets(const float* a, int k) {
  return {wrap(A_ABD * clip1(a)), wrap(A_UP[k] * clip1(a + D_UP[k])), wrap(A_TIP[k] * clip1(a + D_TIP[k])), fmaf(A_LOH, clip1(a[D_LO[k]]), A_LOM[k])};
}

// What follows the physics: the clock and the reference, reward, termination, reset, observation. The four
// lanes of a world call it with its state after the step; E.state gets the state to go on from.
FN void finish(const MimicEnv& E, float* eval, const Target& tg, Trunk& t, Limb& l, Meta& m, const bool fell, const int world, const int k, const int lane) {
  const MimicTables& T = E.tab;
  const bool leg = k < 2;
  const int g = lane & 28;
  ++m.step;
  m.phase += T.stride;
  if (m.phase >= T.nbin) { m.phase -= T.nbin; ++m.loops; }
  Kin K = kinematics(t, l, k);
  const V3 wp = mul(K.Rp, t.w);
  const V3 off = {m.loops * T.delta[0] - t.pos.x, m.loops * T.delta[1] - t.pos.y, -t.pos.z};  // reference positions relative to the root
  const float4* R = reinterpret_cast<const float4*>(T.ref) + size_t(m.phase) * 30;
  const float4* L = R + 10 + 5 * k;
  const float* P = T.pos + size_t(m.phase) * 24 + 6 * k;
  const float4 r0 = R[0], l0 = L[0], l1 = L[1], l2 = L[2], l3 = L[3], l4 = L[4];
  // ---- the limb's tracking errors, summed over the lanes
  Track e;
  const float dth = l.th - l1.w, dthd = l.thd - l3.w;
  e.pose = W_UP[k] * ang2(l.q1, l0) + W_LO[k] * dth * dth + W_TIP[k] * ang2(l.q3, l2);
  e.vel = W_UP[k] * sq(l.w1 - xyz(l1)) + W_LO[k] * dthd * dthd + W_TIP[k] * sq(l.w3 - xyz(l3));
  const V3 up = (leg ? V3{0, 0, 0} : K.r_t) + K.r1, lo = up + K.r2, end = lo + (leg ? K.r3 : mul(K.R2, v3(K_RHAND[k])));
  const V3 rrel = xyz(r0) + off;  // the reference root relative to the root
  float far = fmaxf(fmaxf(sq(xyz(l4) + off - up), sq(v3(P) + off - lo)), sq(v3(P + 3) + off - end));
  e.key = sq(v3(P + 3) - xyz(r0) - end);
  if (k == 2) {
    const V3 head = K.r_t + K.r3, rh = xyz(R[7]);
    e.key += sq(rh - xyz(r0) - head);
    far = fmaxf(far, sq(rh + off - head));
  }
  if (k == 3) {
    e.pose += ang2(t.qa, R[4]);
    e.vel += sq(t.wa - xyz(R[5]));
    far = fmaxf(fmaxf(far, sq(rrel)), sq(xyz(R[6]) + off - K.r_t));
  }
  if (E.rew.w_torque != 0.0f) {  // the PD torques at the new state
    V3 d;
    const float th = K_GLO[k][0] * (tg.lo - l.th) - K_GLO[k][1] * l.thd, tc = fminf(fabsf(th), K_GLO[k][2]);
    e.torque = sq(pd_ball(l.q1, l.w1, tg.up, K_GUP[k], 0.0f, d)) + tc * tc + (k < 3 ? sq(pd_ball(l.q3, l.w3, tg.tip, K_GTIP[k], 0.0f, d)) : sq(pd_ball(t.qa, t.wa, tg.abd, K_GABD, 0.0f, d)));
  } else {
    e.torque = 0.0f;
  }
  auto qsum = [](float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); };
  auto qmax = [](float v) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2)); };
  e.pose = qsum(e.pose); e.vel = qsum(e.vel); e.key = qsum(e.key); e.torque = qsum(e.torque);
  if (!isfinite(far)) far = 1e30f;
  e.dist = qmax(far);
  e.ground = (__ballot_sync(0xffffffffu, fell) >> g & 15u) != 0;
  const bool fail = failed(e, E.rew), over = m.step >= MIMIC_EP_STEPS;
  if (world >= E.n) return;
  if (k == 0) {
    e.pos = sq(rrel); e.rot = ang2(t.q, R[1]);
    e.linv = sq(com_vel(t, K, wp) - xyz(R[2])); e.angv = sq(wp - xyz(R[3]));
    float r = reward(e, E.rew);
    if (!isfinite(r)) r = 0.0f;
    E.reward[world] = r;
    E.done[world] = fail || over;
    E.timeout[world] = over && !fail;
    if (eval) {  // the first episode's return and length
      float* v = eval + size_t(world) * 4;
      if (v[2] == 0.0f) { v[0] += r; v[1] += 1.0f; v[2] = fail || over; v[3] = fail; }
    }
  }
  if (fail || over) {  // reference state initialization at a random instant
    const int ep = m.episode + 1;
    const int p = int((uint64_t(mix(mix(uint32_t(world) * 0x9e3779b9u ^ E.seed) + uint32_t(ep) * 0x85ebca6bu)) * uint32_t(T.nbin)) >> 32);
    load_state(T.state + size_t(p) * SD, k, t, l, m);
    m = {p, 0, 0, ep};
    K = kinematics(t, l, k);
  }
  store_state(E.state + size_t(world) * SD, k, t, l, m);
  observe(E.obs + size_t(world) * OBS, t, l, K, m, k, T);
}
}  // namespace
