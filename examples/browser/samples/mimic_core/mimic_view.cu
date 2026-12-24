// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The live view: everything between the simulator and the renderer, on the GPU. The worlds' states never leave it: kernels
// keep the endless clip going, pull a humanoid by the mouse, test the picking ray, and write the body poses that Bullet4's
// browser copies into its instance buffer. The host reads a 64-byte note for the camera and the status line (mapped memory,
// a frame late, never waited for) and waits once per mouse click.
#include "mimic_state.h"
#include "mimic_env.h"
#include <cstdio>

namespace {
constexpr int PARTS = 13;  // pelvis, torso, head, upper limb k: 3 + k, lower limb (with the hand): 7 + k, feet: 11 + k
constexpr int BONES = 17;  // the reference's stick figure
constexpr float DT = 1.0f / 30.0f;
struct Body { float4 pos, quat, vel, ang; int collidable; float inv_mass, restitution, friction; };  // b4_cuRigidBodyData
static_assert(sizeof(Body) == 80, "b4_cuRigidBodyData");
struct Held { int world, part; float local[3]; float dist; };
struct Note { float focus[3], error, grabbed[3], force, pick, restarts; int world, part, frame, pad[3]; };  // to the host
struct View {
  MimicEnv E;
  float* prev;    // (n, 88) the states one control step ago
  float4* off;    // (n) where a world is shown relative to where it is simulated; its distance to the reference; bad steps
  Body* bodies;   // [part or bone][world]
  float* sum;     // error sum, restarts
  Held* held;
  unsigned long long* best;
  Note *note, *note_dev;  // host address, device address
  int shown, side, focus;
  float spacing;
  void* stream;
};

FN Q4 qconj(Q4 q) { return {q.w, -q.x, -q.y, -q.z}; }
FN V3 qrot(Q4 q, V3 v) { const V3 u = {q.x, q.y, q.z}, t = 2.0f * cross(u, v); return v + q.w * t + cross(u, t); }
FN V3 grid(int w, int side, float s) { return {(w % side - 0.5f * (side - 1)) * s, (w / side - 0.5f * (side - 1)) * s, 0.0f}; }
struct Ref { const float* s; V3 shift; };  // the clip at the world's phase, and the root's displacement by the loops
FN Ref reference(const MimicTables& T, const Meta& m) { return {T.state + size_t(m.phase) * SD, {m.loops * T.delta[0], m.loops * T.delta[1], 0.0f}}; }

// a lane's body poses: the trunk's (three) and the limb's (three)
struct Poses { V3 p[6]; Q4 q[6]; };
FN Poses poses(const Trunk& t, const Limb& l, int k) {
  const Kin K = kinematics(t, l, k);
  const bool leg = k < 2;
  Poses P;
  P.p[0] = t.pos; P.q[0] = t.q;
  P.p[1] = t.pos + K.r_t; P.q[1] = qmul(t.q, t.qa);
  const V3 base = leg ? P.p[0] : P.p[1];
  const Q4 qb = leg ? P.q[0] : P.q[1];
  float s, c;
  sincosf(0.5f * l.th, &s, &c);
  P.p[3] = base + K.r1; P.q[3] = qmul(qb, l.q1);
  P.p[4] = P.p[3] + K.r2; P.q[4] = qmul(P.q[3], leg ? Q4{c, 0, s, 0} : Q4{c, 0, 0, s});
  const V3 tip = (leg ? P.p[4] : P.p[1]) + K.r3;
  const Q4 qt = qmul(leg ? P.q[4] : P.q[1], l.q3);
  P.p[2] = P.p[5] = tip; P.q[2] = P.q[5] = qt;  // [2]: the head (lane 2), [5]: the foot (lanes 0, 1)
  return P;
}
FN int part_of(int i, int k) { return i < 3 ? i : i == 3 ? 3 + k : i == 4 ? 7 + k : 11 + k; }
FN bool mine(int i, int k) { return i < 2 ? k == 3 : i == 2 ? k == 2 : i == 5 ? k < 2 : true; }

// the worlds on their grid. The clip travels; its share up to a world's instant is taken off, so the rows stay straight
__global__ void v_start(View V) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= V.E.n) return;
  float* s = V.E.state + size_t(w) * SD;
  const float f = float(__float_as_int(s[3])) / V.E.tab.nbin;
  const V3 g = grid(w, V.side, V.spacing);
  V.off[w] = {g.x - f * V.E.tab.delta[0], g.y - f * V.E.tab.delta[1], 0.0f, 0.0f};
  for (int i = 0; i < SD; ++i) V.prev[size_t(w) * SD + i] = s[i];
}
// world w starts at the first instant of the clip
__global__ void v_first(View V, int w) {
  float *s = V.E.state + size_t(w) * SD, *p = V.prev + size_t(w) * SD;
  const int i = threadIdx.x, episode = __float_as_int(s[23]);
  if (i >= SD) return;
  if (i != 23) p[i] = s[i] = i == 3 || i == 11 || i == 15 ? 0.0f : V.E.tab.state[i];
  if (i == 0) { const V3 g = grid(w, V.side, V.spacing); V.off[w] = {g.x, g.y, 0.0f, 0.0f}; }
}

// Between two control steps, every world: no time limit; the clip's position goes along with a humanoid that was moved, so
// the policy carries on where it is; one that stays down or loses the motion for 1.5 s goes on from the clip's pose.
__global__ void v_control(View V, int held) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, w = min(i >> 2, V.E.n - 1), k = i & 3;
  const bool real = (i >> 2) < V.E.n;
  const MimicTables& T = V.E.tab;
  Trunk t, rt; Limb l, rl; Meta m, rm;
  load_state(V.E.state + size_t(w) * SD, k, t, l, m);
  const Ref R = reference(T, m);
  load_state(R.s, k, rt, rl, rm);
  const V3 root = rt.pos + R.shift;
  // ---- the mean distance of the bodies to the reference's, seen from the pelvis
  const Poses P = poses(t, l, k), Q = poses(rt, rl, k);
  float err = 0.0f;
  for (int j = 1; j < 6; ++j) if (mine(j, k)) { const V3 d = (P.p[j] - P.p[0]) - (Q.p[j] - Q.p[0]); err += sqrtf(dot(d, d)); }
  err += __shfl_xor_sync(0xffffffffu, err, 1); err += __shfl_xor_sync(0xffffffffu, err, 2);
  err *= 1.0f / (PARTS - 1);
  if (!real) return;
  const float dx = t.pos.x - root.x, dy = t.pos.y - root.y, n = sqrtf(dx * dx + dy * dy);
  float4 off = V.off[w];
  const float bad = w == held || (t.pos.z > 0.5f && err < 0.45f) ? 0.0f : off.w + 1.0f;
  const bool restart = !(bad <= 45.0f), move = restart || !(n <= 0.3f), old = m.step > 200;
  float mx = 0.0f, my = 0.0f;
  if (move) {
    const float s = restart ? 1.0f : 1.0f - 0.3f / n;
    if (isfinite(n)) { mx = s * dx; my = s * dy; }
  }
  if (old) m.step = 1;
  if (restart) { t = rt; l = rl; t.pos = root; }
  else { t.pos.x -= mx; t.pos.y -= my; }
  if (move || old) {
    store_state(V.E.state + size_t(w) * SD, k, t, l, m);
  }
  store_state(V.prev + size_t(w) * SD, k, t, l, m);
  if (k == 0) {
    V.off[w] = {off.x + mx, off.y + my, err, restart ? 0.0f : bad};
    if (w < V.shown) atomicAdd(V.sum, isfinite(err) ? err : 0.0f);
    if (restart) atomicAdd(V.sum + 1, 1.0f);
  }
}

FN V3 lerp(V3 a, V3 b, float u) { return axpy(u, b - a, a); }
FN Q4 nlerp(Q4 a, Q4 b, float u) {
  const float s = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z < 0.0f ? -u : u, r = 1.0f - u;
  return qnorm({r * a.w + s * b.w, r * a.x + s * b.x, r * a.y + s * b.y, r * a.z + s * b.z});
}
FN void put(Body& b, V3 p, Q4 q) { b.pos = {p.x, p.y, p.z, 0.0f}; b.quat = {q.x, q.y, q.z, q.w}; }
FN Q4 along(V3 d) {  // the rotation that takes z to the direction d
  const float n = rsqrtf(fmaxf(dot(d, d), 1e-12f));
  d = n * d;
  return d.z < -0.9999f ? Q4{0, 1, 0, 0} : qnorm({1.0f + d.z, -d.y, d.x, 0.0f});
}
// the shown worlds' bodies, between the last two control steps
__global__ void v_bodies(View V, float u, int sticks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, w = i >> 2, k = i & 3;
  if (w >= V.shown) return;
  Trunk a, b; Limb la, lb; Meta ma, mb;
  load_state(V.prev + size_t(w) * SD, k, a, la, ma);
  load_state(V.E.state + size_t(w) * SD, k, b, lb, mb);
  const V3 o = {V.off[w].x, V.off[w].y, 0.0f};
  {
    const Poses A = poses(a, la, k), B = poses(b, lb, k);
    for (int j = 0; j < 6; ++j) if (mine(j, k)) put(V.bodies[size_t(part_of(j, k)) * V.shown + w], lerp(A.p[j], B.p[j], u) + o, nlerp(A.q[j], B.q[j], u));
  }
  if (!sticks) return;
  // ---- the reference: a stick a bone. Lane k: its limb's two or three; the arms' lanes the trunk's; ends: head, feet, hands
  const Ref ra = reference(V.E.tab, ma), rb = reference(V.E.tab, mb);
  load_state(ra.s, k, a, la, ma);
  load_state(rb.s, k, b, lb, mb);
  const Poses A = poses(a, la, k), B = poses(b, lb, k);
  const V3 oa = o + ra.shift, ob = o + rb.shift;
  auto at = [&](int j) { return lerp(A.p[j] + oa, B.p[j] + ob, u); };
  auto tip = [&](int j, V3 v) { return lerp(A.p[j] + qrot(A.q[j], v) + oa, B.p[j] + qrot(B.q[j], v) + ob, u); };
  auto stick = [&](int bone, V3 p, V3 q) { put(V.bodies[size_t(PARTS + bone) * V.shown + w], 0.5f * (p + q), along(q - p)); };
  const bool leg = k < 2;
  stick(4 * k, leg ? at(0) : tip(1, v3(K_RTIP[2])), at(3));  // (the arms start at the neck)
  stick(4 * k + 1, at(3), at(4));
  if (leg) { stick(4 * k + 2, at(4), at(5)); stick(4 * k + 3, at(5), tip(5, {0.13f, 0.0f, -0.02f})); }
  else stick(4 * k + 2, at(4), tip(4, v3(K_RHAND[k])));
  if (k == 2) { stick(11, at(1), at(2)); stick(16, at(2), tip(2, {0.0f, 0.0f, 0.175f})); }
  if (k == 3) stick(15, at(0), at(1));
}

// ---------------------------------------------------------------------------------------------- the mouse
// the ray against every shown capsule; the feet's boxes as capsules
__global__ void v_ray(View V, float3 ro, float3 rd) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, part = i / V.shown, w = i % V.shown;
  if (part >= PARTS) return;
  const V3 O = {ro.x, ro.y, ro.z}, D = {rd.x, rd.y, rd.z};
  const Body& b = V.bodies[i];
  const Q4 q = {b.quat.w, b.quat.x, b.quat.y, b.quat.z};
  const V3 o = qrot(qconj(q), O - V3{b.pos.x, b.pos.y, b.pos.z}), d = qrot(qconj(q), D);
  float best = 1e30f;
  auto test = [&](const float* g) {
    const V3 a = v3(g), e = v3(g + 3) - a;
    const float L2 = dot(e, e), r = g[6];
    const V3 f = o - a;  // the closest points of the line o + t d and the segment a + s e
    const float ed = dot(e, d), den = L2 - ed * ed, s = den > 1e-9f ? __saturatef((dot(f, e) - ed * dot(f, d)) / den) : 0.0f;
    const V3 x = a + s * e;
    const float t = dot(x - o, d);
    const V3 off = axpy(t, d, o) - x;
    const float h = r * r - dot(off, off);
    if (h > 0.0f && t > 0.0f) best = fminf(best, t - sqrtf(h));
  };
  if (part == 0) { test(K_GT[0]); test(K_GT[1]); }
  else if (part == 1) { test(K_GT[2]); test(K_GT[3]); test(K_GT[4]); }
  else if (part == 2) test(K_GT[5]);
  else if (part < 7) test(K_GL[part - 3][0]);
  else if (part < 11) { test(K_GL[part - 7][1]); if (part >= 9) test(K_GL[part - 7][2]); }
  else { const float foot[7] = {0.0015f, 0.0f, -0.0225f, 0.0885f, 0.0f, -0.0225f, 0.045f}; test(foot); }
  if (best > 0.0f && best < 1e30f) atomicMin(V.best, (unsigned long long)(__float_as_uint(best)) << 32 | uint32_t(i));
}
__global__ void v_grab(View V, float3 ro, float3 rd) {
  const uint64_t h = *V.best;
  Note& N = *V.note_dev;
  if (h == ~0ull) { N.pick = -1.0f; V.held->world = -1; return; }
  const int i = int(uint32_t(h));
  const float t = __uint_as_float(uint32_t(h >> 32));
  const Body& b = V.bodies[i];
  const V3 x = axpy(t, V3{rd.x, rd.y, rd.z}, V3{ro.x, ro.y, ro.z}), l = qrot(qconj({b.quat.w, b.quat.x, b.quat.y, b.quat.z}), x - V3{b.pos.x, b.pos.y, b.pos.z});
  *V.held = {i % V.shown, i / V.shown, {l.x, l.y, l.z}, t};
  N.world = i % V.shown; N.part = i / V.shown; N.pick = t;
}

// The pull of one control step: the impulse at the grabbed point, at most `force` DT, that gives it a velocity toward the
// target, through the mass matrix of the whole articulated body (34 x 34, dense: one world, one thread).
struct Dofs { V3 a[34], p[34]; float arm[34]; };  // axis (angular), anchor; the first three: the root's velocity
__global__ void v_pull(View V, float3 target, float force, float rate, float top) {
  const Held H = *V.held;
  if (H.world < 0) return;
  float* s = V.E.state + size_t(H.world) * SD;
  Trunk t; Limb l[4]; Meta m;
  Kin K[4];
  for (int k = 0; k < 4; ++k) { load_state(s, k, t, l[k], m); K[k] = kinematics(t, l[k], k); }
  // ---- the degrees of freedom: root 6, abdomen 3, then a limb's 3 + 1 + 3 (the left arm: 3 + 1). Positions from the pelvis
  Dofs d;
  float v[34];
  uint64_t mask[PARTS];  // the dofs that move a part
  V3 org[PARTS];
  int n = 0;
  auto ball = [&](const M3& R, V3 p, V3 w, float arm) {
    d.a[n] = R.a; d.a[n + 1] = R.b; d.a[n + 2] = R.c;
    for (int i = 0; i < 3; ++i) { d.p[n + i] = p; d.arm[n + i] = arm; }
    v[n] = w.x; v[n + 1] = w.y; v[n + 2] = w.z;
    n += 3;
    return 7ull << (n - 3);
  };
  const V3 zero = {0, 0, 0};
  for (int i = 0; i < 3; ++i) { d.a[i] = zero; d.p[i] = zero; d.arm[i] = 0.0f; }
  v[0] = t.v.x; v[1] = t.v.y; v[2] = t.v.z; n = 3;
  mask[0] = 7ull | ball(K[0].Rp, zero, t.w, 0.0f); org[0] = zero;
  mask[1] = mask[0] | ball(K[0].Rt, K[0].r_t, t.wa, K_GABD[3]); org[1] = K[0].r_t;
  int first[4];
  for (int k = 0; k < 4; ++k) {
    const bool leg = k < 2;
    first[k] = n;
    const V3 o1 = (leg ? zero : org[1]) + K[k].r1, o2 = o1 + K[k].r2, o3 = (leg ? o2 : org[1]) + K[k].r3;
    org[3 + k] = o1; org[7 + k] = o2;
    mask[3 + k] = mask[leg ? 0 : 1] | ball(K[k].R1, o1, l[k].w1, K_GUP[k][3]);
    d.a[n] = leg ? K[k].R2.b : K[k].R2.c; d.p[n] = o2; d.arm[n] = K_GLO[k][3]; v[n] = l[k].thd;
    mask[7 + k] = mask[3 + k] | 1ull << n;
    ++n;
    if (k < 3) {
      const int part = leg ? 11 + k : 2;
      org[part] = o3;
      mask[part] = mask[leg ? 7 + k : 1] | ball(K[k].R3, o3, l[k].w3, K_GTIP[k][3]);
    }
  }
  auto lin = [&](int i, V3 x) { return i < 3 ? V3{i == 0 ? 1.0f : 0.0f, i == 1 ? 1.0f : 0.0f, i == 2 ? 1.0f : 0.0f} : cross(d.a[i], x - d.p[i]); };
  // ---- the mass matrix
  float M[34][34];
  for (int i = 0; i < 34; ++i) for (int j = 0; j <= i; ++j) M[i][j] = i == j ? d.arm[i] : 0.0f;
  for (int b = 0; b < PARTS; ++b) {
    const int k = b < 3 ? 2 : (b - 3) & 3;
    const float* I = b == 0 ? K_PELVIS : b == 1 ? K_TORSO : b == 2 ? K_TIP[2] : b < 7 ? K_UP[k] : b < 11 ? K_LO[k] : K_TIP[b - 11];
    const M3& R = b == 0 ? K[0].Rp : b == 1 ? K[0].Rt : b == 2 ? K[2].R3 : b < 7 ? K[k].R1 : b < 11 ? K[k].R2 : K[b - 11].R3;
    const V3 mc = mul(R, v3(I + 1));
    const S3 J = rot(R, I + 4);
    V3 lv[34], P[34], L[34];
    for (int i = 0; i < 34; ++i) {
      if (!(mask[b] >> i & 1)) continue;
      lv[i] = lin(i, org[b]);
      P[i] = I[0] * lv[i] + cross(d.a[i], mc);
      L[i] = mul(J, d.a[i]) + cross(mc, lv[i]);
      for (int j = 0; j <= i; ++j) if (mask[b] >> j & 1) M[i][j] += dot(lv[j], P[i]) + dot(d.a[j], L[i]);
    }
  }
  for (int i = 0; i < 34; ++i) {  // its Cholesky factor
    for (int j = 0; j <= i; ++j) {
      float x = M[i][j];
      for (int c = 0; c < j; ++c) x -= M[i][c] * M[j][c];
      M[i][j] = i == j ? sqrtf(x) : x / M[j][j];
    }
  }
  // ---- the grabbed point: its Jacobian, velocity, and answer to an impulse
  const int b = H.part, kb = b < 3 ? 2 : (b - 3) & 3;
  const M3& R = b == 0 ? K[0].Rp : b == 1 ? K[0].Rt : b == 2 ? K[2].R3 : b < 7 ? K[kb].R1 : b < 11 ? K[kb].R2 : K[b - 11].R3;
  const V3 x = org[b] + mul(R, v3(H.local));
  float J[34][3], Y[34][3];
  V3 now = zero;
  for (int i = 0; i < 34; ++i) {
    const V3 j = mask[b] >> i & 1 ? lin(i, x) : zero;
    J[i][0] = j.x; J[i][1] = j.y; J[i][2] = j.z;
    now = axpy(v[i], j, now);
  }
  for (int r = 0; r < 3; ++r) {
    for (int i = 0; i < 34; ++i) { float y = J[i][r]; for (int c = 0; c < i; ++c) y -= M[i][c] * Y[c][r]; Y[i][r] = y / M[i][i]; }
    for (int i = 33; i >= 0; --i) { float y = Y[i][r]; for (int c = i + 1; c < 34; ++c) y -= M[c][i] * Y[c][r]; Y[i][r] = y / M[i][i]; }
  }
  float A[3][3];
  for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) { A[r][c] = r == c ? 1e-4f : 0.0f; for (int i = 0; i < 34; ++i) A[r][c] += J[i][r] * Y[i][c]; }
  const float4 off = V.off[H.world];
  V3 want = rate * (V3{target.x - off.x, target.y - off.y, target.z} - (t.pos + x));
  const float len = sqrtf(dot(want, want));
  want = fminf(1.0f, top / fmaxf(len, 1e-9f)) * want;
  V3 imp = mul(inv(S3{A[0][0], A[1][1], A[2][2], A[0][1], A[0][2], A[1][2]}), want - now);
  const float f = sqrtf(dot(imp, imp));
  imp = fminf(1.0f, force * DT / fmaxf(f, 1e-9f)) * imp;
  V.note_dev->force = fminf(f, force * DT) / DT;
  for (int i = 0; i < 34; ++i) v[i] += Y[i][0] * imp.x + Y[i][1] * imp.y + Y[i][2] * imp.z;
  t.v = v3(v); t.w = v3(v + 3); t.wa = v3(v + 6);
  for (int k = 0; k < 4; ++k) {
    const float* u = v + first[k];
    l[k].w1 = v3(u); l[k].thd = u[3];
    if (k < 3) l[k].w3 = v3(u + 4);
    store_state(s, k, t, l[k], m);
  }
}

__global__ void v_note(View V, int frame, int stepped) {
  Note& N = *V.note_dev;
  const Body& b = V.bodies[V.focus];
  N.focus[0] = b.pos.x; N.focus[1] = b.pos.y; N.focus[2] = b.pos.z;
  if (stepped) { N.error = V.sum[0] / (V.shown * stepped); N.restarts += V.sum[1]; V.sum[0] = V.sum[1] = 0.0f; }
  const Held H = *V.held;
  if (H.world >= 0) {
    const Body& g = V.bodies[size_t(H.part) * V.shown + H.world];
    const V3 x = V3{g.pos.x, g.pos.y, g.pos.z} + qrot({g.quat.w, g.quat.x, g.quat.y, g.quat.z}, v3(H.local));
    N.grabbed[0] = x.x; N.grabbed[1] = x.y; N.grabbed[2] = x.z;
  }
  N.frame = frame;
}
int blocks(long long threads, int size) { return int((threads + size - 1) / size); }
bool good(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
  return e == cudaSuccess;
}
}  // namespace

extern "C" {
// shown worlds (the first ones) stand on a grid of side x side. sticks: room for the reference's stick figures
void* mv_create(const MimicEnv* e, void* stream, int shown, int side, float spacing, int sticks) {
  View* V = new View();
  V->E = *e; V->stream = stream; V->shown = shown; V->side = side; V->spacing = spacing;
  V->focus = shown == side * side ? (side / 2) * side + side / 2 : 0;
  const size_t n = e->n, slots = size_t(shown) * (PARTS + (sticks ? BONES : 0));
  bool ok = cudaMalloc(&V->prev, n * SD * sizeof(float)) == cudaSuccess && cudaMalloc(&V->off, n * sizeof(float4)) == cudaSuccess && cudaMalloc(&V->bodies, slots * sizeof(Body)) == cudaSuccess &&
            cudaMalloc(&V->sum, 2 * sizeof(float)) == cudaSuccess && cudaMalloc(&V->held, sizeof(Held)) == cudaSuccess && cudaMalloc(&V->best, sizeof(uint64_t)) == cudaSuccess &&
            cudaHostAlloc(&V->note, sizeof(Note), cudaHostAllocMapped) == cudaSuccess && cudaHostGetDevicePointer(&V->note_dev, V->note, 0) == cudaSuccess;
  if (!ok) { fprintf(stderr, "mv_create: %s\n", cudaGetErrorString(cudaGetLastError())); return nullptr; }
  cudaMemset(V->bodies, 0, slots * sizeof(Body)); cudaMemset(V->sum, 0, 8); cudaMemset(V->held, 0xff, sizeof(Held)); *V->note = Note{};
  return V;
}
void mv_destroy(void* h) {
  View* V = static_cast<View*>(h);
  cudaStreamSynchronize(cudaStream_t(V->stream));
  cudaFree(V->prev); cudaFree(V->off); cudaFree(V->bodies); cudaFree(V->sum); cudaFree(V->held); cudaFree(V->best); cudaFreeHost(V->note);
  delete V;
}
const void* mv_bodies(void* h) { return static_cast<View*>(h)->bodies; }
const float* mv_note(void* h) { return reinterpret_cast<const float*>(static_cast<View*>(h)->note); }
float* mv_offsets(void* h) { return reinterpret_cast<float*>(static_cast<View*>(h)->off); }
int mv_focus(void* h) { return static_cast<View*>(h)->focus; }
// after a reset of the environment; the focused world at the clip's first instant
int mv_start(void* h) {
  View* V = static_cast<View*>(h);
  const cudaStream_t st = cudaStream_t(V->stream);
  v_start<<<blocks(V->E.n, 128), 128, 0, st>>>(*V);
  v_first<<<1, SD, 0, st>>>(*V, V->focus);
  cudaMemsetAsync(V->held, 0xff, sizeof(Held), st);
  return mimic_observe(&V->E, V->stream) == 0 && good("mv_start");
}
// what comes before a control step; the caller then launches the graph of the policy and the simulator. held: a world or -1
int mv_control(void* h, int held, const float* target, float force, float rate, float top) {
  View* V = static_cast<View*>(h);
  const cudaStream_t st = cudaStream_t(V->stream);
  if (held >= 0) v_pull<<<1, 1, 0, st>>>(*V, {target[0], target[1], target[2]}, force, rate, top);
  v_control<<<blocks(4LL * V->E.n, 128), 128, 0, st>>>(*V, held);
  return mimic_observe(&V->E, V->stream) == 0 && good("mv_control");
}
// the shown bodies at the fraction u of the way between the last two control steps
int mv_draw(void* h, float u, int sticks, int frame, int stepped) {
  View* V = static_cast<View*>(h);
  const cudaStream_t st = cudaStream_t(V->stream);
  v_bodies<<<blocks(4LL * V->shown, 128), 128, 0, st>>>(*V, u, sticks);
  v_note<<<1, 1, 0, st>>>(*V, frame, stepped);
  return good("mv_draw");
}
// a mouse click: the distance of the shape under the ray (direction of length 1), or -1. Waits for the GPU
float mv_pick(void* h, const float* o, const float* d) {
  View* V = static_cast<View*>(h);
  const cudaStream_t st = cudaStream_t(V->stream);
  const float3 ro = {o[0], o[1], o[2]}, rd = {d[0], d[1], d[2]};
  cudaMemsetAsync(V->best, 0xff, sizeof(uint64_t), st);
  v_ray<<<blocks((long long)PARTS * V->shown, 128), 128, 0, st>>>(*V, ro, rd);
  v_grab<<<1, 1, 0, st>>>(*V, ro, rd);
  cudaStreamSynchronize(st);
  return good("mv_pick") ? V->note->pick : -1.0f;
}
void mv_release(void* h) { View* V = static_cast<View*>(h); cudaMemsetAsync(V->held, 0xff, sizeof(Held), cudaStream_t(V->stream)); }
}
