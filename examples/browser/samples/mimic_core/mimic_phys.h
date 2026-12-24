// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Humanoid physics on 4 GPU threads a world: MuJoCo's equations of motion (implicitfast, soft contacts, pyramidal friction)
// solved in O(n) with articulated bodies instead of a 34 x 34 Newton solve.
//
// Lanes: 0 right leg, 1 left leg, 2 right arm + head, 3 left arm. A lane keeps its limb in registers; the trunk (pelvis,
// torso) is computed by all four lanes alike, so the only communication is the quad shuffles that add the limbs up.
//
// One substep of h (MuJoCo's order):
//   1. kinematics, PD joint torques (per-axis on the exponential map of a ball joint, clamped)
//   2. if a foot corner is below the plane: the contact forces. MuJoCo minimizes over all 34 accelerations; the cost depends
//      on them only through the foot's 6 (spatial) accelerations, so the same minimizer comes from the 6 x 6 problem
//        H x + b = w(x),   H, b: the articulated inertia and bias of the whole body seen from the foot (with M, no damping),
//                          w(x): the soft pyramidal contact wrench, piecewise linear -> active-set Newton
//   3. (M + h Kd) qdd = tau - bias + J' f by the articulated-body recursion, semi-implicit Euler
// Not simulated: self-collisions and joint-limit rows (both ~never active on this task); touching the
// ground with any other body ends the episode, so it is only detected.
//
// Conventions: world axes; spatial quantities [angular; linear] at the body's joint anchor; linear accelerations minus g.
#pragma once
#include <cstdint>
#include "model_tables.h"

#define FN __device__ __forceinline__

struct V3 { float x, y, z; };
struct Q4 { float w, x, y, z; };
struct S3 { float xx, yy, zz, xy, xz, yz; };  // symmetric
struct M3 { V3 a, b, c; };                    // columns
FN V3 v3(float x, float y, float z) { return {x, y, z}; }
FN V3 v3(const float* p) { return {p[0], p[1], p[2]}; }
FN V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
FN V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
FN float dot(V3 a, V3 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z)); }
FN V3 cross(V3 a, V3 b) { return {fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)), fmaf(a.x, b.y, -(a.y * b.x))}; }
FN V3 axpy(float s, V3 a, V3 b) { return {fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z)}; }  // s a + b
FN V3 mul(const M3& R, V3 v) { return axpy(v.x, R.a, axpy(v.y, R.b, v.z * R.c)); }
FN V3 tmul(const M3& R, V3 v) { return {dot(R.a, v), dot(R.b, v), dot(R.c, v)}; }
FN M3 mul(const M3& A, const M3& B) { return {mul(A, B.a), mul(A, B.b), mul(A, B.c)}; }
FN V3 col(const S3& S, int k) { return k == 0 ? V3{S.xx, S.xy, S.xz} : k == 1 ? V3{S.xy, S.yy, S.yz} : V3{S.xz, S.yz, S.zz}; }
FN V3 mul(const S3& S, V3 v) { return {dot({S.xx, S.xy, S.xz}, v), dot({S.xy, S.yy, S.yz}, v), dot({S.xz, S.yz, S.zz}, v)}; }
FN S3 operator+(const S3& a, const S3& b) { return {a.xx + b.xx, a.yy + b.yy, a.zz + b.zz, a.xy + b.xy, a.xz + b.xz, a.yz + b.yz}; }
FN S3 operator-(const S3& a, const S3& b) { return {a.xx - b.xx, a.yy - b.yy, a.zz - b.zz, a.xy - b.xy, a.xz - b.xz, a.yz - b.yz}; }
FN M3 operator+(const M3& a, const M3& b) { return {a.a + b.a, a.b + b.b, a.c + b.c}; }
FN M3 operator-(const M3& a, const M3& b) { return {a.a - b.a, a.b - b.b, a.c - b.c}; }
// The inverse of a positive definite matrix by its L D L' factors. (Not by cofactors: with a stiff contact on one edge of the
// foot they cancel in single precision - eps x condition^2 instead of eps x condition.)
FN S3 inv(const S3& s) {
  const float d0 = __fdividef(1.0f, s.xx), l1 = s.xy * d0, l2 = s.xz * d0;
  const float a = fmaf(-l1, s.xy, s.yy), b = fmaf(-l1, s.xz, s.yz), c0 = fmaf(-l2, s.xz, s.zz);
  const float d1 = __fdividef(1.0f, a), l3 = b * d1, d2 = __fdividef(1.0f, fmaf(-l3, b, c0));
  const float m2 = fmaf(l1, l3, -l2);  // inv(L), last row: m2, -l3, 1
  return {fmaf(m2 * m2, d2, fmaf(l1 * l1, d1, d0)), fmaf(l3 * l3, d2, d1), d2, fmaf(-m2 * l3, d2, -l1 * d1), m2 * d2, -l3 * d2};
}
FN S3 outer(float s, V3 u) {  // s u u'
  const V3 t = s * u;
  return {t.x * u.x, t.y * u.y, t.z * u.z, t.x * u.y, t.x * u.z, t.y * u.z};
}
FN Q4 qmul(Q4 a, Q4 b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
FN Q4 qnorm(Q4 q) {
  const float s = rsqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  return {q.w * s, q.x * s, q.y * s, q.z * s};
}
FN M3 q2m(Q4 q) {
  const float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
  const float xx = q.x * x2, yy = q.y * y2, zz = q.z * z2, xy = q.x * y2, xz = q.x * z2, yz = q.y * z2;
  const float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;
  return {{1.0f - yy - zz, xy + wz, xz - wy}, {xy - wz, 1.0f - xx - zz, yz + wx}, {xz + wy, yz - wx, 1.0f - xx - yy}};
}
// q exp(v): sin(|v|/2)/|v| and cos(|v|/2) by their series: a substep turns a joint by well under a radian
FN Q4 qexp_step(Q4 q, V3 v) {
  const float t = 0.25f * dot(v, v);  // (half the angle)^2
  const float s = 0.5f * fmaf(t, fmaf(t, fmaf(t, -1.0f / 5040.0f, 1.0f / 120.0f), -1.0f / 6.0f), 1.0f);
  const float c = fmaf(t, fmaf(t, fmaf(t, -1.0f / 720.0f, 1.0f / 24.0f), -0.5f), 1.0f);
  return qnorm(qmul(q, {c, s * v.x, s * v.y, s * v.z}));
}
// MuJoCo's quat_to_vel: the rotation vector with an angle in (-pi, pi]
FN V3 qlog(Q4 q) {
  const float n2 = q.x * q.x + q.y * q.y + q.z * q.z;
  if (n2 < 1e-16f) return {2.0f * q.x, 2.0f * q.y, 2.0f * q.z};
  const float n = sqrtf(n2);
  float a = 2.0f * atan2f(n, q.w);
  if (a > 3.14159265f) a -= 6.28318531f;
  const float s = a / n;
  return {s * q.x, s * q.y, s * q.z};
}
// R diag-free: the symmetric matrix R S R'
FN S3 rot(const M3& R, const float* s) {
  const V3 a = axpy(s[0], R.a, axpy(s[3], R.b, s[4] * R.c)), b = axpy(s[3], R.a, axpy(s[1], R.b, s[5] * R.c)),
           c = axpy(s[4], R.a, axpy(s[5], R.b, s[2] * R.c));  // R S, columns
  return {a.x * R.a.x + b.x * R.b.x + c.x * R.c.x, a.y * R.a.y + b.y * R.b.y + c.y * R.c.y, a.z * R.a.z + b.z * R.b.z + c.z * R.c.z,
          a.x * R.a.y + b.x * R.b.y + c.x * R.c.y, a.x * R.a.z + b.x * R.b.z + c.x * R.c.z, a.y * R.a.z + b.y * R.b.z + c.y * R.c.z};
}

// ------------------------------------------------------------------------------------------------ articulated bodies
// [N; F] = [A B; B' M] [alpha; a] + [n; f] at a point: the wrench that gives the (articulated) body these accelerations
struct AI { S3 A; M3 B; S3 M; V3 n, f; };
struct Rigid { S3 J; V3 mc; float m; V3 n, f; };  // a rigid body at its joint anchor: B = [mc]x, M = m 1

FN Rigid rigid(const M3& R, V3 w, const float* k) {  // k: mass, m com, inertia at the anchor (body frame)
  Rigid r;
  r.m = k[0];
  r.mc = mul(R, v3(k + 1));
  r.J = rot(R, k + 4);
  r.n = cross(w, mul(r.J, w));
  r.f = cross(w, cross(w, r.mc));
  return r;
}
FN AI ai(const Rigid& r) {
  return {r.J, {{0, r.mc.z, -r.mc.y}, {-r.mc.z, 0, r.mc.x}, {r.mc.y, -r.mc.x, 0}}, {r.m, r.m, r.m, 0, 0, 0}, r.n, r.f};
}
FN void add(AI& I, const Rigid& r) {
  I.A = I.A + r.J;
  I.B.a.y += r.mc.z; I.B.a.z -= r.mc.y; I.B.b.x -= r.mc.z; I.B.b.z += r.mc.x; I.B.c.x += r.mc.y; I.B.c.y -= r.mc.x;
  I.M.xx += r.m; I.M.yy += r.m; I.M.zz += r.m;
  I.n = I.n + r.n;
  I.f = I.f + r.f;
}
FN void add(AI& I, const AI& r) { I.A = I.A + r.A; I.B = I.B + r.B; I.M = I.M + r.M; I.n = I.n + r.n; I.f = I.f + r.f; }
FN AI sub(const AI& I, const AI& r) { return {I.A - r.A, I.B - r.B, I.M - r.M, I.n - r.n, I.f - r.f}; }

// expressed at p instead of b: r = b - p, a_b = a_p + alpha x r + gam
FN void shift(AI& I, V3 r, V3 gam) {
  const M3 B1 = {I.B.a + cross(r, col(I.M, 0)), I.B.b + cross(r, col(I.M, 1)), I.B.c + cross(r, col(I.M, 2))};
  // A - B [r]x - (B1 [r]x)'
  const V3 p0 = r.z * I.B.b - r.y * I.B.c, p1 = r.x * I.B.c - r.z * I.B.a, p2 = r.y * I.B.a - r.x * I.B.b;
  const V3 q0 = r.z * B1.b - r.y * B1.c, q1 = r.x * B1.c - r.z * B1.a, q2 = r.y * B1.a - r.x * B1.b;
  I.A = {I.A.xx - p0.x - q0.x, I.A.yy - p1.y - q1.y, I.A.zz - p2.z - q2.z, I.A.xy - p1.x - q0.y, I.A.xz - p2.x - q0.z, I.A.yz - p2.y - q1.z};
  I.f = I.f + mul(I.M, gam);
  I.n = I.n + mul(I.B, gam) + cross(r, I.f);
  I.B = B1;
}

// Eliminate a ball joint at the point: torque tau - S y on the body for the relative acceleration y (S: armature + h Kd),
// alpha_b = alpha_p + zeta + y. Afterwards alpha_b = c + P alpha_p - E a.
struct Ball { V3 c; M3 P, E; };
FN Ball elim_ball(AI& I, const S3& S, V3 tau, V3 zeta) {
  Ball j;
  const S3 D = inv(I.A + S);
  j.P = {mul(D, col(S, 0)), mul(D, col(S, 1)), mul(D, col(S, 2))};
  j.E = {mul(D, I.B.a), mul(D, I.B.b), mul(D, I.B.c)};
  j.c = mul(D, tau - I.n) + mul(j.P, zeta);
  const V3 a0 = col(I.A, 0), a1 = col(I.A, 1), a2 = col(I.A, 2);
  I.A = {dot(a0, j.P.a), dot(a1, j.P.b), dot(a2, j.P.c), dot(a0, j.P.b), dot(a0, j.P.c), dot(a1, j.P.c)};
  I.M = {I.M.xx - dot(I.B.a, j.E.a), I.M.yy - dot(I.B.b, j.E.b), I.M.zz - dot(I.B.c, j.E.c),
         I.M.xy - dot(I.B.a, j.E.b), I.M.xz - dot(I.B.a, j.E.c), I.M.yz - dot(I.B.b, j.E.c)};
  I.n = tau - mul(S, j.c - zeta);
  I.f = I.f + tmul(I.B, j.c);
  I.B = {tmul(j.P, I.B.a), tmul(j.P, I.B.b), tmul(j.P, I.B.c)};
  return j;
}
FN V3 fwd(const Ball& j, V3 alp, V3 a) { return j.c + mul(j.P, alp) - mul(j.E, a); }

// Eliminate a hinge with the axis u. Afterwards qdd = g - UA . alpha_p - UB . a
struct Hinge { V3 UA, UB; float g; };
FN Hinge elim_hinge(AI& I, V3 u, float s, float tau, V3 zeta) {
  Hinge j;
  const V3 UA = mul(I.A, u), UB = tmul(I.B, u);
  const float di = __fdividef(1.0f, dot(u, UA) + s);
  j.g = di * (tau - dot(u, I.n) - dot(UA, zeta));
  I.n = I.n + mul(I.A, zeta) + j.g * UA;
  I.f = I.f + tmul(I.B, zeta) + j.g * UB;
  j.UA = di * UA;
  j.UB = di * UB;
  I.A = I.A - outer(di, UA);
  I.B = {axpy(-j.UB.x, UA, I.B.a), axpy(-j.UB.y, UA, I.B.b), axpy(-j.UB.z, UA, I.B.c)};
  I.M = I.M - outer(di, UB);
  return j;
}

// [A B; B' M] [x; y] = [p; q]
FN void solve6(const S3& A, const M3& B, const S3& M, V3 p, V3 q, V3& x, V3& y) {
  const S3 Mi = inv(M);
  // T = B Mi (columns), S = A - T B'
  const V3 m0 = col(Mi, 0), m1 = col(Mi, 1), m2 = col(Mi, 2);
  const M3 T = {mul(B, m0), mul(B, m1), mul(B, m2)};
  const S3 S = {A.xx - (T.a.x * B.a.x + T.b.x * B.b.x + T.c.x * B.c.x), A.yy - (T.a.y * B.a.y + T.b.y * B.b.y + T.c.y * B.c.y),
                A.zz - (T.a.z * B.a.z + T.b.z * B.b.z + T.c.z * B.c.z), A.xy - (T.a.x * B.a.y + T.b.x * B.b.y + T.c.x * B.c.y),
                A.xz - (T.a.x * B.a.z + T.b.x * B.b.z + T.c.x * B.c.z), A.yz - (T.a.y * B.a.z + T.b.y * B.b.z + T.c.y * B.c.z)};
  x = mul(inv(S), p - mul(T, q));
  y = mul(Mi, q - tmul(B, x));
}

// ------------------------------------------------------------------------------------------------ the world's state
struct Trunk { V3 pos; Q4 q; V3 v, w; Q4 qa; V3 wa; };       // root position, rotation, velocity (of the anchor, world),
                                                              // angular velocity (body frame); abdomen rotation, velocity
struct Limb { Q4 q1; V3 w1; float th, thd; Q4 q3; V3 w3; };  // upper ball joint, hinge, tip ball joint
struct Target { V3 abd, up, tip; float lo; };                 // PD targets (rotation vectors, hinge angle)
struct Kin { M3 Rp, Rt, R1, R2, R3; V3 r_t, r1, r2, r3; };    // body rotations; anchors relative to the parent's (world axes)

// mk: the threads that take part: the whole warp, or the world's quad when the warp's worlds may be in different branches
constexpr uint32_t WARP = 0xffffffffu;
FN uint32_t quad(int lane) { return 0xFu << (lane & 28); }
template <class T> FN T lane4(T v, int lane, int k, uint32_t mk) { return __shfl_sync(mk, v, (lane & 28) | k); }
FN float sum2(float v, int l, int a, uint32_t m) { return lane4(v, l, a, m) + lane4(v, l, a + 1, m); }
FN V3 sum2(V3 v, int l, int a, uint32_t m) { return {sum2(v.x, l, a, m), sum2(v.y, l, a, m), sum2(v.z, l, a, m)}; }
FN S3 sum2(const S3& v, int l, int a, uint32_t m) { return {sum2(v.xx, l, a, m), sum2(v.yy, l, a, m), sum2(v.zz, l, a, m), sum2(v.xy, l, a, m), sum2(v.xz, l, a, m), sum2(v.yz, l, a, m)}; }
FN M3 sum2(const M3& v, int l, int a, uint32_t m) { return {sum2(v.a, l, a, m), sum2(v.b, l, a, m), sum2(v.c, l, a, m)}; }
FN AI sum2(const AI& v, int l, int a, uint32_t m) { return {sum2(v.A, l, a, m), sum2(v.B, l, a, m), sum2(v.M, l, a, m), sum2(v.n, l, a, m), sum2(v.f, l, a, m)}; }

FN V3 xor1(V3 v, uint32_t m) { return {__shfl_xor_sync(m, v.x, 1), __shfl_xor_sync(m, v.y, 1), __shfl_xor_sync(m, v.z, 1)}; }
FN S3 xor1(const S3& v, uint32_t m) { const V3 a = xor1(V3{v.xx, v.yy, v.zz}, m), b = xor1(V3{v.xy, v.xz, v.yz}, m); return {a.x, a.y, a.z, b.x, b.y, b.z}; }
FN AI xor1(const AI& v, uint32_t m) { return {xor1(v.A, m), {xor1(v.B.a, m), xor1(v.B.b, m), xor1(v.B.c, m)}, xor1(v.M, m), xor1(v.n, m), xor1(v.f, m)}; }

FN Kin kinematics(const Trunk& t, const Limb& l, int k) {
  Kin K;
  const bool leg = k < 2;
  K.Rp = q2m(t.q);
  K.Rt = mul(K.Rp, q2m(t.qa));
  K.r_t = mul(K.Rp, v3(K_RTORSO));
  const M3 Rb = leg ? K.Rp : K.Rt;
  K.R1 = mul(Rb, q2m(l.q1));
  K.r1 = mul(Rb, v3(K_RUP[k]));
  K.r2 = mul(K.R1, v3(K_RLO[k]));
  float s, c;
  sincosf(l.th, &s, &c);
  // leg: about y (c <- c, a), arm: about z (a <- a, b)
  const V3 p = leg ? K.R1.c : K.R1.a, q = leg ? K.R1.a : K.R1.b;
  const V3 p1 = axpy(c, p, s * q), q1 = axpy(c, q, -s * p);
  K.R2 = {leg ? q1 : p1, leg ? K.R1.b : q1, leg ? p1 : K.R1.c};
  const M3 Rl = leg ? K.R2 : K.Rt;  // the tip's parent: the shin, or the torso (lane 2: the head)
  K.R3 = mul(Rl, q2m(l.q3));
  K.r3 = mul(Rl, v3(K_RTIP[k]));
  return K;
}

// PD torque of a ball joint in the body frame, and the implicit diagonal arm + h kd (without kd on clamped axes)
FN V3 pd_ball(Q4 q, V3 w, V3 tar, const float* g, float h, V3& s) {
  const V3 len = qlog(q);
  float e[3] = {tar.x - len.x, tar.y - len.y, tar.z - len.z};
  const float v[3] = {w.x, w.y, w.z};
  float f[3], d[3];
  #pragma unroll
  for (int i = 0; i < 3; ++i) {
    e[i] -= 6.28318531f * rintf(e[i] * 0.159154943f);
    const float t = fmaf(g[0], e[i], -(g[1] * v[i]));
    const bool sat = fabsf(t) >= g[2];
    f[i] = sat ? copysignf(g[2], t) : t;
    d[i] = sat ? g[3] : fmaf(h, g[1], g[3]);
  }
  s = {d[0], d[1], d[2]};
  return {f[0], f[1], f[2]};
}
FN S3 rdr(const M3& R, V3 d) {  // R diag(d) R'
  const V3 a = d.x * R.a, b = d.y * R.b, c = d.z * R.c;
  return {a.x * R.a.x + b.x * R.b.x + c.x * R.c.x, a.y * R.a.y + b.y * R.b.y + c.y * R.c.y, a.z * R.a.z + b.z * R.b.z + c.z * R.c.z,
          a.x * R.a.y + b.x * R.b.y + c.x * R.c.y, a.x * R.a.z + b.x * R.b.z + c.x * R.c.z, a.y * R.a.z + b.y * R.b.z + c.y * R.c.z};
}
FN S3 iso(float s) { return {s, s, s, 0, 0, 0}; }

// ------------------------------------------------------------------------------------------------ candidates for mimic_exact.h
struct Seg { V3 a, b; float r; };
FN Seg seg(const M3& R, V3 o, const float* g) { return {o + mul(R, v3(g)), o + mul(R, v3(g + 3)), g[6]}; }
// closest points of two segments (weights s, t); points are segments of zero length. Returns the squared distance.
FN float segseg(V3 a, V3 u, V3 c, V3 w, float& s, float& t) {
  const V3 r = a - c;
  const float A = dot(u, u), B = dot(w, w), f = dot(w, r), e = dot(u, r), b = dot(u, w);
  const float ia = A > 1e-12f ? 1.0f / A : 0.0f, ib = B > 1e-12f ? 1.0f / B : 0.0f, det = A * B - b * b;
  s = det > 1e-7f * A * B ? __saturatef(__fdividef(b * f - e * B, det)) : 0.0f;
  t = (b * s + f) * ib;
  if (!(t >= 0.0f && t <= 1.0f)) { t = __saturatef(t); }
  s = __saturatef((b * t - e) * ia);
  if (B > 1e-12f) t = __saturatef((b * s + f) * ib);
  const V3 d = axpy(s, u, r) - t * w;
  return dot(d, d);
}
FN bool near(const Seg& p, const Seg& q) {
  float s, t;
  const float r = p.r + q.r;
  return segseg(p.a, p.b - p.a, q.a, q.b - q.a, s, t) < r * r;
}

// Does the world need substep_exact now? Positions relative to the pelvis. Conservative: the foot's box is a capsule, the
// pelvis' two spheres and the two collarbones are one capsule each.
FN bool touches(const Trunk& t, const Limb& l, const Kin& K, int lane, uint32_t mk) {
  const int k = lane & 3;
  const bool leg = k < 2;
  const V3 o1 = (leg ? V3{0, 0, 0} : K.r_t) + K.r1, o2 = o1 + K.r2, o3 = (leg ? o2 : K.r_t) + K.r3;
  const Seg U = seg(K.R1, o1, K_GL[k][0]), L = seg(K.R2, o2, K_GL[k][1]);
  Seg T = seg(leg ? K.R3 : K.R2, leg ? o3 : o2, K_GL[k][2]);
  bool hit = l.th < K_LIM[k][0] || l.th > K_LIM[k][1];
  // ---- the ground (a capsule's or sphere's lowest point); the foot is the fast path's
  float low = fminf(fminf(U.a.z, U.b.z) - U.r, fminf(L.a.z, L.b.z) - L.r);
  if (!leg) low = fminf(low, T.a.z - T.r);
  // ---- the trunk
  const V3 p0 = 0.07f * K.Rp.c, p1 = 0.205f * K.Rp.c;
  const Seg P = {p0, p1, 0.09f};
  const V3 ts = axpy(K_GT[2][2], K.Rt.c, K.r_t);
  const Seg S = {ts, ts, K_GT[2][6]};
  const V3 cm = K.r_t + axpy(-0.0168350004f, K.Rt.a, 0.237618193f * K.Rt.c), cw = 0.128177002f * K.Rt.b;
  const Seg C = {cm - cw, cm + cw, 0.054f};
  V3 hd = axpy(K_GT[5][2], K.R3.c, o3);  // (lane 2's)
  hd = {lane4(hd.x, lane, 2, mk), lane4(hd.y, lane, 2, mk), lane4(hd.z, lane, 2, mk)};
  const Seg H = {hd, hd, K_GT[5][6]};
  low = fminf(low, fminf(fminf(p0.z - 0.09f, p1.z - 0.07f), fminf(fminf(ts.z, hd.z + 0.015f) - 0.11f, fminf(C.a.z, C.b.z) - 0.054f)));
  hit |= t.pos.z + low < 0.0f;
  hit |= near(U, H) || near(L, H) || near(T, H) || near(L, P) || near(L, S) || near(L, C) || near(T, P) || near(T, S) || near(T, C);
  hit |= leg ? near(U, S) || near(U, C) || near(U, T) : near(U, P);
  // ---- the other limbs: the next lane's whole, and half of the opposite one's
  auto from = [&](const Seg& s, int d) {
    const int src = (lane + d) & 3;
    return Seg{{lane4(s.a.x, lane, src, mk), lane4(s.a.y, lane, src, mk), lane4(s.a.z, lane, src, mk)},
               {lane4(s.b.x, lane, src, mk), lane4(s.b.y, lane, src, mk), lane4(s.b.z, lane, src, mk)}, 0.0f};
  };
  {
    const int j = (k + 1) & 3;
    Seg u = from(U, 1), v = from(L, 1), w = from(T, 1);
    u.r = K_GL[j][0][6]; v.r = K_GL[j][1][6]; w.r = K_GL[j][2][6];
    hit |= near(U, u) || near(U, v) || near(U, w) || near(L, u) || near(L, v) || near(L, w) || near(T, u) || near(T, v) || near(T, w);
  }
  {
    const int j = (k + 2) & 3;
    Seg u = from(U, 2), v = from(L, 2), w = from(T, 2);
    u.r = K_GL[j][0][6]; v.r = K_GL[j][1][6]; w.r = K_GL[j][2][6];
    if (leg) hit |= near(U, u) || near(L, v) || near(T, w) || near(U, w) || near(T, u);
    else hit |= near(U, v) || near(L, u) || near(L, w) || near(T, v);
  }
  return hit;
}

constexpr float GRAV = 9.81f;
struct PhysStats { float iters, contacts, solves, unconverged; };

// Level of detail: CONTACT_M: the contact problem in MuJoCo's metric M (a second articulated-body pass); without it, in
// the metric M + h Kd of the integration (one pass, a stiffer foot). COUPLE: exchanges between the feet when both touch.
// DETECT: stop is set (for the whole world) when the state needs the full contact model; a stopped world is not integrated.
// QUAD: the warp's other worlds may be elsewhere.
template <bool CONTACT_M, int COUPLE, int MAXIT, bool STATS, bool DETECT = false, bool QUAD = false>
FN void substep(Trunk& t, Limb& l, const Target& tg, const int lane, const float h, bool last, bool& fell, PhysStats* st, bool* stop = nullptr) {
  const uint32_t mk = QUAD ? quad(lane) : WARP;
  const int k = lane & 3;
  const bool leg = k < 2;
  const Kin K = kinematics(t, l, k);
  if (DETECT) {  // (every quad takes part in the shuffles, stopped or not)
    const bool hit = (__ballot_sync(mk, touches(t, l, K, lane, mk)) >> (lane & 28) & 15u) != 0;
    *stop |= hit;
  }
  // ---- velocities
  const V3 wp = mul(K.Rp, t.w), wat = mul(K.Rt, t.wa), wt = wp + wat;
  const V3 wb = leg ? wp : wt;
  const V3 w1r = mul(K.R1, l.w1), w1 = wb + w1r;
  const V3 u = leg ? K.R2.b : K.R2.c;
  const V3 w2r = l.thd * u, w2 = w1 + w2r;
  const V3 wl = leg ? w2 : wt;
  const V3 w3r = mul(K.R3, l.w3), w3 = wl + w3r;
  const V3 z_t = cross(wp, wat), z1 = cross(wb, w1r), z2 = cross(w1, w2r), z3 = cross(wl, w3r);
  const V3 g_t = cross(wp, cross(wp, K.r_t)), g1 = cross(wb, cross(wb, K.r1)), g2 = cross(w1, cross(w1, K.r2)), g3 = cross(wl, cross(wl, K.r3));
  // ---- joint torques
  V3 da, d1, d3;
  const V3 ta = mul(K.Rt, pd_ball(t.qa, t.wa, tg.abd, K_GABD, h, da));
  const V3 t1 = mul(K.R1, pd_ball(l.q1, l.w1, tg.up, K_GUP[k], h, d1));
  const V3 t3 = mul(K.R3, pd_ball(l.q3, l.w3, tg.tip, K_GTIP[k], h, d3));
  const float t2f = K_GLO[k][0] * (tg.lo - l.th) - K_GLO[k][1] * l.thd;
  const bool sat2 = fabsf(t2f) >= K_GLO[k][2];
  const float t2 = sat2 ? copysignf(K_GLO[k][2], t2f) : t2f, d2 = sat2 ? K_GLO[k][3] : fmaf(h, K_GLO[k][1], K_GLO[k][3]);
  // ---- rigid bodies
  const Rigid bp = rigid(K.Rp, wp, K_PELVIS), bt = rigid(K.Rt, wt, K_TORSO), b1 = rigid(K.R1, w1, K_UP[k]), b2 = rigid(K.R2, w2, K_LO[k]);
  Rigid b3 = rigid(K.R3, w3, K_TIP[k]);
  // ---- heights and the ground
  const float zt = t.pos.z + K.r_t.z, z_1 = (leg ? t.pos.z : zt) + K.r1.z, z_2 = z_1 + K.r2.z, z_3 = (leg ? z_2 : zt) + K.r3.z;
  if (last) {  // does another body than a foot touch? (MimicKit reads the last substep's contact forces)
    auto low = [](const M3& R, float z, const float (*s)[4], int n) {
      float m = 1.0f;
      for (int i = 0; i < n; ++i) m = fminf(m, z + R.a.z * s[i][0] + R.b.z * s[i][1] + R.c.z * s[i][2] - s[i][3]);
      return m;
    };
    float m = fminf(low(K.R1, z_1, K_SUP[k], 2), low(K.R2, z_2, K_SLO[k], 3));
    m = fminf(m, fminf(low(K.Rp, t.pos.z, K_SPELVIS, 2), low(K.Rt, zt, K_STORSO, 5)));
    if (k == 2) m = fminf(m, low(K.R3, z_3, K_SHEAD, 1));
    fell = m < 0.0f;
  }
  // ---- foot corners below the plane
  uint32_t hit = 0;
  const V3 fc = mul(K.R3, v3(K_FOOTPOS)), hx = K_FOOTHALF[0] * K.R3.a, hy = K_FOOTHALF[1] * K.R3.b, hz = K_FOOTHALF[2] * K.R3.c;
  auto corner = [&](int i) { return axpy(i & 1 ? 1.0f : -1.0f, hx, axpy(i & 2 ? 1.0f : -1.0f, hy, axpy(i & 4 ? 1.0f : -1.0f, hz, fc))); };
  if (leg && z_3 < 0.2f) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) hit |= (z_3 + corner(i).z < 0.0f ? 1u : 0u) << i;
  }
  V3 wN = {0, 0, 0}, wF = {0, 0, 0};  // the ground's wrench on the foot, at its anchor

  if (__any_sync(mk, hit != 0)) {
    // ---- the articulated inertias of the limbs in the metric M (or M + h Kd), without contact forces
    const S3 S3_ = CONTACT_M ? iso(K_GTIP[k][3]) : rdr(K.R3, d3), S1_ = CONTACT_M ? iso(K_GUP[k][3]) : rdr(K.R1, d1);
    const S3 Sa_ = CONTACT_M ? iso(K_GABD[3]) : rdr(K.Rt, da);
    const float s2 = CONTACT_M ? K_GLO[k][3] : d2;
    AI tip = ai(b3);
    const Ball u3 = elim_ball(tip, S3_, t3, z3);
    shift(tip, K.r3, g3);
    AI I = ai(b2);
    if (leg) add(I, tip);
    const Hinge u2 = elim_hinge(I, u, s2, t2, z2);
    shift(I, K.r2, g2);
    add(I, b1);
    const Ball u1 = elim_ball(I, S1_, t1, z1);
    shift(I, K.r1, g1);
    AI T = I;
    if (k == 2) add(T, tip);  // the head
    T = sum2(T, lane, 2, mk);
    add(T, bt);
    elim_ball(T, Sa_, ta, z_t);
    shift(T, K.r_t, g_t);
    add(T, bp);
    // ---- the whole body seen from the foot: the pelvis with everything but this leg, outwards through hip, knee, ankle
    // (a joint seen from its other side: torque and relative motion change sign)
    add(T, xor1(I, mk));
    const bool both = COUPLE > 0 && __any_sync(mk, __shfl_xor_sync(mk, hit, 1) != 0 && hit != 0);
    AI H = T;
    Ball o1, o3;
    Hinge o2;
    shift(H, -K.r1, -g1);
    o1 = elim_ball(H, S1_, -t1, -z1);
    add(H, b1);
    shift(H, -K.r2, -g2);
    o2 = elim_hinge(H, u, s2, -t2, -z2);
    add(H, b2);
    shift(H, -K.r3, -g3);
    o3 = elim_ball(H, S3_, -t3, -z3);
    add(H, b3);
    // ---- the soft contacts: J qdd excludes the velocity-product accelerations (MuJoCo's rows), aref = -b J v - k imp dist
    const V3 al1 = z1, ac1 = g1, ac2 = ac1 + cross(al1, K.r2) + g2, al2 = al1 + z2, ac3 = ac2 + cross(al2, K.r3) + g3, al3 = al2 + z3;
    const V3 v3_ = t.v + cross(wp, K.r1) + cross(w1, K.r2) + cross(w2, K.r3);
    const float tc = fmaxf(C_TC, 2.0f * h), kk = 1.0f / (C_DMAX * C_DMAX * tc * tc * C_DR * C_DR), bb = 2.0f / (C_DMAX * tc);
    const V3 k0 = V3{0.0f, 0.0f, -GRAV} - ac3 + bb * v3_, k1 = axpy(bb, w3, -al3);
    auto row = [&](int i, V3& r, V3& c, float& D) {  // corner i: its contact point, the constant of its acceleration, D
      r = corner(i);
      const float d = z_3 + r.z, x = fminf(-d * (1.0f / C_WIDTH), 1.0f), y = 1.0f - x;
      const float imp = C_DMIN + (x <= 0.5f ? 2.0f * x * x : 1.0f - 2.0f * y * y) * (C_DMAX - C_DMIN);
      r.z -= 0.5f * d;
      c = k0 + cross(k1, r);
      c.z += kk * imp * d;
      D = __fdividef(imp, C_IW * (1.0f - imp));
    };
    auto active = [&](V3 al, V3 a) {  // the pyramid rows that push (4 bits a corner)
      uint32_t s = 0;
      for (uint32_t m = hit; m; m &= m - 1) {
        const int i = __ffs(m) - 1;
        V3 r, kc;
        float D;
        row(i, r, kc, D);
        const V3 q = a + cross(al, r) + kc;
        s |= ((q.z + q.y < 0.0f ? 1u : 0u) | (q.z - q.y < 0.0f ? 2u : 0u) | (q.z + q.x < 0.0f ? 4u : 0u) | (q.z - q.x < 0.0f ? 8u : 0u)) << (4 * i);
      }
      return s;
    };
    V3 al = {0, 0, 0}, a = {0, 0, 0};
    uint32_t S = 0;
    if (hit) {  // all pyramid rows of the touching corners: a sticking foot
      #pragma unroll
      for (int i = 0; i < 8; ++i) S |= (hit >> i & 1u) * (15u << (4 * i));
    }
    V3 dn = {0, 0, 0}, df = {0, 0, 0};  // the other foot's contribution to the bias
    const int rounds = both ? COUPLE + 1 : 1;
    for (int c = 0; c < rounds; ++c) {
      if (hit) {
        V3 alo = al, ao = a;
        int it = 0;
        while (true) {
          AI C = {{0, 0, 0, 0, 0, 0}, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, {0, 0, 0, 0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
          for (uint32_t m = hit; m; m &= m - 1) {
            const int i = __ffs(m) - 1;
            const uint32_t s = S >> (4 * i);
            V3 r, kc;
            float D;
            row(i, r, kc, D);
            const float a1 = s & 1u ? D : 0.0f, a2 = s & 2u ? D : 0.0f, a3 = s & 4u ? D : 0.0f, a4 = s & 8u ? D : 0.0f;
            const float zz = a1 + a2 + a3 + a4, yy = a1 + a2, xx = a3 + a4, zy = a1 - a2, zx = a3 - a4;
            const V3 cx = {xx, 0, zx}, cy = {0, yy, zy}, cz = {zx, zy, zz};
            const V3 qx = cross(r, cx), qy = cross(r, cy), qz = cross(r, cz);  // [r]x K, columns
            C.M.xx += xx; C.M.yy += yy; C.M.zz += zz; C.M.xz += zx; C.M.yz += zy;
            C.B.a = C.B.a + qx; C.B.b = C.B.b + qy; C.B.c = C.B.c + qz;
            // - ([r]x K) [r]x
            const V3 e0 = r.z * qy - r.y * qz, e1 = r.x * qz - r.z * qx, e2 = r.y * qx - r.x * qy;
            C.A.xx -= e0.x; C.A.yy -= e1.y; C.A.zz -= e2.z; C.A.xy -= e1.x; C.A.xz -= e2.x; C.A.yz -= e2.y;
            const V3 f = axpy(kc.x, cx, axpy(kc.y, cy, kc.z * cz));
            C.f = C.f + f;
            C.n = C.n + cross(r, f);
          }
          solve6(H.A + C.A, H.B + C.B, H.M + C.M, -(H.n + dn + C.n), -(H.f + df + C.f), al, a);
          uint32_t S1 = active(al, a);
          ++it;
          const bool done = S1 == S;
          if (STATS && !done && it >= MAXIT) st->unconverged += 1.0f;
          if (done || it >= MAXIT) {
            wN = -(C.n + mul(C.A, al) + mul(C.B, a));
            wF = -(C.f + tmul(C.B, al) + mul(C.M, a));
            break;
          }
          if (it >= 2) {  // the full step may overshoot: the cost's minimum along it (convex, piecewise quadratic)
            const V3 dl = al - alo, da = a - ao;
            const V3 Hl = mul(H.A, dl) + mul(H.B, da), Ha = tmul(H.B, dl) + mul(H.M, da);
            const float c1 = dot(dl, Hl) + dot(da, Ha), c0 = dot(alo, Hl) + dot(ao, Ha) + dot(dl, H.n + dn) + dot(da, H.f + df);
            auto slope = [&](float x) {  // d cost / d x at alo + x dl, ao + x da
              float g = c0 + x * c1;
              const V3 lx = axpy(x, dl, alo), ax = axpy(x, da, ao);
              for (uint32_t m = hit; m; m &= m - 1) {
                V3 r, kc;
                float D;
                row(__ffs(m) - 1, r, kc, D);
                const V3 q = ax + cross(lx, r) + kc, e = da + cross(dl, r);
                g += D * (fminf(q.z + q.y, 0.0f) * (e.z + e.y) + fminf(q.z - q.y, 0.0f) * (e.z - e.y) +
                          fminf(q.z + q.x, 0.0f) * (e.z + e.x) + fminf(q.z - q.x, 0.0f) * (e.z - e.x));
              }
              return g;
            };
            float hi = 1.0f, gh = slope(1.0f);
            if (gh > 0.0f) {
              float lo = 0.0f, gl = slope(0.0f), x = 1.0f;
              for (int q = 0; q < 8 && gl < 0.0f; ++q) {
                x = lo + (hi - lo) * fminf(fmaxf(gl / (gl - gh), 0.05f), 0.95f);
                const float g = slope(x);
                if (fabsf(g) < 1e-3f * fabsf(gl)) break;
                if (g < 0.0f) { lo = x; gl = g; } else { hi = x; gh = g; }
              }
              al = axpy(x, dl, alo);
              a = axpy(x, da, ao);
              S1 = active(al, a);
            }
          }
          alo = al; ao = a;
          S = S1;
        }
        if (STATS) { st->iters += it; st->solves += 1.0f; st->contacts += c == 0 ? __popc(hit) : 0; }
      }
      if (c + 1 < rounds) {  // the wrench through the leg to the pelvis, across, and out to the other foot
        V3 n = -tmul(u3.P, wN), f = tmul(u3.E, wN) - wF;
        n = n + cross(K.r3, f);
        float s = dot(u, n);
        n = axpy(-s, u2.UA, n); f = axpy(-s, u2.UB, f);
        n = n + cross(K.r2, f);
        f = f - tmul(u1.E, n); n = tmul(u1.P, n);
        n = n + cross(K.r1, f);
        n = xor1(n, mk); f = xor1(f, mk);
        n = n - cross(K.r1, f);
        f = f - tmul(o1.E, n); n = tmul(o1.P, n);
        n = n - cross(K.r2, f);
        s = dot(u, n);
        n = axpy(-s, o2.UA, n); f = axpy(-s, o2.UB, f);
        n = n - cross(K.r3, f);
        df = f - tmul(o3.E, n); dn = tmul(o3.P, n);
      }
    }
  }

  // ---- (M + h Kd) qdd = tau - bias + J' f
  b3.n = b3.n - wN;
  b3.f = b3.f - wF;
  AI tip = ai(b3);
  const Ball j3 = elim_ball(tip, rdr(K.R3, d3), t3, z3);
  shift(tip, K.r3, g3);
  AI I = ai(b2);
  if (leg) add(I, tip);
  const Hinge j2 = elim_hinge(I, u, d2, t2, z2);
  shift(I, K.r2, g2);
  add(I, b1);
  const Ball j1 = elim_ball(I, rdr(K.R1, d1), t1, z1);
  shift(I, K.r1, g1);
  AI T = I;
  if (k == 2) add(T, tip);
  T = sum2(T, lane, 2, mk);
  add(T, bt);
  const Ball ja = elim_ball(T, rdr(K.Rt, da), ta, z_t);
  shift(T, K.r_t, g_t);
  add(T, bp);
  add(T, sum2(I, lane, 0, mk));
  V3 alp, ap;
  solve6(T.A, T.B, T.M, -T.n, -T.f, alp, ap);
  const V3 at = ap + cross(alp, K.r_t) + g_t, alt = fwd(ja, alp, at);
  const V3 alb = leg ? alp : alt, ab = leg ? ap : at;
  const V3 a1 = ab + cross(alb, K.r1) + g1, al1 = fwd(j1, alb, a1);
  const V3 a2 = a1 + cross(al1, K.r2) + g2;
  const float qdd = j2.g - dot(j2.UA, al1) - dot(j2.UB, a2);
  const V3 al2 = axpy(qdd, u, al1 + z2);
  const V3 all = leg ? al2 : alt, al_ = leg ? a2 : at;
  const V3 a3 = al_ + cross(all, K.r3) + g3, al3 = fwd(j3, all, a3);
  if (DETECT && *stop) return;
  // ---- semi-implicit Euler: velocities, then positions with the new velocities
  t.v = axpy(h, ap, t.v);
  t.v.z -= h * GRAV;
  t.w = axpy(h, tmul(K.Rp, alp), t.w);
  t.wa = axpy(h, tmul(K.Rt, alt - alp - z_t), t.wa);
  l.w1 = axpy(h, tmul(K.R1, al1 - alb - z1), l.w1);
  l.thd = fmaf(h, qdd, l.thd);
  l.w3 = axpy(h, tmul(K.R3, al3 - all - z3), l.w3);
  t.pos = axpy(h, t.v, t.pos);
  t.q = qexp_step(t.q, h * t.w);
  t.qa = qexp_step(t.qa, h * t.wa);
  l.q1 = qexp_step(l.q1, h * l.w1);
  l.th = fmaf(h, l.thd, l.th);
  l.q3 = qexp_step(l.q3, h * l.w3);
}
