// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The full contact model of the original (MuJoCo's rows): on top of mimic_phys.h's feet on the ground
//   - self-collisions of every pair that the original tests (condim 1: one frictionless row a contact),
//   - the knees' and elbows' limits,
//   - ground contact of every body (pyramidal friction).
// They are rare on this task, so the fast kernel only looks for them (touches()); a world that has one
// goes on a list, and a second kernel (k_exact) finishes its control step with substep_exact().
//
// Few worlds, so only latency counts: a world gets a block of 128 threads. Every pair of shapes is a thread's; the 34 x 34
// system is dense, in shared memory. substep_exact minimizes MuJoCo's cost over the accelerations x by Newton's method with an
// exact line search:   (M + J' D J) x = b - J' D c   over the active rows, b = tau - bias.
// The lanes' state (Trunk, Limb) is the same in all 32 quads of the block.
#pragma once
#include "mimic_phys.h"

// ------------------------------------------------------------------------------------------------ narrow phase
struct Self { V3 n, p; float d, iw; int A, B; };  // normal from body A to B, point (relative to the pelvis), distance
// bodies: 0 pelvis, 1 torso, 2 + 3 k + j: lane k's upper, lower and tip body (10: the head)
struct Box { V3 c; M3 R; };

FN float sphere_box(V3 q, V3& n) {  // the signed distance of a point (box frame) from the foot's box; n: outward from the box
  const V3 h = v3(K_FOOTHALF);
  const V3 c = {fminf(fmaxf(q.x, -h.x), h.x), fminf(fmaxf(q.y, -h.y), h.y), fminf(fmaxf(q.z, -h.z), h.z)};
  const V3 d = q - c;
  const float l = sqrtf(dot(d, d));
  if (l > 1e-7f) { n = (1.0f / l) * d; return l; }
  const float x = h.x - fabsf(q.x), y = h.y - fabsf(q.y), z = h.z - fabsf(q.z);
  if (x <= y && x <= z) { n = {copysignf(1.0f, q.x), 0, 0}; return -x; }
  if (y <= z) { n = {0, copysignf(1.0f, q.y), 0}; return -y; }
  n = {0, 0, copysignf(1.0f, q.z)};
  return -z;
}
struct Contacts {  // of a pair
  Self c[2]; int n;
  FN void add(V3 nr, V3 p, float d, float iw, int A, int B) { if (d < 0.0f && n < 2) c[n++] = {nr, p, d, iw, A, B}; }
  FN void round(const Seg& p, const Seg& q, float iw, int A, int B) {
    float s, t;
    const V3 u = p.b - p.a, w = q.b - q.a;
    segseg(p.a, u, q.a, w, s, t);
    const V3 x = axpy(s, u, p.a), d = axpy(t, w, q.a) - x;
    const float len = sqrtf(dot(d, d)), dist = len - p.r - q.r;
    const V3 nr = len > 1e-7f ? (1.0f / len) * d : V3{1, 0, 0};
    add(nr, axpy(p.r + 0.5f * dist, nr, x), dist, iw, A, B);
  }
  FN void box(const Seg& p, const Box& b, float iw, int A, int B) {  // a capsule (body A) and a foot (body B)
    const V3 a = tmul(b.R, p.a - b.c), u = tmul(b.R, p.b - p.a), h = v3(K_FOOTHALF);
    // the distance along the segment is convex: bisect its slope for both ends of the closest interval
    auto slope = [&](float t) {
      const V3 q = axpy(t, u, a);
      const V3 e = {q.x - fminf(fmaxf(q.x, -h.x), h.x), q.y - fminf(fmaxf(q.y, -h.y), h.y), q.z - fminf(fmaxf(q.z, -h.z), h.z)};
      return dot(e, u);
    };
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 18; ++i) { const float m = 0.5f * (lo + hi); if (slope(m) < 0.0f) lo = m; else hi = m; }
    auto at = [&](float t) {
      V3 n;
      const V3 q = axpy(t, u, a);
      const float l = sphere_box(q, n), d = l - p.r;
      add(-mul(b.R, n), b.c + mul(b.R, axpy(-(p.r + 0.5f * d), n, q)), d, iw, A, B);
    };
    const float t0 = hi;
    at(t0);
    // the far end, cut to the part above the box: the second contact of a capsule lying on a face
    const float t1 = t0 < 0.5f ? 1.0f : 0.0f;
    float f = t1 - t0;
    const V3 q0 = axpy(t0, u, a);
    const float qa[3] = {q0.x, q0.y, q0.z}, ua[3] = {u.x, u.y, u.z}, ha[3] = {h.x, h.y, h.z};
    int face = 0;
    float out = -1e9f;
    for (int i = 0; i < 3; ++i) { const float o = fabsf(qa[i]) - ha[i]; if (o > out) { out = o; face = i; } }
    for (int i = 0; i < 3; ++i) {
      if (i == face || fabsf(ua[i]) < 1e-9f) continue;
      const float e = ((f * ua[i] > 0.0f ? ha[i] : -ha[i]) - qa[i]) / ua[i];
      if (f > 0.0f) f = fminf(f, fmaxf(e, 0.0f)); else f = fmaxf(f, fminf(e, 0.0f));
    }
    if (fabsf(f) > 0.05f) at(t0 + f);
  }
  FN void boxes(const Box& p, const Box& q, float iw, int A, int B) {  // foot and foot: the deepest point of the shallowest axis
    const V3 h = v3(K_FOOTHALF), d = q.c - p.c;
    const V3 ax[6] = {p.R.a, p.R.b, p.R.c, q.R.a, q.R.b, q.R.c};
    const float ha[3] = {h.x, h.y, h.z};
    auto ext = [&](const M3& R, V3 n) { return h.x * fabsf(dot(R.a, n)) + h.y * fabsf(dot(R.b, n)) + h.z * fabsf(dot(R.c, n)); };
    float best = 1e9f;
    int bi = 0;
    V3 bn = {1, 0, 0};
    for (int i = 0; i < 15; ++i) {
      V3 n = i < 6 ? ax[i] : cross(ax[(i - 6) / 3], ax[3 + (i - 6) % 3]);
      const float l = sqrtf(dot(n, n));
      if (l < 1e-3f) continue;
      n = (1.0f / l) * n;
      const float c = dot(n, d), g = ext(p.R, n) + ext(q.R, n) - fabsf(c);
      if (g <= 0.0f) return;
      if (g < best - (i >= 6 ? 1e-5f : 0.0f)) { best = g; bi = i; bn = c < 0.0f ? -n : n; }
    }
    auto vert = [&](const M3& R, V3 c, V3 n) {  // the furthest corner along n; the middle of a feature that is level
      const float s0 = dot(R.a, n), s1 = dot(R.b, n), s2 = dot(R.c, n);
      auto sg = [](float s) { return fabsf(s) < 1e-4f ? 0.0f : copysignf(1.0f, s); };
      return c + (sg(s0) * h.x) * R.a + (sg(s1) * h.y) * R.b + (sg(s2) * h.z) * R.c;
    };
    if (bi < 3) add(bn, axpy(0.5f * best, bn, vert(q.R, q.c, -bn)), -best, iw, A, B);
    else if (bi < 6) add(bn, axpy(-0.5f * best, bn, vert(p.R, p.c, bn)), -best, iw, A, B);
    else {
      const int i = (bi - 6) / 3, j = (bi - 6) % 3;
      auto edge = [&](const M3& R, V3 c, V3 n, int e, V3& a, V3& u) {  // the supporting edge along axis e
        const V3 x[3] = {R.a, R.b, R.c};
        a = c;
        for (int m = 0; m < 3; ++m) if (m != e) a = axpy(copysignf(ha[m], dot(x[m], n)), x[m], a);
        a = axpy(-ha[e], x[e], a);
        u = (2.0f * ha[e]) * x[e];
      };
      V3 a, u, c, w;
      edge(p.R, p.c, bn, i, a, u);
      edge(q.R, q.c, -bn, j, c, w);
      float s, t;
      segseg(a, u, c, w, s, t);
      add(bn, 0.5f * (axpy(s, u, a) + axpy(t, w, c)), -best, iw, A, B);
    }
  }
};

// ------------------------------------------------------------------------------------------------ tables
// dofs: 0 root linear (world axes), 3 root angular (pelvis axes), 6 abdomen, 9 + 7 k: lane k's upper joint (3), hinge, tip (3;
// lane 2's: the neck; lane 3 has none). bodies: 0 pelvis, 1 torso, 2 + 3 k + j. shapes: 6 of the trunk (K_GT), 6 + 3 k + j
constexpr int NV = 34, NB = 14, NP = 20, NS = 12, NG = NP + NS + 4, NR = 3 * NP + NS + 4, TH = 128, NPAIR = 120, NCAND = 42;
constexpr uint64_t A_P = 0x3F, A_T = 0x1FF;
constexpr uint64_t anc(int k, int j) { return (k < 2 ? A_P : A_T) | (k == 2 && j == 2 ? 0 : 7ull << (9 + 7 * k)) | (j >= 1 && !(k == 2 && j == 2) ? 1ull << (12 + 7 * k) : 0) | (j == 2 && k < 3 ? 7ull << (13 + 7 * k) : 0); }
__constant__ const uint64_t ANC[NB] = {A_P, A_T, anc(0, 0), anc(0, 1), anc(0, 2), anc(1, 0), anc(1, 1), anc(1, 2), anc(2, 0), anc(2, 1), anc(2, 2), anc(3, 0), anc(3, 1), 0};
__constant__ const uint16_t DESC[NB] = {0x1FFF, 0x1F02, 0x1C, 0x18, 0x10, 0xE0, 0xC0, 0x80, 0x300, 0x200, 0x400, 0x1800, 0x1000, 0};  // the bodies that a body carries, with itself
__constant__ const uint8_t DBODY[NV] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 4, 4, 5, 5, 5, 6, 7, 7, 7, 8, 8, 8, 9, 10, 10, 10, 11, 11, 11, 12};
struct Pairs { uint8_t a[NPAIR] = {}, b[NPAIR] = {}; int n = 0;
  constexpr void add(int i, int j) { a[n] = uint8_t(i); b[n] = uint8_t(j); ++n; }
  constexpr Pairs() {  // capsule before box; without parent and child
    for (int i = 0; i < 6; ++i) for (int k = 0; k < 4; ++k) for (int j = 0; j < 3; ++j) if (!(j == 0 && (k < 2 ? i < 2 : i >= 2 && i < 5))) add(i, 6 + 3 * k + j);
    add(6, 8); add(9, 11); add(0, 5); add(1, 5);
    for (int k = 0; k < 4; ++k) for (int m = k + 1; m < 4; ++m) for (int j = 0; j < 9; ++j) { const int p = 6 + 3 * k + j / 3, q = 6 + 3 * m + j % 3; if (p == 8 && q != 11) add(q, p); else if (p == 11) add(q, p); else add(p, q); }
  }
};
static_assert(Pairs().n == NPAIR);
__constant__ constexpr Pairs PAIR{};
FN int shape_body(int g) { return g < 2 ? 0 : g < 5 ? 1 : g == 5 ? 10 : (g - 6) >= 6 && (g - 6) % 3 == 2 ? g - 5 : g - 4; }  // (the hands are on the lower arms)
FN float shape_iw(int g) { return g < 6 ? K_GTW[g] : K_GLW[(g - 6) / 3][(g - 6) % 3]; }

struct Point { V3 x, t; float D; int b; };  // relative to the pelvis; tangent; 1/R
struct World {  // shared
  M3 R[NB]; V3 P[NB], V[NB], W[NB]; Seg shape[18];
  float I[NB][16], C[NB][16];  // about the pelvis: mass, m com (3), inertia (6), - bias force at zero acceleration (6); summed over what a body carries
  V3 sa[NV], sl[NV], fn[NV], ff[NV];  // a dof's motion, and the momentum that it gives the bodies it carries
  float tau[NV], arm[NV], imp[NV], b[NV], M[NV][NV], H[NV + 1][NV + 1], id[NV];
  Point p[NP]; Self s[NS]; float ld[4], lj[4], lc[4]; int ldof[4];
  float J[NR][NV + 1], K[NR][NV + 1], D[NG], q[NR], dq[NR], f[NR], x[NV], d[NV]; uint8_t act[NG];
  uint32_t bal[2][4]; float red[4];
};

FN float imp_(float d, float dmin, float dmax, float width) {
  const float x = fminf(-d / width, 1.0f), y = 1.0f - x;
  return dmin + (x <= 0.5f ? 2.0f * x * x : 1.0f - 2.0f * y * y) * (dmax - dmin);
}
// ranks of the block's threads with a flag; n: how many
FN int rank_of(World& w, int id, int tid, bool has, int& n) {
  const uint32_t b = __ballot_sync(WARP, has);
  if ((tid & 31) == 0) w.bal[id][tid >> 5] = b;
  __syncthreads();
  int r = __popc(b & ((1u << (tid & 31)) - 1u));
  n = 0;
  for (int i = 0; i < 4; ++i) { const int c = __popc(w.bal[id][i]); n += c; if (i < (tid >> 5)) r += c; }
  __syncthreads();
  return r;
}
FN float total(World& w, int tid, float v) {
  for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(WARP, v, s);
  if ((tid & 31) == 0) w.red[tid >> 5] = v;
  __syncthreads();
  v = w.red[0] + w.red[1] + w.red[2] + w.red[3];
  __syncthreads();
  return v;
}

// ------------------------------------------------------------------------------------------------ the dense system
// element e of a lower triangle of size 35, last row and column first: the trailing part after any pivot is a prefix
struct Tri { int i[5], j[5]; };
FN Tri triangle(int tid) {
  Tri t;
  for (int s = 0; s < 5; ++s) {
    const int e = tid + TH * s;
    int b = int((sqrtf(8.0f * e + 1.0f) - 1.0f) * 0.5f);
    if ((b + 1) * (b + 2) / 2 <= e) ++b;
    if (b * (b + 1) / 2 > e) --b;
    t.i[s] = NV - (e - b * (b + 1) / 2); t.j[s] = NV - b;  // (b = 35 and more: nothing)
  }
  return t;
}
// H = L L' in place, two columns a step; its last row: the right side -> inv(L) of it; id: 1 / diagonal. A thread loads all of
// its elements before it stores any: the loads overlap.
FN void factor(World& w, const Tri& T, int tid) {
  float* H = w.H[0];
  constexpr int LD = NV + 1;
  int ri[5], rj[5];
  #pragma unroll
  for (int s = 0; s < 5; ++s) { ri[s] = T.i[s] * LD; rj[s] = max(T.j[s], 0) * LD; }
  #pragma unroll 1
  for (int k = 0; k < NV; k += 2) {
    const float a = H[k * LD + k], b = H[(k + 1) * LD + k], c = H[(k + 1) * LD + k + 1];
    const int r = (k + 2 + tid) * LD + k;
    const bool in = k + 2 + tid <= NV;
    const float u = in ? H[r] : 0.0f, v = in ? H[r + 1] : 0.0f;
    const float p0 = rsqrtf(a), l = b * p0, p1 = rsqrtf(fmaf(-l, l, c)), y = u * p0;
    __syncthreads();  // (all have read the pivots)
    if (tid == 0) { w.id[k] = p0; w.id[k + 1] = p1; H[(k + 1) * LD + k] = l; }
    if (in) { H[r] = y; H[r + 1] = fmaf(-y, l, v) * p1; }
    __syncthreads();
    float h[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
      const int j = max(T.j[s], 0);
      h[s] = fmaf(-H[ri[s] + k + 1], H[rj[s] + k + 1], fmaf(-H[ri[s] + k], H[rj[s] + k], H[ri[s] + j]));
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) if (T.j[s] > k + 1) H[ri[s] + T.j[s]] = h[s];
    __syncthreads();
  }
}
// H = M + J' K, its last row b - J' (K c); K: the rows' K J, or null for the last solve (imp: with the implicit damping, J' f)
FN void assemble(World& w, const Tri& T, int nr, bool newton) {
  float v[5];
  #pragma unroll
  for (int s = 0; s < 5; ++s) { const int i = T.i[s], j = max(T.j[s], 0); v[s] = i < NV ? w.M[i][j] + (!newton && i == j ? w.imp[i] - w.arm[i] : 0.0f) : w.b[j]; }
  if (newton) {
    #pragma unroll 2
    for (int r = 0; r < nr; ++r)
      #pragma unroll
      for (int s = 0; s < 5; ++s) { const int i = T.i[s], j = max(T.j[s], 0); v[s] = i < NV ? fmaf(w.J[r][i], w.K[r][j], v[s]) : fmaf(-w.J[r][j], w.K[r][NV], v[s]); }
  } else {
    #pragma unroll
    for (int s = 0; s < 5; ++s) if (T.i[s] == NV) for (int r = 0; r < nr; ++r) v[s] = fmaf(w.J[r][max(T.j[s], 0)], w.f[r], v[s]);
  }
  #pragma unroll
  for (int s = 0; s < 5; ++s) if (T.j[s] >= 0) w.H[T.i[s]][T.j[s]] = v[s];
  __syncthreads();
}
// L' y = z (rows 0 .. 31 a lane each, z32, z33 on all); y into out. Warp 0
FN void backward(World& w, int lane, float z, float z32, float z33, float* out) {
  const float y33 = z33 * w.id[33], y32 = (z32 - w.H[33][32] * y33) * w.id[32], di = w.id[lane];
  z -= w.H[33][lane] * y33 + w.H[32][lane] * y32;
  #pragma unroll 4
  for (int k = 31; k >= 0; --k) {
    const float y = __shfl_sync(WARP, z * di, k);
    if (lane < k) z -= w.H[k][lane] * y;
  }
  out[lane] = z * di;
  if (lane < 2) out[32 + lane] = lane ? y33 : y32;
}
FN void forward_backward(World& w, int lane, const float* r, float* out) {  // L L' y = r. Warp 0
  float z = r[lane], z2 = r[32], z3 = r[33];
  const float di = w.id[lane];
  #pragma unroll 4
  for (int k = 0; k < 32; ++k) {
    const float y = __shfl_sync(WARP, z * di, k);
    if (lane > k) z -= w.H[lane][k] * y;
  }
  z *= di;
  float s2 = w.H[32][lane] * z, s3 = w.H[33][lane] * z;
  for (int s = 16; s; s >>= 1) { s2 += __shfl_xor_sync(WARP, s2, s); s3 += __shfl_xor_sync(WARP, s3, s); }
  z2 = (z2 - s2) * w.id[32];
  z3 = (z3 - s3 - w.H[33][32] * z2) * w.id[33];
  backward(w, lane, z, z2, z3, out);
}

template <int MAXIT, bool STATS>
FN void substep_exact(World& w, Trunk& t, Limb& l, const Target& tg, const int tid, const Tri& T, const float h, bool last, bool& fell, PhysStats* st) {
  const int k = tid & 3, lane = tid & 31, d0 = 9 + 7 * k;
  const bool leg = k < 2;
  const V3 O = {0, 0, 0};
  // ---- a lane's bodies, joints and shapes
  {
    const Kin K = kinematics(t, l, k);
    const V3 wp = mul(K.Rp, t.w), wat = mul(K.Rt, t.wa), wt = wp + wat, wb = leg ? wp : wt, w1r = mul(K.R1, l.w1), w1 = wb + w1r;
    const V3 u = leg ? K.R2.b : K.R2.c, w2r = l.thd * u, w2 = w1 + w2r, wl = leg ? w2 : wt, w3r = mul(K.R3, l.w3), w3 = wl + w3r;
    const V3 P2 = (leg ? O : K.r_t) + K.r1, P3 = P2 + K.r2, P4 = (leg ? P3 : K.r_t) + K.r3;
    const V3 Vt = t.v + cross(wp, K.r_t), V2 = (leg ? t.v : Vt) + cross(wb, K.r1), V3_ = V2 + cross(w1, K.r2), V4 = (leg ? V3_ : Vt) + cross(wl, K.r3);
    // accelerations at zero joint accelerations (no gravity: x[0..2] are relative to free fall)
    const V3 At = cross(wp, wat), at = cross(wp, cross(wp, K.r_t)), Ab = leg ? O : At, ab = leg ? O : at;
    const V3 A2 = Ab + cross(wb, w1r), a2 = ab + cross(Ab, K.r1) + cross(wb, cross(wb, K.r1));
    const V3 A3 = A2 + cross(w1, w2r), a3 = a2 + cross(A2, K.r2) + cross(w1, cross(w1, K.r2));
    const V3 Al = leg ? A3 : At, al = leg ? a3 : at, A4 = Al + cross(wl, w3r), a4 = al + cross(Al, K.r3) + cross(wl, cross(wl, K.r3));
    V3 da, d1, d3;
    const V3 ta = pd_ball(t.qa, t.wa, tg.abd, K_GABD, h, da), t1 = pd_ball(l.q1, l.w1, tg.up, K_GUP[k], h, d1), t3 = pd_ball(l.q3, l.w3, tg.tip, K_GTIP[k], h, d3);
    const float tf = K_GLO[k][0] * (tg.lo - l.th) - K_GLO[k][1] * l.thd;
    const bool sat = fabsf(tf) >= K_GLO[k][2];
    if (tid < 4) {
      auto body = [&](int b, const M3& R, V3 P, V3 V, V3 om, V3 A, V3 a, const float* kk) {
        const Rigid r = rigid(R, om, kk);
        w.R[b] = R; w.P[b] = P; w.V[b] = V; w.W[b] = om;
        const V3 N = mul(r.J, A) + cross(r.mc, a) + r.n, F = r.m * a + cross(A, r.mc) + r.f, No = N + cross(P, F), c = axpy(r.m, P, r.mc);
        const float pc = 2.0f * dot(P, r.mc) + r.m * dot(P, P);
        const V3 y = axpy(r.m, P, 2.0f * r.mc);  // - (P mc' + mc P' + m P P')
        const float v[16] = {r.m, c.x, c.y, c.z, r.J.xx + pc - P.x * y.x, r.J.yy + pc - P.y * y.y, r.J.zz + pc - P.z * y.z,
                             r.J.xy - 0.5f * (P.x * y.y + P.y * y.x), r.J.xz - 0.5f * (P.x * y.z + P.z * y.x), r.J.yz - 0.5f * (P.y * y.z + P.z * y.y), -No.x, -No.y, -No.z, -F.x, -F.y, -F.z};
        for (int i = 0; i < 16; ++i) w.I[b][i] = v[i];
      };
      auto dof = [&](int i, V3 a, V3 P, float tau, float arm, float imp) { w.sa[i] = a; w.sl[i] = cross(P, a); w.tau[i] = tau; w.arm[i] = arm; w.imp[i] = imp; };
      auto ball = [&](int i, const M3& R, V3 P, V3 tau, float arm, V3 d) { dof(i, R.a, P, tau.x, arm, d.x); dof(i + 1, R.b, P, tau.y, arm, d.y); dof(i + 2, R.c, P, tau.z, arm, d.z); };
      if (k == 0) {
        body(0, K.Rp, O, t.v, wp, O, O, K_PELVIS);
        ball(3, K.Rp, O, O, 0.0f, O);
        for (int i = 0; i < 3; ++i) { dof(i, O, O, 0.0f, 0.0f, 0.0f); w.sl[i] = {i == 0 ? 1.0f : 0.0f, i == 1 ? 1.0f : 0.0f, i == 2 ? 1.0f : 0.0f}; }
        for (int i = 0; i < 2; ++i) w.shape[i] = seg(K.Rp, O, K_GT[i]);
      }
      if (k == 1) {
        body(1, K.Rt, K.r_t, Vt, wt, At, at, K_TORSO);
        ball(6, K.Rt, K.r_t, ta, K_GABD[3], da);
        for (int i = 2; i < 5; ++i) w.shape[i] = seg(K.Rt, K.r_t, K_GT[i]);
      }
      const int b = 2 + 3 * k;
      body(b, K.R1, P2, V2, w1, A2, a2, K_UP[k]);
      body(b + 1, K.R2, P3, V3_, w2, A3, a3, K_LO[k]);
      body(b + 2, K.R3, P4, V4, w3, A4, a4, K_TIP[k]);
      ball(d0, K.R1, P2, t1, K_GUP[k][3], d1);
      dof(d0 + 3, u, P3, sat ? copysignf(K_GLO[k][2], tf) : tf, K_GLO[k][3], sat ? K_GLO[k][3] : fmaf(h, K_GLO[k][1], K_GLO[k][3]));
      if (k < 3) ball(d0 + 4, K.R3, P4, t3, K_GTIP[k][3], d3);
      w.shape[6 + 3 * k] = seg(K.R1, P2, K_GL[k][0]);
      w.shape[7 + 3 * k] = seg(K.R2, P3, K_GL[k][1]);
      w.shape[8 + 3 * k] = seg(leg ? K.R3 : K.R2, leg ? P4 : P3, K_GL[k][2]);
      if (k == 2) w.shape[5] = seg(K.R3, P4, K_GT[5]);
    }
    __syncthreads();
  }
  // ---- self-collisions: a pair a thread
  int ns, n2, np, nl;
  {
    Contacts c;
    c.n = 0;
    if (tid < NPAIR) {
      const int g = PAIR.a[tid], q = PAIR.b[tid], A = shape_body(g), B = shape_body(q);
      const float iw = shape_iw(g) + shape_iw(q);
      auto foot = [&](int b) { return Box{w.P[b] + mul(w.R[b], v3(K_FOOTPOS)), w.R[b]}; };
      if (q != 8 && q != 11) c.round(w.shape[g], w.shape[q], iw, A, B);
      else if (g == 8) c.boxes(foot(A), foot(B), iw, A, B);
      else c.box(w.shape[g], foot(B), iw, A, B);
    }
    const int r1 = rank_of(w, 0, tid, c.n > 0, ns), r2 = ns + rank_of(w, 1, tid, c.n > 1, n2);
    if (c.n > 0 && r1 < NS) w.s[r1] = c.c[0];
    if (c.n > 1 && r2 < NS) w.s[r2] = c.c[1];
    ns = min(ns + n2, NS);
  }
  // ---- the ground: a sphere or a corner a thread
  {
    Point c = {O, {1, 0, 0}, 0.0f, 0};
    float d = 1.0f, iw = 0.0f;
    if (tid < NCAND) {
      const float* s = nullptr;
      V3 ax = O, r;
      if (tid < 16) {
        const int f = tid >> 3;
        c.b = 4 + 3 * f; iw = K_GLW[f][2];
        r = v3(K_FOOTPOS) + V3{tid & 1 ? K_FOOTHALF[0] : -K_FOOTHALF[0], tid & 2 ? K_FOOTHALF[1] : -K_FOOTHALF[1], tid & 4 ? K_FOOTHALF[2] : -K_FOOTHALF[2]};
      } else if (tid < 32) {
        const int m = (tid - 16) >> 2, lo = tid >> 1 & 1;
        c.b = 2 + 3 * m + lo; iw = K_GLW[m][lo]; s = lo ? K_SLO[m][tid & 1] : K_SUP[m][tid & 1];
        ax = m < 2 ? w.R[c.b].c : w.R[c.b].b;
      } else if (tid < 34) { const int m = tid - 30; c.b = 3 + 3 * m; iw = K_GLW[m][2]; s = K_SLO[m][2]; }
      else if (tid == 34) { c.b = 10; iw = K_GTW[5]; s = K_SHEAD[0]; }
      else if (tid < 37) { c.b = 0; iw = K_GTW[0]; s = K_SPELVIS[tid - 35]; }
      else {
        const int i = tid - 37;
        c.b = 1; iw = K_GTW[2]; s = K_STORSO[i];
        if (i) ax = (1.0f / 0.0836f) * mul(w.R[1], v3(K_GT[i < 3 ? 3 : 4] + 3) - v3(K_GT[i < 3 ? 3 : 4]));
      }
      r = mul(w.R[c.b], s ? v3(s) : r);
      if (s) r.z -= s[3];
      d = t.pos.z + w.P[c.b].z + r.z;
      r.z -= 0.5f * d;
      c.x = w.P[c.b] + r;
      const float n = sqrtf(ax.x * ax.x + ax.y * ax.y);
      if (n > 0.5f) c.t = {ax.x / n, ax.y / n, 0};
    }
    const int r = rank_of(w, 0, tid, d < 0.0f, np);
    np = min(np, NP);
    if (d < 0.0f && r < NP) {
      const float tc = fmaxf(C_TC, 2.0f * h), kk = 1.0f / (C_DMAX * C_DMAX * tc * tc), bb = 2.0f / (C_DMAX * tc), imp = imp_(d, C_DMIN, C_DMAX, C_WIDTH);
      const V3 v = bb * (w.V[c.b] + cross(w.W[c.b], c.x - w.P[c.b]));
      c.D = imp / (iw * C_IWF * (1.0f - imp));
      w.p[r] = c;
      w.J[3 * r][NV] = v.z - GRAV + kk * imp * d;
      w.J[3 * r + 1][NV] = v.x * c.t.x + v.y * c.t.y;
      w.J[3 * r + 2][NV] = v.y * c.t.x - v.x * c.t.y;
      w.D[r] = c.D;
    }
  }
  // ---- the hinges' limits
  {
    const float lo = l.th - K_LIM[k][0], hi = K_LIM[k][1] - l.th, d = tid < 4 ? fminf(lo, hi) : 1.0f;
    const int r = rank_of(w, 1, tid, d < 0.0f, nl);
    if (d < 0.0f) {
      const float tc = fmaxf(L_TC, 2.0f * h), imp = imp_(d, L_DMIN, L_DMAX, L_WIDTH);
      w.lj[r] = lo < hi ? 1.0f : -1.0f; w.ldof[r] = d0 + 3;
      w.D[np + ns + r] = imp / (K_LIMW[k] * (1.0f - imp));
      w.J[3 * np + ns + r][NV] = 2.0f / (L_DMAX * tc) * w.lj[r] * l.thd + imp * d / (L_DMAX * L_DMAX * tc * tc);
    }
    if (tid < ns) {
      const Self& s = w.s[tid];
      const float tc = fmaxf(S_TC, 2.0f * h), imp = imp_(s.d, S_DMIN, S_DMAX, S_WIDTH);
      const V3 v = w.V[s.B] + cross(w.W[s.B], s.p - w.P[s.B]) - w.V[s.A] - cross(w.W[s.A], s.p - w.P[s.A]);
      w.D[np + tid] = imp / (s.iw * (1.0f - imp));
      w.J[3 * np + tid][NV] = 2.0f / (S_DMAX * tc) * dot(s.n, v) + imp * s.d / (S_DMAX * S_DMAX * tc * tc);
    }
  }
  const int ng = np + ns + nl, nr = 3 * np + ns + nl;
  // ---- the mass matrix (composite bodies) and b = tau - bias
  for (int e = tid; e < NB * 16; e += TH) {
    const int b = e >> 4, i = e & 15;
    float v = 0.0f;
    for (int d = b; d < NB - 1; ++d) if (DESC[b] >> d & 1) v += w.I[d][i];
    w.C[b][i] = v;
  }
  __syncthreads();
  if (tid < NV) {
    const float* c = w.C[DBODY[tid]];
    const V3 a = w.sa[tid], v = w.sl[tid], mc = v3(c + 1);
    w.fn[tid] = mul(S3{c[4], c[5], c[6], c[7], c[8], c[9]}, a) + cross(mc, v);
    w.ff[tid] = c[0] * v + cross(a, mc);
    w.b[tid] = w.tau[tid] + dot(a, v3(c + 10)) + dot(v, v3(c + 13));
  }
  __syncthreads();
  #pragma unroll
  for (int s = 0; s < 5; ++s) {
    const int i = T.i[s], j = T.j[s];
    if (j < 0 || i >= NV) continue;
    float v = 0.0f;
    if (ANC[DBODY[i]] >> j & 1) v = dot(w.sa[j], w.fn[i]) + dot(w.sl[j], w.ff[i]);
    else if (ANC[DBODY[j]] >> i & 1) v = dot(w.sa[i], w.fn[j]) + dot(w.sl[i], w.ff[j]);
    if (i == j) v += w.arm[i];
    w.M[i][j] = v;
    w.M[j][i] = v;
  }
  // ---- the rows' Jacobian
  for (int e = tid; e < (np + ns + nl) * NV; e += TH) {
    const int g = e / NV, j = e - g * NV;
    const V3 a = w.sa[j], v = w.sl[j];
    if (g < np) {
      const Point& p = w.p[g];
      const V3 c = ANC[p.b] >> j & 1 ? v + cross(a, p.x) : O;
      w.J[3 * g][j] = c.z;
      w.J[3 * g + 1][j] = c.x * p.t.x + c.y * p.t.y;
      w.J[3 * g + 2][j] = c.y * p.t.x - c.x * p.t.y;
    } else if (g < np + ns) {
      const Self& s = w.s[g - np];
      const int c = int(ANC[s.B] >> j & 1) - int(ANC[s.A] >> j & 1);
      w.J[2 * np + g][j] = c ? c * dot(s.n, v + cross(a, s.p)) : 0.0f;
    } else {
      w.J[2 * np + g][j] = j == w.ldof[g - np - ns] ? w.lj[g - np - ns] : 0.0f;
    }
  }
  if (tid < ng) w.act[tid] = 15;
  __syncthreads();
  // ---- pieces: row values at a point; the active edges; the rows' forces
  auto rows = [&](const float* x, float* q, bool constant) {
    if (tid < nr) {
      float v = constant ? w.J[tid][NV] : 0.0f;
      #pragma unroll 17
      for (int j = 0; j < NV; ++j) v = fmaf(w.J[tid][j], x[j], v);
      q[tid] = v;
    }
    __syncthreads();
  };
  auto bits = [&](int g, const float* q) {
    if (g >= np) return uint8_t(q[2 * np + g] < 0.0f ? 15 : 0);
    const float z = q[3 * g], a = q[3 * g + 1], b = q[3 * g + 2];
    return uint8_t((z + a < 0.0f) | (z - a < 0.0f) << 1 | (z + b < 0.0f) << 2 | (z - b < 0.0f) << 3);
  };
  auto forces = [&]() {  // f = - D min(q, 0) of the rows (a point's edges in its frame)
    if (tid < ng) {
      const float D = w.D[tid];
      if (tid >= np) w.f[2 * np + tid] = -D * fminf(w.q[2 * np + tid], 0.0f);
      else {
        const float z = w.q[3 * tid], a = w.q[3 * tid + 1], b = w.q[3 * tid + 2];
        const float e0 = fminf(z + a, 0.0f), e1 = fminf(z - a, 0.0f), e2 = fminf(z + b, 0.0f), e3 = fminf(z - b, 0.0f);
        w.f[3 * tid] = -D * (e0 + e1 + e2 + e3); w.f[3 * tid + 1] = -D * (e0 - e1); w.f[3 * tid + 2] = -D * (e2 - e3);
      }
    }
    __syncthreads();
  };
  // ---- Newton, from the solution with every row active (a better start than the last substep's: fewer line searches)
  if (ng) {
    #pragma unroll 1
    for (int it = 0;; ++it) {
      for (int e = tid; e < ng * (NV + 1); e += TH) {  // K J (and K c)
        const int g = e / (NV + 1), j = e - g * (NV + 1), a = w.act[g];
        const float D = w.D[g];
        if (g < np) {
          const float z = w.J[3 * g][j], u = w.J[3 * g + 1][j], v = w.J[3 * g + 2][j];
          const float e0 = a & 1 ? z + u : 0.0f, e1 = a & 2 ? z - u : 0.0f, e2 = a & 4 ? z + v : 0.0f, e3 = a & 8 ? z - v : 0.0f;
          w.K[3 * g][j] = D * (e0 + e1 + e2 + e3); w.K[3 * g + 1][j] = D * (e0 - e1); w.K[3 * g + 2][j] = D * (e2 - e3);
        } else {
          w.K[2 * np + g][j] = a ? D * w.J[2 * np + g][j] : 0.0f;
        }
      }
      __syncthreads();
      assemble(w, T, nr, true);
      factor(w, T, tid);
      if (tid < 32) backward(w, lane, w.H[NV][lane], w.H[NV][32], w.H[NV][33], w.d);
      __syncthreads();
      rows(w.d, w.dq, true);  // the rows' values at the full step
      const bool same = !__syncthreads_or(tid < ng && bits(tid, w.dq) != w.act[tid]);
      if (same || it == 0) {
        if (tid < NV) w.x[tid] = w.d[tid];
        if (tid < nr) w.q[tid] = w.dq[tid];
      } else {
        // the cost's slope at x + s (d - x)
        float d = 0.0f, dM = 0.0f;
        if (tid < NV) {
          d = w.d[tid] - w.x[tid];
          #pragma unroll 17
          for (int j = 0; j < NV; ++j) dM = fmaf(w.M[tid][j], w.d[j] - w.x[j], dM);
        }
        const float c1 = total(w, tid, d * dM), c0 = total(w, tid, tid < NV ? dM * w.x[tid] - w.b[tid] * d : 0.0f);
        float q0 = 0, q1 = 0, q2 = 0, e0 = 0, e1 = 0, e2 = 0, D = 0;
        if (tid < np) { q0 = w.q[3 * tid]; q1 = w.q[3 * tid + 1]; q2 = w.q[3 * tid + 2]; e0 = w.dq[3 * tid] - q0; e1 = w.dq[3 * tid + 1] - q1; e2 = w.dq[3 * tid + 2] - q2; D = w.D[tid]; }
        else if (tid < ng) { q0 = w.q[2 * np + tid]; e0 = w.dq[2 * np + tid] - q0; D = w.D[tid]; }
        auto slope = [&](float s) {
          const float z = fmaf(s, e0, q0), a = fmaf(s, e1, q1), b = fmaf(s, e2, q2);
          const float g = tid < np ? fminf(z + a, 0.0f) * (e0 + e1) + fminf(z - a, 0.0f) * (e0 - e1) + fminf(z + b, 0.0f) * (e0 + e2) + fminf(z - b, 0.0f) * (e0 - e2) : fminf(z, 0.0f) * e0;
          return c0 + s * c1 + total(w, tid, D * g);
        };
        float s = 1.0f, hi = 1.0f, gh = slope(1.0f);
        if (gh > 0.0f) {
          float lo = 0.0f, gl = slope(0.0f);
          const float g0 = fabsf(gl);
          #pragma unroll 1
          for (int i = 0; i < 12 && gl < 0.0f; ++i) {
            s = lo + (hi - lo) * fminf(fmaxf(gl / (gl - gh), 0.03f), 0.97f);
            const float g = slope(s);
            if (fabsf(g) < 1e-3f * g0) break;
            if (g < 0.0f) { lo = s; gl = g; } else { hi = s; gh = g; }
          }
        }
        if (tid < NV) w.x[tid] = fmaf(s, d, w.x[tid]);
        if (tid < nr) w.q[tid] = fmaf(s, w.dq[tid] - w.q[tid], w.q[tid]);
      }
      __syncthreads();
      if (same || it + 1 >= MAXIT) {
        if (same) {
          // the solve's constants (D c ~ 1e6) cancel in single precision: one correction from the residual at x
          forces();
          if (tid < NV) {
            float v = w.b[tid];
            #pragma unroll 17
            for (int j = 0; j < NV; ++j) v = fmaf(-w.M[tid][j], w.x[j], v);
            #pragma unroll 4
            for (int r = 0; r < nr; ++r) v = fmaf(w.J[r][tid], w.f[r], v);
            w.H[NV][tid] = v;
          }
          __syncthreads();
          if (tid < 32) forward_backward(w, lane, w.H[NV], w.d);
          __syncthreads();
          if (tid < NV) w.x[tid] += w.d[tid];
          __syncthreads();
          rows(w.x, w.q, true);
        }
        if (STATS) { st->iters += it + 1; st->solves += 1.0f; st->unconverged += !same; }
        break;
      }
      if (tid < ng) w.act[tid] = bits(tid, w.q);
      __syncthreads();
    }
    if (STATS && tid == 0) st->contacts += np + 100.0f * ns + 10000.0f * nl;
    forces();
  }
  if (last) {  // MimicKit's fall: a ground force on another body than a foot
    float m = 0.0f;
    if (tid < NB && tid != 4 && tid != 7) for (int i = 0; i < np; ++i) if (w.p[i].b == tid) m += w.f[3 * i];
    fell = __syncthreads_or(m > 0.1f);
  }
  // ---- (M + h Kd) x = b + J' f, semi-implicit Euler
  assemble(w, T, nr, false);
  factor(w, T, tid);
  if (tid < 32) backward(w, lane, w.H[NV][lane], w.H[NV][32], w.H[NV][33], w.x);
  __syncthreads();
  const float* x = w.x;
  t.v = axpy(h, v3(x), t.v);
  t.v.z -= h * GRAV;
  t.w = axpy(h, v3(x + 3), t.w);
  t.wa = axpy(h, v3(x + 6), t.wa);
  l.w1 = axpy(h, v3(x + d0), l.w1);
  l.thd = fmaf(h, x[d0 + 3], l.thd);
  if (k < 3) l.w3 = axpy(h, v3(x + d0 + 4), l.w3);
  __syncthreads();
  t.pos = axpy(h, t.v, t.pos);
  t.q = qexp_step(t.q, h * t.w);
  t.qa = qexp_step(t.qa, h * t.wa);
  l.q1 = qexp_step(l.q1, h * l.w1);
  l.th = fmaf(h, l.thd, l.th);
  l.q3 = qexp_step(l.q3, h * l.w3);
}
