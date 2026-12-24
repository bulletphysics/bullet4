// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_mimic_cpu_core.h: Portable C++17 cross-platform DeepMimic humanoid physics + RL policy core.
// Direct 1:1 CPU port of MMP_MimicKit/src/{model_tables.h, mimic_phys.h, mimic_task.h, mimic_view.cu}
// running MuJoCo-exact 240 Hz articulated-body dynamics + active-set soft pyramidal foot contacts +
// [464 -> 1024 -> 512 -> 28] ReLU actor policy + 34x34 Cholesky interactive mouse dragging on
// Windows MSVC, macOS Clang, Linux GCC/Clang, and WebAssembly with zero external dependencies.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace b4
{
namespace mimic_cpu
{
constexpr int kSD = 88;
constexpr int kObs = 464;
constexpr int kAct = 28;
constexpr int kParts = 13;
constexpr int kBones = 17;
constexpr float kGrav = 9.81f;
constexpr float kControlDt = 1.0f / 30.0f;
constexpr float kSubDt = 1.0f / 240.0f;
constexpr float kNormEps = 1.0e-2f;
constexpr float kObsClip = 10.0f;

// Exact humanoid_newton.mjb inertial, kinematic, gain, and contact tables (model_tables.h)
static constexpr float K_PELVIS[10] = {9.99559402f, 0.0f, 0.0f, 1.13145077f, 0.196004197f, 0.196004197f, 0.0282920077f, 0.0f, 0.0f, 0.0f};
static constexpr float K_TORSO[10] = {12.0135088f, -0.0338694789f, 0.0f, 1.77726018f, 0.364494145f, 0.33859086f, 0.0733592585f, -2.32830644e-10f, 0.0079538459f, 9.31322575e-10f};
static constexpr float K_UP[4][10] = {
	{4.7434864f, 0.0f, 0.0f, -0.948697269f, 0.255136073f, 0.255136073f, 0.00690699834f, 0.0f, 0.0f, 0.0f},
	{4.7434864f, 0.0f, 0.0f, -0.948697269f, 0.255136073f, 0.255136073f, 0.00690699834f, 0.0f, 0.0f, 0.0f},
	{1.6242758f, 0.0f, -0.211155847f, 0.0f, 0.0375646017f, 0.00156867551f, 0.0375646017f, 0.0f, 0.0f, 5.09361497e-10f},
	{1.6242758f, 0.0f, 0.211155847f, 0.0f, 0.0375646017f, 0.00156867551f, 0.0375646017f, 0.0f, 0.0f, -5.09361497e-10f},
};
static constexpr float K_LO[4][10] = {
	{3.11920881f, 0.0f, 0.0f, -0.600447655f, 0.157772213f, 0.157772213f, 0.00376627874f, 0.0f, 0.0f, 0.0f},
	{3.11920881f, 0.0f, 0.0f, -0.600447655f, 0.157772213f, 0.157772213f, 0.00376627874f, 0.0f, 0.0f, 0.0f},
	{1.59254456f, 0.0f, -0.251015246f, 0.0f, 0.0517345443f, 0.00114874437f, 0.0517345443f, 0.0f, 0.0f, 2.10911205e-10f},
	{1.59254456f, 0.0f, 0.251015246f, 0.0f, 0.0517345443f, 0.00114874437f, 0.0517345443f, 0.0f, 0.0f, -2.10911205e-10f},
};
static constexpr float K_TIP[4][10] = {
	{0.999687195f, 0.0449859239f, 0.0f, -0.022492962f, 0.00143288507f, 0.00539239636f, 0.00530908909f, 0.0f, 0.00101218338f, 0.0f},
	{0.999687195f, 0.0449859239f, 0.0f, -0.022492962f, 0.00143288507f, 0.00539239636f, 0.00530908909f, 0.0f, 0.00101218338f, 0.0f},
	{3.88226438f, 0.0f, 0.0f, 0.679396272f, 0.132909313f, 0.132909313f, 0.0140149742f, 0.0f, 0.0f, 0.0f},
	{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
};
static constexpr float K_RUP[4][3] = {
	{0.0f, -0.0848869979f, 0.0f},
	{0.0f, 0.0848869979f, 0.0f},
	{-0.0240499992f, -0.183109999f, 0.243499994f},
	{-0.0240499992f, 0.183109999f, 0.243499994f},
};
static constexpr float K_RLO[4][3] = {
	{0.0f, 0.0f, -0.421546012f},
	{0.0f, 0.0f, -0.421546012f},
	{0.0f, -0.274787992f, 0.0f},
	{0.0f, 0.274787992f, 0.0f},
};
static constexpr float K_RTIP[4][3] = {
	{0.0f, 0.0f, -0.409869999f},
	{0.0f, 0.0f, -0.409869999f},
	{0.0f, 0.0f, 0.223894f},
	{0.0f, 0.0f, 0.0f},
};
static constexpr float K_RTORSO[3] = {0.0f, 0.0f, 0.236150995f};
static constexpr float K_RHAND[4][3] = {
	{0.0f, 0.0f, 0.0f},
	{0.0f, 0.0f, 0.0f},
	{0.0f, -0.258947015f, 0.0f},
	{0.0f, 0.258947015f, 0.0f},
};
static constexpr float K_GUP[4][4] = {
	{500.0f, 50.0f, 200.0f, 0.0199999996f},
	{500.0f, 50.0f, 200.0f, 0.0199999996f},
	{400.0f, 40.0f, 100.0f, 0.0199999996f},
	{400.0f, 40.0f, 100.0f, 0.0199999996f},
};
static constexpr float K_GLO[4][4] = {
	{500.0f, 50.0f, 150.0f, 0.0199999996f},
	{500.0f, 50.0f, 150.0f, 0.0199999996f},
	{300.0f, 30.0f, 70.0f, 0.00999999978f},
	{300.0f, 30.0f, 70.0f, 0.00999999978f},
};
static constexpr float K_GTIP[4][4] = {
	{400.0f, 40.0f, 90.0f, 0.00999999978f},
	{400.0f, 40.0f, 90.0f, 0.00999999978f},
	{100.0f, 10.0f, 50.0f, 0.00999999978f},
	{0.0f, 0.0f, 0.0f, 1.0f},
};
static constexpr float K_GABD[4] = {1000.0f, 100.0f, 200.0f, 0.0199999996f};
static constexpr float K_FOOTPOS[3] = {0.0450000018f, 0.0f, -0.0225000009f};
static constexpr float K_FOOTHALF[3] = {0.0885000005f, 0.0450000018f, 0.0274999999f};
static constexpr float K_C_TC = 0.0174999996f;
static constexpr float K_C_DR = 1.0f;
static constexpr float K_C_DMIN = 0.899999976f;
static constexpr float K_C_DMAX = 0.969999999f;
static constexpr float K_C_WIDTH = 0.00200000004f;
static constexpr float K_C_IW = 0.147547954f;

static constexpr float K_GT[6][7] = {
	{0.0f, 0.0f, 0.0700000003f, 0.0f, 0.0f, 0.0700000003f, 0.0900000036f},
	{0.0f, 0.0f, 0.204999998f, 0.0f, 0.0f, 0.204999998f, 0.0700000003f},
	{0.0f, 0.0f, 0.119999997f, 0.0f, 0.0f, 0.119999997f, 0.109999999f},
	{-0.0168350004f, -0.128177002f, 0.237618193f, -0.00601250026f, -0.0457774997f, 0.228795484f, 0.0450000018f},
	{-0.0168350004f, 0.128177002f, 0.237618193f, -0.00601250026f, 0.0457774997f, 0.228795484f, 0.0450000018f},
	{0.0f, 0.0f, 0.174999997f, 0.0f, 0.0f, 0.174999997f, 0.0949999988f},
};
static constexpr float K_GL[4][3][7] = {
	{{0.0f, 0.0f, -0.360000014f, 0.0f, 0.0f, -0.0399999917f, 0.0549999997f},
	 {0.0f, 0.0f, -0.354999989f, 0.0f, 0.0f, -0.0300000012f, 0.0500000007f},
	 {-0.0434999987f, 0.0f, -0.0225000009f, 0.13350001f, 0.0f, -0.0225000009f, 0.0527375601f}},
	{{0.0f, 0.0f, -0.360000014f, 0.0f, 0.0f, -0.0399999917f, 0.0549999997f},
	 {0.0f, 0.0f, -0.354999989f, 0.0f, 0.0f, -0.0300000012f, 0.0500000007f},
	 {-0.0434999987f, 0.0f, -0.0225000009f, 0.13350001f, 0.0f, -0.0225000009f, 0.0527375601f}},
	{{0.0f, -0.229999989f, 0.0f, 0.0f, -0.0299999937f, 0.0f, 0.0450000018f},
	 {0.0f, -0.1875f, 0.0f, 0.0f, -0.0349999964f, 0.0f, 0.0399999991f},
	 {0.0f, -0.258947015f, 0.0f, 0.0f, -0.258947015f, 0.0f, 0.0399999991f}},
	{{0.0f, 0.229999989f, 0.0f, 0.0f, 0.0299999937f, 0.0f, 0.0450000018f},
	 {0.0f, 0.1875f, 0.0f, 0.0f, 0.0349999964f, 0.0f, 0.0399999991f},
	 {0.0f, 0.258947015f, 0.0f, 0.0f, 0.258947015f, 0.0f, 0.0399999991f}},
};

static constexpr int D_UP[4] = {14, 21, 6, 10};
static constexpr int D_LO[4] = {17, 24, 9, 13};
static constexpr int D_TIP[4] = {18, 25, 3, 0};
static constexpr int J_UP[4] = {8, 11, 2, 5};
static constexpr int J_LO[4] = {9, 12, 3, 6};
static constexpr int J_TIP[4] = {10, 13, 1, 0};
static constexpr int KEY_IDX[4] = {3, 4, 1, 2};
static constexpr float A_UP[4] = {2.9322f, 2.9322f, 3.351f, 3.351f};
static constexpr float A_TIP[4] = {1.15187973f, 1.15187973f, 1.2566371f, 0.0f};
static constexpr float A_LOM[4] = {1.39625f, 1.39625f, 1.39625f, -1.39625f};
static constexpr float A_ABD = 1.8849556f;
static constexpr float A_LOH = 1.95475f;

struct V3
{
	float x = 0.f, y = 0.f, z = 0.f;
};
struct Q4
{
	float w = 1.f, x = 0.f, y = 0.f, z = 0.f;
};
struct S3
{
	float xx = 0.f, yy = 0.f, zz = 0.f, xy = 0.f, xz = 0.f, yz = 0.f;
};
struct M3
{
	V3 a, b, c;  // columns
};

inline V3 v3(const float* p) { return {p[0], p[1], p[2]}; }
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline float dot(V3 a, V3 b) { return std::fmaf(a.x, b.x, std::fmaf(a.y, b.y, a.z * b.z)); }
inline V3 cross(V3 a, V3 b)
{
	return {std::fmaf(a.y, b.z, -(a.z * b.y)), std::fmaf(a.z, b.x, -(a.x * b.z)), std::fmaf(a.x, b.y, -(a.y * b.x))};
}
inline V3 axpy(float s, V3 a, V3 b) { return {std::fmaf(s, a.x, b.x), std::fmaf(s, a.y, b.y), std::fmaf(s, a.z, b.z)}; }
inline V3 mul(const M3& R, V3 v) { return axpy(v.x, R.a, axpy(v.y, R.b, v.z * R.c)); }
inline V3 tmul(const M3& R, V3 v) { return {dot(R.a, v), dot(R.b, v), dot(R.c, v)}; }
inline M3 mul(const M3& A, const M3& B) { return {mul(A, B.a), mul(A, B.b), mul(A, B.c)}; }
inline V3 col(const S3& S, int k)
{
	return k == 0 ? V3{S.xx, S.xy, S.xz} : (k == 1 ? V3{S.xy, S.yy, S.yz} : V3{S.xz, S.yz, S.zz});
}
inline V3 mul(const S3& S, V3 v)
{
	return {dot({S.xx, S.xy, S.xz}, v), dot({S.xy, S.yy, S.yz}, v), dot({S.xz, S.yz, S.zz}, v)};
}
inline S3 operator+(const S3& a, const S3& b) { return {a.xx + b.xx, a.yy + b.yy, a.zz + b.zz, a.xy + b.xy, a.xz + b.xz, a.yz + b.yz}; }
inline S3 operator-(const S3& a, const S3& b) { return {a.xx - b.xx, a.yy - b.yy, a.zz - b.zz, a.xy - b.xy, a.xz - b.xz, a.yz - b.yz}; }
inline M3 operator+(const M3& a, const M3& b) { return {a.a + b.a, a.b + b.b, a.c + b.c}; }

inline S3 inv(const S3& s)
{
	const float d0 = 1.0f / s.xx, l1 = s.xy * d0, l2 = s.xz * d0;
	const float a = std::fmaf(-l1, s.xy, s.yy), b = std::fmaf(-l1, s.xz, s.yz), c0 = std::fmaf(-l2, s.xz, s.zz);
	const float d1 = 1.0f / a, l3 = b * d1, d2 = 1.0f / std::fmaf(-l3, b, c0);
	const float m2 = std::fmaf(l1, l3, -l2);
	return {std::fmaf(m2 * m2, d2, std::fmaf(l1 * l1, d1, d0)), std::fmaf(l3 * l3, d2, d1), d2,
			std::fmaf(-m2 * l3, d2, -l1 * d1), m2 * d2, -l3 * d2};
}
inline S3 outer(float s, V3 u)
{
	const V3 t = s * u;
	return {t.x * u.x, t.y * u.y, t.z * u.z, t.x * u.y, t.x * u.z, t.y * u.z};
}
inline Q4 qmul(Q4 a, Q4 b)
{
	return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
			a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline Q4 qconj(Q4 q) { return {q.w, -q.x, -q.y, -q.z}; }
inline Q4 qnorm(Q4 q)
{
	const float s = 1.0f / std::sqrt(std::max(1e-24f, q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z));
	return {q.w * s, q.x * s, q.y * s, q.z * s};
}
inline V3 qrot(Q4 q, V3 v)
{
	const V3 u{q.x, q.y, q.z};
	const V3 t = 2.0f * cross(u, v);
	return v + q.w * t + cross(u, t);
}
inline M3 q2m(Q4 q)
{
	const float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
	const float xx = q.x * x2, yy = q.y * y2, zz = q.z * z2, xy = q.x * y2, xz = q.x * z2, yz = q.y * z2;
	const float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;
	return {{1.0f - yy - zz, xy + wz, xz - wy},
			{xy - wz, 1.0f - xx - zz, yz + wx},
			{xz + wy, yz - wx, 1.0f - xx - yy}};
}
inline Q4 qexp_step(Q4 q, V3 v)
{
	const float t = 0.25f * dot(v, v);
	const float s = 0.5f * std::fmaf(t, std::fmaf(t, std::fmaf(t, -1.0f / 5040.0f, 1.0f / 120.0f), -1.0f / 6.0f), 1.0f);
	const float c = std::fmaf(t, std::fmaf(t, std::fmaf(t, -1.0f / 720.0f, 1.0f / 24.0f), -0.5f), 1.0f);
	return qnorm(qmul(q, {c, s * v.x, s * v.y, s * v.z}));
}
inline V3 qlog(Q4 q)
{
	const float n2 = q.x * q.x + q.y * q.y + q.z * q.z;
	if (n2 < 1e-16f) return {2.0f * q.x, 2.0f * q.y, 2.0f * q.z};
	const float n = std::sqrt(n2);
	float a = 2.0f * std::atan2(n, q.w);
	if (a > 3.14159265f) a -= 6.28318531f;
	const float s = a / n;
	return {s * q.x, s * q.y, s * q.z};
}
inline S3 rot(const M3& R, const float* s)
{
	const V3 a = axpy(s[0], R.a, axpy(s[3], R.b, s[4] * R.c));
	const V3 b = axpy(s[3], R.a, axpy(s[1], R.b, s[5] * R.c));
	const V3 c = axpy(s[4], R.a, axpy(s[5], R.b, s[2] * R.c));
	return {a.x * R.a.x + b.x * R.b.x + c.x * R.c.x, a.y * R.a.y + b.y * R.b.y + c.y * R.c.y,
			a.z * R.a.z + b.z * R.b.z + c.z * R.c.z, a.x * R.a.y + b.x * R.b.y + c.x * R.c.y,
			a.x * R.a.z + b.x * R.b.z + c.x * R.c.z, a.y * R.a.z + b.y * R.b.z + c.y * R.c.z};
}
inline S3 rdr(const M3& R, V3 d)
{
	const V3 a = d.x * R.a, b = d.y * R.b, c = d.z * R.c;
	return {a.x * R.a.x + b.x * R.b.x + c.x * R.c.x, a.y * R.a.y + b.y * R.b.y + c.y * R.c.y,
			a.z * R.a.z + b.z * R.b.z + c.z * R.c.z, a.x * R.a.y + b.x * R.b.y + c.x * R.c.y,
			a.x * R.a.z + b.x * R.b.z + c.x * R.c.z, a.y * R.a.z + b.y * R.b.z + c.y * R.c.z};
}
inline S3 iso(float s) { return {s, s, s, 0.f, 0.f, 0.f}; }

inline int ctz32(uint32_t m)
{
	int idx = 0;
	while ((m & 1u) == 0u)
	{
		m >>= 1u;
		++idx;
	}
	return idx;
}

inline int floatAsInt(float f)
{
	int i = 0;
	std::memcpy(&i, &f, sizeof(int));
	return i;
}
inline float intAsFloat(int i)
{
	float f = 0.f;
	std::memcpy(&f, &i, sizeof(float));
	return f;
}

struct AI
{
	S3 A;
	M3 B;
	S3 M;
	V3 n, f;
};
struct Rigid
{
	S3 J;
	V3 mc;
	float m;
	V3 n, f;
};
inline Rigid rigid(const M3& R, V3 w, const float* k)
{
	Rigid r;
	r.m = k[0];
	r.mc = mul(R, v3(k + 1));
	r.J = rot(R, k + 4);
	r.n = cross(w, mul(r.J, w));
	r.f = cross(w, cross(w, r.mc));
	return r;
}
inline AI ai(const Rigid& r)
{
	return {r.J, {{0, r.mc.z, -r.mc.y}, {-r.mc.z, 0, r.mc.x}, {r.mc.y, -r.mc.x, 0}}, {r.m, r.m, r.m, 0, 0, 0}, r.n, r.f};
}
inline void add(AI& I, const Rigid& r)
{
	I.A = I.A + r.J;
	I.B.a.y += r.mc.z; I.B.a.z -= r.mc.y;
	I.B.b.x -= r.mc.z; I.B.b.z += r.mc.x;
	I.B.c.x += r.mc.y; I.B.c.y -= r.mc.x;
	I.M.xx += r.m; I.M.yy += r.m; I.M.zz += r.m;
	I.n = I.n + r.n;
	I.f = I.f + r.f;
}
inline void add(AI& I, const AI& r)
{
	I.A = I.A + r.A;
	I.B = I.B + r.B;
	I.M = I.M + r.M;
	I.n = I.n + r.n;
	I.f = I.f + r.f;
}
inline void shift(AI& I, V3 r, V3 gam)
{
	const M3 B1 = {I.B.a + cross(r, col(I.M, 0)), I.B.b + cross(r, col(I.M, 1)), I.B.c + cross(r, col(I.M, 2))};
	const V3 p0 = r.z * I.B.b - r.y * I.B.c, p1 = r.x * I.B.c - r.z * I.B.a, p2 = r.y * I.B.a - r.x * I.B.b;
	const V3 q0 = r.z * B1.b - r.y * B1.c, q1 = r.x * B1.c - r.z * B1.a, q2 = r.y * B1.a - r.x * B1.b;
	I.A = {I.A.xx - p0.x - q0.x, I.A.yy - p1.y - q1.y, I.A.zz - p2.z - q2.z,
		   I.A.xy - p1.x - q0.y, I.A.xz - p2.x - q0.z, I.A.yz - p2.y - q1.z};
	I.f = I.f + mul(I.M, gam);
	I.n = I.n + mul(I.B, gam) + cross(r, I.f);
	I.B = B1;
}

struct Ball
{
	V3 c;
	M3 P, E;
};
inline Ball elim_ball(AI& I, const S3& S, V3 tau, V3 zeta)
{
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
inline V3 fwd(const Ball& j, V3 alp, V3 a) { return j.c + mul(j.P, alp) - mul(j.E, a); }

struct Hinge
{
	V3 UA, UB;
	float g;
};
inline Hinge elim_hinge(AI& I, V3 u, float s, float tau, V3 zeta)
{
	Hinge j;
	const V3 UA = mul(I.A, u), UB = tmul(I.B, u);
	const float di = 1.0f / (dot(u, UA) + s);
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

inline void solve6(const S3& A, const M3& B, const S3& M, V3 p, V3 q, V3& x, V3& y)
{
	const S3 Mi = inv(M);
	const V3 m0 = col(Mi, 0), m1 = col(Mi, 1), m2 = col(Mi, 2);
	const M3 T = {mul(B, m0), mul(B, m1), mul(B, m2)};
	const S3 S = {
		A.xx - (T.a.x * B.a.x + T.b.x * B.b.x + T.c.x * B.c.x),
		A.yy - (T.a.y * B.a.y + T.b.y * B.b.y + T.c.y * B.c.y),
		A.zz - (T.a.z * B.a.z + T.b.z * B.b.z + T.c.z * B.c.z),
		A.xy - (T.a.x * B.a.y + T.b.x * B.b.y + T.c.x * B.c.y),
		A.xz - (T.a.x * B.a.z + T.b.x * B.b.z + T.c.x * B.c.z),
		A.yz - (T.a.y * B.a.z + T.b.y * B.b.z + T.c.y * B.c.z),
	};
	x = mul(inv(S), p - mul(T, q));
	y = mul(Mi, q - tmul(B, x));
}

struct Trunk
{
	V3 pos;
	Q4 q;
	V3 v, w;
	Q4 qa;
	V3 wa;
};
struct Limb
{
	Q4 q1;
	V3 w1;
	float th = 0.f, thd = 0.f;
	Q4 q3;
	V3 w3;
};
struct Meta
{
	int phase = 0, step = 0, loops = 0, episode = 0;
};
struct Target
{
	V3 abd, up, tip;
	float lo = 0.f;
};
struct Kin
{
	M3 Rp, Rt, R1, R2, R3;
	V3 r_t, r1, r2, r3;
};

inline void loadState(const float* s, Trunk& t, Limb l[4], Meta& m)
{
	t.pos = {s[0], s[1], s[2]};
	t.q = {s[4], s[5], s[6], s[7]};
	t.v = {s[8], s[9], s[10]};
	t.w = {s[12], s[13], s[14]};
	t.qa = {s[16], s[17], s[18], s[19]};
	t.wa = {s[20], s[21], s[22]};
	m.phase = floatAsInt(s[3]);
	m.step = floatAsInt(s[11]);
	m.loops = floatAsInt(s[15]);
	m.episode = floatAsInt(s[23]);
	for (int k = 0; k < 4; ++k)
	{
		const float* q = s + 24 + 16 * k;
		l[k].q1 = {q[0], q[1], q[2], q[3]};
		l[k].w1 = {q[4], q[5], q[6]};
		l[k].th = q[7];
		l[k].q3 = {q[8], q[9], q[10], q[11]};
		l[k].w3 = {q[12], q[13], q[14]};
		l[k].thd = q[15];
	}
}

inline void storeState(float* s, const Trunk& t, const Limb l[4], const Meta& m)
{
	s[0] = t.pos.x; s[1] = t.pos.y; s[2] = t.pos.z; s[3] = intAsFloat(m.phase);
	s[4] = t.q.w; s[5] = t.q.x; s[6] = t.q.y; s[7] = t.q.z;
	s[8] = t.v.x; s[9] = t.v.y; s[10] = t.v.z; s[11] = intAsFloat(m.step);
	s[12] = t.w.x; s[13] = t.w.y; s[14] = t.w.z; s[15] = intAsFloat(m.loops);
	s[16] = t.qa.w; s[17] = t.qa.x; s[18] = t.qa.y; s[19] = t.qa.z;
	s[20] = t.wa.x; s[21] = t.wa.y; s[22] = t.wa.z; s[23] = intAsFloat(m.episode);
	for (int k = 0; k < 4; ++k)
	{
		float* q = s + 24 + 16 * k;
		q[0] = l[k].q1.w; q[1] = l[k].q1.x; q[2] = l[k].q1.y; q[3] = l[k].q1.z;
		q[4] = l[k].w1.x; q[5] = l[k].w1.y; q[6] = l[k].w1.z; q[7] = l[k].th;
		q[8] = l[k].q3.w; q[9] = l[k].q3.x; q[10] = l[k].q3.y; q[11] = l[k].q3.z;
		q[12] = l[k].w3.x; q[13] = l[k].w3.y; q[14] = l[k].w3.z; q[15] = l[k].thd;
	}
}

inline Kin kinematics(const Trunk& t, const Limb& l, int k)
{
	Kin K;
	const bool leg = k < 2;
	K.Rp = q2m(t.q);
	K.Rt = mul(K.Rp, q2m(t.qa));
	K.r_t = mul(K.Rp, v3(K_RTORSO));
	const M3 Rb = leg ? K.Rp : K.Rt;
	K.R1 = mul(Rb, q2m(l.q1));
	K.r1 = mul(Rb, v3(K_RUP[k]));
	K.r2 = mul(K.R1, v3(K_RLO[k]));
	const float s = std::sin(l.th), c = std::cos(l.th);
	const V3 p = leg ? K.R1.c : K.R1.a, q = leg ? K.R1.a : K.R1.b;
	const V3 p1 = axpy(c, p, s * q), q1 = axpy(c, q, -s * p);
	K.R2 = {leg ? q1 : p1, leg ? K.R1.b : q1, leg ? p1 : K.R1.c};
	const M3 Rl = leg ? K.R2 : K.Rt;
	K.R3 = mul(Rl, q2m(l.q3));
	K.r3 = mul(Rl, v3(K_RTIP[k]));
	return K;
}

inline V3 pd_ball(Q4 q, V3 w, V3 tar, const float* g, float h, V3& s)
{
	const V3 len = qlog(q);
	float e[3] = {tar.x - len.x, tar.y - len.y, tar.z - len.z};
	const float v[3] = {w.x, w.y, w.z};
	float f[3], d[3];
	for (int i = 0; i < 3; ++i)
	{
		e[i] -= 6.28318531f * std::rintf(e[i] * 0.159154943f);
		const float t = std::fmaf(g[0], e[i], -(g[1] * v[i]));
		const bool sat = std::fabs(t) >= g[2];
		f[i] = sat ? std::copysign(g[2], t) : t;
		d[i] = sat ? g[3] : std::fmaf(h, g[1], g[3]);
	}
	s = {d[0], d[1], d[2]};
	return {f[0], f[1], f[2]};
}

// Single 240 Hz MuJoCo-exact articulated physics substep (LOD 2: CONTACT_M=true, COUPLE=3, MAXIT=12).
inline void physicsSubstep(Trunk& t, Limb l[4], const Target tg[4], float h)
{
	Kin K[4];
	for (int k = 0; k < 4; ++k) K[k] = kinematics(t, l[k], k);

	const V3 wp = mul(K[0].Rp, t.w);
	const V3 wat = mul(K[0].Rt, t.wa);
	const V3 wt = wp + wat;
	const V3 z_t = cross(wp, wat);
	const V3 g_t = cross(wp, cross(wp, K[0].r_t));

	V3 da;
	const V3 ta = mul(K[0].Rt, pd_ball(t.qa, t.wa, tg[0].abd, K_GABD, h, da));
	const Rigid bp = rigid(K[0].Rp, wp, K_PELVIS);
	const Rigid bt = rigid(K[0].Rt, wt, K_TORSO);

	V3 u[4], w1[4], w2[4], w3[4], z1[4], z2[4], z3[4], g1[4], g2[4], g3[4];
	V3 d1[4], d3[4], t1[4], t3[4];
	float t2[4], d2[4];
	Rigid b1[4], b2[4], b3[4];
	uint32_t hit[4] = {0, 0, 0, 0};
	float z_3[4] = {};

	auto footCorner = [&](int k, int i) {
		const V3 fc = mul(K[k].R3, v3(K_FOOTPOS));
		const V3 hx = K_FOOTHALF[0] * K[k].R3.a;
		const V3 hy = K_FOOTHALF[1] * K[k].R3.b;
		const V3 hz = K_FOOTHALF[2] * K[k].R3.c;
		return axpy(i & 1 ? 1.0f : -1.0f, hx, axpy(i & 2 ? 1.0f : -1.0f, hy, axpy(i & 4 ? 1.0f : -1.0f, hz, fc)));
	};

	const float zt = t.pos.z + K[0].r_t.z;
	for (int k = 0; k < 4; ++k)
	{
		const bool leg = k < 2;
		const V3 wb = leg ? wp : wt;
		const V3 w1r = mul(K[k].R1, l[k].w1);
		w1[k] = wb + w1r;
		u[k] = leg ? K[k].R2.b : K[k].R2.c;
		const V3 w2r = l[k].thd * u[k];
		w2[k] = w1[k] + w2r;
		const V3 wl = leg ? w2[k] : wt;
		const V3 w3r = mul(K[k].R3, l[k].w3);
		w3[k] = wl + w3r;
		z1[k] = cross(wb, w1r);
		z2[k] = cross(w1[k], w2r);
		z3[k] = cross(wl, w3r);
		g1[k] = cross(wb, cross(wb, K[k].r1));
		g2[k] = cross(w1[k], cross(w1[k], K[k].r2));
		g3[k] = cross(wl, cross(wl, K[k].r3));

		t1[k] = mul(K[k].R1, pd_ball(l[k].q1, l[k].w1, tg[k].up, K_GUP[k], h, d1[k]));
		t3[k] = mul(K[k].R3, pd_ball(l[k].q3, l[k].w3, tg[k].tip, K_GTIP[k], h, d3[k]));
		const float t2f = K_GLO[k][0] * (tg[k].lo - l[k].th) - K_GLO[k][1] * l[k].thd;
		const bool sat2 = std::fabs(t2f) >= K_GLO[k][2];
		t2[k] = sat2 ? std::copysign(K_GLO[k][2], t2f) : t2f;
		d2[k] = sat2 ? K_GLO[k][3] : std::fmaf(h, K_GLO[k][1], K_GLO[k][3]);

		b1[k] = rigid(K[k].R1, w1[k], K_UP[k]);
		b2[k] = rigid(K[k].R2, w2[k], K_LO[k]);
		b3[k] = rigid(K[k].R3, w3[k], K_TIP[k]);

		const float z_1 = (leg ? t.pos.z : zt) + K[k].r1.z;
		const float z_2 = z_1 + K[k].r2.z;
		z_3[k] = (leg ? z_2 : zt) + K[k].r3.z;
		if (leg && z_3[k] < 0.2f)
		{
			for (int i = 0; i < 8; ++i)
				hit[k] |= (z_3[k] + footCorner(k, i).z < 0.0f ? 1u : 0u) << i;
		}
	}

	V3 wN[4] = {}, wF[4] = {};
	if (hit[0] != 0 || hit[1] != 0)
	{
		AI tip[4], I[4];
		Ball u3[4], u1[4];
		Hinge u2[4];
		for (int k = 0; k < 4; ++k)
		{
			const bool leg = k < 2;
			const S3 S3_ = iso(K_GTIP[k][3]);
			const S3 S1_ = iso(K_GUP[k][3]);
			const float s2 = K_GLO[k][3];
			tip[k] = ai(b3[k]);
			u3[k] = elim_ball(tip[k], S3_, t3[k], z3[k]);
			shift(tip[k], K[k].r3, g3[k]);
			I[k] = ai(b2[k]);
			if (leg) add(I[k], tip[k]);
			u2[k] = elim_hinge(I[k], u[k], s2, t2[k], z2[k]);
			shift(I[k], K[k].r2, g2[k]);
			add(I[k], b1[k]);
			u1[k] = elim_ball(I[k], S1_, t1[k], z1[k]);
			shift(I[k], K[k].r1, g1[k]);
		}
		AI T_base = I[2];
		add(T_base, tip[2]);  // head
		add(T_base, I[3]);
		add(T_base, bt);
		elim_ball(T_base, iso(K_GABD[3]), ta, z_t);
		shift(T_base, K[0].r_t, g_t);
		add(T_base, bp);

		AI H[2];
		Ball o1[2], o3[2];
		Hinge o2[2];
		V3 k0[2], k1[2];
		const float tc = std::max(K_C_TC, 2.0f * h);
		const float kk = 1.0f / (K_C_DMAX * K_C_DMAX * tc * tc * K_C_DR * K_C_DR);
		const float bb = 2.0f / (K_C_DMAX * tc);

		for (int k = 0; k < 2; ++k)
		{
			H[k] = T_base;
			add(H[k], I[k ^ 1]);
			const S3 S3_ = iso(K_GTIP[k][3]);
			const S3 S1_ = iso(K_GUP[k][3]);
			const float s2 = K_GLO[k][3];
			shift(H[k], -K[k].r1, -g1[k]);
			o1[k] = elim_ball(H[k], S1_, -t1[k], -z1[k]);
			add(H[k], b1[k]);
			shift(H[k], -K[k].r2, -g2[k]);
			o2[k] = elim_hinge(H[k], u[k], s2, -t2[k], -z2[k]);
			add(H[k], b2[k]);
			shift(H[k], -K[k].r3, -g3[k]);
			o3[k] = elim_ball(H[k], S3_, -t3[k], -z3[k]);
			add(H[k], b3[k]);

			const V3 al1 = z1[k], ac1 = g1[k];
			const V3 ac2 = ac1 + cross(al1, K[k].r2) + g2[k], al2 = al1 + z2[k];
			const V3 ac3 = ac2 + cross(al2, K[k].r3) + g3[k], al3 = al2 + z3[k];
			const V3 v3_ = t.v + cross(wp, K[k].r1) + cross(w1[k], K[k].r2) + cross(w2[k], K[k].r3);
			k0[k] = V3{0.0f, 0.0f, -kGrav} - ac3 + bb * v3_;
			k1[k] = axpy(bb, w3[k], -al3);
		}

		auto contactRow = [&](int k, int i, V3& r, V3& c, float& D) {
			r = footCorner(k, i);
			const float d = z_3[k] + r.z;
			const float x = std::min(-d * (1.0f / K_C_WIDTH), 1.0f);
			const float y = 1.0f - x;
			const float imp = K_C_DMIN + (x <= 0.5f ? 2.0f * x * x : 1.0f - 2.0f * y * y) * (K_C_DMAX - K_C_DMIN);
			r.z -= 0.5f * d;
			c = k0[k] + cross(k1[k], r);
			c.z += kk * imp * d;
			D = imp / (K_C_IW * (1.0f - imp));
		};
		auto activeMask = [&](int k, V3 al, V3 a) {
			uint32_t s = 0;
			for (uint32_t m = hit[k]; m; m &= m - 1)
			{
				const int i = ctz32(m);
				V3 r, kc;
				float D;
				contactRow(k, i, r, kc, D);
				const V3 q = a + cross(al, r) + kc;
				s |= ((q.z + q.y < 0.0f ? 1u : 0u) | (q.z - q.y < 0.0f ? 2u : 0u) |
					  (q.z + q.x < 0.0f ? 4u : 0u) | (q.z - q.x < 0.0f ? 8u : 0u))
					 << (4 * i);
			}
			return s;
		};

		V3 al[2] = {}, a[2] = {};
		uint32_t S[2] = {0, 0};
		for (int k = 0; k < 2; ++k)
		{
			if (hit[k])
				for (int i = 0; i < 8; ++i) S[k] |= ((hit[k] >> i) & 1u) * (15u << (4 * i));
		}
		V3 dn[2] = {}, df[2] = {};
		const bool both = (hit[0] != 0 && hit[1] != 0);
		const int rounds = both ? 4 : 1;
		for (int c = 0; c < rounds; ++c)
		{
			for (int k = 0; k < 2; ++k)
			{
				if (!hit[k]) continue;
				V3 alo = al[k], ao = a[k];
				int it = 0;
				while (true)
				{
					AI C{};
					for (uint32_t m = hit[k]; m; m &= m - 1)
					{
						const int i = ctz32(m);
						const uint32_t s = S[k] >> (4 * i);
						V3 r, kc;
						float D;
						contactRow(k, i, r, kc, D);
						const float a1 = (s & 1u) ? D : 0.0f, a2 = (s & 2u) ? D : 0.0f;
						const float a3 = (s & 4u) ? D : 0.0f, a4 = (s & 8u) ? D : 0.0f;
						const float zz = a1 + a2 + a3 + a4, yy = a1 + a2, xx = a3 + a4;
						const float zy = a1 - a2, zx = a3 - a4;
						const V3 cx{xx, 0, zx}, cy{0, yy, zy}, cz{zx, zy, zz};
						const V3 qx = cross(r, cx), qy = cross(r, cy), qz = cross(r, cz);
						C.M.xx += xx; C.M.yy += yy; C.M.zz += zz; C.M.xz += zx; C.M.yz += zy;
						C.B.a = C.B.a + qx; C.B.b = C.B.b + qy; C.B.c = C.B.c + qz;
						const V3 e0 = r.z * qy - r.y * qz, e1 = r.x * qz - r.z * qx, e2 = r.y * qx - r.x * qy;
						C.A.xx -= e0.x; C.A.yy -= e1.y; C.A.zz -= e2.z;
						C.A.xy -= e1.x; C.A.xz -= e2.x; C.A.yz -= e2.y;
						const V3 f = axpy(kc.x, cx, axpy(kc.y, cy, kc.z * cz));
						C.f = C.f + f;
						C.n = C.n + cross(r, f);
					}
					solve6(H[k].A + C.A, H[k].B + C.B, H[k].M + C.M, -(H[k].n + dn[k] + C.n), -(H[k].f + df[k] + C.f),
						   al[k], a[k]);
					uint32_t S1 = activeMask(k, al[k], a[k]);
					++it;
					if (S1 == S[k] || it >= 12)
					{
						wN[k] = -(C.n + mul(C.A, al[k]) + mul(C.B, a[k]));
						wF[k] = -(C.f + tmul(C.B, al[k]) + mul(C.M, a[k]));
						break;
					}
					if (it >= 2)
					{
						const V3 dl = al[k] - alo, da_ = a[k] - ao;
						const V3 Hl = mul(H[k].A, dl) + mul(H[k].B, da_);
						const V3 Ha = tmul(H[k].B, dl) + mul(H[k].M, da_);
						const float c1 = dot(dl, Hl) + dot(da_, Ha);
						const float c0 = dot(alo, Hl) + dot(ao, Ha) + dot(dl, H[k].n + dn[k]) + dot(da_, H[k].f + df[k]);
						auto slope = [&](float x) {
							float g = c0 + x * c1;
							const V3 lx = axpy(x, dl, alo), ax_ = axpy(x, da_, ao);
							for (uint32_t m = hit[k]; m; m &= m - 1)
							{
								V3 r, kc;
								float D;
								contactRow(k, ctz32(m), r, kc, D);
								const V3 q = ax_ + cross(lx, r) + kc;
								const V3 e = da_ + cross(dl, r);
								g += D * (std::min(q.z + q.y, 0.0f) * (e.z + e.y) +
										  std::min(q.z - q.y, 0.0f) * (e.z - e.y) +
										  std::min(q.z + q.x, 0.0f) * (e.z + e.x) +
										  std::min(q.z - q.x, 0.0f) * (e.z - e.x));
							}
							return g;
						};
						float hi = 1.0f, gh = slope(1.0f);
						if (gh > 0.0f)
						{
							float lo = 0.0f, gl = slope(0.0f), x = 1.0f;
							for (int q = 0; q < 8 && gl < 0.0f; ++q)
							{
								x = lo + (hi - lo) * std::clamp(gl / (gl - gh), 0.05f, 0.95f);
								const float g = slope(x);
								if (std::fabs(g) < 1e-3f * std::fabs(gl)) break;
								if (g < 0.0f) { lo = x; gl = g; } else { hi = x; gh = g; }
							}
							al[k] = axpy(x, dl, alo);
							a[k] = axpy(x, da_, ao);
							S1 = activeMask(k, al[k], a[k]);
						}
					}
					alo = al[k]; ao = a[k];
					S[k] = S1;
				}
			}
			if (c + 1 < rounds)
			{
				V3 pn[2], pf[2];
				for (int k = 0; k < 2; ++k)
				{
					V3 n = -tmul(u3[k].P, wN[k]), f = tmul(u3[k].E, wN[k]) - wF[k];
					n = n + cross(K[k].r3, f);
					const float s = dot(u[k], n);
					n = axpy(-s, u2[k].UA, n); f = axpy(-s, u2[k].UB, f);
					n = n + cross(K[k].r2, f);
					f = f - tmul(u1[k].E, n); n = tmul(u1[k].P, n);
					pn[k] = n + cross(K[k].r1, f);
					pf[k] = f;
				}
				for (int k = 0; k < 2; ++k)
				{
					V3 n = pn[k ^ 1], f = pf[k ^ 1];
					n = n - cross(K[k].r1, f);
					f = f - tmul(o1[k].E, n); n = tmul(o1[k].P, n);
					n = n - cross(K[k].r2, f);
					const float s = dot(u[k], n);
					n = axpy(-s, o2[k].UA, n); f = axpy(-s, o2[k].UB, f);
					n = n - cross(K[k].r3, f);
					df[k] = f - tmul(o3[k].E, n);
					dn[k] = tmul(o3[k].P, n);
				}
			}
		}
	}

	// ---- (M + h Kd) qdd = tau - bias + J' f
	AI tip[4], I[4];
	Ball j3[4], j1[4];
	Hinge j2[4];
	for (int k = 0; k < 4; ++k)
	{
		const bool leg = k < 2;
		b3[k].n = b3[k].n - wN[k];
		b3[k].f = b3[k].f - wF[k];
		tip[k] = ai(b3[k]);
		j3[k] = elim_ball(tip[k], rdr(K[k].R3, d3[k]), t3[k], z3[k]);
		shift(tip[k], K[k].r3, g3[k]);
		I[k] = ai(b2[k]);
		if (leg) add(I[k], tip[k]);
		j2[k] = elim_hinge(I[k], u[k], d2[k], t2[k], z2[k]);
		shift(I[k], K[k].r2, g2[k]);
		add(I[k], b1[k]);
		j1[k] = elim_ball(I[k], rdr(K[k].R1, d1[k]), t1[k], z1[k]);
		shift(I[k], K[k].r1, g1[k]);
	}

	AI T = I[2];
	add(T, tip[2]);
	add(T, I[3]);
	add(T, bt);
	const Ball ja = elim_ball(T, rdr(K[0].Rt, da), ta, z_t);
	shift(T, K[0].r_t, g_t);
	add(T, bp);
	add(T, I[0]);
	add(T, I[1]);

	V3 alp, ap;
	solve6(T.A, T.B, T.M, -T.n, -T.f, alp, ap);
	const V3 at = ap + cross(alp, K[0].r_t) + g_t;
	const V3 alt = fwd(ja, alp, at);

	for (int k = 0; k < 4; ++k)
	{
		const bool leg = k < 2;
		const V3 alb = leg ? alp : alt, ab = leg ? ap : at;
		const V3 a1 = ab + cross(alb, K[k].r1) + g1[k];
		const V3 al1 = fwd(j1[k], alb, a1);
		const V3 a2 = a1 + cross(al1, K[k].r2) + g2[k];
		const float qdd = j2[k].g - dot(j2[k].UA, al1) - dot(j2[k].UB, a2);
		const V3 al2 = axpy(qdd, u[k], al1 + z2[k]);
		const V3 all = leg ? al2 : alt, al_ = leg ? a2 : at;
		const V3 a3 = al_ + cross(all, K[k].r3) + g3[k];
		const V3 al3 = fwd(j3[k], all, a3);

		l[k].w1 = axpy(h, tmul(K[k].R1, al1 - alb - z1[k]), l[k].w1);
		l[k].thd = std::fmaf(h, qdd, l[k].thd);
		l[k].w3 = axpy(h, tmul(K[k].R3, al3 - all - z3[k]), l[k].w3);
		l[k].q1 = qexp_step(l[k].q1, h * l[k].w1);
		l[k].th = std::fmaf(h, l[k].thd, l[k].th);
		l[k].q3 = qexp_step(l[k].q3, h * l[k].w3);
	}
	t.v = axpy(h, ap, t.v);
	t.v.z -= h * kGrav;
	t.w = axpy(h, tmul(K[0].Rp, alp), t.w);
	t.wa = axpy(h, tmul(K[0].Rt, alt - alp - z_t), t.wa);
	t.pos = axpy(h, t.v, t.pos);
	t.q = qexp_step(t.q, h * t.w);
	t.qa = qexp_step(t.qa, h * t.wa);
}

inline V3 wrapRotvec(V3 a)
{
	const float n = std::sqrt(dot(a, a));
	if (n <= 3.14159265f) return a;
	return ((n - 6.28318531f * std::rintf(n * 0.159154943f)) / n) * a;
}
inline float clip1(float x) { return std::clamp(x, -1.0f, 1.0f); }
inline V3 clip1v(const float* p) { return {clip1(p[0]), clip1(p[1]), clip1(p[2])}; }
inline void put3(float* o, V3 v) { o[0] = v.x; o[1] = v.y; o[2] = v.z; }
inline void put6(float* o, const M3& R) { put3(o, R.a); put3(o + 3, R.c); }

struct MotionTables
{
	const float* state = nullptr;  // [nbin * 88]
	const float* tar = nullptr;    // [nbin * 108]
	int nbin = 0;
	int stride = 0;
	float delta[2] = {};
};

inline void computeTargets(const float a[kAct], Target out[4])
{
	for (int k = 0; k < 4; ++k)
	{
		out[k].abd = wrapRotvec(A_ABD * clip1v(a));
		out[k].up = wrapRotvec(A_UP[k] * clip1v(a + D_UP[k]));
		out[k].tip = wrapRotvec(A_TIP[k] * clip1v(a + D_TIP[k]));
		out[k].lo = std::fmaf(A_LOH, clip1(a[D_LO[k]]), A_LOM[k]);
	}
}

inline void buildObservation(float o[kObs], const Trunk& t, const Limb l[4], const Meta& m, const MotionTables& T)
{
	Kin K[4];
	for (int k = 0; k < 4; ++k) K[k] = kinematics(t, l[k], k);
	const V3 wp = mul(K[0].Rp, t.w);
	const V3 comVel = t.v + cross(wp, (K_PELVIS[3] / K_PELVIS[0]) * K[0].Rp.c);

	float* J = o + 13;
	float* D = o + 97;
	o[0] = t.pos.z;
	put6(o + 1, K[0].Rp);
	put3(o + 7, comVel);
	put3(o + 10, wp);
	put6(J, q2m(t.qa));
	put3(D, t.wa);
	put3(o + 125, K[2].r_t + K[2].r3);  // head

	for (int k = 0; k < 4; ++k)
	{
		const bool leg = k < 2;
		put6(J + 6 * J_UP[k], q2m(l[k].q1));
		const float s = std::sin(l[k].th), c = std::cos(l[k].th);
		put6(J + 6 * J_LO[k], leg ? M3{{c, 0, -s}, {0, 1, 0}, {s, 0, c}} : M3{{c, s, 0}, {-s, c, 0}, {0, 0, 1}});
		put3(D + D_UP[k], l[k].w1);
		D[D_LO[k]] = l[k].thd;
		const V3 end = (leg ? V3{0, 0, 0} : K[k].r_t) + K[k].r1 + K[k].r2 +
					   (leg ? K[k].r3 : mul(K[k].R2, v3(K_RHAND[k])));
		put3(o + 125 + 3 * KEY_IDX[k], end);
		if (k < 3)
		{
			put6(J + 6 * J_TIP[k], q2m(l[k].q3));
			put3(D + D_TIP[k], l[k].w3);
		}
		if (!leg) put6(J + 6 * (J_LO[k] + 1), M3{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
	}

	// Future motion targets 1, 2, 3 steps ahead (3 x 108 = 324 floats -> o[140..463])
	for (int s = 0; s < 3; ++s)
	{
		int p = m.phase + (s + 1) * T.stride;
		int lp = m.loops;
		if (p >= T.nbin) { p -= T.nbin; ++lp; }
		const float* src = T.tar + size_t(p) * 108u;
		float* dst = o + 140 + 108 * s;
		std::memcpy(dst, src, 108 * sizeof(float));
		dst[0] += float(lp) * T.delta[0] - t.pos.x;
		dst[1] += float(lp) * T.delta[1] - t.pos.y;
	}
}

// ReLU actor MLP with EmpiricalNormalization (exact match to MMP_PPO.cu + MMP_PPO_RELU).
// Weight matrices W are stored row-major (in, out) so y = x * W + b.
struct ActorPolicy
{
	struct Layer
	{
		int inDim = 0;
		int outDim = 0;
		std::vector<float> W;  // [inDim * outDim]
		std::vector<float> b;  // [outDim]
	};
	std::vector<float> mean;   // [kObs]
	std::vector<float> stdv;   // [kObs]
	std::vector<Layer> layers;

	bool valid() const { return mean.size() == kObs && stdv.size() == kObs && layers.size() >= 2; }

	void eval(const float rawObs[kObs], float outAct[kAct]) const
	{
		std::vector<float> cur(kObs), nxt;
		for (int i = 0; i < kObs; ++i)
		{
			float v = (rawObs[i] - mean[size_t(i)]) / (stdv[size_t(i)] + kNormEps);
			cur[size_t(i)] = std::clamp(v, -kObsClip, kObsClip);
		}
		for (size_t li = 0; li < layers.size(); ++li)
		{
			const Layer& L = layers[li];
			const bool last = (li + 1 == layers.size());
			const int outCount = last ? std::min(kAct, L.outDim) : L.outDim;
			nxt.assign(size_t(outCount), 0.0f);
			for (int j = 0; j < outCount; ++j) nxt[size_t(j)] = L.b[size_t(j)];
			// Row-major W[i * L.outDim + j] -> outer loop over i is cache-friendly & auto-vectorizes on all compilers!
			const float* wBase = L.W.data();
			for (int i = 0; i < L.inDim; ++i)
			{
				const float xi = cur[size_t(i)];
				if (xi == 0.0f) continue;  // skips ~60% of rows after ReLU!
				const float* wRow = wBase + size_t(i) * size_t(L.outDim);
				for (int j = 0; j < outCount; ++j) nxt[size_t(j)] += xi * wRow[j];
			}
			if (!last)
			{
				for (int j = 0; j < outCount; ++j)
					if (nxt[size_t(j)] < 0.0f) nxt[size_t(j)] = 0.0f;
			}
			cur.swap(nxt);
		}
		for (int j = 0; j < kAct; ++j) outAct[j] = (j < int(cur.size())) ? cur[size_t(j)] : 0.0f;
	}
};

// Exact 34x34 articulated mass-matrix right-mouse pulling (1:1 port of mimic_view.cu::v_pull).
inline float applyArticulatedPull(float state[kSD], int part, const float localPt[3], const float offXY[2],
								  const float targetWorld[3], float maxForce, float rate = 12.0f, float top = 6.0f)
{
	if (part < 0 || part >= kParts) return 0.f;
	Trunk t;
	Limb l[4];
	Meta m;
	loadState(state, t, l, m);
	Kin K[4];
	for (int k = 0; k < 4; ++k) K[k] = kinematics(t, l[k], k);

	V3 dA[34], dP[34];
	float dArm[34], v[34];
	uint64_t mask[kParts] = {};
	V3 org[kParts] = {};
	int n = 0;
	auto ball = [&](const M3& R, V3 p, V3 w, float arm) -> uint64_t {
		dA[n] = R.a; dA[n + 1] = R.b; dA[n + 2] = R.c;
		for (int i = 0; i < 3; ++i) { dP[n + i] = p; dArm[n + i] = arm; }
		v[n] = w.x; v[n + 1] = w.y; v[n + 2] = w.z;
		n += 3;
		return 7ull << (n - 3);
	};
	const V3 zero{0, 0, 0};
	for (int i = 0; i < 3; ++i) { dA[i] = zero; dP[i] = zero; dArm[i] = 0.f; }
	v[0] = t.v.x; v[1] = t.v.y; v[2] = t.v.z;
	n = 3;
	mask[0] = 7ull | ball(K[0].Rp, zero, t.w, 0.0f);
	org[0] = zero;
	mask[1] = mask[0] | ball(K[0].Rt, K[0].r_t, t.wa, K_GABD[3]);
	org[1] = K[0].r_t;
	int first[4] = {};
	for (int k = 0; k < 4; ++k)
	{
		const bool leg = k < 2;
		first[k] = n;
		const V3 o1 = (leg ? zero : org[1]) + K[k].r1;
		const V3 o2 = o1 + K[k].r2;
		const V3 o3 = (leg ? o2 : org[1]) + K[k].r3;
		org[3 + k] = o1;
		org[7 + k] = o2;
		mask[3 + k] = mask[leg ? 0 : 1] | ball(K[k].R1, o1, l[k].w1, K_GUP[k][3]);
		dA[n] = leg ? K[k].R2.b : K[k].R2.c;
		dP[n] = o2;
		dArm[n] = K_GLO[k][3];
		v[n] = l[k].thd;
		mask[7 + k] = mask[3 + k] | (1ull << n);
		++n;
		if (k < 3)
		{
			const int pIdx = leg ? (11 + k) : 2;
			org[pIdx] = o3;
			mask[pIdx] = mask[leg ? (7 + k) : 1] | ball(K[k].R3, o3, l[k].w3, K_GTIP[k][3]);
		}
	}

	auto lin = [&](int i, V3 x) -> V3 {
		return (i < 3) ? V3{i == 0 ? 1.f : 0.f, i == 1 ? 1.f : 0.f, i == 2 ? 1.f : 0.f} : cross(dA[i], x - dP[i]);
	};

	float M[34][34];
	for (int i = 0; i < 34; ++i)
		for (int j = 0; j <= i; ++j) M[i][j] = (i == j) ? dArm[i] : 0.0f;

	for (int b = 0; b < kParts; ++b)
	{
		const int k = (b < 3) ? 2 : ((b - 3) & 3);
		const float* I = (b == 0) ? K_PELVIS : (b == 1) ? K_TORSO : (b == 2) ? K_TIP[2]
						 : (b < 7) ? K_UP[k] : (b < 11) ? K_LO[k] : K_TIP[b - 11];
		const M3& R = (b == 0) ? K[0].Rp : (b == 1) ? K[0].Rt : (b == 2) ? K[2].R3
					  : (b < 7) ? K[k].R1 : (b < 11) ? K[k].R2 : K[b - 11].R3;
		const V3 mc = mul(R, v3(I + 1));
		const S3 J = rot(R, I + 4);
		V3 lv[34], P[34], L[34];
		for (int i = 0; i < 34; ++i)
		{
			if (!((mask[b] >> i) & 1ull)) continue;
			lv[i] = lin(i, org[b]);
			P[i] = I[0] * lv[i] + cross(dA[i], mc);
			L[i] = mul(J, dA[i]) + cross(mc, lv[i]);
			for (int j = 0; j <= i; ++j)
				if ((mask[b] >> j) & 1ull) M[i][j] += dot(lv[j], P[i]) + dot(dA[j], L[i]);
		}
	}

	for (int i = 0; i < 34; ++i)
	{
		for (int j = 0; j <= i; ++j)
		{
			float x = M[i][j];
			for (int c = 0; c < j; ++c) x -= M[i][c] * M[j][c];
			M[i][j] = (i == j) ? std::sqrt(std::max(1e-12f, x)) : (x / M[j][j]);
		}
	}

	const int b = part;
	const int kb = (b < 3) ? 2 : ((b - 3) & 3);
	const M3& R = (b == 0) ? K[0].Rp : (b == 1) ? K[0].Rt : (b == 2) ? K[2].R3
				  : (b < 7) ? K[kb].R1 : (b < 11) ? K[kb].R2 : K[b - 11].R3;
	const V3 x = org[b] + mul(R, v3(localPt));
	float J[34][3], Y[34][3];
	V3 now = zero;
	for (int i = 0; i < 34; ++i)
	{
		const V3 j = ((mask[b] >> i) & 1ull) ? lin(i, x) : zero;
		J[i][0] = j.x; J[i][1] = j.y; J[i][2] = j.z;
		now = axpy(v[i], j, now);
	}
	for (int r = 0; r < 3; ++r)
	{
		for (int i = 0; i < 34; ++i)
		{
			float y = J[i][r];
			for (int c = 0; c < i; ++c) y -= M[i][c] * Y[c][r];
			Y[i][r] = y / M[i][i];
		}
		for (int i = 33; i >= 0; --i)
		{
			float y = Y[i][r];
			for (int c = i + 1; c < 34; ++c) y -= M[c][i] * Y[c][r];
			Y[i][r] = y / M[i][i];
		}
	}
	float A[3][3];
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
		{
			A[r][c] = (r == c) ? 1e-4f : 0.0f;
			for (int i = 0; i < 34; ++i) A[r][c] += J[i][r] * Y[i][c];
		}

	V3 want = rate * (V3{targetWorld[0] - offXY[0], targetWorld[1] - offXY[1], targetWorld[2]} - (t.pos + x));
	const float len = std::sqrt(dot(want, want));
	want = std::min(1.0f, top / std::max(len, 1e-9f)) * want;
	V3 imp = mul(inv(S3{A[0][0], A[1][1], A[2][2], A[0][1], A[0][2], A[1][2]}), want - now);
	const float f = std::sqrt(dot(imp, imp));
	imp = std::min(1.0f, maxForce * kControlDt / std::max(f, 1e-9f)) * imp;
	for (int i = 0; i < 34; ++i) v[i] += Y[i][0] * imp.x + Y[i][1] * imp.y + Y[i][2] * imp.z;

	t.v = v3(v);
	t.w = v3(v + 3);
	t.wa = v3(v + 6);
	for (int k = 0; k < 4; ++k)
	{
		const float* u = v + first[k];
		l[k].w1 = v3(u);
		l[k].thd = u[3];
		if (k < 3) l[k].w3 = v3(u + 4);
	}
	storeState(state, t, l, m);
	return std::min(f, maxForce * kControlDt) / kControlDt;
}

// Capsule-ray hit test against all 13 parts of a humanoid (exact port of mimic_view.cu::v_ray).
inline float rayHitPart(const V3& partPos, const Q4& partQuat, int part, const V3& ro, const V3& rd)
{
	const V3 o = qrot(qconj(partQuat), ro - partPos);
	const V3 d = qrot(qconj(partQuat), rd);
	float best = 1e30f;
	auto testCap = [&](const float* g) {
		const V3 a = v3(g), e = v3(g + 3) - a;
		const float L2 = dot(e, e), r = g[6];
		const V3 f = o - a;
		const float ed = dot(e, d), den = L2 - ed * ed;
		const float s = (den > 1e-9f) ? std::clamp((dot(f, e) - ed * dot(f, d)) / den, 0.0f, 1.0f) : 0.0f;
		const V3 x = a + s * e;
		const float t = dot(x - o, d);
		const V3 off = axpy(t, d, o) - x;
		const float h = r * r - dot(off, off);
		if (h > 0.0f && t > 0.0f) best = std::min(best, t - std::sqrt(h));
	};
	if (part == 0) { testCap(K_GT[0]); testCap(K_GT[1]); }
	else if (part == 1) { testCap(K_GT[2]); testCap(K_GT[3]); testCap(K_GT[4]); }
	else if (part == 2) testCap(K_GT[5]);
	else if (part < 7) testCap(K_GL[part - 3][0]);
	else if (part < 11) { testCap(K_GL[part - 7][1]); if (part >= 9) testCap(K_GL[part - 7][2]); }
	else { const float foot[7] = {0.0015f, 0.0f, -0.0225f, 0.0885f, 0.0f, -0.0225f, 0.045f}; testCap(foot); }
	return best;
}

}  // namespace mimic_cpu
}  // namespace b4
