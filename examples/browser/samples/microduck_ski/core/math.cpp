// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// (A copy of mmp_online/wuji/src/wuji_math.cpp, plus wm_log1p.)
// The transcendental functions of the freestanding <cmath> (shim/cmath), in double precision: the float functions
// convert, call these and round once, which makes them correctly rounded except in rare near-ties (double carries
// 29 more bits than float). Written for float arguments of moderate size (|x| < 1e6 for sin and cos: Cody-Waite
// reduction with fdlibm's constants; the task's angles are a few radians). No libc: only compiler builtins, so the
// native and the WebAssembly builds compute the same bits.
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <cmath>
#define __builtin_fabs(x) ::fabs(x)
#define __builtin_copysign(x, y) ::copysign(x, y)
#define __builtin_floor(x) ::floor(x)
#define __builtin_rint(x) ::rint(x)
#define __builtin_sqrt(x) ::sqrt(x)
#define __builtin_isfinite(x) ::isfinite(x)
#define __builtin_isinf(x) ::isinf(x)
#define __builtin_signbit(x) ::signbit(x)
#define __builtin_huge_val() (__builtin_bit_cast(double, 0x7ff0000000000000uLL))
#endif

namespace {

inline uint64_t bits(double x) { return __builtin_bit_cast(uint64_t, x); }
inline double from_bits(uint64_t b) { return __builtin_bit_cast(double, b); }
inline double pow2i(int n) { return from_bits(uint64_t(n + 1023) << 52); }  // 2^n, -1022 <= n <= 1023
inline double scale2(double x, int n) {                                     // x 2^n
  if (n > 1023) return x * pow2i(1023) * pow2i(n - 1023);
  if (n < -1022) return x * pow2i(n + 1000) * pow2i(-1000);
  return x * pow2i(n);
}

constexpr double PI = 3.14159265358979311600e+00, PIO2 = 1.57079632679489655800e+00, PIO4 = 7.85398163397448278999e-01,
                 PIO6 = 5.23598775598298815659e-01, SQRT3 = 1.73205080756887719318e+00;
constexpr double INF = __builtin_huge_val();

// fdlibm's kernels on [-pi/4, pi/4]
inline double k_sin(double x) {
  const double z = x * x, v = z * x;
  const double r = 8.33333333332248946124e-03 +
                   z * (-1.98412698298579493134e-04 +
                        z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)));
  return x + v * (-1.66666666666666324348e-01 + z * r);
}
inline double k_cos(double x) {
  const double z = x * x;
  const double r = z * (4.16666666666666019037e-02 +
                        z * (-1.38888888888741095749e-03 +
                             z * (2.48015872894767294178e-05 +
                                  z * (-2.75573143513906633035e-07 +
                                       z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
  return 1.0 - 0.5 * z + z * r;
}

// x = n pi/2 + y, |y| <= ~pi/4 (fdlibm's first-round medium reduction: pi/2 to 33 + 53 bits)
inline double reduce_pio2(double x, int& n) {
  const double fn = __builtin_rint(x * 6.36619772367581382433e-01);
  const double r = x - fn * 1.57079632673412561417e+00;  // (exact: pio2_1 has 33 bits)
  const double w = fn * 6.07710050650619224932e-11;
  const double q = fn - 4.0 * __builtin_floor(fn * 0.25);  // (fn mod 4, exact)
  n = int(q);
  return r - w;
}

}  // namespace

extern "C" {

double wm_sin(double x) {
  if (!__builtin_isfinite(x)) return x - x;
  if (__builtin_fabs(x) < PIO4) return k_sin(x);
  int n;
  const double y = reduce_pio2(x, n);
  switch (n) {
    case 0: return k_sin(y);
    case 1: return k_cos(y);
    case 2: return -k_sin(y);
    default: return -k_cos(y);
  }
}

double wm_cos(double x) {
  if (!__builtin_isfinite(x)) return x - x;
  if (__builtin_fabs(x) < PIO4) return k_cos(x);
  int n;
  const double y = reduce_pio2(x, n);
  switch (n) {
    case 0: return k_cos(y);
    case 1: return -k_sin(y);
    case 2: return -k_cos(y);
    default: return k_sin(y);
  }
}

double wm_tan(double x) { return wm_sin(x) / wm_cos(x); }

// sin(pi x), cos(pi x): x = n / 2 + r exactly, |r| <= 1/4
double wm_sinpi(double x) {
  if (!__builtin_isfinite(x)) return x - x;
  const double fn = __builtin_rint(2.0 * x);
  const double r = x - 0.5 * fn;
  const int n = int(fn - 4.0 * __builtin_floor(fn * 0.25));
  const double y = r * PI;
  double s;
  switch (n) {
    case 0: s = k_sin(y); break;
    case 1: s = k_cos(y); break;
    case 2: s = -k_sin(y); break;
    default: s = -k_cos(y); break;
  }
  return s == 0.0 ? __builtin_copysign(0.0, x) : s;
}

double wm_cospi(double x) {
  if (!__builtin_isfinite(x)) return x - x;
  const double fn = __builtin_rint(2.0 * x);
  const double r = x - 0.5 * fn;
  const int n = int(fn - 4.0 * __builtin_floor(fn * 0.25));
  const double y = r * PI;
  double c;
  switch (n) {
    case 0: c = k_cos(y); break;
    case 1: c = -k_sin(y); break;
    case 2: c = -k_cos(y); break;
    default: c = k_sin(y); break;
  }
  return c == 0.0 ? 0.0 : c;
}

// exp: x = k ln2 + r, |r| <= ln2 / 2, exp(r) by its Taylor series to r^13 (truncation < 1e-17)
double wm_exp(double x) {
  if (x != x) return x;
  if (x > 709.782712893383973096) return INF;
  if (x < -745.13321910194110842) return 0.0;
  const double k = __builtin_rint(x * 1.44269504088896338700e+00);
  const double r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
  double p = 1.0 / 6227020800.0;  // 1/13!
  const double c[13] = {1.0, 1.0, 1.0 / 2, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040, 1.0 / 40320,
                        1.0 / 362880, 1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600};
  for (int i = 12; i >= 0; --i) p = p * r + c[i];
  return scale2(p, int(k));
}

// exp(x) - 1: the Taylor series for |x| < 1/2 (no cancellation), else exp(x) - 1
double wm_expm1(double x) {
  if (x != x) return x;
  if (__builtin_fabs(x) < 0.5) {
    constexpr double c[19] = {0.0, 1.0, 1.0 / 2, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040,
                              1.0 / 40320, 1.0 / 362880, 1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600,
                              1.0 / 6227020800.0, 1.0 / 87178291200.0, 1.0 / 1307674368000.0,
                              1.0 / 20922789888000.0, 1.0 / 355687428096000.0, 1.0 / 6402373705728000.0};
    double p = 0.0;
    for (int i = 18; i >= 1; --i) p = (p + c[i]) * x;
    return p;
  }
  if (x > 709.782712893383973096) return INF;
  return wm_exp(x) - 1.0;
}

// log: x = 2^e m, m in [sqrt(1/2), sqrt(2)), log(m) = 2 atanh(s), s = (m - 1) / (m + 1)
double wm_log(double x) {
  if (x != x) return x;
  if (x < 0.0) return (x - x) / 0.0;
  if (x == 0.0) return -INF;
  if (x == INF) return x;
  int adj = 0;
  if (x < 2.2250738585072014e-308) {  // (subnormal)
    x *= 18014398509481984.0;          // 2^54
    adj = -54;
  }
  const uint64_t b = bits(x);
  int e = int((b >> 52) & 0x7ff) - 1023 + adj;
  double m = from_bits((b & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
  if (m > 1.41421356237309514547) {
    m *= 0.5;
    e += 1;
  }
  const double f = m - 1.0;
  const double s = f / (2.0 + f), z = s * s;
  constexpr double inv_odd[12] = {1.0, 1.0 / 3, 1.0 / 5, 1.0 / 7, 1.0 / 9, 1.0 / 11, 1.0 / 13, 1.0 / 15, 1.0 / 17,
                                  1.0 / 19, 1.0 / 21, 1.0 / 23};
  double R = inv_odd[11];
  for (int k = 10; k >= 1; --k) R = R * z + inv_odd[k];
  R *= z;
  const double lm = 2.0 * s + 2.0 * s * R;
  const double de = double(e);
  return de * 6.93147180369123816490e-01 + (de * 1.90821492927058770002e-10 + lm);
}

// log(1 + x): 2 atanh(s), s = x / (2 + x), for |x| < 1/2 (no cancellation; |s| < 1/3), else log(1 + x) (1 + x is
// exact in double for a float x >= 1/2)
double wm_log1p(double x) {
  if (x != x) return x;
  if (x == -1.0) return -INF;
  if (x < -1.0) return (x - x) / 0.0;
  if (__builtin_fabs(x) < 0.5) {
    const double s = x / (2.0 + x), z = s * s;
    double R = 1.0 / 39;
    for (int k = 37; k >= 3; k -= 2) R = R * z + 1.0 / k;
    return 2.0 * s + 2.0 * s * (R * z);
  }
  return wm_log(1.0 + x);
}

// atan: atan(1/t) = pi/2 - atan(t), atan(t) = pi/6 + atan((sqrt3 t - 1) / (sqrt3 + t)), then the series to t^29
double wm_atan(double x) {
  if (x != x) return x;
  const bool neg = x < 0.0;
  double t = __builtin_fabs(x);
  const bool inv = t > 1.0;
  if (inv) t = 1.0 / t;
  const bool shift = t > 2.67949192431122695847e-01;  // tan(pi/12)
  if (shift) t = (t * SQRT3 - 1.0) / (SQRT3 + t);
  const double z = t * t;
  constexpr double inv_odd[15] = {1.0, 1.0 / 3, 1.0 / 5, 1.0 / 7, 1.0 / 9, 1.0 / 11, 1.0 / 13, 1.0 / 15, 1.0 / 17,
                                  1.0 / 19, 1.0 / 21, 1.0 / 23, 1.0 / 25, 1.0 / 27, 1.0 / 29};
  double s = inv_odd[14];
  for (int k = 13; k >= 0; --k) s = s * -z + inv_odd[k];  // (alternating: 1 - z/3 + z^2/5 ...)
  double r = t * s;
  if (shift) r += PIO6;
  if (inv) r = PIO2 - r;
  return neg ? -r : r;
}

double wm_atan2(double y, double x) {
  if (y != y || x != x) return y + x;
  if (y == 0.0) {
    if (x > 0.0 || (x == 0.0 && !__builtin_signbit(x))) return y;
    return __builtin_signbit(y) ? -PI : PI;
  }
  if (x == 0.0) return y > 0.0 ? PIO2 : -PIO2;
  if (__builtin_isinf(x)) {
    if (__builtin_isinf(y)) return __builtin_copysign(x > 0.0 ? PIO4 : 3.0 * PIO4, y);
    return __builtin_copysign(x > 0.0 ? 0.0 : PI, y);
  }
  if (__builtin_isinf(y)) return __builtin_copysign(PIO2, y);
  const double r = wm_atan(__builtin_fabs(y / x));
  return __builtin_copysign(x > 0.0 ? r : PI - r, y);
}

double wm_asin(double x) { return wm_atan2(x, __builtin_sqrt((1.0 - x) * (1.0 + x))); }
double wm_acos(double x) { return wm_atan2(__builtin_sqrt((1.0 - x) * (1.0 + x)), x); }

double wm_sinh(double x) {
  const double e = wm_expm1(__builtin_fabs(x));
  const double r = 0.5 * (e + e / (e + 1.0));
  return x < 0.0 ? -r : r;
}
double wm_cosh(double x) {
  const double e = wm_exp(__builtin_fabs(x));
  return 0.5 * (e + 1.0 / e);
}
double wm_tanh(double x) {
  if (__builtin_fabs(x) > 20.0) return x > 0.0 ? 1.0 : -1.0;
  const double e = wm_expm1(2.0 * __builtin_fabs(x));
  const double r = e / (e + 2.0);
  return x < 0.0 ? -r : r;
}

double wm_pow(double x, double y) {
  if (y == 0.0 || x == 1.0) return 1.0;
  if (x != x || y != y) return x + y;
  if (y == 1.0) return x;
  const bool yint = __builtin_floor(y) == y && __builtin_isfinite(y);
  const bool yodd = yint && __builtin_fabs(y) < 9007199254740992.0 &&
                    __builtin_floor(y * 0.5) * 2.0 != y;
  if (x == 0.0) {
    if (y > 0.0) return yodd ? x : 0.0;
    return yodd ? __builtin_copysign(INF, x) : INF;
  }
  if (x < 0.0) {
    if (!yint) return (x - x) / 0.0;
    const double r = wm_pow(-x, y);
    return yodd ? -r : r;
  }
  if (__builtin_isinf(x)) return y > 0.0 ? INF : 0.0;
  if (__builtin_isinf(y)) {
    if (x == 1.0) return 1.0;
    return (x > 1.0) == (y > 0.0) ? INF : 0.0;
  }
  return wm_exp(y * wm_log(x));
}

}  // extern "C"
