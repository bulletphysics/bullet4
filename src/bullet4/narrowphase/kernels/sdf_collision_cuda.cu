/*
 * CUDA adaptation of the SDF collision objective, temporal manifold and projected
 * Nelder-Mead algorithm from https://github.com/savant117/sdf-dcd-demo.
 * Copyright (c) 2026 Chris Giles
 * Permission to use, copy, modify, distribute and sell this software and its
 * documentation for any purpose is hereby granted without fee, provided that
 * the above copyright notice appear in all copies. Chris Giles makes no
 * representations about suitability for any purpose. Provided "as is" without
 * express or implied warranty. See examples/Metamorphysics/python/assets/sdf_dcd/LICENSE.
 */
#include "bullet4/common/array.h"
#include "bullet4/common/status.h"
#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/rigid_body_data.h"
#include <algorithm>
#include <cooperative_groups.h>
#include <limits>
#include "bullet4/shared/launch.h"
#include "bullet4/shared/compound_midphase.h"

namespace {
namespace cg = cooperative_groups;
#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && defined(B4_CPU)
using ::b4_det_math::atan2f;
using ::b4_det_math::cosf;
using ::b4_det_math::sinf;
#endif
using V = b4_cuFloat4;
using Body = b4_cuRigidBodyData;
using Contact = b4_cuContact4Data;
constexpr int MAX_SEEDS = 32, CACHE_POINTS = 32, SMALL_CACHE_POINTS = 4, CACHE_PROBES = 16, COLLIDE_BLOCK = 128;
// One triangle of a MESH, as a shape of its own in a mesh pair's search (collideKernel<.., MESH>): its corners in the
// mesh's frame in p[0..8], its radius in spacing.x.
constexpr int MESH_TRIANGLE = 1000;
// A MESH's quantized BVH (the World's, b4_GpuNarrowPhaseCUDA::registerConcaveMeshShape's): a node, and the bounds and
// quantization b4_CompoundMidphase.h's walk reads.
struct BvhNode {
    unsigned short m_quantizedAabbMin[3];
    unsigned short m_quantizedAabbMax[3];
    int m_escapeIndexOrTriangleIndex;
};
struct BvhBounds {
    V m_aabbMin, m_aabbMax, m_quantization;
};
struct Child;
struct Shape {
    int kind, nx, ny, nz;
    float p[9];
    V lo, hi, origin, spacing;
    const float *grid;
    const V *seeds;
    int numSeeds;
    const Child *children; // COMPOUND only: device copies of the child shapes
    int numChildren;
    const Body *bodies;    // TRIANGLE only: the world's bodies, whose nx, ny, nz are the corners (p[0]: the radius)
    int body;              // TRIANGLE only: the body that uses it (its frame is the shape's), or -1
    const V *corners;      // MESH only: 3 per triangle (nx of them), in its frame (p[0]: the radius)
    const BvhNode *nodes;  // MESH only: its BVH (lo, hi: its bounds; spacing: its quantization)
};
struct Child {
    Shape shape; // never a compound
    V position, orientation;
};
struct CachePoint {
    V localA, localB, normal;
    int feature;
    bool active;
};
// A pair's warm-start cache. The default (up to 4 contacts per pair) uses the small layout; a world that asks for
// more contacts gets the 32-point one. Always keeping 32 points made every pair's cache 8x larger and the
// collision kernel about 4x slower on scenes that never use them.
template <int N> struct CacheT {
    unsigned long long key;
    int count;
    CachePoint point[N];
};
struct Point {
    V x, normal, pointB;
    float separation, softmax;
    bool cached;
    int feature;
};
bool check(cudaError_t e) {
    if (e == cudaSuccess)
        return true;
    b4_ReportError(B4_ERR_CUDA, cudaGetErrorString(e));
    return false;
}
struct DeviceScope {
    int old;
    explicit DeviceScope(int d) {
        check(cudaGetDevice(&old));
        check(cudaSetDevice(d));
    }
    ~DeviceScope() { cudaSetDevice(old); }
};
template <class T> void alloc(T *&p, size_t n) {
    check(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
}
__device__ V v(float x = 0, float y = 0, float z = 0) { return b4_cuMakeFloat4(x, y, z, 0); }
__device__ float len(V a) { return sqrtf(b4_cuDot3F4(a, a)); }
__device__ V unit(V a) {
    float l = len(a);
    return l > 1e-10f ? a / l : v(0, 1, 0);
}
__device__ V clamp3(V a, V lo, V hi) { return min(max(a, lo), hi); }
__device__ V abs3(V a) { return v(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
// AssembleNIST's thread SDFs (its plugin, assemblenist_sdf.cc): the signed distance to the periodic trapezoid
// clamp(top - tan60 |s - P/2|, lo, hi) in the axial half-plane (r, s), s = P frac(z/P - theta/2pi + phase).
__device__ float segmentDistance(float r, float s, float ar, float as, float br, float bs) {
    float vr = br - ar, vs = bs - as;
    float t = fminf(fmaxf(((r - ar) * vr + (s - as) * vs) / (vr * vr + vs * vs), 0.f), 1.f);
    return hypotf(r - (ar + t * vr), s - (as + t * vs));
}
__device__ float threadProfile(float r, float s, float P, float top, float lo, float hi, bool below) {
    const float tan60 = 1.7320508075688772f;
    float s0 = fmaxf(.5f * P - (top - lo) / tan60, 0.f);
    float s1 = fmaxf(.5f * P - (top - hi) / tan60, s0);
    float s2 = P - s1, s3 = P - s0;
    const float pr[8] = {hi, lo, lo, hi, hi, lo, lo, hi};
    const float ps[8] = {s2 - P, s3 - P, s0, s1, s2, s3, P + s0, P + s1};
    float best = INFINITY;
    for (int i = 0; i < 7; ++i)
        best = fminf(best, segmentDistance(r, s, pr[i], ps[i], pr[i + 1], ps[i + 1]));
    float rs = fminf(fmaxf(top - tan60 * fabsf(s - .5f * P), lo), hi);
    bool inside = below ? r < rs : r > rs;
    return inside ? -best : best;
}
__device__ float helixS(V x, float P, float phase, float *r) {
    *r = hypotf(x.x, x.y);
    float u = x.z / P - atan2f(x.y, x.x) * 0.15915494309189535f + phase;
    return P * (u - floorf(u));
}
__device__ float boltDistance(const float *a, V x) {
    float P = a[0], rp = a[1], root = a[2], crest = a[3], z0 = a[4], z1 = a[5], r;
    float s = helixS(x, P, a[8], &r);
    float d = threadProfile(r, s, P, rp + .25f * P * 1.7320508075688772f, root, crest, true);
    d = fmaxf(d, z0 - x.z);
    d = fmaxf(d, x.z - z1);
    return fmaxf(d, (x.z - z1 + (r - root)) * 0.7071067811865476f);
}
__device__ float hexagon2d(float x, float y, float a) {
    const float kx = -0.8660254037844386f, ky = .5f, kz = 0.5773502691896258f;
    float px = fabsf(y), py = fabsf(x);
    float d = 2.f * fminf(kx * px + ky * py, 0.f);
    px -= d * kx;
    py -= d * ky;
    float qx = px - fminf(fmaxf(px, -kz * a), kz * a), qy = py - a;
    float l = hypotf(qx, qy);
    return qy < 0 ? -l : l;
}
__device__ float nutDistance(const float *a, V x) {
    float P = a[0], rp = a[1], c = a[2], minor = a[3], major = a[4], flat = a[5], z0 = a[6], z1 = a[7], r;
    float s = helixS(x, P, a[8], &r);
    float hole = threadProfile(r, s, P, rp + c + .25f * P * 1.7320508075688772f, minor, major, false);
    float wx = hexagon2d(x.x, x.y, flat), wy = fabsf(x.z - .5f * (z1 + z0)) - .5f * (z1 - z0);
    float body = hypotf(fmaxf(wx, 0.f), fmaxf(wy, 0.f)) + fminf(fmaxf(wx, wy), 0.f);
    return fmaxf(hole, body);
}
// A TRIANGLE's corners, where its bodies are now (world space).
__device__ void triangleCorners(const Shape &s, V *a, V *b, V *c) {
    const V pa = s.bodies[s.nx].m_pos, pb = s.bodies[s.ny].m_pos, pc = s.bodies[s.nz].m_pos;
    *a = v(pa.x, pa.y, pa.z);
    *b = v(pb.x, pb.y, pb.z);
    *c = v(pc.x, pc.y, pc.z);
}
// The point of triangle abc nearest p (Ericson, Real-Time Collision Detection, 5.1.5).
__device__ V closestOnTriangle(V p, V a, V b, V c) {
    V ab = b - a, ac = c - a, ap = p - a;
    float d1 = b4_cuDot3F4(ab, ap), d2 = b4_cuDot3F4(ac, ap);
    if (d1 <= 0 && d2 <= 0)
        return a;
    V bp = p - b;
    float d3 = b4_cuDot3F4(ab, bp), d4 = b4_cuDot3F4(ac, bp);
    if (d3 >= 0 && d4 <= d3)
        return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0)
        return a + ab * (d1 / (d1 - d3));
    V cp = p - c;
    float d5 = b4_cuDot3F4(ab, cp), d6 = b4_cuDot3F4(ac, cp);
    if (d6 >= 0 && d5 <= d6)
        return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
        return a + ac * (d2 / (d2 - d6));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    float denom = 1.f / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}
// A TRIANGLE's field at x in the frame of the body that uses it: the distance to the triangle where its corners are
// now, minus its radius. (Its gradient is leafField's central differences, whose step its lo and hi set: the hot
// field functions stay as they are for the other kinds.)
__device__ float triangleField(const Shape &s, V x) {
    if (!s.bodies || s.body < 0)
        return INFINITY;
    const Body &owner = s.bodies[s.body];
    V a, b, c, w = b4_cuQuatRotate(owner.m_quat, x) + owner.m_pos;
    triangleCorners(s, &a, &b, &c);
    w = v(w.x, w.y, w.z);
    return len(w - closestOnTriangle(w, a, b, c)) - s.p[0];
}
__device__ float leafRaw(const Shape &s, V x) {
    switch (s.kind) {
    case b4_SdfCollisionCUDA::BOLT:
        return boltDistance(s.p, x);
    case b4_SdfCollisionCUDA::NUT:
        return nutDistance(s.p, x);
    case b4_SdfCollisionCUDA::SPHERE:
        return len(x) - s.p[0];
    case b4_SdfCollisionCUDA::TRIANGLE:
        return triangleField(s, x);
    case MESH_TRIANGLE:
        return len(x - closestOnTriangle(x, v(s.p[0], s.p[1], s.p[2]), v(s.p[3], s.p[4], s.p[5]),
                                         v(s.p[6], s.p[7], s.p[8]))) - s.spacing.x;
    case b4_SdfCollisionCUDA::MESH: {   // (evaluate: every triangle; a mesh pair searches one triangle at a time)
        float d = INFINITY;
        for (int t = 0; t < s.nx; ++t)
            d = fminf(d, len(x - closestOnTriangle(x, s.corners[3 * t], s.corners[3 * t + 1], s.corners[3 * t + 2])));
        return d - s.p[0];
    }
    case b4_SdfCollisionCUDA::BOX: {
        V q = abs3(x) - v(s.p[0], s.p[1], s.p[2]);
        return len(max(q, v())) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.f);
    }
    case b4_SdfCollisionCUDA::CYLINDER: {
        float a = sqrtf(x.x * x.x + x.z * x.z) - s.p[0], b = fabsf(x.y) - s.p[1];
        return hypotf(fmaxf(a, 0.f), fmaxf(b, 0.f)) + fminf(fmaxf(a, b), 0.f);
    }
    case b4_SdfCollisionCUDA::TORUS:
        return hypotf(sqrtf(x.x * x.x + x.z * x.z) - s.p[0], x.y) - s.p[1];
    case b4_SdfCollisionCUDA::CAPSULE:
        x.y -= fminf(fmaxf(x.y, -s.p[1]), s.p[1]);
        return len(x) - s.p[0];
    case b4_SdfCollisionCUDA::PLANE:
        return x.x * s.p[0] + x.y * s.p[1] + x.z * s.p[2] - s.p[3];
    default: {
        V q = v((x.x - s.origin.x) / s.spacing.x, (x.y - s.origin.y) / s.spacing.y,
                (x.z - s.origin.z) / s.spacing.z);
        V c = clamp3(q, v(), v(s.nx - 1, s.ny - 1, s.nz - 1));
        int ix = min((int)c.x, s.nx - 2), iy = min((int)c.y, s.ny - 2), iz = min((int)c.z, s.nz - 2);
        float tx = c.x - ix, ty = c.y - iy, tz = c.z - iz, result = 0;
#pragma unroll
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int d = 0; d < 2; ++d)
                    result += s.grid[((ix + a) * s.ny + iy + b) * s.nz + iz + d] * (a ? tx : 1 - tx) *
                              (b ? ty : 1 - ty) * (d ? tz : 1 - tz);
        // Outside the stored domain, extend the boundary field by Euclidean distance.
        return result +
               len(v((q.x - c.x) * s.spacing.x, (q.y - c.y) * s.spacing.y, (q.z - c.z) * s.spacing.z));
    }
    }
}
__device__ float leafField(const Shape &s, V x, V *grad = nullptr) {
    float d = leafRaw(s, x);
    if (grad) {
        if (s.kind == b4_SdfCollisionCUDA::SPHERE)
            *grad = unit(x);
        else if (s.kind == b4_SdfCollisionCUDA::PLANE)
            *grad = v(s.p[0], s.p[1], s.p[2]);
        else if (s.kind == b4_SdfCollisionCUDA::BOX) {
            V q = abs3(x) - v(s.p[0], s.p[1], s.p[2]), outside = max(q, v());
            V signs = v(x.x < 0 ? -1.f : 1.f, x.y < 0 ? -1.f : 1.f, x.z < 0 ? -1.f : 1.f);
            if (len(outside) > 0)
                *grad = unit(outside) * signs;
            else {
                int axis = q.x > q.y ? (q.x > q.z ? 0 : 2) : (q.y > q.z ? 1 : 2);
                *grad = v();
                grad->s[axis] = signs.s[axis];
            }
        } else if (s.kind == b4_SdfCollisionCUDA::CAPSULE) {
            x.y -= fminf(fmaxf(x.y, -s.p[1]), s.p[1]);
            *grad = unit(x);
        } else if (s.kind == b4_SdfCollisionCUDA::CYLINDER || s.kind == b4_SdfCollisionCUDA::TORUS) {
            float radius = hypotf(x.x, x.z);
            V radial = radius > 1e-9f ? v(x.x / radius, 0, x.z / radius) : v(1, 0, 0);
            float dx = radius - s.p[0];
            if (s.kind == b4_SdfCollisionCUDA::TORUS) {
                float l = hypotf(dx, x.y);
                *grad = l > 1e-9f ? radial * (dx / l) + v(0, x.y / l, 0) : radial;
            } else {
                float dy = fabsf(x.y) - s.p[1], ox = fmaxf(dx, 0.f), oy = fmaxf(dy, 0.f),
                      outside = hypotf(ox, oy), sign = x.y < 0 ? -1.f : 1.f;
                *grad = outside > 0 ? radial * (ox / outside) + v(0, sign * oy / outside, 0)
                                    : (dx > dy ? radial : v(0, sign, 0));
            }
        } else {
            float h = s.kind == b4_SdfCollisionCUDA::GRID
                          ? .25f * fminf(s.spacing.x, fminf(s.spacing.y, s.spacing.z))
                          : 1e-4f * fmaxf(len(s.hi - s.lo), 1e-3f);
            *grad = v((leafRaw(s, x + v(h, 0, 0)) - leafRaw(s, x - v(h, 0, 0))) / (2 * h),
                      (leafRaw(s, x + v(0, h, 0)) - leafRaw(s, x - v(0, h, 0))) / (2 * h),
                      (leafRaw(s, x + v(0, 0, h)) - leafRaw(s, x - v(0, 0, h))) / (2 * h));
        }
    }
    return d;
}
// A compound is the union of its children: the nearest child's distance, and
// that child's gradient rotated back into the compound frame.
__device__ float field(const Shape &s, V x, V *grad = nullptr) {
    if (s.kind != b4_SdfCollisionCUDA::COMPOUND)
        return leafField(s, x, grad);
    int best = 0;
    float d = INFINITY;
    for (int i = 0; i < s.numChildren; ++i) {
        const Child &c = s.children[i];
        float di = leafRaw(c.shape, b4_cuQuatInvRotate(c.orientation, x - c.position));
        if (di < d) {
            d = di;
            best = i;
        }
    }
    if (grad) {
        const Child &c = s.children[best];
        V local;
        leafField(c.shape, b4_cuQuatInvRotate(c.orientation, x - c.position), &local);
        *grad = b4_cuQuatRotate(c.orientation, local);
    }
    return d;
}
__device__ float worldField(const Shape &s, const Body &b, V x, V *g = nullptr) {
    V local = b4_cuQuatInvRotate(b.m_quat, x - b.m_pos), grad;
    float d = field(s, local, g ? &grad : nullptr);
    if (g)
        *g = b4_cuQuatRotate(b.m_quat, grad);
    return d;
}
struct Objective {
    const Shape &sa, &sb;
    const Body &a, &b;
    const Point *found;
    int count;
    const V *starts; // (and repelled by the starts of the round's earlier seeds)
    int startCount;
    b4_SdfSettings settings;
    __device__ float operator()(V x) const {
        float da = worldField(sa, a, x), db = worldField(sb, b, x), diff = da - db;
        float value = .5f * (da + db + sqrtf(diff * diff + settings.epsilon));
        for (int i = 0; i < count; ++i)
            value -= settings.alpha * len(x - found[i].x);
        for (int i = 0; i < startCount; ++i)
            value -= settings.alpha * len(x - starts[i]);
        return value;
    }
};
__device__ V optimize(const Objective &g, V seed, V lo, V hi, bool cached) {
    V x = clamp3(seed, lo, hi),
      step = max((hi - lo) * .1f,
                 v(.5f * g.settings.tolerance, .5f * g.settings.tolerance, .5f * g.settings.tolerance));
    if (cached)
        step = min(step, v(5 * g.settings.tolerance, 5 * g.settings.tolerance, 5 * g.settings.tolerance));
    V points[4] = {x, x, x, x};
    float values[4];
    for (int axis = 0; axis < 3; ++axis) {
        points[axis + 1].s[axis] += x.s[axis] + step.s[axis] <= hi.s[axis] ? step.s[axis] : -step.s[axis];
        points[axis + 1] = clamp3(points[axis + 1], lo, hi);
    }
    for (int i = 0; i < 4; ++i)
        values[i] = g(points[i]);
    for (int iter = 0; iter < g.settings.iterations; ++iter) {
        for (int i = 1; i < 4; ++i)
            for (int j = i; j > 0 && values[j] < values[j - 1]; --j) {
                float f = values[j];
                values[j] = values[j - 1];
                values[j - 1] = f;
                V q = points[j];
                points[j] = points[j - 1];
                points[j - 1] = q;
            }
        float extent =
            fmaxf(len(points[1] - points[0]), fmaxf(len(points[2] - points[0]), len(points[3] - points[0])));
        if (extent < g.settings.tolerance || values[3] - values[0] < .05f * g.settings.tolerance)
            break;
        V center = (points[0] + points[1] + points[2]) / 3.f;
        V reflected = clamp3(center + (center - points[3]), lo, hi);
        float fr = g(reflected);
        if (fr < values[0]) {
            V expanded = clamp3(center + 2.f * (center - points[3]), lo, hi);
            float fe = g(expanded);
            points[3] = fe < fr ? expanded : reflected;
            values[3] = fminf(fe, fr);
        } else if (fr < values[2]) {
            points[3] = reflected;
            values[3] = fr;
        } else {
            V contracted = center + ((fr < values[3] ? reflected : points[3]) - center) * .5f;
            float fc = g(contracted);
            if (fc < fminf(fr, values[3])) {
                points[3] = contracted;
                values[3] = fc;
            } else
                for (int i = 1; i < 4; ++i) {
                    points[i] = points[0] + (points[i] - points[0]) * .5f;
                    values[i] = g(points[i]);
                }
        }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (values[i] < values[best])
            best = i;
    return points[best];
}
__device__ unsigned hash(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__device__ float random(unsigned &state) {
    state = hash(state + 0x9e3779b9u);
    return (state >> 8) * (1.f / 16777216.f);
}
// A TRIANGLE's or a mesh triangle's seeds (they register none): its corners and centroid, where they are now.
__device__ int triangleSeeds(const Shape &s) {
    return (s.kind == b4_SdfCollisionCUDA::TRIANGLE && s.bodies) || s.kind == MESH_TRIANGLE ? 4 : 0;
}
__device__ V triangleSeed(const Shape &s, const Body &body, int i) {
    V corner[3];
    if (s.kind == MESH_TRIANGLE)
        for (int k = 0; k < 3; ++k)
            corner[k] = b4_cuQuatRotate(body.m_quat, v(s.p[3 * k], s.p[3 * k + 1], s.p[3 * k + 2])) + body.m_pos;
    else
        triangleCorners(s, corner, corner + 1, corner + 2);
    return i < 3 ? corner[i] : (corner[0] + corner[1] + corner[2]) * (1.f / 3.f);
}
__device__ V sample(const Shape &sa, const Shape &sb, const Body &a, const Body &b, V lo, V hi,
                    unsigned &rng) {
    V p = lo + v(random(rng), random(rng), random(rng)) * (hi - lo);
    int seen = 0;
    for (int k = 0; k < 2; ++k) {
        const Shape &s = k ? sb : sa;
        const Body &body = k ? b : a;
        for (int i = 0; i < s.numSeeds; ++i) {
            V q = b4_cuQuatRotate(body.m_quat, s.seeds[i]) + body.m_pos;
            if (q.x >= lo.x && q.y >= lo.y && q.z >= lo.z && q.x <= hi.x && q.y <= hi.y && q.z <= hi.z) {
                ++seen;
                if (random(rng) < 1.f / seen)
                    p = q;
            }
        }
        for (int i = 0, n = triangleSeeds(s); i < n; ++i) {
            V q = triangleSeed(s, body, i);
            if (q.x >= lo.x && q.y >= lo.y && q.z >= lo.z && q.x <= hi.x && q.y <= hi.y && q.z <= hi.z) {
                ++seen;
                if (random(rng) < 1.f / seen)
                    p = q;
            }
        }
    }
    return p;
}
__device__ float radicalInverse(unsigned index, unsigned base) {
    float value = 0.f, weight = 1.f / base;
    while (index) {
        value += (index % base) * weight;
        index /= base;
        weight /= base;
    }
    return value;
}
// Unjittered Halton points explore the overlap without a PRNG. Prefer the
// nearest supplied surface seed inside it, with ties resolved by seed order.
// Advancing the sequence keeps discovering concave regions after the cache fills.
__device__ V sampleFixed(const Shape &sa, const Shape &sb, const Body &a, const Body &b,
                         V lo, V hi, unsigned index) {
    V target = lo + v(radicalInverse(index, 2), radicalInverse(index, 3),
                      radicalInverse(index, 5)) * (hi - lo);
    V result = target;
    float best = INFINITY;
    for (int k = 0; k < 2; ++k) {
        const Shape &s = k ? sb : sa;
        const Body &body = k ? b : a;
        for (int i = 0; i < s.numSeeds; ++i) {
            V q = b4_cuQuatRotate(body.m_quat, s.seeds[i]) + body.m_pos;
            if (q.x >= lo.x && q.y >= lo.y && q.z >= lo.z && q.x <= hi.x && q.y <= hi.y && q.z <= hi.z) {
                float distance = b4_cuDot3F4(q - target, q - target);
                if (distance < best) { best = distance; result = q; }
            }
        }
        for (int i = 0, n = triangleSeeds(s); i < n; ++i) {
            V q = triangleSeed(s, body, i);
            if (q.x >= lo.x && q.y >= lo.y && q.z >= lo.z && q.x <= hi.x && q.y <= hi.y && q.z <= hi.z) {
                float distance = b4_cuDot3F4(q - target, q - target);
                if (distance < best) { best = distance; result = q; }
            }
        }
    }
    return result;
}
__global__ void aabbKernel(int n, const Body *bodies, const int *mapping, const Shape *shapes, V *aabbs,
                           float margin, const float *marginGpu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mapping[i] < 0)
        return;
    if (marginGpu) // (the margin a step computed on the device: setMarginGpu)
        margin = *marginGpu;
    const Shape &s = shapes[mapping[i]];
    const Body &b = bodies[i];
    if (s.kind == b4_SdfCollisionCUDA::MESH)   // (static: the World's box, from its BVH, stays)
        return;
    if (s.kind == b4_SdfCollisionCUDA::TRIANGLE) {     // (the triangle where its corners are, in world space)
        if (!s.bodies)
            return;
        V p0, p1, p2;
        triangleCorners(s, &p0, &p1, &p2);
        const float r = s.p[0] + margin * .5f;
        V low = min(min(p0, p1), p2) - v(r, r, r), high = max(max(p0, p1), p2) + v(r, r, r);
        low.w = aabbs[2 * i].w;
        high.w = aabbs[2 * i + 1].w;
        aabbs[2 * i] = low;
        aabbs[2 * i + 1] = high;
        return;
    }
    V center = (s.lo + s.hi) * .5f, half = (s.hi - s.lo) * .5f;
    V wc = b4_cuQuatRotate(b.m_quat, center) + b.m_pos;
    V e = abs3(b4_cuQuatRotate(b.m_quat, v(half.x, 0, 0))) +
          abs3(b4_cuQuatRotate(b.m_quat, v(0, half.y, 0))) +
          abs3(b4_cuQuatRotate(b.m_quat, v(0, 0, half.z)));
    e += v(margin * .5f, margin * .5f, margin * .5f);
    V low = wc - e, high = wc + e;
    low.w = aabbs[2 * i].w;
    high.w = aabbs[2 * i + 1].w;
    aabbs[2 * i] = low;
    aabbs[2 * i + 1] = high;
}
// A BOLT-NUT pair's contact of one lane (settings.threadContacts): the point of the nut's surface deepest in the bolt
// among those of the lane's sector of `sectors` around the nut's axis and kind of surface (lane & 3: the flank below a
// tooth, the flank above it, the teeth's crests, the end faces), over every turn of the thread, a few azimuths of the
// sector and two radii of the flanks. A few searched points leave most of a helix without contacts, and a pushed nut
// rode over the crests there; flanks held all round turn an axial push into the nut's rotation, as a thread does.
__device__ float threadPoint(const Shape &nut, V childPos, V childQuat, const Shape &bolt, const Body &bn,
                             const Body &bb, int lane, int sectors, V *best) {
    const float tan60 = 1.7320508075688772f, *a = nut.p;
    float P = a[0], top = a[1] + a[2] + .25f * P * tan60, minor = a[3], major = a[4], z0 = a[6], z1 = a[7],
          phase = a[8], crest = fminf(bolt.p[3], major), depth = INFINITY;
    int kind = lane & 3, sector = lane >> 2;
    auto test = [&](V local) {
        V x = b4_cuQuatRotate(bn.m_quat, b4_cuQuatRotate(childQuat, local) + childPos) + bn.m_pos;
        float d = worldField(bolt, bb, x);
        if (d < depth) {
            depth = d;
            *best = x;
        }
    };
    const int AZIMUTHS = 3;
    for (int k = 0; k < AZIMUTHS; ++k) {
        float theta = 6.283185307179586f * (sector + (k + .5f) / AZIMUTHS) / sectors, c = cosf(theta),
              sn = sinf(theta);
        if (kind == 3) { // the faces' inner edges
            float r = major * 1.05f;
            test(v(r * c, r * sn, z0));
            test(v(r * c, r * sn, z1));
            continue;
        }
        for (int j = 0; j < (kind == 2 ? 1 : 2); ++j) {
            // a point (r, s) of the nut's thread profile (threadProfile, s in [0, P)): a crest's middle, or a flank's
            float r = fminf(fmaxf(top - tan60 * .5f * P, minor), major), sp = 0;
            if (kind < 2) {
                r = minor + (j ? .7f : .3f) * (crest - minor);
                float half = fminf((top - r) / tan60, .5f * P);
                sp = .5f * P + (kind ? half : -half);
            }
            float base = sp / P + theta * 0.15915494309189535f - phase; // z / P = base + n (helixS)
            for (float n = ceilf(z0 / P - base); (base + n) * P <= z1; n += 1.f)
                test(v(r * c, r * sn, (base + n) * P));
        }
    }
    return depth;
}
// A pair per tile of G lanes (a power of two, at least the seeds), each lane running one seed's search: first the
// cached points' refinements, all at once, then the exploration seeds, repelled by the refined points. The reference
// searches one seed after another, each repelled by the points found before it (a thread per pair ran up to 32
// searches in sequence); here a seed is repelled by the starts of the round's earlier seeds instead of their points,
// which spreads a manifold the same way where refinements stay near their starts.
// A capsule (cs: a CAPSULE shape along its y axis, or a compound of one; on body cb) against another shape (os on ob):
// its segment sampled in the other's field at CAPSULE_SAMPLES points, as computeContactSphereTriangle a sphere's centre
// against a triangle. Candidates: the segment's ends; the samples below a neighbour and not above the other (minima,
// refined by golden section between their neighbours, and the ends of level stretches, such as a capsule lying half
// over a box's edge). Each within the margin is a contact along the other's gradient there, the deepest
// min(contacts, seeds) of them (the seeds bound the contacts' room per pair). capsuleA: the capsule is the pair's
// body A (ia), else B (ib).
constexpr int CAPSULE_SAMPLES = 16, CAPSULE_REFINE = 12, CAPSULE_MAX = 2 * CAPSULE_SAMPLES;
__device__ void capsuleContacts(const Shape &cs, const Body &cb, const Shape &os, const Body &ob, bool capsuleA, int ia,
                                int ib, const b4_SdfSettings &settings, Contact *contacts, int *count, int childB = -1) {
    const Shape &capsule = cs.kind == b4_SdfCollisionCUDA::COMPOUND ? cs.children[0].shape : cs;
    V centre = v(), orientation = b4_cuMakeFloat4(0, 0, 0, 1);
    if (cs.kind == b4_SdfCollisionCUDA::COMPOUND) {
        centre = cs.children[0].position;
        orientation = cs.children[0].orientation;
    }
    const float radius = capsule.p[0], half = capsule.p[1];
    V axis = b4_cuQuatRotate(orientation, v(0, half, 0));
    V p0 = b4_cuQuatRotate(cb.m_quat, centre - axis) + cb.m_pos, p1 = b4_cuQuatRotate(cb.m_quat, centre + axis) + cb.m_pos;
    p0.w = p1.w = 0;
    V d = p1 - p0;
    auto distance = [&](float t) { return worldField(os, ob, p0 + d * t); };
    float sampled[CAPSULE_SAMPLES];
    for (int k = 0; k < CAPSULE_SAMPLES; ++k)
        sampled[k] = distance(k / float(CAPSULE_SAMPLES - 1));
    // (level: within 1e-5 m, so that a flat surface's rounding makes no minima)
    const float level = 1e-5f, step = 1.f / (CAPSULE_SAMPLES - 1);
    float ts[CAPSULE_MAX];
    int features[CAPSULE_MAX], candidates = 0;
    ts[candidates] = 0.f;
    features[candidates++] = 0;
    ts[candidates] = 1.f;
    features[candidates++] = 1;
    for (int k = 1; k + 1 < CAPSULE_SAMPLES; ++k) {
        float left = sampled[k - 1], here = sampled[k], right = sampled[k + 1];
        if (here > left + level || here > right + level || (here > left - level && here > right - level))
            continue;
        float t = k * step;
        if (here < left - level && here < right - level) {
            // a minimum: golden section between the neighbours
            const float g = 0.6180339887f;
            float lo = t - step, hi = t + step, x1 = hi - g * (hi - lo), x2 = lo + g * (hi - lo);
            float f1 = distance(x1), f2 = distance(x2);
            for (int i = 0; i < CAPSULE_REFINE; ++i) {
                if (f1 < f2) {
                    hi = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = hi - g * (hi - lo);
                    f1 = distance(x1);
                } else {
                    lo = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = lo + g * (hi - lo);
                    f2 = distance(x2);
                }
            }
            t = .5f * (lo + hi);
        }
        if (t > .5f * step && t < 1.f - .5f * step) {   // (not an end again)
            ts[candidates] = t;
            features[candidates++] = 2 + k;
        }
    }
    // the contacts: the deepest first
    float separations[CAPSULE_MAX];
    for (int c = 0; c < candidates; ++c)
        separations[c] = distance(ts[c]) - radius;
    int room = min(settings.contacts, settings.seeds);
    for (int kept = 0; kept < room; ++kept) {
        int best = -1;
        for (int c = 0; c < candidates; ++c)
            if (separations[c] < settings.margin && (best < 0 || separations[c] < separations[best]))
                best = c;
        if (best < 0)
            return;
        float separation = separations[best];
        separations[best] = INFINITY;
        V x = p0 + d * ts[best], g;
        float dist = worldField(os, ob, x, &g);
        V n = unit(g);   // (from the other shape towards the capsule's axis)
        if (!isfinite(separation) || !isfinite(n.x))
            continue;
        // the pair's normal from A to B, and the point on B
        V normal = capsuleA ? -n : n, pointB = capsuleA ? x - n * dist : x - n * radius;
        int out = atomicAdd(count, 1);
        Contact contact{};
        V pb = pointB - normal * (.5f * settings.contactOffset);
        pb.w = separation - settings.contactOffset;
        contact.m_worldPosB[0] = pb;
        contact.m_worldNormalOnB = -normal;
        contact.m_worldNormalOnB.w = 1;
        const Body &a = capsuleA ? cb : ob, &b = capsuleA ? ob : cb;
        contact.m_bodyAPtrAndSignBit = a.m_invMass == 0 ? -ia : ia;
        contact.m_bodyBPtrAndSignBit = b.m_invMass == 0 ? -ib : ib;
        contact.m_childIndexA = features[best];
        contact.m_childIndexB = childB;
        contact.m_frictionCoeffCmp =
            (unsigned short)(fminf(1.f, fmaxf(a.m_frictionCoeff * b.m_frictionCoeff, 0.f)) * 65535.f);
        contact.m_restituitionCoeffCmp =
            (unsigned short)(fminf(1.f, fmaxf(a.m_restituitionCoeff, b.m_restituitionCoeff)) * 65535.f);
        contacts[out] = contact;
    }
}
// A sphere (ss: a SPHERE shape, or a compound of one; on body sb) against another shape (os on ob): its centre c
// projected onto the other's surface - p = c - n(c) d(c), then corrected by the field and gradient there, s = p -
// n(p) d(p) - and the separation (c - s) . n(p) - radius, along n(p). Exact for distance fields (p is then the nearest
// point already); for a grid, whose field is only extended by Euclidean distance outside it (where a sphere's centre
// may be), p and s are read near its surface, within its band. One contact, if within the margin. sphereA: the
// sphere is the pair's body A (ia), else B (ib).
__device__ void sphereContact(const Shape &ss, const Body &sb, const Shape &os, const Body &ob, bool sphereA, int ia,
                              int ib, const b4_SdfSettings &settings, Contact *contacts, int *count, int childB = -1) {
    const bool child = ss.kind == b4_SdfCollisionCUDA::COMPOUND;
    const Shape &sphere = child ? ss.children[0].shape : ss;
    V c = b4_cuQuatRotate(sb.m_quat, child ? ss.children[0].position : v()) + sb.m_pos, g;
    c.w = 0;
    const float radius = sphere.p[0];
    float d = worldField(os, ob, c, &g);
    V n = unit(g);   // (from the other shape towards the sphere)
    V p = c - n * d;
    d = worldField(os, ob, p, &g);
    n = unit(g);
    const V surface = p - n * d;
    const float dist = b4_cuDot3F4(c - surface, n) - radius;
    if (!(dist < settings.margin) || !isfinite(dist) || !isfinite(n.x))
        return;
    // the pair's normal from A to B, and the point on B (the other's surface, or the sphere's)
    V normal = sphereA ? -n : n, pointB = sphereA ? surface : c - n * radius;
    int out = atomicAdd(count, 1);
    Contact contact{};
    V pb = pointB - normal * (.5f * settings.contactOffset);
    pb.w = dist - settings.contactOffset;
    contact.m_worldPosB[0] = pb;
    contact.m_worldNormalOnB = -normal;
    contact.m_worldNormalOnB.w = 1;
    const Body &a = sphereA ? sb : ob, &b = sphereA ? ob : sb;
    contact.m_bodyAPtrAndSignBit = a.m_invMass == 0 ? -ia : ia;
    contact.m_bodyBPtrAndSignBit = b.m_invMass == 0 ? -ib : ib;
    contact.m_childIndexA = 0;
    contact.m_childIndexB = childB;
    contact.m_frictionCoeffCmp =
        (unsigned short)(fminf(1.f, fmaxf(a.m_frictionCoeff * b.m_frictionCoeff, 0.f)) * 65535.f);
    contact.m_restituitionCoeffCmp =
        (unsigned short)(fminf(1.f, fmaxf(a.m_restituitionCoeff, b.m_restituitionCoeff)) * 65535.f);
    contacts[out] = contact;
}
// A MESH pair's candidate triangles: each pair with a MESH (on either side) becomes one pair per triangle of its BVH
// under the other body's box (in the mesh's frame, grown by the mesh's radius), its index in z - b4_CompoundMidphase.h's
// walk, as the World's own bvhTraversalKernel walks the same tree; any other pair is kept as it is, z = -1.
__global__ void expandMeshPairsKernel(int np, const int *pairCount, const b4_cuInt4 *pairs, const Body *bodies,
                                      const V *aabbs, const int *mapping, const Shape *shapes, b4_cuInt4 *out,
                                      int *outCount, int capacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= np || (pairCount && i >= *pairCount))
        return;
    const int ia = pairs[i].x, ib = pairs[i].y;
    if (mapping[ia] < 0 || mapping[ib] < 0)
        return;
    const Shape &sa = shapes[mapping[ia]], &sb = shapes[mapping[ib]];
    const bool meshA = sa.kind == b4_SdfCollisionCUDA::MESH, meshB = sb.kind == b4_SdfCollisionCUDA::MESH;
    auto emit = [&](int triangle) {
        const int slot = atomicAdd(outCount, 1);
        if (slot < capacity)
            out[slot] = b4_cuMakeInt4(ia, ib, triangle, 0);
    };
    if (!meshA && !meshB) {
        emit(-1);
        return;
    }
    if (meshA && meshB)
        return;
    const Shape &mesh = meshA ? sa : sb;
    const Body &body = bodies[meshA ? ia : ib];
    const int other = meshA ? ib : ia;
    const b4_cuMidphaseTransform x =
        b4_cuMidphaseRelative(body.m_pos, body.m_quat, b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f),
                               b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f));
    V centre, half;
    b4_cuMidphaseBoxIntoA(x, aabbs[2 * other], aabbs[2 * other + 1], &centre, &half);
    half += v(mesh.p[0], mesh.p[0], mesh.p[0]);
    const BvhBounds bounds{mesh.lo, mesh.hi, mesh.spacing};
    b4_cuMidphaseQuery(mesh.nodes, bounds, 0, centre, half, false, [&](int triangle, int) { emit(triangle); });
}
// A MESH's triangle as a shape (MESH_TRIANGLE) for one mesh pair's search.
__device__ Shape meshTriangle(const Shape &mesh, int triangle) {
    Shape s{};
    s.kind = MESH_TRIANGLE;
    const float r = mesh.p[0];
    V lo = mesh.corners[3 * triangle], hi = lo;
    for (int k = 0; k < 3; ++k) {
        const V c = mesh.corners[3 * triangle + k];
        s.p[3 * k] = c.x;
        s.p[3 * k + 1] = c.y;
        s.p[3 * k + 2] = c.z;
        lo = min(lo, c);
        hi = max(hi, c);
    }
    s.spacing = v(r, r, r);
    s.lo = lo - v(r, r, r);   // (only the gradient's finite-difference step)
    s.hi = hi + v(r, r, r);
    return s;
}
template <int G, int CP, bool MESH>
__global__ void collideKernel(int np, const int* pairCount, const b4_cuInt4 *pairs, const Body *bodies, const V *aabbs,
                              const int *mapping, const Shape *shapes, b4_SdfSettings settings,
                              const CacheT<CP> *previous, CacheT<CP> *next, unsigned cacheMask, unsigned frame,
                              Contact *contacts, int *count, const float *marginGpu) {
    if (marginGpu) // (the margin a step computed on the device: setMarginGpu)
        settings.margin = *marginGpu;
    using Cache = CacheT<CP>;
    __shared__ Point points[COLLIDE_BLOCK];
    __shared__ V origins[COLLIDE_BLOCK];
    cg::thread_block_tile<G> tile = cg::tiled_partition<G>(cg::this_thread_block());
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) / G, lane = tile.thread_rank();
    if (idx >= np || (pairCount && idx >= *pairCount))
        return;
    Point *found = points + threadIdx.x - lane; // the pair's points
    V *starts = origins + threadIdx.x - lane;   // and its seeds' starts in a round
    int ia = pairs[idx].x, ib = pairs[idx].y;
    if (ia > ib) {
        int tmp = ia;
        ia = ib;
        ib = tmp;
    }
    const Body &a = bodies[ia];
    const Body &b = bodies[ib];
    if ((a.m_invMass == 0 && b.m_invMass == 0) || mapping[ia] < 0 || mapping[ib] < 0)
        return;
    // A mesh pair (expandMeshPairsKernel) searches one of its triangles, a shape of its own (MESH_TRIANGLE), whose box
    // bounds the search; the cache and the contacts tell the pair's triangles apart.
    const int tri = MESH ? pairs[idx].z : -1;
    Shape triangle;
    const bool meshA = MESH && tri >= 0 && shapes[mapping[ia]].kind == b4_SdfCollisionCUDA::MESH;
    const bool meshB = MESH && tri >= 0 && !meshA;
    if (MESH && tri >= 0)
        triangle = meshTriangle(shapes[mapping[meshA ? ia : ib]], tri);
    const Shape &sa = meshA ? triangle : shapes[mapping[ia]];
    const Shape &sb = meshB ? triangle : shapes[mapping[ib]];
    V lo = max(aabbs[2 * ia], aabbs[2 * ib]), hi = min(aabbs[2 * ia + 1], aabbs[2 * ib + 1]);
    if (MESH && tri >= 0) {
        const Body &mb = meshA ? a : b;
        V tlo = v(INFINITY, INFINITY, INFINITY), thi = -tlo, r = v(triangle.spacing.x, triangle.spacing.x,
                                                                      triangle.spacing.x) + v(settings.margin, settings.margin, settings.margin);
        for (int k = 0; k < 3; ++k) {
            const V c = b4_cuQuatRotate(mb.m_quat, v(triangle.p[3 * k], triangle.p[3 * k + 1], triangle.p[3 * k + 2])) +
                        mb.m_pos;
            tlo = min(tlo, c);
            thi = max(thi, c);
        }
        // (the other body's box and the triangle's, grown by its radius: not the mesh body's, which has no skin)
        const int other = meshA ? ib : ia;
        lo = max(aabbs[2 * other], tlo - r);
        hi = min(aabbs[2 * other + 1], thi + r);
    }
    lo.w = hi.w = 0;
    if (lo.x > hi.x || lo.y > hi.y || lo.z > hi.z)
        return;
    // (a compound of one child: a shape placed in its body's frame)
    auto leaf = [](const Shape &s) -> const Shape & {
        return s.kind == b4_SdfCollisionCUDA::COMPOUND && s.numChildren == 1 ? s.children[0].shape : s;
    };
    bool nutA = leaf(sa).kind == b4_SdfCollisionCUDA::NUT && leaf(sb).kind == b4_SdfCollisionCUDA::BOLT,
         nutB = leaf(sb).kind == b4_SdfCollisionCUDA::NUT && leaf(sa).kind == b4_SdfCollisionCUDA::BOLT;
    if (settings.threadContacts && (nutA || nutB)) {
        if (lane >= settings.seeds)
            return;
        const Shape &ns = nutA ? sa : sb;
        bool child = ns.kind == b4_SdfCollisionCUDA::COMPOUND;
        V x = v(), g;
        float d = threadPoint(leaf(ns), child ? ns.children[0].position : v(),
                              child ? ns.children[0].orientation : b4_cuMakeFloat4(0, 0, 0, 1), nutA ? sb : sa, nutA ? a : b,
                              nutA ? b : a, lane, settings.seeds / 4, &x);
        if (!(d < settings.margin))
            return;
        worldField(nutA ? sb : sa, nutA ? b : a, x, &g);
        V ub = unit(g), normal = nutA ? -ub : ub, pointB = nutA ? x - ub * d : x; // (normal: from A to B)
        if (!isfinite(normal.x))
            return;
        int out = atomicAdd(count, 1);
        Contact contact{};
        V pb = pointB - normal * (.5f * settings.contactOffset);
        pb.w = d - settings.contactOffset;
        contact.m_worldPosB[0] = pb;
        contact.m_worldNormalOnB = -normal;
        contact.m_worldNormalOnB.w = 1;
        contact.m_bodyAPtrAndSignBit = a.m_invMass == 0 ? -ia : ia;
        contact.m_bodyBPtrAndSignBit = b.m_invMass == 0 ? -ib : ib;
        contact.m_childIndexA = lane;
        contact.m_childIndexB = MESH ? tri : -1;
        contact.m_frictionCoeffCmp =
            (unsigned short)(fminf(1.f, fmaxf(a.m_frictionCoeff * b.m_frictionCoeff, 0.f)) * 65535.f);
        contact.m_restituitionCoeffCmp =
            (unsigned short)(fminf(1.f, fmaxf(a.m_restituitionCoeff, b.m_restituitionCoeff)) * 65535.f);
        contacts[out] = contact;
        return;
    }
    if (settings.capsuleContacts && (leaf(sa).kind == b4_SdfCollisionCUDA::CAPSULE ||
                                     leaf(sb).kind == b4_SdfCollisionCUDA::CAPSULE)) {
        if (lane == 0) {
            bool capsuleA = leaf(sa).kind == b4_SdfCollisionCUDA::CAPSULE;
            capsuleContacts(capsuleA ? sa : sb, capsuleA ? a : b, capsuleA ? sb : sa, capsuleA ? b : a, capsuleA, ia,
                            ib, settings, contacts, count, MESH ? tri : -1);
        }
        return;
    }
    if (settings.sphereContacts && (leaf(sa).kind == b4_SdfCollisionCUDA::SPHERE ||
                                    leaf(sb).kind == b4_SdfCollisionCUDA::SPHERE)) {
        if (lane == 0) {
            bool sphereA = leaf(sa).kind == b4_SdfCollisionCUDA::SPHERE;
            sphereContact(sphereA ? sa : sb, sphereA ? a : b, sphereA ? sb : sa, sphereA ? b : a, sphereA, ia, ib,
                          settings, contacts, count, MESH ? tri : -1);
        }
        return;
    }
    unsigned long long key = ((unsigned long long)(ia + 1) << 32) | (unsigned)(ib + 1);
    unsigned slot = hash(ia * 73856093u ^ ib * 19349663u) & cacheMask;
    if (MESH && tri >= 0) {   // (a mesh pair's triangle: a cache entry of its own)
        const unsigned long long t = (unsigned long long)(tri + 1) * 0x9e3779b97f4a7c15ull;
        key ^= t ^ (t >> 29);
        slot = hash(ia * 73856093u ^ ib * 19349663u ^ (unsigned)(tri + 1) * 83492791u) & cacheMask;
    }
    const Cache *cache = nullptr;
    for (int probe = 0; probe < CACHE_PROBES; ++probe) {
        const Cache *entry = previous + ((slot + probe) & cacheMask);
        if (entry->key == key) { cache = entry; break; }
        if (entry->key == 0) break;
    }
    int foundCount = 0;
    unsigned pairHash = hash(ia * 73856093u ^ ib * 19349663u ^ frame * 83492791u);
    int cached = cache ? min(cache->count, settings.seeds) : 0;
    // The reference skips exploration for a fully supported convex pair.
    // Keep exploration for grids and nonconvex shapes, where new regions matter.
    auto convex = [](int kind) {
        return kind != b4_SdfCollisionCUDA::TORUS && kind != b4_SdfCollisionCUDA::GRID &&
               kind != b4_SdfCollisionCUDA::COMPOUND;
    };
    bool fullConvexCache = cached == settings.contacts && convex(sa.kind) && convex(sb.kind);
    for (int i = 0; i < cached; ++i) fullConvexCache &= cache->point[i].active;
    int seedCount = fullConvexCache ? cached : settings.seeds;
    for (int round = 0; round < 2; ++round) {
        int first = round ? cached : 0, last = round ? seedCount : cached, seed = first + lane;
        if (first == last)
            continue;
        bool fromCache = !round, keep = seed < last;
        V start = v(), previousNormal = v();
        if (keep) {
            if (fromCache) {
                const CachePoint &p = cache->point[seed];
                V xa = b4_cuQuatRotate(a.m_quat, p.localA) + a.m_pos,
                  xb = b4_cuQuatRotate(b.m_quat, p.localB) + b.m_pos;
                start = a.m_invMass == 0 ? xb : (b.m_invMass == 0 ? xa : (xa + xb) * .5f);
                previousNormal = p.normal;
            } else {
                unsigned sequence = ((frame * settings.seeds + seed) & 0x3fffffffu) + 1u,
                         rng = hash(pairHash ^ seed * 0x85ebca6bu);
                start = settings.stochasticSampling ? sample(sa, sb, a, b, lo, hi, rng)
                                                   : sampleFixed(sa, sb, a, b, lo, hi, sequence);
            }
            starts[lane] = start;
        }
        tile.sync();
        Point point{};
        if (keep) {
            int feature =
                fromCache ? cache->point[seed].feature : (int)((frame * MAX_SEEDS + seed) & 0x3fffffffu);
            Objective g{sa, sb, a, b, found, foundCount, starts, lane, settings};
            V x = optimize(g, start, lo, hi, fromCache), ga, gb;
            for (int j = 0; j < foundCount; ++j)
                keep &= !(len(x - found[j].x) < settings.tolerance);
            float da = worldField(sa, a, x, &ga), db = worldField(sb, b, x, &gb);
            V na = unit(ga), nb = -unit(gb), normal = da < db ? na : nb;
            if (fromCache)
                normal = b4_cuDot3F4(na, previousNormal) > b4_cuDot3F4(nb, previousNormal) ? na : nb;
            // Overlapping: da + db, the overlap's thickness of exact distance fields anywhere in it; or (shallowOverlap)
            // twice the shallower depth, which is that where the search converged (da = db) and never deeper - for
            // fields that are not distances deep inside (grids of thin walls), whose sum at a point deep in one body and
            // barely in the other was a penetration of the deep one's depth.
            float separation = settings.shallowOverlap ? 2.f * fmaxf(da, db) : da + db;
            // (projections along unit gradients: a grid's gradient can be much shorter than 1 near its medial axes, and
            // dividing by its square put points millimetres from both surfaces)
            V ua = unit(ga), ub = unit(gb);
            if (da > 0 || db > 0) {
                V gap = ua * da - ub * db;
                separation = len(gap);
                if (da > 0 && db > 0 && separation > 1e-6f &&
                    !(fromCache && b4_cuDot3F4(gap, previousNormal) < 0))
                    normal = gap / separation;
            }
            V pb = x - ub * db;
            point = {x,          normal, pb,
                     separation, .5f * (da + db + sqrtf((da - db) * (da - db) + settings.epsilon)),
                     fromCache,  feature};
        }
        // a duplicate of a point kept by an earlier seed of the round
        for (int j = 0; j + 1 < last - first; ++j) {
            bool earlier = tile.shfl((int)keep, j);
            V other = v(tile.shfl(point.x.x, j), tile.shfl(point.x.y, j), tile.shfl(point.x.z, j));
            if (earlier && lane > j && len(point.x - other) < settings.tolerance)
                keep = false;
        }
        unsigned kept = tile.ballot(keep);
        if (keep)
            found[foundCount + __popc(kept & ((1u << lane) - 1))] = point;
        foundCount += __popc(kept);
        tile.sync();
    }
    // Rank exploration candidates before publishing contacts. Only the retained
    // manifold reaches the solver, so an unretained random seed cannot create a
    // one-step impulse with a new feature ID on every frame.
    float rank = INFINITY;
    if (lane < foundCount) {
        rank = found[lane].softmax + (found[lane].cached ? 0.f : settings.cacheReplacementThreshold);
        for (int j = 0; j < foundCount; ++j)
            rank -= settings.alpha * len(found[lane].x - found[j].x);
        if (isnan(rank))
            rank = INFINITY;
    }
    int order = 0; // the point's place by rank (ties by index)
    for (int j = 0; j < foundCount; ++j) {
        float other = tile.shfl(rank, j);
        order += other < rank || (other == rank && j < lane);
    }
    int retained = min(foundCount, settings.contacts);
    // Hash collisions only drop warm-start information; they never drop contacts.
    int entry = -1;
    if (lane == 0)
        for (int probe = 0; probe < CACHE_PROBES; ++probe)
            if (atomicCAS(&next[(slot + probe) & cacheMask].key, 0ull, key) == 0ull) {
                entry = (slot + probe) & cacheMask;
                break;
            }
    entry = tile.shfl(entry, 0);
    Cache *destination = entry < 0 ? nullptr : next + entry;
    if (destination && lane == 0)
        destination->count = retained;
    bool emit = lane < foundCount && order < retained; // published if within the margin and finite
    if (emit) {
        const Point &p = found[lane];
        if (destination)
            destination->point[order] = {b4_cuQuatInvRotate(a.m_quat, p.x - a.m_pos),
                                         b4_cuQuatInvRotate(b.m_quat, p.x - b.m_pos), p.normal, p.feature,
                                         p.separation < settings.margin};
        emit = p.separation < settings.margin && isfinite(p.separation) && isfinite(p.normal.x);
    }
    // a point as the solver reads it: on B, offset by half the skin, w = the separation less the skin
    auto solverPoint = [&](const Point &p) {
        V pb = p.pointB - p.normal * (.5f * settings.contactOffset);
        pb.w = p.separation - settings.contactOffset;
        return pb;
    };
    // a contact of this pair with `normal` (from A to B), no points yet
    auto pairContact = [&](V normal) {
        Contact contact{};
        contact.m_worldNormalOnB = -normal;
        contact.m_bodyAPtrAndSignBit = a.m_invMass == 0 ? -ia : ia;
        contact.m_bodyBPtrAndSignBit = b.m_invMass == 0 ? -ib : ib;
        contact.m_childIndexB = MESH ? tri : -1;
        contact.m_frictionCoeffCmp =
            (unsigned short)(fminf(1.f, fmaxf(a.m_frictionCoeff * b.m_frictionCoeff, 0.f)) * 65535.f);
        contact.m_restituitionCoeffCmp =
            (unsigned short)(fminf(1.f, fmaxf(a.m_restituitionCoeff, b.m_restituitionCoeff)) * 65535.f);
        return contact;
    };
    if (!(settings.packAngle > 0.f)) { // every point a one-point contact
        if (emit) {
            const Point &p = found[lane];
            int out = atomicAdd(count, 1);
            Contact contact = pairContact(p.normal);
            contact.m_worldPosB[0] = solverPoint(p);
            b4_cuContact4Data_setNumPoints(&contact, 1);
            contact.m_childIndexA = p.feature;
            contacts[out] = contact;
        }
        return;
    }
    // pack_contacts: the published points, in the order of their feature IDs, each into the first manifold whose first
    // point's normal is within the angle of its own and that has room (four points), else into a new one. A manifold
    // has its first point's normal, each point its own depth, and its first (smallest) feature ID as its key.
    // Feature order, not rank, keeps the manifolds' membership and keys from one step to the next: the solver
    // recycles and warm starts a pair's manifolds by key, and ranks swap with the slightest change in depth, which
    // shuffled points between manifolds (resting plates crept ~0.04 mm/s). Cached points keep their IDs and new ones
    // get larger IDs, so the first manifolds hold the oldest points and a newcomer joins the last. One lane packs:
    // a pair has at most 32 points.
    int lanes[CACHE_POINTS], published = 0; // the lanes of the published points, by feature ID
    for (int j = 0; j < foundCount; ++j)
        if (tile.shfl((int)emit, j) && lane == 0) {
            int feature = found[j].feature, at = published++;
            for (; at > 0 && found[lanes[at - 1]].feature > feature; --at)
                lanes[at] = lanes[at - 1];
            lanes[at] = j;
        }
    if (lane != 0 || !published)
        return;
    float cosAngle = cosf(settings.packAngle * (3.14159265f / 180.f));
    int manifoldOf[CACHE_POINTS], first[CACHE_POINTS], size[CACHE_POINTS], manifolds = 0;
    for (int i = 0; i < published; ++i) {
        const Point &p = found[lanes[i]];
        int k = 0;
        while (k < manifolds && !(size[k] < 4 && b4_cuDot3F4(p.normal, found[first[k]].normal) >= cosAngle))
            ++k;
        if (k == manifolds) {
            first[k] = lanes[i];
            size[k] = 0;
            ++manifolds;
        }
        manifoldOf[i] = k;
        ++size[k];
    }
    int out = atomicAdd(count, manifolds);
    for (int k = 0; k < manifolds; ++k) {
        const Point &head = found[first[k]];
        Contact contact = pairContact(head.normal);
        int n = 0;
        for (int i = 0; i < published; ++i)
            if (manifoldOf[i] == k)
                contact.m_worldPosB[n++] = solverPoint(found[lanes[i]]);
        b4_cuContact4Data_setNumPoints(&contact, n);
        contact.m_childIndexA = head.feature;
        contacts[out + k] = contact;
    }
}
__global__ void evaluateKernel(Shape shape, int n, const float *xyz, float *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    V grad;
    float d = field(shape, v(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]), &grad);
    result[4 * i] = d;
    result[4 * i + 1] = grad.x;
    result[4 * i + 2] = grad.y;
    result[4 * i + 3] = grad.z;
}
} // namespace
struct b4_SdfCollisionCUDA::Impl {
    int device, maxBodies, maxPairs;
    unsigned cacheSize = 1, frame = 0;
    b4_Array<Shape> shapes;
    b4_Array<b4_Array<float>> hostSeeds; // per shape, for compounds
    b4_Array<int> mapping;
    b4_Array<void *> allocations;
    Shape *gpuShapes = nullptr;
    int *gpuMapping = nullptr;
    Contact *contacts = nullptr;
    int *count = nullptr;
    const float *marginGpu = nullptr; // setMarginGpu's (nullptr: settings.margin)
    unsigned char *cache[2] = {nullptr, nullptr}; // CacheT<cachePoints> entries, cacheSize of them
    int cachePoints = SMALL_CACHE_POINTS;
    size_t cacheBytes() const {
        return cacheSize * (cachePoints > SMALL_CACHE_POINTS ? sizeof(CacheT<CACHE_POINTS>) : sizeof(CacheT<SMALL_CACHE_POINTS>));
    }
    void allocCache() {
        alloc(cache[0], cacheBytes());
        alloc(cache[1], cacheBytes());
        check(cudaMemset(cache[0], 0, cacheBytes()));
        check(cudaMemset(cache[1], 0, cacheBytes()));
    }
    // The layout follows the contacts setting; changing it drops the warm-start data.
    void setCachePoints(int contacts) {
        int wanted = contacts > SMALL_CACHE_POINTS ? CACHE_POINTS : SMALL_CACHE_POINTS;
        if (wanted == cachePoints)
            return;
        DeviceScope scope(device);
        cudaDeviceSynchronize();
        cudaFree(cache[0]);
        cudaFree(cache[1]);
        cachePoints = wanted;
        allocCache();
    }
    size_t contactCapacity = 0;
    bool dirty = true;
    int numTriangles = 0;
    const void *triangleBodies = nullptr;
    int numMeshes = 0;
    b4_cuInt4 *meshPairs = nullptr;   // (max_pairs: a mesh world's pairs, one per candidate triangle)
    int *meshPairCount = nullptr;
    // The TRIANGLE shapes read their corners from this bodies buffer (the one the collider is run with).
    void bindBodies(const void *bodies) {
        if (!numTriangles || bodies == triangleBodies)
            return;
        for (Shape &s : shapes)
            if (s.kind == b4_SdfCollisionCUDA::TRIANGLE)
                s.bodies = static_cast<const Body *>(bodies);
        triangleBodies = bodies;
        dirty = true;
    }
    b4_SdfSettings settings;
    Impl(int nb, int np, int dev) : device(dev), maxBodies(nb), maxPairs(np), mapping(nb, -1) {
        DeviceScope scope(device);
        while (cacheSize < (unsigned)np * 2)
            cacheSize <<= 1;
        alloc(gpuMapping, nb);
        alloc(count, 1);
        allocCache();
    }
    ~Impl() {
        DeviceScope scope(device);
        cudaDeviceSynchronize();
        for (void *p : allocations)
            cudaFree(p);
        cudaFree(gpuShapes);
        cudaFree(gpuMapping);
        cudaFree(contacts);
        cudaFree(count);
        cudaFree(cache[0]);
        cudaFree(cache[1]);
        cudaFree(meshPairs);
        cudaFree(meshPairCount);
    }
    void upload() {
        if (!dirty)
            return;
        cudaFree(gpuShapes);
        alloc(gpuShapes, shapes.size());
        check(cudaMemcpy(gpuShapes, shapes.data(), shapes.size() * sizeof(Shape), cudaMemcpyHostToDevice));
        check(cudaMemcpy(gpuMapping, mapping.data(), mapping.size() * sizeof(int), cudaMemcpyHostToDevice));
        dirty = false;
    }
    bool seeds(Shape &shape, b4_Span<const float> seeds) {
        if (seeds.size() % 3) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Seeds must contain XYZ triples");
            return false;
        }
        for (float f : seeds)
            if (!std::isfinite(f)) {
                b4_ReportError(B4_ERR_INVALID_ARG, "Seeds must be finite");
                return false;
            }
        shape.numSeeds = (int)(seeds.size() / 3);
        shape.seeds = nullptr;
        b4_Array<float> copy;
        copy.reserve(seeds.size());
        for (float f : seeds)
            copy.push_back(f);
        hostSeeds.push_back(static_cast<b4_Array<float>&&>(copy));
        if (seeds.empty())
            return true;
        b4_Array<V> vertices((size_t)shape.numSeeds);
        for (int i = 0; i < shape.numSeeds; ++i)
            vertices[(size_t)i] = {seeds[3 * (size_t)i], seeds[3 * (size_t)i + 1], seeds[3 * (size_t)i + 2], 0};
        V *p = nullptr;
        alloc(p, vertices.size());
        allocations.push_back(p);
        check(cudaMemcpy(p, vertices.data(), vertices.size() * sizeof(V), cudaMemcpyHostToDevice));
        shape.seeds = p;
        return true;
    }
};
b4_SdfCollisionCUDA::b4_SdfCollisionCUDA(int nb, int np, int device) : m(nullptr) {
    if (nb < 1 || np < 1 || np > (1 << 25)) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Positive body/pair capacities required");
        return;
    }
    if (device < 0)
        check(cudaGetDevice(&device));
    m = new Impl(nb, np, device);
}
b4_SdfCollisionCUDA::~b4_SdfCollisionCUDA() { delete m; }
int b4_SdfCollisionCUDA::addShape(Kind kind, b4_Span<const float> p, b4_Span<const float> bounds,
                                   b4_Span<const float> seeds) {
    static const int counts[] = {1, 3, 2, 2, 2, 4, 0, 0, 9, 9};
    if (!m || kind < SPHERE || kind > NUT || kind == GRID || kind == COMPOUND || (int)p.size() != counts[kind] ||
        bounds.size() != 6) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Invalid SDF shape parameters or bounds");
        return -1;
    }
    for (float f : p)
        if (!std::isfinite(f)) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Shape parameters must be finite");
            return -1;
        }
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(bounds[i]) || !std::isfinite(bounds[i + 3]) || bounds[i] >= bounds[i + 3]) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Bounds must be finite and nonempty");
            return -1;
        }
    if (kind != PLANE && kind != BOLT && kind != NUT)
        for (float f : p)
            if (f <= 0) {
                b4_ReportError(B4_ERR_INVALID_ARG, "Shape dimensions must be positive");
                return -1;
            }
    if (kind == PLANE && fabsf(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - 1.f) > 1e-4f) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Plane normal must have unit length");
        return -1;
    }
    DeviceScope scope(m->device);
    Shape s{};
    s.kind = kind;
    for (size_t i = 0; i < p.size(); ++i)
        s.p[i] = p[i];
    s.lo = {bounds[0], bounds[1], bounds[2], 0};
    s.hi = {bounds[3], bounds[4], bounds[5], 0};
    if (!m->seeds(s, seeds))
        return -1;
    m->shapes.push_back(s);
    m->dirty = true;
    return (int)m->shapes.size() - 1;
}
int b4_SdfCollisionCUDA::addGrid(const float *values, const int dims[3], const float origin[3],
                                  const float spacing[3], b4_Span<const float> seeds) {
    if (!m) {
        b4_ReportError(B4_ERR_INVALID_ARG, "SDF collider not initialized");
        return -1;
    }
    DeviceScope scope(m->device);
    Shape s{};
    s.kind = GRID;
    size_t count = 1;
    for (int i = 0; i < 3; ++i) {
        if (dims[i] < 2 || !std::isfinite(spacing[i]) || spacing[i] <= 0 || !std::isfinite(origin[i])) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Grid requires dimensions >=2, finite origin and positive spacing");
            return -1;
        }
        count *= (size_t)dims[i];
    }
    if (count > (size_t)std::numeric_limits<int>::max()) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Grid too large");
        return -1;
    }
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(values[i])) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Grid values must be finite");
            return -1;
        }
    s.nx = dims[0];
    s.ny = dims[1];
    s.nz = dims[2];
    s.origin = s.lo = {origin[0], origin[1], origin[2], 0};
    s.spacing = {spacing[0], spacing[1], spacing[2], 0};
    s.hi = {origin[0] + (dims[0] - 1) * spacing[0], origin[1] + (dims[1] - 1) * spacing[1],
            origin[2] + (dims[2] - 1) * spacing[2], 0};
    float *data = nullptr;
    alloc(data, count);
    m->allocations.push_back(data);
    check(cudaMemcpy(data, values, count * sizeof(float), cudaMemcpyHostToDevice));
    s.grid = data;
    if (!m->seeds(s, seeds))
        return -1;
    m->shapes.push_back(s);
    m->dirty = true;
    return (int)m->shapes.size() - 1;
}
namespace {
// q (XYZW) applied to v, on the host.
void rotate(const float *q, const float *v, float *out) {
    const float t[3] = {2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]),
                        2 * (q[0] * v[1] - q[1] * v[0])};
    out[0] = v[0] + q[3] * t[0] + q[1] * t[2] - q[2] * t[1];
    out[1] = v[1] + q[3] * t[1] + q[2] * t[0] - q[0] * t[2];
    out[2] = v[2] + q[3] * t[2] + q[0] * t[1] - q[1] * t[0];
}
} // namespace
int b4_SdfCollisionCUDA::addCompound(b4_Span<const int> children, b4_Span<const float> poses) {
    if (!m || children.empty() || poses.size() != 7 * children.size()) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Compound needs one or more children, each with a 7-float pose");
        return -1;
    }
    for (float f : poses)
        if (!std::isfinite(f)) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Compound child poses must be finite");
            return -1;
        }
    DeviceScope scope(m->device);
    b4_Array<Child> list(children.size());
    b4_Array<float> seeds;
    float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < children.size(); ++i) {
        int index = children[i];
        if (index < 0 || index >= (int)m->shapes.size()) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Invalid compound child shape index");
            return -1;
        }
        const Shape &child = m->shapes[(size_t)index];
        if (child.kind == TRIANGLE || child.kind == MESH) {
            b4_ReportError(B4_ERR_INVALID_ARG, "A triangle or a mesh cannot be a compound's child");
            return -1;
        }
        if (child.kind == COMPOUND) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Compound children cannot be compounds");
            return -1;
        }
        const float *position = &poses[7 * i];
        float q[4] = {poses[7 * i + 3], poses[7 * i + 4], poses[7 * i + 5], poses[7 * i + 6]};
        float norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        if (norm < 1e-6f) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Compound child orientation must be a nonzero quaternion");
            return -1;
        }
        for (float &f : q)
            f /= norm;
        list[i] = {child, {position[0], position[1], position[2], 0}, {q[0], q[1], q[2], q[3]}};
        for (int corner = 0; corner < 8; ++corner) {
            const float local[3] = {corner & 1 ? child.hi.x : child.lo.x, corner & 2 ? child.hi.y : child.lo.y,
                                    corner & 4 ? child.hi.z : child.lo.z};
            float world[3];
            rotate(q, local, world);
            for (int a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], world[a] + position[a]);
                hi[a] = std::max(hi[a], world[a] + position[a]);
            }
        }
        const b4_Array<float> &childSeeds = m->hostSeeds[(size_t)index];
        for (size_t k = 0; k + 2 < childSeeds.size(); k += 3) {
            float world[3];
            rotate(q, &childSeeds[k], world);
            for (int a = 0; a < 3; ++a)
                seeds.push_back(world[a] + position[a]);
        }
    }
    Shape s{};
    s.kind = COMPOUND;
    s.lo = {lo[0], lo[1], lo[2], 0};
    s.hi = {hi[0], hi[1], hi[2], 0};
    Child *data = nullptr;
    alloc(data, list.size());
    m->allocations.push_back(data);
    check(cudaMemcpy(data, list.data(), list.size() * sizeof(Child), cudaMemcpyHostToDevice));
    s.children = data;
    s.numChildren = (int)list.size();
    if (!m->seeds(s, seeds.span()))
        return -1;
    m->shapes.push_back(s);
    m->dirty = true;
    return (int)m->shapes.size() - 1;
}
int b4_SdfCollisionCUDA::addMesh(const float *triangles, int numTriangles, const void *bvhNodes, int numNodes,
                                  const float aabbMin[3], const float aabbMax[3], const float quantization[3],
                                  float radius) {
    if (!m || numTriangles < 1 || numNodes < 1 || !triangles || !bvhNodes || !std::isfinite(radius) || radius <= 0) {
        b4_ReportError(B4_ERR_INVALID_ARG, "addMesh needs triangles, their BVH's nodes and a finite radius > 0");
        return -1;
    }
    for (int i = 0; i < 9 * numTriangles; ++i)
        if (!std::isfinite(triangles[i])) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Mesh corners must be finite");
            return -1;
        }
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(aabbMin[i]) || !std::isfinite(aabbMax[i]) || !(quantization[i] > 0) || aabbMin[i] > aabbMax[i]) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Invalid mesh BVH bounds or quantization");
            return -1;
        }
    DeviceScope scope(m->device);
    b4_Array<V> corners(3 * (size_t)numTriangles);
    for (size_t i = 0; i < corners.size(); ++i)
        corners[i] = {triangles[3 * i], triangles[3 * i + 1], triangles[3 * i + 2], 0};
    V *gpuCorners = nullptr;
    BvhNode *gpuNodes = nullptr;
    alloc(gpuCorners, corners.size());
    m->allocations.push_back(gpuCorners);
    alloc(gpuNodes, (size_t)numNodes);
    m->allocations.push_back(gpuNodes);
    check(cudaMemcpy(gpuCorners, corners.data(), corners.size() * sizeof(V), cudaMemcpyHostToDevice));
    check(cudaMemcpy(gpuNodes, bvhNodes, (size_t)numNodes * sizeof(BvhNode), cudaMemcpyHostToDevice));
    if (!m->meshPairs) {
        alloc(m->meshPairs, (size_t)m->maxPairs);
        alloc(m->meshPairCount, 1);
    }
    Shape s{};
    s.kind = MESH;
    s.nx = numTriangles;
    s.ny = numNodes;
    s.p[0] = radius;
    s.lo = {aabbMin[0], aabbMin[1], aabbMin[2], 0};
    s.hi = {aabbMax[0], aabbMax[1], aabbMax[2], 0};
    s.spacing = {quantization[0], quantization[1], quantization[2], 0};
    s.corners = gpuCorners;
    s.nodes = gpuNodes;
    s.body = -1;
    m->shapes.push_back(s);
    m->hostSeeds.emplace_back();
    ++m->numMeshes;
    m->dirty = true;
    return (int)m->shapes.size() - 1;
}
int b4_SdfCollisionCUDA::addTriangles(const int *vertexBodies, int count, float radius) {
    if (!m || count < 1 || !vertexBodies || !std::isfinite(radius) || radius < 0) {
        b4_ReportError(B4_ERR_INVALID_ARG, "addTriangles needs one or more triangles and a finite radius >= 0");
        return -1;
    }
    for (int i = 0; i < 3 * count; ++i)
        if (vertexBodies[i] < 0 || vertexBodies[i] >= m->maxBodies) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Invalid triangle corner body");
            return -1;
        }
    const int first = (int)m->shapes.size();
    for (int i = 0; i < count; ++i) {
        Shape s{};
        s.kind = TRIANGLE;
        s.nx = vertexBodies[3 * i];
        s.ny = vertexBodies[3 * i + 1];
        s.nz = vertexBodies[3 * i + 2];
        s.p[0] = radius;
        const float extent = radius + .5f;
        s.lo = {-extent, -extent, -extent, 0};
        s.hi = {extent, extent, extent, 0};
        s.body = -1;
        s.bodies = static_cast<const Body *>(m->triangleBodies);
        m->shapes.push_back(s);
        m->hostSeeds.emplace_back();
    }
    m->numTriangles += count;
    m->dirty = true;
    return first;
}
void b4_SdfCollisionCUDA::setBodyShape(int body, int shape) {
    if (!m || body < 0 || body >= m->maxBodies || shape < 0 || shape >= (int)m->shapes.size()) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Invalid body or shape index");
        return;
    }
    Shape &next = m->shapes[(size_t)shape];
    if (next.kind == TRIANGLE && next.body >= 0 && next.body != body) {
        b4_ReportError(B4_ERR_INVALID_ARG, "A triangle shape belongs to one body");
        return;
    }
    if (m->mapping[(size_t)body] >= 0 && m->shapes[(size_t)m->mapping[(size_t)body]].kind == TRIANGLE)
        m->shapes[(size_t)m->mapping[(size_t)body]].body = -1;
    if (next.kind == TRIANGLE)
        next.body = body;
    if (m->mapping[(size_t)body] >= 0 && m->mapping[(size_t)body] != shape)
        clearCache();
    m->mapping[(size_t)body] = shape;
    m->dirty = true;
}
void b4_SdfCollisionCUDA::setSettings(const b4_SdfSettings &s) {
    if (!m)
        return;
    if (s.lanesPerPair < 0 || s.lanesPerPair > 32 || (s.lanesPerPair && (s.lanesPerPair & (s.lanesPerPair - 1)))) {
        b4_ReportError(B4_ERR_INVALID_ARG, "lanes_per_pair must be 0 or a power of two <=32");
        return;
    }
    if (s.iterations < 1 || s.iterations > 10000 || s.seeds < 1 || s.seeds > MAX_SEEDS || s.contacts < 1 ||
        s.contacts > CACHE_POINTS ||
        !std::isfinite(s.tolerance) || s.tolerance <= 0 || !std::isfinite(s.epsilon) || s.epsilon < 0 ||
        !std::isfinite(s.alpha) || s.alpha < 0 || !std::isfinite(s.margin) || s.margin < 0 ||
        !std::isfinite(s.contactOffset) || s.contactOffset < 0 || s.contactOffset > s.margin ||
        !std::isfinite(s.cacheReplacementThreshold) || s.cacheReplacementThreshold < 0 ||
        (s.threadContacts && s.seeds < 4)) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Invalid SDF settings (seeds and contacts must be 1..32)");
        return;
    }
    if (!std::isfinite(s.packAngle) || s.packAngle < 0 || s.packAngle > 90) {
        b4_ReportError(B4_ERR_INVALID_ARG, "pack_contacts must be an angle from 0 to 90 degrees");
        return;
    }
    if (s.contactOffset != m->settings.contactOffset ||
        s.stochasticSampling != m->settings.stochasticSampling)
        clearCache();
    m->setCachePoints(s.contacts);
    m->settings = s;
}
b4_SdfSettings b4_SdfCollisionCUDA::settings() const { return m->settings; }
void b4_SdfCollisionCUDA::updateAabbs(int n, const void *bodies, void *aabbs, cudaStream_t stream, bool subset) {
    if (!m || n < 0 || n > m->maxBodies) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Body capacity exceeded");
        return;
    }
    if (!subset)
        for (int i = 0; i < n; ++i)
            if (m->mapping[(size_t)i] < 0) {
                b4_ReportError(B4_ERR_INVALID_ARG, "Every body must have an SDF shape assigned");
                return;
            }
    DeviceScope scope(m->device);
    m->bindBodies(bodies);
    m->upload();
    if (n)
        B4_LAUNCH(aabbKernel, (n + 127) / 128, 128, 0, stream)(n, (const Body *)bodies, m->gpuMapping, m->gpuShapes,
                                                        (V *)aabbs, m->settings.margin, m->marginGpu);
    check(cudaGetLastError());
}
int b4_SdfCollisionCUDA::computeDevice(int np, const int* pairCount, const void *pairs, const void *bodies, const void *aabbs,
                                        cudaStream_t stream) {
    if (!m || np < 0 || np > m->maxPairs) {
        b4_ReportError(B4_ERR_INVALID_ARG, "SDF pair capacity exceeded; raise max_pairs");
        return 0;
    }
    DeviceScope scope(m->device);
    size_t need = (size_t)(np && m->numMeshes ? m->maxPairs : np) * m->settings.seeds;
    if (need > m->contactCapacity) {
        cudaFree(m->contacts);
        alloc(m->contacts, need);
        m->contactCapacity = need;
    }
    int current = (m->frame + 1) & 1, previous = m->frame & 1;
    check(cudaMemsetAsync(m->cache[current], 0, m->cacheBytes(), stream));
    check(cudaMemsetAsync(m->count, 0, sizeof(int), stream));
    if (np && m->numMeshes) {
        // a mesh pair becomes one pair per candidate triangle: max_pairs of them at most
        check(cudaMemsetAsync(m->meshPairCount, 0, sizeof(int), stream));
        B4_LAUNCH(expandMeshPairsKernel, (np + 127) / 128, 128, 0, stream)(
            np, pairCount, (const b4_cuInt4 *)pairs, (const Body *)bodies, (const V *)aabbs, m->gpuMapping,
            m->gpuShapes, m->meshPairs, m->meshPairCount, m->maxPairs);
    }
    if (np) {
        const bool meshes = m->numMeshes > 0;
        if (meshes) {
            np = m->maxPairs;
            pairCount = m->meshPairCount;
            pairs = m->meshPairs;
        }
        using Kernel = decltype(&collideKernel<1, SMALL_CACHE_POINTS, false>);
        Kernel smallKernels[] = {collideKernel<1, SMALL_CACHE_POINTS, false>, collideKernel<2, SMALL_CACHE_POINTS, false>,
                          collideKernel<4, SMALL_CACHE_POINTS, false>, collideKernel<8, SMALL_CACHE_POINTS, false>,
                          collideKernel<16, SMALL_CACHE_POINTS, false>, collideKernel<32, SMALL_CACHE_POINTS, false>};
        decltype(&collideKernel<1, CACHE_POINTS, false>) large[] = {
            collideKernel<1, CACHE_POINTS, false>, collideKernel<2, CACHE_POINTS, false>, collideKernel<4, CACHE_POINTS, false>,
            collideKernel<8, CACHE_POINTS, false>, collideKernel<16, CACHE_POINTS, false>, collideKernel<32, CACHE_POINTS, false>};
        Kernel smallMesh[] = {collideKernel<1, SMALL_CACHE_POINTS, true>, collideKernel<2, SMALL_CACHE_POINTS, true>,
                              collideKernel<4, SMALL_CACHE_POINTS, true>, collideKernel<8, SMALL_CACHE_POINTS, true>,
                              collideKernel<16, SMALL_CACHE_POINTS, true>, collideKernel<32, SMALL_CACHE_POINTS, true>};
        decltype(&collideKernel<1, CACHE_POINTS, true>) largeMesh[] = {
            collideKernel<1, CACHE_POINTS, true>, collideKernel<2, CACHE_POINTS, true>, collideKernel<4, CACHE_POINTS, true>,
            collideKernel<8, CACHE_POINTS, true>, collideKernel<16, CACHE_POINTS, true>, collideKernel<32, CACHE_POINTS, true>};
        int log = 0; // (lanes per pair: 2^log >= seeds)
        while ((1 << log) < std::max(m->settings.seeds, m->settings.lanesPerPair))
            ++log;
        auto launch = [&](auto collide, auto *prev, auto *next) {
            B4_LAUNCH_COOP(collide, ((np << log) + COLLIDE_BLOCK - 1) / COLLIDE_BLOCK, COLLIDE_BLOCK, 0, stream)(
                np, pairCount, (const b4_cuInt4 *)pairs, (const Body *)bodies, (const V *)aabbs, m->gpuMapping,
                m->gpuShapes, m->settings, prev, next, m->cacheSize - 1, m->frame, m->contacts, m->count, m->marginGpu);
        };
        if (m->cachePoints > SMALL_CACHE_POINTS)
            launch((meshes ? largeMesh : large)[log], (const CacheT<CACHE_POINTS> *)m->cache[previous],
                   (CacheT<CACHE_POINTS> *)m->cache[current]);
        else
            launch((meshes ? smallMesh : smallKernels)[log], (const CacheT<SMALL_CACHE_POINTS> *)m->cache[previous],
                   (CacheT<SMALL_CACHE_POINTS> *)m->cache[current]);
    }
    check(cudaGetLastError());
    ++m->frame;
    return (int)need;
}
const int* b4_SdfCollisionCUDA::contactCountGpu() const { return m->count; }
void b4_SdfCollisionCUDA::setMarginGpu(const float *margin) { m->marginGpu = margin; }
void b4_SdfCollisionCUDA::reserveContacts(int pairs) {
    const size_t need = (size_t)std::max(pairs, 0) * m->settings.seeds;
    if (need <= m->contactCapacity)
        return;
    DeviceScope scope(m->device);
    check(cudaDeviceSynchronize()); // (the old buffer may still be read by work in flight)
    cudaFree(m->contacts);
    alloc(m->contacts, need);
    m->contactCapacity = need;
}
const float *b4_SdfCollisionCUDA::marginGpu() const { return m->marginGpu; }
int b4_SdfCollisionCUDA::pairCapacity() const { return m->maxPairs; }
int b4_SdfCollisionCUDA::compute(int np, const void *pairs, const void *bodies, const void *aabbs, cudaStream_t stream) {
    computeDevice(np, nullptr, pairs, bodies, aabbs, stream);
    DeviceScope scope(m->device);
    int count = 0;
    // Wait through the configured CUDA scheduling policy before a pageable
    // copy; the driver's implicit wait inside cudaMemcpyAsync can busy-spin.
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpyAsync(&count, m->count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return count;
}
void b4_SdfCollisionCUDA::evaluate(int shape, int n, const float *xyz, float *output) {
    if (!m || shape < 0 || shape >= (int)m->shapes.size() || n < 0) {
        b4_ReportError(B4_ERR_INVALID_ARG, "Invalid shape or point count");
        return;
    }
    if (!n)
        return;
    for (size_t i = 0; i < 3 * (size_t)n; ++i)
        if (!std::isfinite(xyz[i])) {
            b4_ReportError(B4_ERR_INVALID_ARG, "Evaluation points must be finite");
            return;
        }
    DeviceScope scope(m->device);
    float *points = nullptr, *result = nullptr;
    alloc(points, 3 * (size_t)n);
    alloc(result, 4 * (size_t)n);
    if (points && result &&
        check(cudaMemcpy(points, xyz, 3 * (size_t)n * sizeof(float), cudaMemcpyHostToDevice))) {
        B4_LAUNCH(evaluateKernel, (n + 127) / 128, 128)(m->shapes[(size_t)shape], n, points, result);
        if (check(cudaGetLastError()))
            check(cudaMemcpy(output, result, 4 * (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    cudaFree(points);
    cudaFree(result);
}
void b4_SdfCollisionCUDA::clearCache() {
    DeviceScope scope(m->device);
    check(cudaMemset(m->cache[0], 0, m->cacheBytes()));
    check(cudaMemset(m->cache[1], 0, m->cacheBytes()));
}
void *b4_SdfCollisionCUDA::contacts() const { return m->contacts; }
int b4_SdfCollisionCUDA::device() const { return m->device; }
int b4_SdfCollisionCUDA::maxBodies() const { return m->maxBodies; }
