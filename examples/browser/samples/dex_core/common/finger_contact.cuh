// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// TDS slots support contacts between two different bodies. For links on the
// same hand, use a bounded normal spring with damping and apply J^T f to both
// digits. Use one deepest sphere pair per digit pair, excluding adjacent links
// within a digit. The common arm Jacobian cancels for this internal force.
#if defined(PEG_FINE_CONTACT) || defined(ROBOT_CONTACT)
D int first_joint(int f) { return f == 0 ? 7 : 8 + 4 * f; }
D int end_joint(int f, int link) {
  // Count the revolute ancestors of MC/PP/DP (thumb) or PP/MP/DP.
  if (f == 0) return link == 0 ? 9 : link == 1 ? 11 : 12;
  return first_joint(f) + 2 + link + (f == 4);
}
D V finger_jac(B b, int i, int j, V p) { return cross(joint_axis(b, j, i), p - b.pos(jlinks[j], i)); }
D V finger_speed(B b, int i, int f, int link, V p) {
  V v = {};
  for (int j = first_joint(f); j < end_joint(f, link); j++) v = v + finger_jac(b, i, j, p) * b.S(36 + j, i);
  return v;
}
#endif
#if defined(PEG_FINE_CONTACT) && !defined(ROBOT_CONTACT)
D V sample_center(B b, int i, int k) {
  int link = lids[k / 3];
  return b.pos(link, i) + rot(b.rotq(link, i), read3(spheres + 4 * k));
}
__global__ void interdigit(B b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, f = blockIdx.y;
  if (i >= b.N) return;
  float tau[5] = {};
  for (int other = 0; other < 5; other++) {
    if (other == f) continue;
    // A canonical pair order gives both threads the same normal and point.
    int a = min(f, other), d = max(f, other), ma = 0, md = 0;
    float depth = 0;
    V p = {}, n = {};
    for (int u = 0; u < 9; u++) {
      int s = 3 + 9 * a + u;
      V x = sample_center(b, i, s);
      for (int v = 0; v < 9; v++) {
        int t = 3 + 9 * d + v;
        V delta = x - sample_center(b, i, t);
        float ra = spheres[4 * s + 3], rd = spheres[4 * t + 3], l = len(delta);
        float overlap = ra + rd - l - .0005f;
        if (overlap > depth && l > 1e-6f) {
          depth = overlap;
          n = delta * (1.f / l);
          p = x - n * (ra - .5f * (ra + rd - l));
          ma = u / 3;
          md = v / 3;
        }
      }
    }
    if (depth > 0) {
      V rel = finger_speed(b, i, a, ma, p) - finger_speed(b, i, d, md, p);
      float force = clamp(600.f * depth - 2.f * dot(rel, n), 0.f, 5.f);
      V F = n * (f == a ? force : -force);
      for (int j = first_joint(f); j < end_joint(f, f == a ? ma : md); j++)
        tau[j - first_joint(f)] += dot(finger_jac(b, i, j, p), F);
    }
  }
  for (int j = first_joint(f); j < end_joint(f, 2); j++)
    b.params[(62 + j - 7) * b.N + i] = tau[j - first_joint(f)];
}
#endif
