// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Raw observation rows. Reposing actor/critic 331/413, FMB 332/423.
// The teacher and the learner see the same noise draw. No label enters student inputs.
D V force_at(B b, int i, int k) { return b.get(b.c, 12 * k, i) * (120.f * b.imp[4 * k * b.N + i]); }
D void adept_observe(B b, int i) {
#ifdef VISION
  float* o = b.teacher + 756 * i;
  float* student = b.obs + 4812 * i;
#else
  float* o = b.obs + OBS_STRIDE * i;
#endif
#if defined(REPOSE) || defined(PEG_LIFT)
  float* v = o + 331;
  constexpr int state = 94, goalv = 107, actv = 112, torque = 170, forcev = 199, rotv = 217;
  constexpr int goalo = 54, acto = 59, forceo = 117, roto = 135;
#else
  float* v = o + 332;
  constexpr int state = 123, goalv = 136, actv = 141, torque = 94, forcev = 405, rotv = 199;
  constexpr int goalo = 47, acto = 50, forceo = 314, roto = 108;
  o[755] = 0;
#endif
  RNG r = rng(b, i);
  float a = b.level();
  for (int j = 0; j < 29; j++) {
    float q = b.S(j, i), qd = b.S(36 + j, i), ref = b.U(j, i);
    o[j] = q + b.X(9 + j, i) + a * .08f * r.noise();
    v[j] = q;
    v[29 + j] = qd;
    v[torque + j] = clamp(b.U(29 + j, i) * (ref - q) - b.U(58 + j, i) * qd, -effort[j], effort[j]);
    o[acto + j] = v[actv + j] = b.act[i * 32 + j];
    o[acto + 29 + j] = v[actv + 29 + j] = ref;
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
    V force = {};
    if (k == 5)
      force = force_at(b, i, 0);
    else
      for (int j = 1; j <= 3; j++) force = force + force_at(b, i, 3 * k + j);
    if (k < PAD_SLOTS) force = force + force_at(b,i,32+k);
    for (int l = 0; l < 3; l++) {
      int u = 3 * k + l;
      float y = component(p, l);
      o[29 + u] = y + component(dn, l);
      v[58 + u] = y;
      v[76 + u] = first ? 0 : (y - b.X(45 + u, i)) * 60;
      b.X(45 + u, i) = y;
      o[forceo + u] = v[forcev + u] = component(force, l);
    }
  }
  for (int k = 0; k < 3; k++) {
    o[goalo + k] = v[goalv + k] = b.X(82 + k, i);
    v[state + 7 + k] = b.S(68 + k, i);
    v[state + 10 + k] = b.S(65 + k, i);
  }
  v[goalv + 3] = 1;
  v[goalv + 4] = b.X(89, i);
  for (int k = 0; k < 4; k++) o[roto + k] = v[rotv + k] = b.X(85 + k, i);
  for (int k = 0; k < 7; k++) v[state + k] = b.S(k < 3 ? 33 + k : 26 + k, i);
#if defined(FMB) && !defined(PEG_LIFT)
  V f = {};
  for (int k = 0; k < 8; k++) f = f + b.get(b.c, BOARD_C + 12 * k, i) * (120.f * b.imp[(BOARD_I + 4 * k) * b.N + i]);
  for (int k = 0; k < 7; k++) o[304 + k] = v[395 + k] = k < 3 ? b.X(76 + k, i) : float(k == 5);
  for (int k = 0; k < 3; k++) o[311 + k] = v[402 + k] = component(f, k);
#endif
#if defined(REPOSE) || defined(CLONE) || defined(PEG_LIFT)
#if defined(REPOSE) || defined(PEG_LIFT)
  float* teach = o;
#else
  float* teach = b.teacher + 744 * i;
  for (int j = 0; j < 47; j++) teach[j] = o[j];
  for (int j = 0; j < 3; j++) teach[54 + j] = o[goalo + j];
  for (int j = 0; j < 58; j++) teach[59 + j] = o[acto + j];
  for (int j = 0; j < 18; j++) teach[117 + j] = o[forceo + j];
  for (int j = 0; j < 4; j++) teach[135 + j] = o[roto + j];
#endif
  for (int k = 0; k < 7; k++)
    teach[47 + k] = v[state + k] + b.X(38 + k, i) + a * (k < 3 ? .03f : .1f) * r.noise();
  teach[57] = 1;
  teach[58] = b.X(89, i);
#endif
#ifdef VISION
  for (int j = 0; j < 47; j++) student[j] = o[j];
  for (int j = 0; j < 29; j++) student[47 + j] = b.U(j, i);
#endif
  save(b, i, r);
}

__global__ void adept_cloud(B b) {
  int i = blockIdx.x;
#ifdef __CUDACC__
  int k = threadIdx.x;
  V p = b.get(b.s, 33, i) + rot(b.quat(b.s, 29, i), read3(cloud + 192 * b.obj(i) + 3 * k) * b.X(89, i));
#ifdef VISION
  float* o = b.teacher + 756 * i;
#else
  float* o = b.obs + OBS_STRIDE * i;
#endif
  for (int j = 0; j < 3; j++) {
    int t = 3 * k + j;
#if defined(REPOSE) || defined(PEG_LIFT)
    o[139 + t] = o[331 + 221 + t] = component(p, j);
#else
    o[112 + t] = o[332 + 203 + t] = component(p, j);
#ifdef CLONE
    b.teacher[744 * i + 139 + t] = component(p, j);
#endif
#endif
  }
#else
#ifdef VISION
  float* o = b.teacher + 756 * i;
#else
  float* o = b.obs + OBS_STRIDE * i;
#endif
  for (int k = 0; k < 64; ++k) {
    V p = b.get(b.s, 33, i) + rot(b.quat(b.s, 29, i), read3(cloud + 192 * b.obj(i) + 3 * k) * b.X(89, i));
    for (int j = 0; j < 3; j++) {
      int t = 3 * k + j;
#if defined(REPOSE) || defined(PEG_LIFT)
      o[139 + t] = o[331 + 221 + t] = component(p, j);
#else
      o[112 + t] = o[332 + 203 + t] = component(p, j);
#ifdef CLONE
      b.teacher[744 * i + 139 + t] = component(p, j);
#endif
#endif
    }
  }
#endif
}

#ifdef VISION
#ifdef FULL_DR
D V sample_atlas(B b, int i, int slot, float u, float v) {
  int tile = int(b.X(219 + slot, i));
  int ix = int(floorf(u * 64)) & 63, iy = int(floorf(v * 64)) & 63;
  auto c = b.textures + 3 * (tile * 4096 + 64 * iy + ix);
  return V{float(c[0]), float(c[1]), float(c[2])} * (1.f / 255);
}
#endif
// Measured Rizon left and center pinholes. One thread per RGB ray. The mesh SDF,
// fixture cross-section and articulated collision spheres share physics poses.
__global__ void stereo(B b) {
  int i = blockIdx.x, k = blockIdx.y * 128 + threadIdx.x;
  // robot_T_cam and K from Dex robots/rizon_sharpa/camera_{calibration,intrinsics}.
  // Downsample the 320x240 reference with the half-pixel convention.
  bool left = k < 768;
  float u = (k % 32 + .5f) * 10 - .5f, v = (k / 32 % 24 + .5f) * 10 - .5f;
  float x = left ? (u - 155.12941f) / 308.18265f : (u - 163.63234f) / 307.15909f;
  float y = left ? (v - 118.29990f) / 308.10147f : (v - 118.10423f) / 307.02084f;
  V eye = left ? V{.596431f, .634340f, .551821f} : V{1.269742f, -.054335f, .612170f};
  V ray = unit(left ? V{.053226f * x - .998514f * y - .011716f, -.359930f * x - .008239f * y - .932943f,
                        .931460f * x + .053873f * y - .359834f}
                    : V{.018559f * x + .339431f * y - .940448f, .999654f * x + .011238f * y + .023784f,
                        .018641f * x - .940564f * y - .339104f});
#ifdef FULL_DR
  int row = left ? 205 : 212;
  eye = b.get(b.x, row, i);
  ray = unit(rot(b.quat(b.x, row + 3, i), {x, y, 1}));
#endif
  float dist = ray.z < 0 ? (b.X(2, i) - eye.z) / ray.z : 1e4f;
  V color = ray.z < 0 && on_table(b, i, eye + ray * dist) ? V{.64f, .56f, .43f} : V{.15f, .17f, .2f};
#ifdef FULL_DR
  V xy = eye + ray * dist;
  bool visible = dist > 0 && dist < 1.9f && on_table(b, i, xy);
  color = visible ? sample_atlas(b, i, 0, xy.x + b.X(227, i), xy.y) : sample_atlas(b, i, 3, u / 320, v / 240);
  if (!visible) dist = 1.9f;
#endif
  V board = board_location(b, i), normal;
  float t = (board.z + .025f - eye.z) / ray.z;
  V rel = eye + ray * t - board;
  if (t > 0 && t < dist && board_distance(b, {rel.x, rel.y, 0}, normal) < 0) {
    color = {.2f, .44f, .62f};
#ifdef FULL_DR
    color = sample_atlas(b, i, 1, rel.x * 4 + .5f, rel.y * 4 + .5f);
#endif
    dist = t;
  }
  V center = b.get(b.s, 33, i), r = eye - center;
  float along = -dot(r, ray);
  Shape shape = b.shape(i);
  if (sq(r + ray * along) < shape.half * shape.half * 3) {
    Q q = conjq(b.quat(b.s, 29, i));
    t = fmaxf(0, along - 1.74f * shape.half);
    for (int j = 0; j < 32 && t < dist && t < along + 1.74f * shape.half; j++) {
      V y = rot(q, r + ray * t);
      float outside = fmaxf(fabsf(y.x), fmaxf(fabsf(y.y), fabsf(y.z))) - shape.half;
      float d = outside > 0 ? outside : shape.distance(y, normal);
      if (outside <= 0 && d < .001f) {
        color = V{.95f, .35f, .06f} * (.55f + .45f * fabsf(dot(rot(q, ray), normal)));
#ifdef FULL_DR
        color = sample_atlas(b, i, 2, y.x * 8.f + .5f, (y.y + y.z) * 6.f + .5f) *
                (.55f + .45f * fabsf(dot(rot(q, ray), normal)));
#endif
        dist = t;
        break;
      }
      t += fmaxf(.001f, d);
    }
  }
  for (int j = 0; j < 48; j++) {
    const float* s = spheres + j * 4;
    int l = lids[j / 3];
    V diff = b.pos(l, i) + rot(b.rotq(l, i), read3(s)) - eye;
    float z = dot(diff, ray), d = s[3] * s[3] - sq(diff - ray * z);
    if (d > 0 && z > 0 && z - sqrtf(d) < dist) {
      dist = z - sqrtf(d);
      color = V{.93f, .93f, .95f} * (.4f + .6f * sqrtf(d) / s[3]);
    }
  }
#ifdef FULL_DR
  float gain = b.X(226, i);
  color = {clamp(gain * color.x * b.X(223, i), 0, 1), clamp(gain * color.y * b.X(224, i), 0, 1),
           clamp(gain * color.z * b.X(225, i), 0, 1)};
#endif
  float* pixel = b.obs + 4812 * i + 76 + 3 * k;
  pixel[0] = color.x;
  pixel[1] = color.y;
  pixel[2] = color.z;
}
#endif
