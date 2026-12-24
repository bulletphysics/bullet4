// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Rizon-Sharpa reposing and FMB. State quaternion layout is xyzw.
// Rows 76..78 board, 79..81 spawn, 82..88 target pose, 89 shape scale.
// All positions are in the robot base frame. Row 0 holds the RNG bit pattern.
D void set3(B b, int row, int i, V x) {
  b.X(row, i) = x.x;
  b.X(row + 1, i) = x.y;
  b.X(row + 2, i) = x.z;
}
#ifdef CPLUS
#include "cplus.cuh"
#endif
D void adept_reset(B b, int i, RNG& r, bool init) {
  constexpr float pi = 3.14159265f;
  float a = b.level();
  if (init) {
    b.done[i] = b.timeout[i] = 0;
    b.rew[i] = 0;
  }
  for (int j = 1; j < 89; j++) b.X(j, i) = 0;
#ifdef PEG_TASK
  for (int j = 90; j < 103; j++) b.X(j, i) = 0;
  b.X(90, i) = b.X(91, i) = 3;
#endif
  V p, g;
  Q q, t;
#ifdef REPOSE
  b.X(2, i) = .23f;
  b.X(3, i) = .585f;
  b.X(5, i) = 1;
  b.X(7, i) = 1 - .5f * a * r.next();
  if (init) b.X(89, i) = .5f + .5f * r.next();
  p = {.585f + .25f * a * r.noise(), .35f * a * r.noise(), .215f + .4f};
  Q rx = axis({1, 0, 0}, pi * a * r.noise()), ry = axis({0, 1, 0}, pi * a * r.noise());
  q = mul(rx, ry);
  g = {.585f + .2f * r.noise(), .3f * r.noise(), .30f + .65f * r.next()};
  rx = axis({1, 0, 0}, pi * r.noise());
  ry = axis({0, 1, 0}, pi * r.noise());
  t = mul(ry, rx);
  float mass = 1 + a * (1.8f * r.next() - .8f);
#else
  V shift = {.02f * r.noise(), .02f * r.noise(), .02f * r.noise()};
  b.X(2, i) = .23f + shift.z;
  b.X(3, i) = .585f + shift.x;
  b.X(4, i) = shift.y;
  sincosf(.034906585f * r.noise(), &b.X(6, i), &b.X(5, i));
  b.X(7, i) = 1 - .7f * a * r.next();
  b.X(89, i) = 1;
  V board;
  for (int trial = 0;; trial++) {
    p = {.485f + .2f * r.next(), -.38f + .76f * r.next(), .33f};
    board = {.485f + .2f * r.next(), -.23f + .46f * r.next(), .255f};
    if (fabsf(p.x - board.x) >= .14f || fabsf(p.y - board.y) >= .12f) break;
    if (trial == 32) {
      b.logs[14 * b.N + i] += 1;
      break;
    }
  }
  p = p + shift;
  set3(b, 76, i, board + shift);
  Q rx = axis({1, 0, 0}, pi * r.noise()), ry = axis({0, 1, 0}, pi * r.noise());
  q = mul(mul(rx, ry), upright());
#ifdef PEG_DAT
  p.z=safe_drop(p,q,board_location(b,i));
#endif
  g = seat(b, i);
#ifdef PEG_GOAL_COURSE
  // An episode keeps its initial goal. Evaluation always targets the seat.
  g.z += b.adr[4];
#endif
  t = upright();
#if defined(CLONE) || defined(PEG_LIFT)
#ifdef PEG_TASK
  float step = 24.f;
#else
  float step = b.adr[0];
#endif
  V start = {p.x, p.y, .5f}, top = g + V{0, 0, .2f};
  g = start + (top - start) * clamp(step / 24, 0, 1) + (g - top) * clamp((step - 24) / 25, 0, 1);
#endif
  float mass = 1 + a * (2.5f * r.next() - .5f);
#endif
  set3(b, 79, i, p);
  set3(b, 82, i, g);
  set3(b, 85, i, xyz(t));
  b.X(88, i) = t.w;
  b.S(29, i) = q.x;
  b.S(30, i) = q.y;
  b.S(31, i) = q.z;
  b.S(32, i) = q.w;
  b.S(33, i) = p.x;
  b.S(34, i) = p.y;
  b.S(35, i) = p.z;
  for (int j = 36; j < 71; j++) b.S(j, i) = 0;
  for (int j = 0; j < 29; j++) {
#ifdef REPOSE
    float start = spawn_lo[j] + (spawn_hi[j] - spawn_lo[j]) * r.next();
#else
    float start = home_q[j];
#endif
    b.U(j, i) = b.S(j, i) = start;
    b.U(29 + j, i) = kp[j] * (1 + a * (1.5f * r.next() - .5f));
    b.U(58 + j, i) = kd[j] * (1 + a * (1.5f * r.next() - .5f));
    b.X(9 + j, i) = .08f * a * r.noise();
    b.act[32 * i + j] = 0;
  }
  for (int j = 0; j < 7; j++) b.X(38 + j, i) = (j < 3 ? .02f : .08f) * a * r.noise();
#ifdef FULL_DR
  // A separate reset stream leaves the reference pose/noise sequence intact.
  RNG dr = {(r.v ^ 0xcb891cabU) | 1U};
  for (int j = 0; j < 29; j++) {
    b.params[(4 + j) * b.N + i] = rotor[j] * (.01f + .99f * a * dr.next() - 1.f);
    b.params[(33 + j) * b.N + i] = joint_friction[j] * 5.f * a * dr.next();
  }
  // One (static, dynamic, restitution) triple per contact link plus peg.
  for (int k = 0; k <= 16; k++) {
    b.X(104 + 3 * k, i) = 1 + a * (.7f * dr.next() - .5f);
    b.X(105 + 3 * k, i) = 1 - .7f * a * dr.next();
    b.X(106 + 3 * k, i) = 1 - .2f * a * dr.next();
  }
  b.X(7, i) = b.X(153, i);
  for (int k = 0; k < 48; k++) b.X(156 + k, i) = 0;
  b.X(204, i) = 0;
#ifdef ROBOT_CONTACT
  for (int j=228;j<237;++j) b.X(j,i)=1;
  for (int j=237;j<=241;++j) b.X(j,i)=0;
#ifdef CPLUS
  for(int j=242;j<=255;++j) b.X(j,i)=0;
#ifdef VISION
  b.X(249,i)=float(b.labels && dr.next()<b.adr[5]);
#else
  if(b.adr[5]>0.f) {
    float best=1.e6f;
    for(int k=0;k<HOVER_COUNT;++k) {
      const float* xy=hover_refs+115*k;
      float dx=p.x-xy[0],dy=p.y-xy[1],d=dx*dx+dy*dy;
      if(d<best){best=d;b.X(249,i)=float(k);}
    }
  }
#endif
#endif
#endif
#ifdef VISION
  // Rizon left eye in base. Center eye relative to the randomized left eye.
  // Compose xyz Euler angles using the calibrated poses, in metres and radians.
  Q base = {};
  V origin = {};
  for (int cam = 0; cam < 2; cam++) {
    float da = cam ? .034906585f : .008726646f, dp = cam ? .003f : .005f;
    V xyz0 = cam ? V{1.24113572f, 1.22130001f, -3.06628360f} : V{2.99298022f, -1.19840516f, -1.42398159f};
    V loc = cam ? V{.33992512f, -.66338528f, .61289039f} : V{.596431f, .634340f, .551821f};
    Q qx = axis({1, 0, 0}, xyz0.x + da * dr.noise());
    Q qy = axis({0, 1, 0}, xyz0.y + da * dr.noise());
    Q qz = axis({0, 0, 1}, xyz0.z + da * dr.noise());
    Q qcam = mul(qz, mul(qy, qx));
    loc = loc + V{dr.noise(), dr.noise(), dr.noise()} * dp;
    if (cam) {
      loc = origin + rot(base, loc);
      qcam = mul(base, qcam);
    } else {
      origin = loc;
      base = qcam;
    }
    int row = 205 + 7 * cam;
    set3(b, row, i, loc);
    set3(b, row + 3, i, xyz(qcam));
    b.X(row + 6, i) = qcam.w;
  }
  b.X(219, i) = dr.v % TABLES;
  dr.next();
  b.X(220, i) = TABLES + dr.v % OBJECTS_RGB;
  dr.next();
  b.X(221, i) = TABLES + dr.v % OBJECTS_RGB;
  dr.next();
  b.X(222, i) = TABLES + OBJECTS_RGB + dr.v % BACKGROUNDS;
  for (int k = 0; k < 3; k++) b.X(223 + k, i) = 1.f + .18f * dr.noise();
  b.X(226, i) = .75f + .5f * dr.next();
  b.X(227, i) = dr.next();
#endif
#endif
  float scale = b.X(89, i);
  for (int j = 0; j < 4; j++) b.params[j * b.N + i] = mass * b.model(i)[j] * (j ? scale * scale : 1);
  for (int j = 0; j < IMPULSES; j++) b.imp[j * b.N + i] = 0;
}

D void adept_command(B b, int i, float* act) {
  RNG r = rng(b, i);
#ifdef CLONE
  if (b.labels && r.next() < .5f)
    for (int j = 0; j < 29; j++) act[j] = b.labels[32 * i + j];
#endif
  float a = b.level();
#ifdef CPLUS
#ifdef VISION
  if (b.labels && b.X(249,i))
    for(int j=0;j<29;++j) act[j]=b.labels[32*i+j];
#endif
  guarded_arm(b,i,act);
#endif
  for (int j = 0; j < 29; j++) {
    act[j] = clamp(act[j], -1, 1);
#ifdef CPLUS
    if(j<7)continue;
#endif
    float v = velocity[j] / 60;
#ifdef FMB
    if (j < 7) v *= 1 - .5f * a;
#endif
    b.U(j, i) = clamp(b.U(j, i) + clamp(.1f * act[j], -v, v), lower[j], upper[j]);
  }
#ifdef REPOSE
  if (int(b.X(1, i)) % 60 == 0) {
    for (int j = 64; j <= 67; j += 3) {
      V dir = unit({r.noise(), r.noise(), r.noise()});
      set3(b, j, i, dir * (10 * a * r.next()));
    }
  }
  float far = 0;
  for (int k = 0; k < 6; k++) far = fmaxf(far, sq(b.pos(point_ids[k], i) - b.get(b.s, 33, i)));
  if (far <= .09f) {
    for (int j = 0; j < 3; j++) {
      b.S(68 + j, i) += b.X(64 + j, i) / 60;
      b.S(65 + j, i) += .01f * b.params[i] * b.X(67 + j, i) / (60 * b.params[(j + 1) * b.N + i]);
    }
  }
#endif
  save(b, i, r);
}

D void adept_measure(B b, int i) {
  V p = b.get(b.s, 33, i), g = b.get(b.x, 82, i);
  Q q = b.quat(b.s, 29, i), t = b.quat(b.x, 85, i);
  float a = b.level(), posture = 0;
#ifdef REPOSE
  V half = {.15f, .15f, .15f}, grasp = p;
  float sharp = 15 + 5 * a, reach_sharp = 5, tol = .1f, trans = 0, yaw = 0;
  for (int j = 7; j < 29; j++) {
    float d = b.S(j, i) - home_q[j];
    posture -= .01f * (1 - a) * d * d;
  }
#else
  V half = {.05f, .03f, .20f}, grasp = p + rot(q, {0, 0, -.04f});
  float sharp = 15, reach_sharp = 10, tol = .03f - .01f * a, trans = .02f, yaw = .034906585f;
#ifdef VISION
  tol = .02f;
#endif
#endif
  float err = 0, far = 0, near = 10;
  for (int k = 0; k < 8; k++) {
    V x = {k & 1 ? half.x : -half.x, k & 2 ? half.y : -half.y, k & 4 ? half.z : -half.z};
    err += len(p - g + rot(q, x) - rot(t, x)) * .125f;
  }
  for (int k = 0; k < 15; k++) {
    float d = len(b.pos(point_ids[k], i) - grasp);
    far = fmaxf(far, d);
    near = fminf(near, d);
  }
  float target = 5 * expf(-sharp * err), reach = expf(-reach_sharp * far);
  float total = target + reach + posture;
#ifdef PEG_TASK
  // Transient loss of a contact for up to two control ticks is permitted.
  bool thumb = false, other = false;
  for (int j = 1; j < 16; j++) {
    bool contact = b.imp[4 * j * b.N + i] > 1.e-6f;
    if (j%3==0 && j/3<=PAD_SLOTS) contact |= b.imp[4*(31+j/3)*b.N+i]>1.e-6f;
    if (j < 4)
      thumb |= contact;
    else
      other |= contact;
  }
  float* logs = b.logs + i;
  b.X(90, i) = thumb ? 0 : b.X(90, i) + 1;
  b.X(91, i) = other ? 0 : b.X(91, i) + 1;
  bool grip = b.X(90, i) < 3 && b.X(91, i) < 3;
  V zaxis = rot(conjq(q), {0, 0, 1});
  float low = 1;
  for (int j = 0; j < 64; j++) low = fminf(low, dot(zaxis, read3(b.model(i) + 5 + 3 * j)));
  float clearance = p.z + low - b.X(2, i);
  bool high = grip && clearance > .1f;
  V over = seat(b, i) + V{0, 0, .20f};
  bool aligned = grip && len(p - over) < .05f && fabsf(q.y) > .991444861f;
  bool flags[4] = {thumb || other, grip, high, aligned};
#ifdef ROBOT_CONTACT
  bool approaching = !b.X(97,i);
#endif
  for (int j = 0; j < 4; j++) {
    float& count = b.X(92 + j, i);
    count = flags[j] ? count + 1 : 0;
    if (count >= (j == 0 ? 1 : j == 1 ? 6 : 30) && !b.X(96 + j, i)) {
      b.X(96 + j, i) = 1;
      logs[(16 + j) * b.N] += 1;
    }
  }
#ifdef PEG_LIFT
  // The additional rewards are specific to the peg pretraining teacher.
  // Contact-free ballistic motion earns no lift or transport reward.
  float quality = clamp(b.X(93, i) / 6, 0, 1);
  float lifted = quality * clamp(clearance / .12f, 0, 1);
  float steady = 1.f / (1.f + sq(b.get(b.s, 68, i)) + .0025f * sq(b.get(b.s, 65, i)));
  float proximity = expf(-6 * len(p - over));
  float orientation = expf(-5 * (1 - q.y * q.y));
  float bonus = .4f * quality + lifted * (1.5f + steady * (.5f + 2 * proximity + orientation));
  // Ease early exploration with a graded fingertip lift signal, fading with gravity.
  bonus += (1.f - b.adr[3]) * quality * clamp(clearance / .025f, 0, 1);
  total = reach + .3f * expf(-5 * far) + bonus + (.1f + .9f * quality) * target;
  logs[2 * b.N] += total - reach - target;
#endif
#ifdef ROBOT_CONTACT
  // Worst clearance in either substep. No cost beyond the margin and no
  // fingertip height cost, so the pads can reach a peg lying on the table.
  float deficit = 0, gap = 1;
  for (int j = 0; j < ARM_SLOTS; ++j) {
    float d = b.X(228 + j, i);
    gap = fminf(gap, d);
    deficit = fmaxf(deficit, 1.f - d / (j < 7 ? .050f : .025f));
    b.X(228 + j, i) = 1;
  }
  float penalty = .75f * powf(fminf(deficit, 1.f), 2.f);
  float samples = b.X(239, i), slip = b.X(238, i);
  // Suppress fast sliding in an airborne pinch, allowing rolling/regrasp.
  float slip_cost =
      (clearance > .01f && samples > 0) ? .2f * clamp((slip / samples - .025f) / .125f, 0.f, 1.f) : 0.f;
  total -= penalty + slip_cost;
  logs[20 * b.N] += deficit > 0;
  logs[21 * b.N] += gap <= .004f;
  logs[22 * b.N] += b.X(237, i) > .001f;
  logs[23 * b.N] += penalty;
  logs[24 * b.N] += slip;
  logs[25 * b.N] += samples;
  logs[26 * b.N] += slip_cost;
  // Prefer an elbow-up branch even when the elbow is outside the finite
  // table footprint. Exclude the deliberately low base and shoulder.
  float height = b.X(2, i);
  float upper_arm = b.pos(jlinks[2], i).z - height;
  float elbow = b.pos(jlinks[3], i).z - height;
  float forearm = b.pos(jlinks[4], i).z - height;
  float arm_low = fmaxf(1.f - elbow / .28f, fmaxf(1.f - upper_arm / .15f, 1.f - forearm / .19f));
  float elbow_cost = .45f * powf(clamp(arm_low, 0.f, 1.f), 2.f);
  // Until the first stable pinch, bring the wrist over the grasp point
  // before descending. Use the knuckles, so the fingers can curl freely.
  V wrist = b.pos(arm_lids[8], i);
  V knuckles = (b.pos(jlinks[12], i) + b.pos(jlinks[20], i)) * .5f;
  V offset = wrist - grasp;
  float lateral = sqrtf(offset.x * offset.x + offset.y * offset.y);
  float down = unit(wrist - knuckles).z;
  float low_wrist = clamp((.11f - offset.z) / .11f, 0.f, 1.f);
  float tilt = clamp((.60f - down) / .90f, 0.f, 1.f);
  float side = clamp((lateral - .10f) / .16f, 0.f, 1.f);
  float descending = clamp((.27f - offset.z) / .15f, 0.f, 1.f);
  float approach_cost =
      approaching ? .16f * low_wrist * low_wrist + descending * (.08f * tilt * tilt + .10f * side * side)
                  : 0.f;
#ifdef CPLUS
  // Elbow posture throughout transport. Score the direction of the actual
  // approach in the last 150 mm, allowing a tilted hand and subsequent regrasp.
  V vw = (wrist - b.get(b.x,250,i))*60.f;
  float speed = len(vw);
  float h = fmaxf((.365f-elbow)/.22f, fmaxf((.21f-upper_arm)/.15f,(.225f-forearm)/.15f));
  elbow_cost = .60f*powf(clamp(h,0,1.5f),2.f);
  float toward = clamp((-vw.z+.015f)/(speed+.02f),0.f,1.f);
  if(approaching) {
    float above = clamp((offset.z-.015f)/.065f,0.f,1.f);
    float reach_side = clamp((lateral-.14f)/.15f,0.f,1.f);
    approach_cost = .22f*(1-above)*(1-above) + descending*(.16f*reach_side*reach_side+
        .09f*(1-toward)*clamp(speed/.15f,0.f,1.f));
  }
  float near_gap = clamp((.065f-gap)/.065f,0.f,1.f);
  float rush = clamp((speed-.35f)/.35f,0.f,2.f);
  float jam = clamp((.002f-gap)*200.f,0.f,1.f);
  total -= .23f*near_gap*near_gap + .55f*jam + .12f*rush*rush;
  // Credit controlled progress with a supported peg. The reorientation
  // term uses improvement in goal orientation rather than accumulated spin.
  if (grip && clearance>.01f) {
    float align = fabsf(q.y);
    if(b.X(253,i)>0)total+=4.f*(align-b.X(254,i));
    b.X(254,i)=align;
    b.X(253,i)=1;
    total+=.12f*clamp(clearance/.055f,0.f,1.f)*clamp(err/.045f,0.f,1.f);
  } else b.X(253,i)=0;
  logs[33*b.N]+=speed;
  logs[34*b.N]+=speed>.35f;
  logs[35*b.N]=fmaxf(logs[35*b.N],speed);
  logs[36*b.N]+=gap<0.f;
  logs[37*b.N]=fmaxf(logs[37*b.N],-gap);
  logs[38*b.N]+=elbow<.28f;
#endif
  total -= elbow_cost + approach_cost;
  logs[27 * b.N] += elbow;
  logs[28 * b.N] += elbow < .20f;
  logs[29 * b.N] += elbow_cost;
  logs[30 * b.N] += approaching && b.X(97, i) && lateral <= .10f && offset.z >= .11f && down >= .60f;
  logs[31 * b.N] += fminf(fminf(upper_arm, elbow), fminf(forearm, wrist.z - height)) < 0.f;
  logs[32 * b.N] += approach_cost;
#ifdef OVERHEAD_BONUS
  // Only the first sustained grasp qualifies. Carry its approach quality
  // through to placement, without constraining the subsequent wrist turn.
  if (approaching && b.X(97, i)) {
    float pointing = clamp((down + .15f) / .80f, 0.f, 1.f);
    float above = clamp((offset.z - .04f) / .08f, 0.f, 1.f);
    float centered = clamp((.20f - lateral) / .11f, 0.f, 1.f);
    b.X(241, i) = pointing * above * centered;
    total += 10.f * b.X(241, i);
  }
  total += .65f * b.X(241, i) * target;
#endif
#ifdef PICKUP_SHAPING
  // Optional early C auxiliary reward. Gate the lift bonus on a sustained
  // pinch and taper it near the goal, so seating is still preferable.
  float pinch = clamp(b.X(93, i) / 6.f, 0.f, 1.f);
  float airborne = clamp(clearance / .06f, 0.f, 1.f);
  float assistance = pinch * (.45f + airborne * (1.25f + .6f * expf(-6.f * len(p - g))));
  total += assistance * clamp(err / .08f, 0.f, 1.f);
#endif
  b.X(237, i) = b.X(238, i) = b.X(239, i) = 0;
#endif
#endif
  bool bad = !isfinite(total);
  for (int j = 0; j < 71; j++) bad |= !isfinite(b.S(j, i));
  bool hit = !bad && err < tol;
  b.X(63, i) = hit;
  float dwell = b.X(8, i);
  b.X(8, i) = hit ? dwell + 1.f / 60.f : 0;
  bool hold = b.X(8, i) >= 2.f && dwell < 2.f;
  bool oob = p.z < .23f - trans - .03f ||
             fabsf(p.x - .585f) > .3675f * cosf(yaw) + .61f * sinf(yaw) + trans + .03f ||
             fabsf(p.y) > .61f * cosf(yaw) + .3675f * sinf(yaw) + trans + .03f;
  bool time = ++b.X(1, i) >= b.limit - 1;
  bool trunc = time;
#ifdef FMB
  trunc |= hold;
#endif
  b.timeout[i] = trunc;
  b.done[i] = bad || oob || trunc;
  b.rew[i] = bad ? 0 : .01f * total;
  float* l = b.logs + i;
  int n = b.N;
  l[0] += total;
  l[n] += target;
  l[3 * n] += reach;
  l[4 * n] += posture;
  l[5 * n] += hit;
  l[6 * n] += hold;
  l[7 * n] += oob;
  l[8 * n] += time;
  l[9 * n] += bad;
  l[10 * n] += err;
  l[11 * n] = fmaxf(l[11 * n], p.z);
  l[12 * n] += near < .05f;
  l[15 * n] += b.done[i];
}
