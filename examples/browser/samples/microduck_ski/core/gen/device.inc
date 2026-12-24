// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#line 20 "ski.cu"
constexpr int NV = 6 + NJ;          // base angular, base linear velocity (world), joints
constexpr int NA = NJ - 1;          // actions: every joint but the mouth
constexpr int NP = 8, NC = NP + NBALL + 1, NR = 3 * NC;   // contacts: 4 corners a ski, the body's balls, a pine;
                                    // rows: normal, along, across
constexpr int NON = 11;             // at most this many touch at once (the rest wait a step)
constexpr int NDOF = 11;            // at most: the base's 6 and a leg's 5 velocities
constexpr int NSCAN = 12;
constexpr int OBS = 3 + 3 + NJ + NJ + NA + 3 + 5 + 2 + NSCAN + 3 + 1 + 2 + 2 + 1 + 3 + 2;
constexpr int SUBSTEPS = 4;
constexpr float DT = 0.005f, STEP_DT = 0.02f;
constexpr float ACTION_SCALE = 0.5f;
constexpr float TURN_RATE = 2.6f, TURN_ACCEL = 6.0f;   // full steering turns this fast [rad/s], less when that takes more grip [m/s2]
constexpr float OFF_COURSE = 1.3f;                 // it never points further from the course's direction [rad]
constexpr float JUMP_PAY = 3.0f;                  // a landed jump earns this for every m/s it rose: a good one about what a fall costs
constexpr int BOOST_STEPS = 60, MOST_BOOSTS = 3;     // a present: 1.2 s of push
constexpr float BOOST = 7.0f, BOOST_TOP = 6.3f;      // so hard [m/s2], up to this speed
constexpr float BRAKE = 4.0f;                         // the brake slows by this [m/s2], down to a walk
constexpr float THROW = 10.f;                        // a snowball's speed [m/s]
constexpr int STUCK = 150;                         // a player's duck that stands still for so many steps is put back on the course
constexpr float BANK_TOP = 2.3f;                  // this far from the middle, it may not point further up the bank [m]
constexpr float SIDECUT = 1.5f;                    // the skis' waist: tipped on edge by a, they turn with radius SIDECUT / sin(a) [m]
constexpr float MU_BODY = 0.5f;                    // the duck itself on the snow
constexpr float STAND = 0.120f, CROUCH = 0.088f;   // the trunk's height over the skis' soles, along its own up
constexpr float TURN = 6.2831853f;                 // a trick is one full turn
constexpr float TRICK_RATE = 17.f;                 // it starts only if this rate [rad/s] can finish it before landing
constexpr float TRICK_PUSH = 1.25f;                // the help in the air: at most this much more rate a physics step
enum { NONE, SPIN_LEFT, SPIN_RIGHT, FRONT_FLIP, BACK_FLIP };
enum { ACT_BOOST = 5, ACT_THROW };                  // (what a player can ask for besides the four tricks)
constexpr int JUMP_STEPS = 12;                     // the push-off after the button is let go: 0.24 s

enum { RIDING, TUMBLING, RISING };                  // Env::phase
enum { L_FALL, L_TIMEOUT, L_EPISODES, L_STEPS, L_HEADING, L_SPEED, L_AIR, L_JUMPS, L_POP, L_LANDED, L_AIRS, L_REWARD,
       L_HEIGHT, L_MAXAIR, L_SPINS, L_SPINS_LANDED, L_FLIPS, L_FLIPS_LANDED,
       L_RISES, L_RISEN, L_RISE_TIME, L_DOWN, L_LEAN, L_TURNING, L_TURN, L_CRASHES, L_STONES, L_BUNNIES, L_GIFTS, L_BOOSTS, L_THROWN, L_HITS, NLOG };
enum { PINE = 1, STONE, BUNNY };                    // Env::crashed: into what

struct Env {
  Snow snow;
  float gravity, mu_along, mu_across, drag;       // (up to here: SkiEnv.set_snow writes it)
  Ramps ramps;                                    // of its 10 m of hill and the next
  float steer, steer_target, crouch, jump;        // the player's commands
  float want, turn;                               // the heading to follow [rad] and how fast it turns [rad/s]
  float lean[3];                                  // where the trunk's up should point: into the turn
  int phase, phase_time, tries, touch, stood;     // RIDING, or fallen; steps in it; ...; steps the body touched the snow
  float help;                                     // 0..1 of a hop and a torque help it up: faded out as it learns
  int touched, crashed;                           // in the last physics step; into what
  int wish, wish_time;                            // the trick asked for, and how long that still counts (or until, in training)
  int trick;                                      // the one it is doing
  float axis[3], turned, landing;                 // about this axis, so far [rad]; seconds until it lands
  int landed;                                     // steps since a finished trick touched down (0: none)
  int steer_time, jump_time, jump_phase;          // steps left; phase 0 riding, 1 crouched, 2 pushing off
  int coach;                                      // a practice run at a ramp: 1 with a jump, 2 without
  int coach_cell;                                 // which ramp
  float let_go;                                   // where on it the button is let go
  int player, player_time;                        // how the training's player steers: 0 a stick, 1 keys, 2 at random
  float aim;                                      // where on the course it wants to be, left of the middle [m]
  int leave;                                      // steps it may still leave the snow: after a jump, a ramp, a drop
  int age, air;                                   // steps in the episode, steps in the air
  int tick;                                       // steps since the start (a put-back duck's go on): the bunnies' clock
  int boosts, boost, gift_last;                   // presents in its pack; steps this burst still lasts; the last one it took
  unsigned gone[2];                               // bunnies that vanished: a bit each
  float ball[6]; int ball_time;                   // the snowball in the air: where, how fast; steps left (0: none)
  int still;                                      // steps it has been standing still
  float pop;                                      // fastest rise off the snow in this push-off
  float hop; int hop_time;                        // the same until the jump has paid: steps on the snow until it does
  int contact[2];
  float last_action[NA], prev_action[NA];
  float impulses[NR];                             // warm start
  unsigned rng;
};

struct Ski {
  int N, manual;
  float *state, *next_state, *control, *velocity, *factor, *axis, *links, *scratch;
  float *obs, *actions, *reward, *level, *command, *log;
  unsigned char *done, *timeout;
  Env* env;
};

struct Args {   // by value into the kernels
  int N, manual, obs_row, act_row;
  float *state, *control, *velocity, *factor, *axis, *links, *obs, *actions, *reward, *level, *command, *log;
  unsigned char *done, *timeout;
  Env* env;
};

struct V3 { float x, y, z; };
__device__ inline V3 v3(float x, float y, float z) { return {x, y, z}; }
__device__ inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
__device__ inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__device__ inline V3 unit(V3 a) { return (1.f / sqrtf(dot(a, a) + 1e-12f)) * a; }
__device__ inline V3 rotate(const float* q, V3 v) {     // q = x y z w
  V3 u = {q[0], q[1], q[2]}, t = 2.f * cross(u, v);
  return v + q[3] * t + cross(u, t);
}
__device__ inline V3 unrotate(const float* q, V3 v) { float c[4] = {-q[0], -q[1], -q[2], q[3]}; return rotate(c, v); }
__device__ inline float clampf(float x, float a, float b) { return fminf(b, fmaxf(a, x)); }
__device__ inline float wrap(float a) { return a - 6.2831853f * floorf(a / 6.2831853f + 0.5f); }
__device__ inline float uniform(unsigned& s) {
  s = s * 747796405u + 2891336453u;
  unsigned w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
  return (float)(((w >> 22) ^ w) >> 8) * (1.f / 16777216.f);
}
__device__ inline float uniform(unsigned& s, float a, float b) { return a + (b - a) * uniform(s); }
__device__ inline V3 snow_normal(const Env& E, float x, float y, float* h) {
  float hx, hy;
  *h = snow_height(E.snow, E.ramps, x, y, &hx, &hy);
  return unit(v3(-hx, -hy, 1.f));
}
__device__ inline float course_heading(const Snow& s, float x) {
  float y, d1, d2;
  snow_course(s, x, &y, &d1, &d2);
  return atanf(d1);
}
__device__ inline float off_middle(const Snow& s, float x, float y) {     // [m], + to the left
  float yc, d1, d2;
  snow_course(s, x, &yc, &d1, &d2);
  return (y - yc) / sqrtf(1.f + d1 * d1);
}

#define STATE(r) A.state[(r) * A.N + e]
#define LINK(l, k) A.links[(7 * (l) + (k)) * A.N + e]
#define WORLD int e = blockIdx.x * blockDim.x + threadIdx.x; if (e >= A.N) return; Env& E = A.env[e];
#define LOG(k, v) atomicAdd(A.log + (k), float(v))

__global__ void k_pre(Args A) {
  WORLD
  bool limp = E.phase == TUMBLING;
  for (int j = 0, a = 0; j < NJ; ++j) {
    float target = q0[j];
    if (j != MOUTH) {
      float x = clampf(A.actions[e * A.act_row + a], -4.f, 4.f);
      E.prev_action[a] = E.last_action[a];
      E.last_action[a++] = x;
      if (!limp) target += ACTION_SCALE * x;
    } else {
      target += E.air > 5 || limp ? 0.4f : 0.f;   // (quack: the beak opens in the air, and in the snow)
    }
    A.control[j * A.N + e] = clampf(target, joint_lo[j], joint_hi[j]);
    A.control[(NJ + j) * A.N + e] = limp ? 0.15f * KP : KP;
    A.control[(2 * NJ + j) * A.N + e] = limp ? 0.4f * KD : KD;
  }
}

// M x = y in place, with tds_bake's factorization M = L^T D L
__device__ void solve(const float* f, float* x) {
  for (int i = NV - 1; i >= 0; --i)
    for (int j = tree[i], o = factor_index[i] + 1; j >= 0; j = tree[j]) x[j] -= f[o++] * x[i];
  for (int i = 0; i < NV; ++i) {
    x[i] /= f[factor_index[i]];
  }
  for (int i = 0; i < NV; ++i)
    for (int j = tree[i], o = factor_index[i] + 1; j >= 0; j = tree[j]) x[i] -= f[o++] * x[j];
}

// the same for an x that is zero but for the velocities dof[0..n) (a chain, from the base out)
__device__ void solve_chain(const float* f, float* x, const int* dof, int n) {
  for (int k = n - 1; k >= 0; --k) {
    int i = dof[k];
    for (int j = tree[i], o = factor_index[i] + 1; j >= 0; j = tree[j]) x[j] -= f[o++] * x[i];
  }
  for (int k = 0; k < n; ++k) x[dof[k]] /= f[factor_index[dof[k]]];
  for (int i = 0; i < NV; ++i)
    for (int j = tree[i], o = factor_index[i] + 1; j >= 0; j = tree[j]) x[i] -= f[o++] * x[j];
}

// Gravity, air drag, the game's help in the air and the contacts, on the velocities predict left: projected
// Gauss-Seidel over 4 corners a ski (it slides along, its edge grips across), the balls of the body and one pine.
__global__ void k_contact(Args A) {
  WORLD
  float v[NV], f[NF], axes[NV][6];
  for (int i = 0; i < NV; ++i) v[i] = A.velocity[i * A.N + e];
  for (int i = 0; i < NF; ++i) f[i] = A.factor[i * A.N + e];
  for (int i = 0; i < NV; ++i) for (int k = 0; k < 6; ++k) axes[i][k] = A.axis[(6 * i + k) * A.N + e];
  // (a uniform acceleration moves the free base only, whatever the joints do. A crouched duck has less drag)
  float hsnow;
  V3 base = v3(STATE(4), STATE(5), STATE(6)), nbase = snow_normal(E, base.x, base.y, &hsnow);
  float tall = clampf((base.z - hsnow - 0.05f) / 0.07f, 0.3f, 1.f);
  float speed = sqrtf(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]), drag = 1.f / (1.f + DT * E.drag * tall * speed);
  v[3] *= drag;
  v[4] *= drag;
  v[5] = v[5] * drag - DT * E.gravity;
  if (A.manual && A.command[5 * e + 4] > 0.5f && E.phase == RIDING && (E.contact[0] || E.contact[1])) {      // the brake
    float k = 1.f - DT * BRAKE * clampf((speed - 1.2f) / 0.6f, 0.f, 1.f) / fmaxf(speed, 1.f);
    v[3] *= k; v[4] *= k; v[5] *= k;
  }

  // almost standing (a ramp's top is level): it pushes itself along, as skiers do with their poles. Or a boost
  if (E.phase == RIDING && (speed < 0.8f || E.boost > 0) && (E.contact[0] || E.contact[1])) {
    float q[4];
    for (int k = 0; k < 4; ++k) q[k] = STATE(k);
    V3 f = rotate(q, v3(1, 0, 0));
    f = DT * (E.boost > 0 ? BOOST * clampf((BOOST_TOP - speed) / 1.5f, 0.f, 1.f) : 2.5f * (1.f - speed / 0.8f)) * unit(f - dot(f, nbase) * nbase);
    v[3] += f.x; v[4] += f.y; v[5] += f.z;
  }

  // a trick: a torque on the trunk brings it to the rate that finishes the turn in time, then stops the turn
  if (E.trick && !E.contact[0] && !E.contact[1]) {
    float w[NV] = {E.axis[0], E.axis[1], E.axis[2]};
    solve(f, w);
    float rate = v[0] * E.axis[0] + v[1] * E.axis[1] + v[2] * E.axis[2];
    float left = TURN - E.turned, want = left > 0.05f ? fminf(left / fmaxf(E.landing - 0.10f, 0.04f), TRICK_RATE * 1.1f) : 4.f * left;
    float give = w[0] * E.axis[0] + w[1] * E.axis[1] + w[2] * E.axis[2];
    float push = clampf(want - rate, -TRICK_PUSH, TRICK_PUSH) / (give + 1e-9f);
    for (int j = 0; j < NV; ++j) v[j] += push * w[j];
    E.turned += DT * (v[0] * E.axis[0] + v[1] * E.axis[1] + v[2] * E.axis[2]);
    E.landing = fmaxf(E.landing - DT, 0.f);
  }
  if (E.help > 0.f && E.phase == RISING && E.phase_time < 40 && !(E.contact[0] && E.contact[1])) {
    // getting up, while it learns to: the same help turns the hopping duck onto its skis, facing down the course
    float q[4];
    for (int k = 0; k < 4; ++k) q[k] = STATE(k);
    V3 x = rotate(q, v3(1, 0, 0)), y = rotate(q, v3(0, 1, 0)), z = rotate(q, v3(0, 0, 1));
    V3 n = nbase;
    V3 d = v3(cosf(E.want), sinf(E.want), 0), tx = unit(d - dot(d, n) * n), ty = cross(n, tx);
    V3 err = 0.5f * (cross(x, tx) + cross(y, ty) + cross(z, n));
    float sine = sqrtf(dot(err, err)), angle = atan2f(sine, 0.5f * (dot(x, tx) + dot(y, ty) + dot(z, n) - 1.f));
    V3 axis = sine > 0.02f ? (1.f / sine) * err : angle > 1.f ? x : v3(0, 0, 0);
    float rate = fminf(angle / fmaxf(E.landing - 0.10f, 0.05f), TRICK_RATE);
    float want[3] = {rate * axis.x, rate * axis.y, rate * axis.z}, most = E.help * TRICK_PUSH;
    for (int k = 0; k < 3; ++k) {
      float w[NV] = {};
      w[k] = 1.f;
      solve(f, w);
      float push = clampf(want[k] - v[k], -most, most) / w[k];
      for (int j = 0; j < NV; ++j) v[j] += push * w[j];
    }
    E.landing = fmaxf(E.landing - DT, 0.f);
  }

  float J[3 * NON][NDOF], W[3 * NON][NV], inv[3 * NON], bias[NON], x[3 * NON];
  const int* dofs[NON];
  int nd[NON], id[NON], count = 0;                // (only those that touch, packed: the GPU's threads go through them together)
  // reply: the velocities a unit torque or force on this body gives, if there are several contacts on it
  auto contact = [&](int i, V3 p, float sep, const V3* d, const int* dof, int n, const float (*reply)[NV]) {
    if (sep >= 0.03f || count == NON) return;
    int r = 3 * count;
    id[count] = i;
    dofs[count] = dof;
    nd[count] = n;
    // apart: it may close the gap in this step. Overlapping: pushed out, at most at 0.4 m/s
    bias[count++] = sep > 0 ? sep / DT : -fminf(0.2f * fmaxf(-sep - 0.0005f, 0.f) / DT, 0.4f);
    for (int m = 0; m < 3; ++m, ++r) {
      V3 t = cross(p, d[m]);
      if (!reply) for (int j = 0; j < NV; ++j) W[r][j] = 0;
      for (int j = 0; j < n; ++j) {
        const float* a = axes[dof[j]];
        J[r][j] = t.x * a[0] + t.y * a[1] + t.z * a[2] + d[m].x * a[3] + d[m].y * a[4] + d[m].z * a[5];
        if (!reply) W[r][dof[j]] = J[r][j];
      }
      if (reply)
        for (int j = 0; j < NV; ++j) W[r][j] = t.x * reply[0][j] + t.y * reply[1][j] + t.z * reply[2][j] + d[m].x * reply[3][j] + d[m].y * reply[4][j] + d[m].z * reply[5][j];
      else solve_chain(f, W[r], dof, n);
      float diag = 0;
      for (int j = 0; j < n; ++j) diag += J[r][j] * W[r][dof[j]];
      inv[r] = 1.f / (1.02f * diag + 1e-9f);
      x[r] = 0.9f * E.impulses[3 * i + m];
      for (int j = 0; j < NV; ++j) v[j] += W[r][j] * x[r];
    }
  };
  // the pine it could run into: the nearest, for the ball (or ski tip) that is closest to it
  float off = off_middle(E.snow, base.x, base.y), near = 0.03f, px = 0, py = 0;
  V3 tree = v3(0, 0, 0);
  int hit = -1;
  bool pines = fabsf(off) > SNOW_PINE_FROM - 0.6f;
  V3 tip[NBALL + 2];
  for (int s = 0; s < 2; ++s) {
    float q[4], h;
    for (int k = 0; k < 4; ++k) q[k] = LINK(ski_link[s], 3 + k);
    V3 c = v3(LINK(ski_link[s], 0), LINK(ski_link[s], 1), LINK(ski_link[s], 2));
    V3 along = rotate(q, v3(1, 0, 0)), across = rotate(q, v3(0, 1, 0));
    tip[NBALL + s] = c + SKI_X * along;
    V3 at[4], up[4];
    float sep[4];
    bool any = false;
    for (int k = 0; k < 4; ++k) {
      at[k] = c + rotate(q, v3(k < 2 ? SKI_X : -SKI_X, k & 1 ? SKI_Y : -SKI_Y, -SKI_Z));
      up[k] = snow_normal(E, at[k].x, at[k].y, &h);
      sep[k] = (at[k].z - h) * up[k].z;
      any |= sep[k] < 0.03f;
    }
    if (!any) continue;
    float reply[6][NV];
    for (int m = 0; m < 6; ++m) {
      for (int j = 0; j < NV; ++j) reply[m][j] = 0;
      for (int j = 0; j < NDOF; ++j) reply[m][ski_dof[s][j]] = axes[ski_dof[s][j]][m];
      solve_chain(f, reply[m], ski_dof[s], NDOF);
    }
    for (int k = 0; k < 4; ++k) {
      V3 n = up[k], t = unit(along - dot(along, n) * n), l = cross(n, t);
      // carving: on its edge a ski's waist bends its track into the turn, so its two ends point along an arc
      float bend = clampf(-dot(across, n), -0.9f, 0.9f) / SIDECUT * (k < 2 ? SKI_X : -SKI_X);
      t = unit(t + bend * l);
      V3 d[3] = {n, t, cross(n, t)};
      contact(4 * s + k, at[k], sep[k], d, ski_dof[s], NDOF, reply);
    }
  }
  for (int b = 0; b < NBALL; ++b) {
    float q[4], h;
    int l = ball_link[b];
    for (int k = 0; k < 4; ++k) q[k] = LINK(l, 3 + k);
    V3 c = tip[b] = v3(LINK(l, 0), LINK(l, 1), LINK(l, 2)) + rotate(q, v3(ball_at[b][0], ball_at[b][1], ball_at[b][2]));
    if (dot(c - v3(base.x, base.y, hsnow), nbase) > ball_radius[b] + 0.06f) continue;      // (well over the snow's plane under the trunk)
    V3 n = snow_normal(E, c.x, c.y, &h), t = unit(cross(v3(0, 1, 0), n)), d[3] = {n, t, cross(n, t)};
    contact(NP + b, c - ball_radius[b] * n, (c.z - h) * n.z - ball_radius[b], d, ball_dof[b], ball_dofs[b], nullptr);
  }
  if (pines)
    for (int i = (int)floorf(base.x / SNOW_PINE_CELL) - 1, k = 0; k < 4; ++k) {
      float tx, ty, size;
      if (!snow_pine(E.snow, i + k, off > 0 ? 1 : -1, &tx, &ty, &size)) continue;
      for (int b = 0; b < NBALL + 2; ++b) {
        float dx = tip[b].x - tx, dy = tip[b].y - ty, d = sqrtf(dx * dx + dy * dy) - 0.09f * size - (b < NBALL ? ball_radius[b] : 0.01f);
        if (d < near) { near = d; hit = b; px = dx; py = dy; }
      }
    }
  V3 out = v3(px, py, 0);
  int what_hit = PINE;
  if (E.snow.hard > 0.f) {                                               // stones: balls, half in the snow
    const Ramps none = {{0, 0, 1, 0, 0, -100000}, {0, 0, 1, 0, 0, -100000}};
    float a, b_;
    for (int i = (int)floorf(base.x / SNOW_STONE_CELL) - 1, k = 0; k < 6; ++k) {
      float tx, ty, r;
      if (!snow_stone(E.snow, i + k / 2, k & 1, &tx, &ty, &r) || fabsf(tx - base.x) + fabsf(ty - base.y) > 1.2f) continue;
      V3 m = v3(tx, ty, snow_height(E.snow, none, tx, ty, &a, &b_) + SNOW_STONE_SUNK * r);
      for (int b = 0; b < NBALL + 2; ++b) {
        V3 from = tip[b] - m;
        float d = sqrtf(dot(from, from)) - r - (b < NBALL ? ball_radius[b] : 0.01f);
        if (d < near) { near = d; hit = b; out = from; what_hit = STONE; }
      }
    }
    if (E.phase == RIDING && E.phase_time > 40)                          // bunnies: who touches one stumbles (not just after getting up)
      for (int i = (int)floorf(base.x / SNOW_BUNNY_CELL) - 1, k = 0; k < 6; ++k) {
        float bx, by, up, to;
        int id_ = 2 * (i + k / 2) + (k & 1);
        if (id_ < 0 || id_ > 63 || (E.gone[id_ >> 5] >> (id_ & 31) & 1u)) continue;
        if (!snow_bunny(E.snow, i + k / 2, k & 1, STEP_DT * E.tick, &bx, &by, &up, &to) || fabsf(bx - base.x) + fabsf(by - base.y) > 1.2f) continue;
        V3 m = v3(bx, by, snow_height(E.snow, none, bx, by, &a, &b_) + SNOW_BUNNY_RADIUS + up);
        for (int b = 0; b < NBALL + 2; ++b) {
          V3 from = tip[b] - m;
          if (dot(from, from) < (SNOW_BUNNY_RADIUS + (b < NBALL ? ball_radius[b] : 0.01f)) * (SNOW_BUNNY_RADIUS + (b < NBALL ? ball_radius[b] : 0.01f))) { E.crashed = BUNNY; E.gone[id_ >> 5] |= 1u << (id_ & 31); }
        }
      }
  }
  if (hit >= 0) {
    V3 n = unit(out), side = unit(cross(v3(0, 0, 1), n)), d[3] = {n, side, cross(n, side)};
    contact(NC - 1, tip[hit] - (hit < NBALL ? ball_radius[hit] : 0.01f) * n, near, d, hit < NBALL ? ball_dof[hit] : ski_dof[hit - NBALL],
            hit < NBALL ? ball_dofs[hit] : NDOF, nullptr);
  }
  for (int it = 0; it < 6; ++it)
    for (int i = 0; i < count; ++i) {
      const int* dof = dofs[i];
      bool ski = id[i] < NP;
      float along = ski ? E.mu_along : MU_BODY, across = ski ? E.mu_across : MU_BODY;
      for (int m = 0; m < 3; ++m) {
        int r = 3 * i + m;
        float jv = m == 0 ? bias[i] : 0.f;
        for (int j = 0; j < nd[i]; ++j) jv += J[r][j] * v[dof[j]];
        float limit = (m == 1 ? along : across) * x[3 * i];
        float next = x[r] - inv[r] * jv;
        next = m == 0 ? fmaxf(next, 0.f) : clampf(next, -limit, limit);
        float dx = next - x[r];
        x[r] = next;
        for (int j = 0; j < NV; ++j) v[j] += W[r][j] * dx;
      }
    }
  for (int i = 0; i < NV; ++i) A.velocity[i * A.N + e] = v[i];
  float force[4] = {};                                                   // on the left ski, the right one, the body, by a pine
  for (int r = 0; r < NR; ++r) E.impulses[r] = 0;
  for (int i = 0; i < count; ++i) {
    for (int m = 0; m < 3; ++m) E.impulses[3 * id[i] + m] = x[3 * i + m];
    int what = id[i] < 4 ? 0 : id[i] < NP ? 1 : id[i] < NP + NBALL_FALL ? 2 : id[i] == NC - 1 ? 3 : -1;     // (its knees may touch)
    if (what >= 0) force[what] += x[3 * i];
  }
  E.contact[0] = force[0] > 1e-5f;
  E.contact[1] = force[1] > 1e-5f;
  E.touched = force[2] > 1e-5f;
  if (force[3] > 0.25f && !E.crashed) E.crashed = what_hit;                                   // [N s]: the whole duck stopped from 0.3 m/s
}

__device__ void quat_mul(const float* a, const float* b, float* o) {
  o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
  o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
  o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
  o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}

// Seconds until a duck that flies from p with velocity v stands on the snow again
__device__ float landing_time(const Env& E, V3 p, V3 v) {
  float a, b;
  for (float t = 0.04f; t < 1.6f; t += 0.04f) {
    V3 q = p + t * v - v3(0, 0, 0.5f * E.gravity * t * t);
    if (q.z - STAND_HEIGHT < snow_height(E.snow, E.ramps, q.x, q.y, &a, &b)) return t - 0.02f;
  }
  return 1.6f;
}

// where the trunk's up belongs: between the vertical and the snow's normal, and into the turn, as its forces balance
__device__ void set_lean(Env& E, V3 v, V3 n) {
  float vh = sqrtf(v.x * v.x + v.y * v.y) + 1e-6f, a = clampf(1.1f * E.turn * vh / E.gravity, -1.5f, 1.5f) / vh;
  V3 l = unit(unit(v3(0, 0, 1) + n) + v3(-a * v.y, a * v.x, 0));
  E.lean[0] = l.x; E.lean[1] = l.y; E.lean[2] = l.z;
}

__device__ void reset(const Args& A, int e, Env& E, bool first) {
  unsigned& g = E.rng;
  float level = *A.level, hard = level * uniform(g);    // each run its own difficulty, up to the curriculum's
  if (!A.manual) {
    E.snow.seed = (unsigned)(uniform(g) * 16777216.f);
    E.snow.slope = uniform(g, 0.17f, 0.24f + 0.21f * level);        // (the game's: 0.30 to 0.42)
    E.snow.hard = 0;                                                // (gates, stones and bunnies are the player's business)
    E.snow.bump = uniform(g, 0.f, 0.004f + 0.026f * hard);
    E.snow.kick = hard;
    E.snow.wind = fminf(1.f, 1.5f * level) * uniform(g);
    E.gravity = uniform(g, 4.5f, 5.5f);
    E.mu_along = uniform(g, 0.02f, 0.05f);
    E.mu_across = uniform(g, 1.2f, 1.8f);
    E.drag = uniform(g, 0.05f, 0.09f);
  }
  // anywhere on the course, already moving, some of them in the air
  float px = A.manual ? 1.f : uniform(g, 0.f, 60.f), from = A.manual ? 0.f : uniform(g, -1.6f, 1.6f);
  if (A.manual && !first && isfinite(STATE(4) + STATE(5))) px = STATE(4);           // (up again where it fell)
  E.coach_cell = snow_cell(px);
  Kicker K = snow_kicker(E.snow, E.coach_cell);
  bool at_ramp = !A.manual && K.height > 0 && uniform(g) < 0.6f;  // (most of them just before a jump ramp)
  if (at_ramp && level > 0.25f) {                                 // (big ones, once there are tricks to practise)
    float kick = E.snow.kick;
    E.snow.kick = uniform(g, 0.6f, 1.f);
    K.height *= E.snow.kick / kick;
  }
  bool tumble = !A.manual && !at_ramp && level > 0.1f && uniform(g) < 0.35f;        // (some start as fallen ones)
  if (tumble) from *= 1.7f;                                       // (also high up a bank)
  float yc, d1, d2, py, yaw = A.manual ? 0.f : at_ramp ? uniform(g, -0.12f, 0.12f) : uniform(g, -0.4f, 0.4f);
  if (at_ramp) {
    float back = uniform(g, 0.3f, 3.f), side = uniform(g, -0.5f, 0.5f);
    px = K.x - back * K.c - side * K.s;
    py = K.y - back * K.s + side * K.c;
    yaw += atan2f(K.s, K.c);
  } else {
    snow_course(E.snow, px, &yc, &d1, &d2);
    if (A.manual) from = snow_lane(E.snow, px);
    py = yc + from * sqrtf(1.f + d1 * d1);
    yaw += atanf(d1);
  }
  E.ramps = snow_ramps(E.snow, px);
  float speed = A.manual ? 1.f : uniform(g, 0.3f, 2.f + 2.5f * level);
  float drop = !A.manual && uniform(g) < 0.25f ? uniform(g, 0.02f, 0.05f + 0.25f * level) : 0.004f;
  float h;
  V3 n = snow_normal(E, px, py, &h);
  V3 forward = v3(cosf(yaw), sinf(yaw), 0);
  forward = unit(forward - dot(forward, n) * n);
  // the base: x along forward, z along the snow's normal
  V3 side = cross(n, forward);
  float m00 = forward.x, m10 = forward.y, m20 = forward.z, m01 = side.x, m11 = side.y, m21 = side.z, m02 = n.x, m12 = n.y, m22 = n.z;
  float w = 0.5f * sqrtf(fmaxf(1e-6f, 1 + m00 + m11 + m22)), k = 0.25f / w;
  float q[4] = {(m21 - m12) * k, (m02 - m20) * k, (m10 - m01) * k, w};
  float tilt = A.manual ? 0.f : tumble ? 1.f : 0.1f, t[4] = {uniform(g, -tilt, tilt), uniform(g, -tilt, tilt), tumble ? uniform(g, -1.f, 1.f) : 0.f,
                                                             tumble ? uniform(g, -0.3f, 0.3f) : 1.f}, r[4];
  quat_mul(q, t, r);
  float len = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]) + 1e-6f;
  for (int i = 0; i < 4; ++i) STATE(i) = r[i] / len;
  V3 p = v3(px, py, h) + (tumble ? uniform(g, 0.14f, 0.3f) : STAND_HEIGHT + drop) * n;
  STATE(4) = p.x; STATE(5) = p.y; STATE(6) = p.z;
  float loose = A.manual ? 0.f : tumble ? 0.5f : 0.1f;
  for (int j = 0; j < NJ; ++j) {
    STATE(7 + j) = clampf(q0[j] + (j == MOUTH ? 0.f : uniform(g, -loose, loose)), joint_lo[j], joint_hi[j]);
    STATE(7 + NJ + 6 + j) = 0;
  }
  for (int i = 0; i < NR; ++i) E.impulses[i] = 0;
  for (int i = 0; i < NA; ++i) E.last_action[i] = E.prev_action[i] = 0;
  E.age = first && !A.manual ? (int)uniform(g, 0.f, 900.f) : 0;    // (the first episodes end at different times)
  // practice runs are short, so that there are many: 4.4 s
  E.coach = at_ramp ? (uniform(g) < 0.75f ? 1 : 2) : 0;
  E.let_go = uniform(g, 1.2f, 1.62f);
  if (at_ramp) { E.age = 780; speed = fmaxf(speed, uniform(g, 1.5f, 1.5f + 3.f * level)); }
  if (tumble) E.age = 700;
  V3 v = speed * forward;
  float roll = A.manual ? 0.f : tumble ? 9.f : 0.5f;
  for (int i = 0; i < 3; ++i) STATE(7 + NJ + i) = uniform(g, -roll, roll);
  STATE(7 + NJ + 3) = v.x; STATE(7 + NJ + 4) = v.y; STATE(7 + NJ + 5) = v.z;
  E.air = 0;
  E.leave = 20;
  E.still = 0;
  E.boost = at_ramp && uniform(g) < 0.2f * level ? BOOST_STEPS / 2 : 0;
  E.pop = E.hop = 0;
  E.contact[0] = E.contact[1] = 0;
  E.phase = tumble ? TUMBLING : RIDING;
  E.help = A.level[1] * uniform(g, 0.6f, 1.2f);
  E.phase_time = E.tries = E.touch = E.stood = E.touched = E.crashed = 0;
  E.steer = E.steer_target = E.crouch = E.jump = 0;
  E.want = yaw;
  E.turn = 0;
  set_lean(E, v, n);
  E.wish = E.wish_time = E.trick = E.landed = 0;
  E.turned = E.landing = 0;
  E.player = (int)uniform(g, 0.f, 2.6f);
  E.player_time = 0;
  E.aim = 0;
  E.jump_phase = 0;
  E.jump_time = (int)uniform(g, 25.f, 150.f);
}

// The bunny nearest to where it is going, up to 7 m away and 35 degrees aside, or straight ahead
__device__ void throw_ball(Env& E, V3 p, V3 v) {
  const Ramps none = {{0, 0, 1, 0, 0, -100000}, {0, 0, 1, 0, 0, -100000}};
  float vh = sqrtf(v.x * v.x + v.y * v.y), a, b;
  V3 dir = vh > 0.3f ? (1.f / vh) * v3(v.x, v.y, 0) : v3(cosf(E.want), sinf(E.want), 0), from = p + 0.12f * dir + v3(0, 0, 0.10f);
  V3 to = THROW * 0.9f * dir + v3(0, 0, v.z + 1.0f);
  float best = 1e9f;
  for (int i = (int)floorf(p.x / SNOW_BUNNY_CELL) - 1, k = 0; k < 6; ++k) {
    int id = 2 * (i + k / 2) + (k & 1);
    if (id < 0 || id > 63 || (E.gone[id >> 5] >> (id & 31) & 1u)) continue;
    float T = 0, x, y, up, side;
    V3 rel = v3(0, 0, 0);
    bool there = true;
    for (int m = 0; m < 3 && there; ++m) {                               // (where it will be when the ball arrives)
      there = snow_bunny(E.snow, i + k / 2, k & 1, STEP_DT * E.tick + T, &x, &y, &up, &side);
      if (there) { rel = v3(x, y, snow_height(E.snow, none, x, y, &a, &b) + SNOW_BUNNY_RADIUS + up) - from; T = sqrtf(dot(rel, rel)) / THROW; }
    }
    float far = sqrtf(rel.x * rel.x + rel.y * rel.y), ahead = rel.x * dir.x + rel.y * dir.y;
    if (!there || far > 7.f || far < 0.2f || ahead < 0.82f * far || far >= best) continue;
    best = far;
    to = (1.f / T) * rel + v3(0, 0, 0.5f * E.gravity * T);
  }
  E.ball[0] = from.x; E.ball[1] = from.y; E.ball[2] = from.z; E.ball[3] = to.x; E.ball[4] = to.y; E.ball[5] = to.z;
  E.ball_time = 60;
}

// Presents it skis over, the snowball in the air
__device__ void play(const Args& A, int e, Env& E, V3 p) {
  const Ramps none = {{0, 0, 1, 0, 0, -100000}, {0, 0, 1, 0, 0, -100000}};
  float x, y, a, b;
  for (int k = 0; k < 2; ++k) {
    int i = (int)floorf(p.x / SNOW_GIFT_CELL + 0.1f) - k;
    if (i <= E.gift_last || !snow_gift(E.snow, i, &x, &y) || (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y) > 0.28f * 0.28f || p.z - snow_height(E.snow, none, x, y, &a, &b) > 0.45f) continue;
    E.gift_last = i;
    E.boosts = min(E.boosts + 1, MOST_BOOSTS);
    LOG(L_GIFTS, 1);
    break;
  }
  if (E.ball_time > 0) {
    if (E.ball_time == 60) LOG(L_THROWN, 1);
    --E.ball_time;
    V3 at = v3(E.ball[0], E.ball[1], E.ball[2]), u = v3(E.ball[3], E.ball[4], E.ball[5]), go = STEP_DT * u - v3(0, 0, 0.5f * E.gravity * STEP_DT * STEP_DT), next = at + go;
    for (int i = (int)floorf(next.x / SNOW_BUNNY_CELL) - 1, k = 0; k < 6; ++k) {
      int id = 2 * (i + k / 2) + (k & 1);
      float up, side;
      if (id < 0 || id > 63 || (E.gone[id >> 5] >> (id & 31) & 1u) || !snow_bunny(E.snow, i + k / 2, k & 1, STEP_DT * E.tick, &x, &y, &up, &side)) continue;
      V3 m = v3(x, y, snow_height(E.snow, none, x, y, &a, &b) + SNOW_BUNNY_RADIUS + up) - at;
      V3 off = m - clampf(dot(m, go) / dot(go, go), 0.f, 1.f) * go;
      if (dot(off, off) < 0.20f * 0.20f) { E.gone[id >> 5] |= 1u << (id & 31); E.ball_time = 0; LOG(L_HITS, 1); }
    }
    if (next.z < snow_height(E.snow, snow_ramps(E.snow, next.x), next.x, next.y, &a, &b)) E.ball_time = 0;
    E.ball[0] = next.x; E.ball[1] = next.y; E.ball[2] = next.z; E.ball[5] -= E.gravity * STEP_DT;
  }
}

__device__ void commands(const Args& A, int e, Env& E, V3 p, V3 v) {
  unsigned& g = E.rng;
  float vh = sqrtf(v.x * v.x + v.y * v.y), here = course_heading(E.snow, p.x);
  if (A.manual) {                       // the player: steer, crouch held or not (letting go jumps)
    const float* c = A.command + 5 * e;
    E.steer_target = E.phase == RIDING ? clampf(c[0], -1.f, 1.f) : 0.f;      // (steering waits until it is up)
    int act = (int)(c[2] + 0.5f);
    if (act >= SPIN_LEFT && act <= BACK_FLIP) { E.wish = act; E.wish_time = 25; }      // (a press counts for half a second)
    else if (E.wish_time > 0 && --E.wish_time == 0) E.wish = NONE;
    if (act == ACT_BOOST && E.boosts > 0 && E.boost == 0 && E.phase == RIDING) { --E.boosts; E.boost = BOOST_STEPS; LOG(L_BOOSTS, 1); }
    if (act == ACT_THROW && E.ball_time == 0 && E.phase == RIDING) throw_ball(E, p, v);
    bool held = c[1] > 0.5f && E.phase == RIDING;
    if (held) E.jump_phase = 1;
    else if (E.jump_phase == 1) { E.jump_phase = 2; E.jump_time = JUMP_STEPS; E.pop = 0; LOG(L_JUMPS, 1); }
    else if (E.jump_phase == 2 && --E.jump_time <= 0) { E.jump_phase = 0; LOG(L_POP, E.pop); }
  } else {
    float to;                           // the heading this player would like
    if (E.coach) {                      // as a player takes a ramp: at its middle, crouched on it, up at its lip
      const Kicker& K = E.ramps.here.cell == E.coach_cell ? E.ramps.here : E.ramps.next;
      float dx = p.x - K.x, dy = p.y - K.y, x = dx * K.c + dy * K.s, side = -dx * K.s + dy * K.c;
      bool there = K.cell == E.coach_cell;
      to = atan2f(K.s, K.c) - (x < 0 ? clampf(1.3f * side / fmaxf(-x, 0.8f), -0.6f, 0.6f) : 0.f);
      if (E.coach == 1 && there) {
        if (E.jump_phase == 0 && x > -0.6f && x < E.let_go) E.jump_phase = 1;
        else if (E.jump_phase == 1 && x >= E.let_go) { E.jump_phase = 2; E.jump_time = JUMP_STEPS; E.pop = 0; LOG(L_JUMPS, 1); }
        else if (E.jump_phase == 2 && --E.jump_time <= 0) { E.jump_phase = 0; LOG(L_POP, E.pop); }
      }
      if (!there || (x > 2.4f && E.jump_phase == 0 && !E.trick)) { E.coach = 0; E.jump_time = 80; }
    } else {                            // along the course, from one side to the other
      if (--E.player_time <= 0) {
        E.player_time = (int)uniform(g, 40.f, 160.f);
        E.aim = uniform(g, -1.5f, 1.5f);
        if (E.player == 2) { float u = uniform(g); E.steer_target = u < 0.25f ? 0.f : u < 0.45f ? 1.f : u < 0.65f ? -1.f : uniform(g, -1.f, 1.f); }
      }
      float off = off_middle(E.snow, p.x, p.y);
      to = course_heading(E.snow, p.x + 0.6f * fmaxf(vh, 1.f) * cosf(here)) + clampf(0.9f * (E.aim - off), -0.7f, 0.7f);
      if (--E.jump_time <= 0) {
        if (E.jump_phase == 2) LOG(L_POP, E.pop);
        E.jump_phase = (E.jump_phase + 1) % 3;
        E.jump_time = E.jump_phase == 0 ? (int)uniform(g, 40.f, 200.f)
                    : E.jump_phase == 1 ? (int)uniform(g, 15.f, 75.f) : JUMP_STEPS;
        if (E.jump_phase == 2) { E.pop = 0; LOG(L_JUMPS, 1); }
      }
    }
    if (E.player != 2 || E.coach) {
      float d = wrap(to - E.want);
      E.steer_target = E.player == 1 ? (fabsf(d) > 0.12f ? (d > 0 ? 1.f : -1.f) : 0.f) : clampf(2.2f * d, -1.f, 1.f);
    }
  }
  E.steer += clampf(E.steer_target - E.steer, -0.08f, 0.08f);       // (as a thumb moves: 4 a second)
  E.crouch = E.jump_phase == 1;
  E.jump = E.jump_phase == 2;
  // steering turns the heading to follow; let go, it drifts to the course's
  bool ground = E.contact[0] || E.contact[1];
  float course = vh > 0.3f ? atan2f(v.y, v.x) : E.want;
  if (E.phase != RIDING) { E.want = here; E.turn = 0; }
  else if (!ground && E.air > 3 && E.leave > 0) { E.want = course; E.turn = 0; }
  else {
    float rest = 1.f - fabsf(E.steer), back = clampf(0.7f * wrap(here - E.want), -0.5f, 0.5f);
    E.turn = E.steer * fminf(TURN_RATE, TURN_ACCEL / fmaxf(vh, 0.5f)) + rest * back;
    float next = E.want + STEP_DT * E.turn;
    if (vh > 0.8f) next = course + clampf(wrap(next - course), -0.6f, 0.6f);       // (not further than it can follow)
    // up a bank it may point less and less far from the course: whoever holds an arrow rides along it, not up until it stops
    float over = wrap(next - here), aside = off_middle(E.snow, p.x, p.y);
    float most = OFF_COURSE * clampf((BANK_TOP - (over > 0 ? aside : -aside)) / 1.4f, 0.f, 1.f);
    if (fabsf(over) > most) {
      next = here + (over > 0 ? most : -most);
      E.turn = clampf(wrap(next - E.want) / STEP_DT, -TURN_RATE, TURN_RATE);
    }
    E.want = wrap(next);
  }
}

__global__ void k_post(Args A) {
  WORLD
  float q[4], joint[NJ];
  for (int i = 0; i < 4; ++i) q[i] = STATE(i);
  for (int j = 0; j < NJ; ++j) joint[j] = STATE(7 + j);
  V3 p = v3(STATE(4), STATE(5), STATE(6)), w = v3(STATE(7 + NJ), STATE(8 + NJ), STATE(9 + NJ));
  V3 v = v3(STATE(10 + NJ), STATE(11 + NJ), STATE(12 + NJ));
  bool finite = isfinite(p.x + p.y + p.z + v.x + v.y + v.z + joint[0] + w.x + w.y + w.z);
  if (finite && snow_cell(p.x) != E.ramps.here.cell) E.ramps = snow_ramps(E.snow, p.x);
  float h;
  V3 n = snow_normal(E, p.x, p.y, &h), up = rotate(q, v3(0, 0, 1)), forward = rotate(q, v3(1, 0, 0));
  float speed = sqrtf(dot(v, v)), vh = sqrtf(v.x * v.x + v.y * v.y);
  bool ground = E.contact[0] || E.contact[1];
  bool upside = up.z < 0.25f || dot(up, n) < 0.25f, flipping = E.trick >= FRONT_FLIP;
  E.touch = E.touched ? E.touch + 1 : 0;
  bool lost = !finite || speed > 15.f || fabsf(off_middle(E.snow, p.x, p.y)) > (A.manual ? 11.f : 5.5f);
  bool trip = A.manual && A.command[5 * e + 3] > 0.5f;                   // (to test wipeouts)
  if (E.crashed == BUNNY && E.phase == RIDING) trip = true;
  if (trip) { V3 s = cross(v3(0, 0, 1), v); STATE(7 + NJ) += 4.f * s.x; STATE(8 + NJ) += 4.f * s.y; STATE(9 + NJ) += 3.f; STATE(12 + NJ) += 0.8f; }
  bool fell = E.phase == RIDING && !lost && (trip || (upside && (ground || !flipping)) || E.touch >= 2 || E.crashed);
  if (E.crashed) { LOG(L_CRASHES, 1); if (E.phase == RIDING) LOG(E.crashed == STONE ? L_STONES : E.crashed == BUNNY ? L_BUNNIES : L_CRASHES, E.crashed != PINE); E.crashed = 0; }

  // ---- rewards (a second)
  float course = atan2f(v.y, v.x), yaw = atan2f(forward.y, forward.x);
  float off = wrap(course - E.want), slip = wrap(yaw - course), moving = clampf(speed - 0.3f, 0.f, 1.f);
  float r = 1.f;
  V3 lean = v3(E.lean[0], E.lean[1], E.lean[2]), tilt = cross(up, lean);
  r += flipping && !ground ? 1.f : 1.5f * expf(-dot(tilt, tilt) / 0.10f);
  r += moving * (ground ? 2.0f * expf(-off * off / 0.08f) + 0.5f * expf(-fabsf(off) / 0.6f) : E.leave > 0 ? 1.7f : 0.6f);
  if (ground || E.leave > 0)
    r += moving * (E.trick && !ground ? 1.5f : 0.5f * expf(-slip * slip / 0.1f) + 1.0f * expf(-slip * slip / 0.012f));   // (carving, not skidding)
  r += 1.5f * clampf(speed / 5.f, 0.f, 1.f);
  // the skis: parallel, and apart from each other
  float qs[2][4]; V3 sp[2], sf[2];
  for (int s = 0; s < 2; ++s) {
    for (int k = 0; k < 4; ++k) qs[s][k] = LINK(ski_link[s], 3 + k);
    sp[s] = v3(LINK(ski_link[s], 0), LINK(ski_link[s], 1), LINK(ski_link[s], 2));
    sf[s] = rotate(qs[s], v3(1, 0, 0));
  }
  V3 mid = unit(sf[0] + sf[1]), cr = cross(sf[0], sf[1]);
  float gap = dot(sp[0] - sp[1], cross(up, mid));                       // left minus right
  r -= 1.0f * dot(cr, cr) + 20.f * clampf(0.055f - gap, 0.f, 0.05f) + 10.f * clampf(gap - 0.13f, 0.f, 0.1f);
  float su[2] = {dot(rotate(qs[0], v3(0, 0, 1)), n), dot(rotate(qs[1], v3(0, 0, 1)), n)};
  float tuck = dot(p - 0.5f * (sp[0] + sp[1]), up);                     // the trunk's height over its skis
  float target = E.crouch > 0 ? CROUCH : STAND, dh = tuck - target;
  if (ground && !E.jump) r += 1.0f * expf(-dh * dh / (0.015f * 0.015f)) + 0.5f * (E.contact[0] && E.contact[1]);
  else r += E.leave > 0 ? 1.2f : -0.5f;                                 // (a jump costs nothing, hopping through a turn does)
  float rise = dot(v, n);
  float popped = 0;
  if (E.jump) {
    r += 14.0f * clampf(rise, 0.f, 1.8f);
    popped = 1.5f * *A.level * (clampf(rise, E.pop, 1.8f) - fminf(E.pop, 1.8f));   // (for the fastest rise of this push-off)
    E.pop = fmaxf(E.pop, rise);
  } else if (ground) {
    r -= 0.5f * clampf(rise - 0.4f, 0.f, 1.f);
  }
  float rate = 0, pose = 0, fast = 0;
  for (int i = 0; i < NA; ++i) { float d = E.last_action[i] - E.prev_action[i]; rate += d * d; }
  for (int j = 0; j < NJ; ++j) {
    float d = joint[j] - q0[j], s = STATE(13 + NJ + j);
    pose += pose_weight[j] * d * d;
    fast += s * s;
  }
  r -= 0.02f * rate + pose * (E.trick ? 0.3f : 1.f) + 0.0005f * fast + (E.trick || E.phase ? 0.f : 0.02f * (w.x * w.x + w.y * w.y));
  // a trick: tucked in the air; a bonus once it has ridden away from it
  float bonus = popped;
  if (E.trick && !ground) r += 1.5f * expf(-(tuck - 0.082f) * (tuck - 0.082f) / (0.015f * 0.015f));
  if (E.trick && ground) {
    bool full = fabsf(TURN - E.turned) < 0.6f;
    if (full && !fell) E.landed = E.trick < FRONT_FLIP ? 1 : 2;
    if (!full) bonus -= 0.5f;
    E.trick = NONE;
    E.age = min(E.age, 1000 - 30);                                       // (time to show that it stays up)
    E.wish_time = 0;
    E.air = 0;
    E.pop = 0;
    E.jump_time = max(E.jump_time, 30);
    E.landing = 0;
    E.turned = 0;
    E.axis[0] = 25;                                                      // steps until it counts
  } else if (E.landed && --E.axis[0] <= 0) {
    LOG(E.landed == 1 ? L_SPINS_LANDED : L_FLIPS_LANDED, 1);
    bonus += 1.f;
    E.landed = 0;
  }
  // a jump pays once it has landed and ridden on
  if (fell || E.phase != RIDING) E.hop = 0;
  else if (E.jump) { E.hop = fmaxf(E.hop, fminf(rise, 1.8f)); E.hop_time = 15; }
  else if (E.hop > 0 && ground && --E.hop_time <= 0) { bonus += JUMP_PAY * *A.level * E.hop; E.hop = 0; }      // (little at first: landing comes before leaping)
  if (E.phase == TUMBLING) r = bonus = 0;                                // (limp: nothing it could do)
  if (E.phase == RISING) {                                               // on its skis, up, facing down the course; much less than riding pays
    bonus = 0;
    r = 1.0f * dot(up, n) + 1.0f * clampf((p.z - h) * n.z / STAND, 0.f, 1.f) + 0.4f * (su[0] + su[1]) + 0.3f * cosf(wrap(yaw - course_heading(E.snow, p.x)))
      + 0.3f * (E.contact[0] + E.contact[1]) * (up.z > 0.5f) - 0.01f * rate - 0.0002f * fast;
  }
  float reward = STEP_DT * r - (fell ? 2.f : 0.f) + bonus;

  // ---- the air
  {
    const Kicker& K = E.ramps.here;
    float x = (p.x - K.x) * K.c + (p.y - K.y) * K.s, y = -(p.x - K.x) * K.s + (p.y - K.y) * K.c;
    bool ramp = K.height > 0 && x > 0 && x < SNOW_KICK_LENGTH + 0.2f && fabsf(y) < SNOW_KICK_HALF_WIDTH + 0.4f;
    if (E.jump || ramp || E.phase) E.leave = 8;
    else if (!ground && E.leave > 0) E.leave = 3;                        // (as long as the flight lasts, then it is over)
    else if (E.leave > 0) --E.leave;
  }
  if (!ground) ++E.air;
  else {
    if (E.air > 5 && E.phase == RIDING) { LOG(L_AIRS, 1); LOG(L_MAXAIR, E.air * STEP_DT); }
    E.air = 0;
  }

  // ---- a wipeout: it tumbles until it lies still, hops up and stands
  bool failed = false;
  E.still = E.phase == RIDING && speed < 0.25f ? E.still + 1 : 0;
  if (A.manual && E.still >= STUCK) failed = true;
  ++E.phase_time;
  if (fell) {
    LOG(L_FALL, 1);
    E.phase = TUMBLING;
    E.phase_time = E.tries = E.trick = E.landed = E.wish = E.wish_time = E.jump_phase = 0;
    E.age = min(E.age, 1000 - 250);
  } else if (E.phase == TUMBLING) {
    if (E.phase_time >= 90 || (E.phase_time >= 30 && speed < 0.7f && dot(w, w) < 16.f)) {
      float to = course_heading(E.snow, p.x), sp_ = clampf(v.x * cosf(to) + v.y * sinf(to), 0.8f, 2.5f);
      if (A.manual) E.help = E.tries >= 1 ? 1.f : A.level[1];            // (a player waits for one try of its own)
      if (E.help > 0.f) {
        V3 d = v3(cosf(to), sinf(to), 0), hop = sp_ * unit(d - dot(d, n) * n) + 1.35f * n;
        v = v + E.help * (hop - v);
        STATE(10 + NJ) = v.x; STATE(11 + NJ) = v.y; STATE(12 + NJ) = v.z;
      }
      E.phase = RISING;
      E.phase_time = E.stood = E.air = 0;
      if (E.help > 0.f) E.contact[0] = E.contact[1] = 0;
      E.want = to;
      E.landing = E.help * 2.7f / E.gravity;
      if (E.tries++ == 0) LOG(L_RISES, 1);
    }
  } else if (E.phase == RISING) {
    float aside = wrap(yaw - course_heading(E.snow, p.x));
    E.stood = ground && !E.touched && dot(up, n) > 0.8f && tuck > 0.06f && fabsf(aside) < OFF_COURSE ? E.stood + 1 : 0;
    if (E.stood >= 8) {
      LOG(L_RISEN, 1);
      LOG(L_RISE_TIME, E.phase_time * STEP_DT);
      E.phase = RIDING;
      E.phase_time = 0;
      E.want = yaw;
      E.touch = 0;
      bonus = 1.f;
      reward += bonus;
      E.jump_time = max(E.jump_time, 40);
    } else if (E.phase_time > 60 + 140 * (1.f - E.help)) {               // (4 s)
      if (E.tries >= 3) failed = true;
      else { E.phase = TUMBLING; E.phase_time = 75; }                    // (again, soon)
    }
  }
  if (lost || (failed && !A.manual)) reward = -2.f;

  ++E.age;
  ++E.tick;
  if (E.phase != RIDING) E.boost = 0;
  else if (E.boost > 0 && ground) --E.boost;                             // (one asked for in the air starts when it lands)
  if (E.snow.hard > 0.f) play(A, e, E, p);
  else if (!A.manual && E.phase == RIDING && E.boost == 0 && uniform(E.rng) < 0.003f * *A.level) E.boost = BOOST_STEPS;    // (to learn to ride one)
  bool over = lost || failed, out = !over && E.age >= 1000 && !A.manual;                         // 20 s
  if (E.phase == RIDING) LOG(L_STEPS, 1); else LOG(L_DOWN, 1);
  if (finite && E.phase == RIDING) {
    LOG(L_REWARD, reward);
    LOG(L_SPEED, speed);
    LOG(L_AIR, !ground);
    LOG(L_HEIGHT, fabsf(ground ? dh : 0.f));
    LOG(L_HEADING, ground ? fabsf(off) : 0.f);
    if (ground && fabsf(E.turn) > 0.7f) {
      LOG(L_TURNING, 1);
      LOG(L_LEAN, acosf(clampf(dot(up, n), -1.f, 1.f)));
      LOG(L_TURN, fabsf(E.turn) * vh);
    }
  }
  A.reward[e] = reward;
  A.done[e] = over || out;
  A.timeout[e] = out;
  if (over || out) {
    LOG(L_EPISODES, 1);
    if (out) LOG(L_TIMEOUT, 1);
    reset(A, e, E, false);
    p = v3(STATE(4), STATE(5), STATE(6)); v = v3(STATE(10 + NJ), STATE(11 + NJ), STATE(12 + NJ));
    n = snow_normal(E, p.x, p.y, &h);
  }
  commands(A, e, E, p, v);
  set_lean(E, v, n);

  // ---- take-off: how long is this flight, and is there time for the trick?
  if (E.phase == RIDING && !over && !out && !ground) {
    if (!E.trick) E.landing = landing_time(E, p, v);
    if (!A.manual && E.air == 2) {
      float level = *A.level, u = uniform(E.rng);
      bool spins = level > 0.25f, flips = level > 0.5f;
      E.wish = !spins || uniform(E.rng) > 0.75f ? NONE : flips && u < 0.6f ? (u < 0.3f ? FRONT_FLIP : BACK_FLIP)
             : (uniform(E.rng) < 0.5f ? SPIN_LEFT : SPIN_RIGHT);
      float slack = (E.landing - 0.12f - TURN / TRICK_RATE) / STEP_DT;    // (a player presses a little later, in time)
      bool late = uniform(E.rng) < 0.08f;                                // (sometimes too late: to fall well is a skill, too)
      E.wish_time = E.wish && (slack >= 0 || late) ? 1 + (int)uniform(E.rng, 0.f, late ? 14.f : fminf(slack, 8.f)) : 0;
    }
    bool now = A.manual ? E.wish_time > 0 : E.wish_time > 0 && --E.wish_time == 0;
    if (now && E.wish && !E.trick && !E.landed && E.air >= 2 && E.landing > 0.12f) {      // (nobody stops a player who starts it too late)
      V3 z = v3(0, 0, 1), axis = E.wish < FRONT_FLIP ? unit(z + n) : unit(cross(z, v));
      if (E.wish == SPIN_RIGHT || E.wish == BACK_FLIP) axis = -1.f * axis;
      E.axis[0] = axis.x; E.axis[1] = axis.y; E.axis[2] = axis.z;
      E.trick = E.wish;
      E.turned = 0;
      E.wish = NONE;
      E.wish_time = 0;
      LOG(E.trick < FRONT_FLIP ? L_SPINS : L_FLIPS, 1);
    }
  } else if (ground && E.phase == RIDING) E.landing = 0;
}

__global__ void k_observe(Args A) {
  WORLD
  float q[4];
  for (int i = 0; i < 4; ++i) q[i] = STATE(i);
  V3 p = v3(STATE(4), STATE(5), STATE(6)), w = v3(STATE(7 + NJ), STATE(8 + NJ), STATE(9 + NJ));
  V3 v = v3(STATE(10 + NJ), STATE(11 + NJ), STATE(12 + NJ)), forward = rotate(q, v3(1, 0, 0));
  float yaw = atan2f(forward.y, forward.x), c = cosf(yaw), s = sinf(yaw), h;
  V3 n = snow_normal(E, p.x, p.y, &h);
  float* o = A.obs + e * A.obs_row;
  auto put = [&](V3 a, float k) { *o++ = k * a.x; *o++ = k * a.y; *o++ = k * a.z; };
  put(unrotate(q, w), 0.25f);
  put(unrotate(q, v3(0, 0, -1)), 1.f);
  for (int j = 0; j < NJ; ++j) *o++ = STATE(7 + j) - q0[j];
  for (int j = 0; j < NJ; ++j) *o++ = 0.05f * STATE(13 + NJ + j);
  for (int j = 0; j < NA; ++j) *o++ = E.last_action[j];
  put(v3(c * v.x + s * v.y, -s * v.x + c * v.y, v.z), 0.5f);            // forward, left, up
  *o++ = E.steer; *o++ = E.crouch; *o++ = E.jump; 
  float left = E.trick ? 1.f - E.turned / TURN : 0.f;                   // of the turn, signed by its direction
  *o++ = E.trick == SPIN_LEFT ? left : E.trick == SPIN_RIGHT ? -left : 0.f;
  *o++ = E.trick == FRONT_FLIP ? left : E.trick == BACK_FLIP ? -left : 0.f;
  float off = wrap(yaw - E.want);
  *o++ = sinf(off); *o++ = cosf(off);
  const float ahead[NSCAN] = {-0.1f, 0.1f, 0.2f, 0.35f, 0.5f, 0.75f, 1.05f, 1.4f, 0.3f, 0.3f, 0.9f, 0.9f};
  const float left_[NSCAN] = {0, 0, 0, 0, 0, 0, 0, 0, 0.2f, -0.2f, 0.4f, -0.4f};
  for (int i = 0; i < NSCAN; ++i) {                                     // the snow ahead, and to both sides
    float a, b, hs = snow_height(E.snow, E.ramps, p.x + c * ahead[i] - s * left_[i], p.y + s * ahead[i] + c * left_[i], &a, &b);
    *o++ = clampf(4.f * (hs - p.z + STAND), -3.f, 3.f);
  }
  put(unrotate(q, n), 1.f);
  *o++ = clampf(5.f * (p.z - h), 0.f, 5.f);
  *o++ = E.contact[0]; *o++ = E.contact[1];
  *o++ = fminf(E.air * STEP_DT, 2.f);
  *o++ = E.landing;
  *o++ = 0.5f * E.turn;
  put(unrotate(q, v3(E.lean[0], E.lean[1], E.lean[2])), 1.f);
  *o++ = E.phase == TUMBLING; *o++ = E.phase == RISING;
}

__global__ void k_reset_all(Args A, unsigned seed) {
  WORLD
  Env keep = E;                                   // (a player's hill, from set_snow, stays)
  memset(&E, 0, sizeof E);
  E.rng = snow_hash(seed, e);
  for (int j = 0; j < NJ; ++j) {
    A.control[j * A.N + e] = q0[j];
    A.control[(NJ + j) * A.N + e] = KP;
    A.control[(2 * NJ + j) * A.N + e] = KD;
  }
  if (A.manual && keep.gravity > 0) {
    E.snow = keep.snow; E.gravity = keep.gravity; E.mu_along = keep.mu_along; E.mu_across = keep.mu_across; E.drag = keep.drag;
  } else if (A.manual) E.snow = {0.27f, 0.f, 0.f, 0.f, 0.f, 1u}, E.gravity = 5.f, E.mu_along = 0.03f, E.mu_across = 0.8f, E.drag = 0.08f;
  reset(A, e, E, true);
  commands(A, e, E, v3(STATE(4), STATE(5), STATE(6)), v3(STATE(10 + NJ), STATE(11 + NJ), STATE(12 + NJ)));
}

