// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// mmp_ppo_cpu.cpp: Pure C++17 CPU (and WebAssembly) implementation of the unified mmp_ppo.h C ABI.
// Zero external dependencies (no CUDA, no cuBLAS, no PyTorch). Matches MMP_PPO.cu's exact parameter
// layout, padded observation/action dimensions, empirical observation normalization, GAE with timeout
// bootstrapping, clipped PPO surrogate + value loss + entropy bonus, adaptive KL LR, and Adam.
#include "../include/mmp_ppo.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

constexpr int MAX_LAYERS = MMP_PPO_MAX_HIDDEN + 1;
constexpr float kNormEps = 1.0e-2f;
constexpr float kLogSqrt2Pi = 0.91893853320467274178f;

enum { S_LR, S_SURR, S_VLOSS, S_ENT, S_STEP, S_STD, S_STD_SUM, S_KL, S_N = 16 };
enum { E_RET, E_CNT, E_LEN, E_N = 4 };

inline int round_up(int x, int a) { return (x + a - 1) / a * a; }
inline size_t padded64(size_t n) { return (n + 63u) & ~size_t(63u); }

// Deterministic xorshift64* + Box-Muller Gaussian RNG (reproducible across platforms & WebAssembly).
struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  bool has_spare = false;
  float spare = 0.0f;

  explicit Rng(uint64_t seed) {
    s = seed ? seed : 0x9e3779b97f4a7c15ull;
    next_u64();
    next_u64();
  }
  uint64_t next_u64() {
    uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return x * 2685821657736338717ull;
  }
  float uniform01() {
    return static_cast<float>((next_u64() >> 40) + 1ull) * (1.0f / 16777217.0f);
  }
  float normal() {
    if (has_spare) {
      has_spare = false;
      return spare;
    }
    const float u1 = std::max(uniform01(), 1.0e-7f);
    const float u2 = uniform01();
    const float r = std::sqrt(-2.0f * std::log(u1));
    const float th = 6.28318530717958647692f * u2;
    spare = r * std::sin(th);
    has_spare = true;
    return r * std::cos(th);
  }
};

inline float act_fn(float z, bool use_relu) {
  return use_relu ? (z > 0.0f ? z : 0.0f) : (z >= 0.0f ? z : (std::exp(z) - 1.0f));
}

inline float act_deriv_from_h(float h, bool use_relu) {
  return use_relu ? (h > 0.0f ? 1.0f : 0.0f) : (h >= 0.0f ? 1.0f : (h + 1.0f));
}

// Cache-friendly row-major GEMMs:
// Y (M x N) = X (M x K) * W (K x N) + bias (N)
void gemm_forward(const float* X, const float* W, const float* b, float* Y, int M, int K, int N, bool apply_act,
                  bool use_relu) {
  for (int i = 0; i < M; ++i) {
    float* yi = Y + size_t(i) * N;
    for (int j = 0; j < N; ++j) yi[j] = b[j];
    const float* xi = X + size_t(i) * K;
    for (int k = 0; k < K; ++k) {
      const float xik = xi[k];
      if (xik == 0.0f) continue;
      const float* wk = W + size_t(k) * N;
      for (int j = 0; j < N; ++j) yi[j] += xik * wk[j];
    }
    if (apply_act) {
      for (int j = 0; j < N; ++j) yi[j] = act_fn(yi[j], use_relu);
    }
  }
}

// Backward through Y = act(X * W + b) (dY is already post-activation derivative if apply_act=false,
// or multiplied by act_deriv_from_h(Y) before calling).
// Accumulates dW += X^T * dZ, db += sum_i dZ[i], and computes dX = dZ * W^T (if dX != nullptr).
void gemm_backward(const float* X, const float* W, const float* dZ, float* dW, float* db, float* dX, int M, int K,
                   int N) {
  if (dX) std::memset(dX, 0, size_t(M) * K * sizeof(float));
  for (int i = 0; i < M; ++i) {
    const float* dzi = dZ + size_t(i) * N;
    const float* xi = X + size_t(i) * K;
    for (int j = 0; j < N; ++j) db[j] += dzi[j];
    for (int k = 0; k < K; ++k) {
      const float xik = xi[k];
      const float* wk = W + size_t(k) * N;
      float* dwk = dW + size_t(k) * N;
      if (xik != 0.0f) {
        for (int j = 0; j < N; ++j) dwk[j] += xik * dzi[j];
      }
      if (dX) {
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) acc += dzi[j] * wk[j];
        dX[size_t(i) * K + k] = acc;
      }
    }
  }
}

struct NetLayout {
  int L = 0;
  int sizes[MAX_LAYERS + 1] = {};
  size_t w[MAX_LAYERS] = {};
  size_t b[MAX_LAYERS] = {};
};

struct CpuPpo {
  int N = 0, T = 0, O = 0, Oa = 0, Oc = 0, coff = 0, OPa = 0, OPc = 0;
  int Ar = 0, AP = 0, AO = 0, AR = 0;
  int epochs = 4, minibatches = 4, S = 0;
  int clipped_value = 1, adaptive = 1, obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  int std_mode = MMP_PPO_STD_SCALAR;
  int deterministic = 0, update_norm = 1;
  float clip = 0.2f, gamma = 0.99f, lam = 0.95f, vcoef = 1.0f, ecoef = 0.01f;
  float lr0 = 1e-3f, max_grad_norm = 1.0f, desired_kl = 0.01f;
  float std_min = 1e-6f, std_max = 1e6f, obs_clip = 0.0f, min_lr = 1e-5f, max_lr = 1e-2f;
  MmpPpoCurriculum cur = mmp_ppo_curriculum_default();

  const float* env_obs = nullptr;
  const float* env_rew = nullptr;
  const uint8_t* env_done = nullptr;
  const uint8_t* env_timeout = nullptr;
  float* env_actions = nullptr;

  NetLayout na, nc;
  size_t split = 0, n_params = 0;
  std::vector<float> p, g, m, v;
  float stats[S_N] = {};
  float ep[E_N] = {};
  std::vector<float> ep_ret, ep_len;

  // Empirical normalizer: 3 * O floats (mean, var, std) + count.
  std::vector<float> nrm;
  double nrm_count = 0.0;

  // Rollout buffers.
  std::vector<float> buf_obs, buf_act, buf_mu, buf_sig, buf_logp, buf_val, buf_rew, buf_done, buf_ret, buf_adv;
  std::vector<float> last_val;

  // Reusable scratch buffers for forward/backward passes.
  std::vector<float> xa, xc;
  std::vector<std::vector<float>> ha, hc, dha, dhc;
  std::vector<float> out_a, out_c, dout_a, dout_c;
  std::vector<int> perm;

  Rng rng{42};
  uint32_t iter = 0;
#ifdef MMP_PPO_RELU
  bool use_relu = true;
#else
  bool use_relu = false;
#endif

  static void make_layout(NetLayout& net, const int* sizes, int L, size_t& off) {
    net.L = L;
    for (int l = 0; l <= L; ++l) net.sizes[l] = sizes[l];
    for (int l = 0; l < L; ++l) {
      net.w[l] = off;
      off += padded64(size_t(sizes[l]) * sizes[l + 1]);
      net.b[l] = off;
      off += padded64(size_t(sizes[l + 1]));
    }
  }

  bool init(const MmpPpoConfig& cfg, uint64_t seed) {
    rng = Rng(seed);
    N = cfg.num_envs;
    T = cfg.num_steps_per_env;
    Oa = cfg.obs_actor_dim;
    Oc = cfg.obs_critic_dim;
    Ar = cfg.act_dim;
    obs_clip = cfg.obs_clip;
    coff = Oc ? Oa : 0;
    if (!Oc) Oc = Oa;
    O = round_up(coff + Oc, 4);
    OPa = round_up(Oa, 8);
    OPc = round_up(Oc, 8);
    AP = round_up(Ar, 4);
    AO = 2 * AP;
    AR = Ar <= 12 ? 12 : 32;

    if (N < 1 || T < 1 || Ar < 1 || Ar > 32) return false;
    const int na_h = cfg.num_actor_hidden;
    const int nc_h = cfg.num_critic_hidden;
    if (na_h < 1 || nc_h < 1 || na_h + 1 > MAX_LAYERS || nc_h + 1 > MAX_LAYERS) return false;

    int sa[MAX_LAYERS + 1];
    sa[0] = OPa;
    for (int k = 0; k < na_h; ++k) sa[k + 1] = cfg.actor_hidden[k];
    sa[na_h + 1] = AO;

    int sc[MAX_LAYERS + 1];
    sc[0] = OPc;
    for (int k = 0; k < nc_h; ++k) sc[k + 1] = cfg.critic_hidden[k];
    sc[nc_h + 1] = 1;

    epochs = std::max(1, cfg.epochs);
    minibatches = std::max(1, cfg.minibatches);
    if ((size_t(T) * N) % size_t(minibatches) != 0) return false;
    S = int((size_t(T) * N) / size_t(minibatches));

    clipped_value = cfg.clipped_value;
    adaptive = cfg.adaptive_lr;
    obs_norm_mode = cfg.obs_norm_mode;
    std_mode = cfg.std_mode;
    clip = cfg.clip_param;
    gamma = cfg.gamma;
    lam = cfg.lam;
    vcoef = cfg.value_loss_coef;
    ecoef = cfg.entropy_coef;
    lr0 = cfg.learning_rate;
    max_grad_norm = cfg.max_grad_norm;
    desired_kl = cfg.desired_kl;
    std_min = std::max(cfg.std_min, 1.0e-6f);
    std_max = cfg.std_max > std_min ? cfg.std_max : 1.0e6f;
    min_lr = cfg.min_lr > 0.0f ? cfg.min_lr : 1.0e-5f;
    max_lr = cfg.max_lr > min_lr ? cfg.max_lr : 1.0e-2f;

    size_t off = 0;
    make_layout(na, sa, na_h + 1, off);
    split = off;
    make_layout(nc, sc, nc_h + 1, off);
    n_params = off;

    p.assign(n_params, 0.0f);
    g.assign(n_params, 0.0f);
    m.assign(n_params, 0.0f);
    v.assign(n_params, 0.0f);
    std::memset(stats, 0, sizeof(stats));
    std::memset(ep, 0, sizeof(ep));
    stats[S_LR] = lr0;
    ep_ret.assign(size_t(N), 0.0f);
    ep_len.assign(size_t(N), 0.0f);

    nrm.assign(3 * size_t(O), 0.0f);
    for (int k = 0; k < O; ++k) {
      nrm[size_t(O) + k] = 1.0f;      // var
      nrm[2 * size_t(O) + k] = 1.0f;  // std
    }
    nrm_count = 0.0;

    const size_t TN = size_t(T) * N;
    buf_obs.assign(TN * O, 0.0f);
    buf_act.assign(TN * AP, 0.0f);
    buf_mu.assign(TN * AP, 0.0f);
    buf_sig.assign(TN * AP, 0.0f);
    buf_logp.assign(TN, 0.0f);
    buf_val.assign(TN, 0.0f);
    buf_rew.assign(TN, 0.0f);
    buf_done.assign(TN, 0.0f);
    buf_ret.assign(TN, 0.0f);
    buf_adv.assign(TN, 0.0f);
    last_val.assign(size_t(N), 0.0f);
    perm.resize(TN);

    const int maxRows = std::max(N, S);
    xa.resize(size_t(maxRows) * OPa);
    xc.resize(size_t(maxRows) * OPc);
    ha.resize(size_t(na.L));
    dha.resize(size_t(na.L));
    for (int l = 0; l < na.L - 1; ++l) {
      ha[l].resize(size_t(maxRows) * na.sizes[l + 1]);
      dha[l].resize(size_t(maxRows) * na.sizes[l + 1]);
    }
    out_a.resize(size_t(maxRows) * AO);
    dout_a.resize(size_t(maxRows) * AO);

    hc.resize(size_t(nc.L));
    dhc.resize(size_t(nc.L));
    for (int l = 0; l < nc.L - 1; ++l) {
      hc[l].resize(size_t(maxRows) * nc.sizes[l + 1]);
      dhc[l].resize(size_t(maxRows) * nc.sizes[l + 1]);
    }
    out_c.resize(size_t(maxRows) * 1);
    dout_c.resize(size_t(maxRows) * 1);
    return true;
  }

  void normalize_rows(const float* raw, const int* indices, int rows) {
    const float* mean = nrm.data();
    const float* stdv = nrm.data() + 2 * size_t(O);
    const bool use_norm = (obs_norm_mode != MMP_PPO_NORM_OFF) && (nrm_count > 0.0);
    for (int r = 0; r < rows; ++r) {
      const int idx = indices ? indices[r] : r;
      const float* src = raw + size_t(idx) * O;
      float* dstA = xa.data() + size_t(r) * OPa;
      float* dstC = xc.data() + size_t(r) * OPc;
      for (int k = 0; k < OPa; ++k) {
        if (k < Oa) {
          float v = use_norm ? (src[k] - mean[k]) / (stdv[k] + kNormEps) : src[k];
          if (obs_clip > 0.0f) v = std::clamp(v, -obs_clip, obs_clip);
          dstA[k] = v;
        } else {
          dstA[k] = 0.0f;
        }
      }
      for (int k = 0; k < OPc; ++k) {
        if (k < Oc) {
          const int col = coff + k;
          float v = use_norm ? (src[col] - mean[col]) / (stdv[col] + kNormEps) : src[col];
          if (obs_clip > 0.0f) v = std::clamp(v, -obs_clip, obs_clip);
          dstC[k] = v;
        } else {
          dstC[k] = 0.0f;
        }
      }
    }
  }

  void update_normalizer(const float* raw, int rows) {
    if (rows <= 0) return;
    double* mean_ptr = nullptr;
    (void)mean_ptr;
    const double n_old = nrm_count;
    const double n_batch = double(rows);
    const double n_new = n_old + n_batch;
    for (int k = 0; k < O; ++k) {
      double bmean = 0.0;
      for (int r = 0; r < rows; ++r) bmean += double(raw[size_t(r) * O + k]);
      bmean /= n_batch;
      double bvar = 0.0;
      for (int r = 0; r < rows; ++r) {
        const double d = double(raw[size_t(r) * O + k]) - bmean;
        bvar += d * d;
      }
      bvar /= n_batch;
      const double old_m = double(nrm[k]);
      const double old_v = double(nrm[size_t(O) + k]);
      const double delta = bmean - old_m;
      const double new_m = (n_old > 0.0) ? (old_m + delta * (n_batch / n_new)) : bmean;
      const double new_v =
          (n_old > 0.0) ? ((old_v * n_old + bvar * n_batch + delta * delta * n_old * n_batch / n_new) / n_new) : bvar;
      nrm[k] = float(new_m);
      nrm[size_t(O) + k] = float(std::max(0.0, new_v));
      nrm[2 * size_t(O) + k] = float(std::sqrt(std::max(0.0, new_v)));
    }
    nrm_count = n_new;
  }

  void forward_net(const NetLayout& net, const float* X, std::vector<std::vector<float>>& H, float* out, int rows) {
    const float* cur_in = X;
    for (int l = 0; l < net.L; ++l) {
      const bool hidden = (l < net.L - 1);
      float* dst = hidden ? H[l].data() : out;
      gemm_forward(cur_in, p.data() + net.w[l], p.data() + net.b[l], dst, rows, net.sizes[l], net.sizes[l + 1], hidden,
                   use_relu);
      cur_in = dst;
    }
  }

  void backward_net(const NetLayout& net, const float* X, const std::vector<std::vector<float>>& H,
                    std::vector<std::vector<float>>& dH, const float* dOut, int rows) {
    const float* cur_dZ = dOut;
    for (int l = net.L - 1; l >= 0; --l) {
      const float* in_l = (l == 0) ? X : H[l - 1].data();
      float* dX = (l == 0) ? nullptr : dH[l - 1].data();
      gemm_backward(in_l, p.data() + net.w[l], cur_dZ, g.data() + net.w[l], g.data() + net.b[l], dX, rows,
                    net.sizes[l], net.sizes[l + 1]);
      if (l > 0) {
        const int sz = rows * net.sizes[l];
        const float* hprev = H[l - 1].data();
        for (int idx = 0; idx < sz; ++idx) dX[idx] *= act_deriv_from_h(hprev[idx], use_relu);
        cur_dZ = dX;
      }
    }
  }

  float compute_sigma(const float* actor_out_row, int k) const {
    const float* blast = p.data() + na.b[na.L - 1];
    float raw = 1.0f;
    if (std_mode == MMP_PPO_STD_SCALAR) {
      raw = blast[AP + k];
    } else if (std_mode == MMP_PPO_STD_LOG_STD) {
      raw = std::exp(std::clamp(blast[AP + k], -10.0f, 10.0f));
    } else {
      raw = actor_out_row[AP + k];
    }
    return std::clamp(raw, std_min, std_max);
  }

  bool begin_iter() {
    stats[S_SURR] = 0.0f;
    stats[S_VLOSS] = 0.0f;
    stats[S_ENT] = 0.0f;
    stats[S_STD_SUM] = 0.0f;
    stats[S_KL] = 0.0f;
    return true;
  }

  bool act(int t) {
    if (t < 0 || t >= T) return false;
    const size_t base = size_t(t) * N;
    std::memcpy(buf_obs.data() + base * O, env_obs, size_t(N) * O * sizeof(float));
    normalize_rows(env_obs, nullptr, N);
    forward_net(na, xa.data(), ha, out_a.data(), N);
    forward_net(nc, xc.data(), hc, out_c.data(), N);

    for (int i = 0; i < N; ++i) {
      const float* ao = out_a.data() + size_t(i) * AO;
      float* b_mu = buf_mu.data() + (base + i) * AP;
      float* b_sig = buf_sig.data() + (base + i) * AP;
      float* b_act = buf_act.data() + (base + i) * AP;
      float* e_act = env_actions + size_t(i) * AR;
      float logp = 0.0f;
      for (int k = 0; k < Ar; ++k) {
        const float mu = ao[k];
        const float sig = compute_sigma(ao, k);
        const float z = deterministic ? 0.0f : rng.normal();
        const float a = mu + sig * z;
        b_mu[k] = mu;
        b_sig[k] = sig;
        b_act[k] = a;
        e_act[k] = a;
        const float d = (a - mu) / sig;
        logp += -0.5f * d * d - std::log(sig) - kLogSqrt2Pi;
      }
      for (int k = Ar; k < AP; ++k) {
        b_mu[k] = 0.0f;
        b_sig[k] = 1.0f;
        b_act[k] = 0.0f;
      }
      buf_logp[base + i] = logp;
      buf_val[base + i] = out_c[i];
    }
    return true;
  }

  bool process(int t) {
    if (t < 0 || t >= T) return false;
    const size_t base = size_t(t) * N;
    for (int i = 0; i < N; ++i) {
      const float r = env_rew[i];
      const uint8_t d = env_done[i];
      const uint8_t to = env_timeout ? env_timeout[i] : 0;
      float rew = r;
      if (to) rew += gamma * buf_val[base + i];
      buf_rew[base + i] = rew;
      buf_done[base + i] = d ? 1.0f : 0.0f;
      ep_ret[i] += r;
      ep_len[i] += 1.0f;
      if (d) {
        ep[E_RET] += ep_ret[i];
        ep[E_CNT] += 1.0f;
        ep[E_LEN] += ep_len[i];
        ep_ret[i] = 0.0f;
        ep_len[i] = 0.0f;
      }
    }
    if (obs_norm_mode == MMP_PPO_NORM_PER_STEP && update_norm) {
      update_normalizer(buf_obs.data() + base * O, N);
    }
    return true;
  }

  bool returns() {
    normalize_rows(env_obs, nullptr, N);
    forward_net(nc, xc.data(), hc, last_val.data(), N);

    for (int i = 0; i < N; ++i) {
      float gae = 0.0f;
      float next_v = last_val[i];
      for (int t = T - 1; t >= 0; --t) {
        const size_t idx = size_t(t) * N + i;
        const float nonterm = 1.0f - buf_done[idx];
        const float delta = buf_rew[idx] + gamma * next_v * nonterm - buf_val[idx];
        gae = delta + gamma * lam * nonterm * gae;
        buf_adv[idx] = gae;
        buf_ret[idx] = gae + buf_val[idx];
        next_v = buf_val[idx];
      }
    }
    const size_t TN = size_t(T) * N;
    double mean = 0.0;
    for (size_t i = 0; i < TN; ++i) mean += buf_adv[i];
    mean /= double(TN);
    double var = 0.0;
    for (size_t i = 0; i < TN; ++i) {
      const double d = buf_adv[i] - mean;
      var += d * d;
    }
    const float inv_std = 1.0f / float(std::sqrt(var / double(TN)) + 1.0e-8);
    for (size_t i = 0; i < TN; ++i) buf_adv[i] = float((buf_adv[i] - mean) * inv_std);
    return true;
  }

  bool update() {
    const size_t TN = size_t(T) * N;
    std::iota(perm.begin(), perm.end(), 0);
    if (cur.ordered_minibatches == MMP_PPO_SHUFFLED) {
      for (size_t i = TN - 1; i > 0; --i) {
        const size_t j = size_t(rng.next_u64() % (i + 1));
        std::swap(perm[i], perm[j]);
      }
    }

    const float invS = 1.0f / float(S);
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1.0e-8f;
    const int warm_steps = std::max(0, cur.critic_warmup_iters) * std::max(1, epochs * minibatches);

    for (int ep_i = 0; ep_i < epochs; ++ep_i) {
      for (int mb = 0; mb < minibatches; ++mb) {
        const int* mb_idx = perm.data() + size_t(mb) * S;
        normalize_rows(buf_obs.data(), mb_idx, S);
        forward_net(na, xa.data(), ha, out_a.data(), S);
        forward_net(nc, xc.data(), hc, out_c.data(), S);

        std::fill(g.begin(), g.end(), 0.0f);
        std::fill(dout_a.begin(), dout_a.begin() + size_t(S) * AO, 0.0f);
        std::fill(dout_c.begin(), dout_c.begin() + size_t(S), 0.0f);

        double surr_sum = 0.0, vloss_sum = 0.0, ent_sum = 0.0, kl_sum = 0.0, std_sum = 0.0;
        const float* blast = p.data() + na.b[na.L - 1];
        float* g_blast = g.data() + na.b[na.L - 1];

        for (int r = 0; r < S; ++r) {
          const int idx = mb_idx[r];
          const float* ao = out_a.data() + size_t(r) * AO;
          float* dao = dout_a.data() + size_t(r) * AO;
          const float* old_mu = buf_mu.data() + size_t(idx) * AP;
          const float* old_sig = buf_sig.data() + size_t(idx) * AP;
          const float* act_v = buf_act.data() + size_t(idx) * AP;

          float logp = 0.0f, kl = 0.0f, ent = 0.0f;
          float sigs[32];
          for (int k = 0; k < Ar; ++k) {
            const float mu = ao[k];
            const float sig = compute_sigma(ao, k);
            sigs[k] = sig;
            std_sum += sig;
            const float d = (act_v[k] - mu) / sig;
            logp += -0.5f * d * d - std::log(sig) - kLogSqrt2Pi;
            const float om = old_mu[k], os = old_sig[k];
            kl += std::log(sig / os) + (os * os + (om - mu) * (om - mu)) / (2.0f * sig * sig) - 0.5f;
            ent += std::log(sig) + 0.5f + kLogSqrt2Pi;
          }
          kl_sum += kl;
          ent_sum += ent;

          const float adv = buf_adv[idx];
          const float ratio = std::exp(std::clamp(logp - buf_logp[idx], -20.0f, 20.0f));
          const float surr1 = -adv * ratio;
          const float ratio_c = std::clamp(ratio, 1.0f - clip, 1.0f + clip);
          const float surr2 = -adv * ratio_c;
          const bool use_unclipped = (surr1 >= surr2);
          surr_sum += use_unclipped ? surr1 : surr2;

          // d(loss)/d(logp)
          const float dL_dlogp = use_unclipped ? (-adv * ratio * invS) : 0.0f;
          const float dL_dent = -ecoef * invS;

          for (int k = 0; k < Ar; ++k) {
            const float mu = ao[k];
            const float sig = sigs[k];
            const float diff = act_v[k] - mu;
            const float dlogp_dmu = diff / (sig * sig);
            float dmu = dL_dlogp * dlogp_dmu;
            if (cur.bounds_coef > 0.0f) {
              const float over = std::max(0.0f, std::fabs(mu) - cur.bounds_limit);
              if (over > 0.0f) dmu += 2.0f * cur.bounds_coef * over * (mu >= 0.0f ? 1.0f : -1.0f) * invS;
            }
            dao[k] = dmu;

            const float dlogp_dsig = (diff * diff) / (sig * sig * sig) - 1.0f / sig;
            const float dL_dsig = dL_dlogp * dlogp_dsig + dL_dent / sig;
            if (std_mode == MMP_PPO_STD_SCALAR) {
              const float raw = blast[AP + k];
              if (raw > std_min && raw < std_max) g_blast[AP + k] += dL_dsig;
            } else if (std_mode == MMP_PPO_STD_LOG_STD) {
              const float raw = std::exp(std::clamp(blast[AP + k], -10.0f, 10.0f));
              if (raw > std_min && raw < std_max) g_blast[AP + k] += dL_dsig * sig;
            } else {
              const float raw = ao[AP + k];
              dao[AP + k] = (raw > std_min && raw < std_max) ? dL_dsig : 0.0f;
            }
          }

          // Value loss
          const float val = out_c[r];
          const float ret = buf_ret[idx];
          const float old_v = buf_val[idx];
          float dv = 0.0f;
          if (clipped_value) {
            const float v_cl = old_v + std::clamp(val - old_v, -clip, clip);
            const float l1 = (val - ret) * (val - ret);
            const float l2 = (v_cl - ret) * (v_cl - ret);
            if (l1 >= l2) {
              vloss_sum += l1;
              dv = 2.0f * (val - ret) * vcoef * invS;
            } else {
              vloss_sum += l2;
              const bool active = std::fabs(val - old_v) <= clip;
              dv = active ? (2.0f * (v_cl - ret) * vcoef * invS) : 0.0f;
            }
          } else {
            vloss_sum += (val - ret) * (val - ret);
            dv = 2.0f * (val - ret) * vcoef * invS;
          }
          dout_c[r] = dv;
        }

        const float mean_kl = float(kl_sum * invS);
        const float mean_std = float(std_sum / double(size_t(S) * Ar));
        stats[S_SURR] += float(surr_sum * invS);
        stats[S_VLOSS] += float(vloss_sum * invS);
        stats[S_ENT] += float(ent_sum * invS);
        stats[S_KL] += mean_kl;
        stats[S_STD] = mean_std;
        stats[S_STD_SUM] += mean_std;

        if (adaptive && desired_kl > 0.0f) {
          float lr = stats[S_LR];
          if (mean_kl > desired_kl * 2.0f)
            lr = std::max(min_lr, lr / 1.5f);
          else if (mean_kl < desired_kl * 0.5f && mean_kl > 0.0f)
            lr = std::min(max_lr, lr * 1.5f);
          stats[S_LR] = lr;
        }

        backward_net(na, xa.data(), ha, dha, dout_a.data(), S);
        backward_net(nc, xc.data(), hc, dhc, dout_c.data(), S);

        // Zero unused std weight columns for scalar/log_std modes.
        if (std_mode != MMP_PPO_STD_HETEROSCEDASTIC) {
          const int in_last = na.sizes[na.L - 1];
          float* gw = g.data() + na.w[na.L - 1];
          for (int row = 0; row < in_last; ++row)
            for (int col = AP; col < AO; ++col) gw[size_t(row) * AO + col] = 0.0f;
        }

        // Per-network gradient norm clipping.
        double norm_a = 0.0, norm_c = 0.0;
        for (size_t i = 0; i < split; ++i) norm_a += double(g[i]) * g[i];
        for (size_t i = split; i < n_params; ++i) norm_c += double(g[i]) * g[i];
        const float scale_a =
            (max_grad_norm > 0.0f && norm_a > double(max_grad_norm) * max_grad_norm)
                ? float(max_grad_norm / (std::sqrt(norm_a) + 1.0e-6))
                : 1.0f;
        const float scale_c =
            (max_grad_norm > 0.0f && norm_c > double(max_grad_norm) * max_grad_norm)
                ? float(max_grad_norm / (std::sqrt(norm_c) + 1.0e-6))
                : 1.0f;

        stats[S_STEP] += 1.0f;
        const float step_f = stats[S_STEP];
        const float bc1 = 1.0f - std::pow(beta1, step_f);
        const float bc2 = 1.0f - std::pow(beta2, step_f);
        const bool freeze_actor = (int(step_f) <= warm_steps);
        const float lr_a = freeze_actor ? 0.0f : stats[S_LR];
        const float lr_c = (cur.critic_lr > 0.0f) ? cur.critic_lr : stats[S_LR];

        for (size_t i = 0; i < n_params; ++i) {
          const bool is_actor = (i < split);
          const float lr = is_actor ? lr_a : lr_c;
          if (lr == 0.0f) continue;
          const float gi = g[i] * (is_actor ? scale_a : scale_c);
          m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
          v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
          const float mh = m[i] / bc1;
          const float vh = v[i] / bc2;
          p[i] -= lr * mh / (std::sqrt(vh) + eps);
        }
      }
    }

    if (obs_norm_mode == MMP_PPO_NORM_PER_ITER && update_norm) {
      update_normalizer(buf_obs.data(), int(TN));
    }
    ++iter;
    return true;
  }
};

}  // namespace

extern "C" {

MmpPpoConfig mmp_ppo_config_default(void) {
  MmpPpoConfig c = {};
  c.num_envs = 4096;
  c.num_steps_per_env = 24;
  c.obs_actor_dim = 48;
  c.obs_critic_dim = 0;
  c.act_dim = 12;
  c.num_actor_hidden = 3;
  c.actor_hidden[0] = 512;
  c.actor_hidden[1] = 256;
  c.actor_hidden[2] = 128;
  c.num_critic_hidden = 3;
  c.critic_hidden[0] = 512;
  c.critic_hidden[1] = 256;
  c.critic_hidden[2] = 128;
  c.epochs = 5;
  c.minibatches = 4;
  c.clipped_value = 1;
  c.adaptive_lr = 1;
  c.tf32 = 1;
  c.gemm_api = 0;
  c.streams = 1;
  c.epi = 0;
  c.bf16 = 0;
  c.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  c.std_mode = MMP_PPO_STD_SCALAR;
  c.clip_param = 0.2f;
  c.gamma = 0.99f;
  c.lam = 0.95f;
  c.value_loss_coef = 1.0f;
  c.entropy_coef = 0.01f;
  c.learning_rate = 1.0e-3f;
  c.max_grad_norm = 1.0f;
  c.desired_kl = 0.01f;
  c.std_min = 1.0e-6f;
  c.std_max = 1.0e6f;
  c.obs_clip = 0.0f;
  c.min_lr = 1.0e-5f;
  c.max_lr = 1.0e-2f;
  return c;
}

MmpPpoCurriculum mmp_ppo_curriculum_default(void) {
  MmpPpoCurriculum c = {};
  c.imitation_mode = MMP_PPO_IMITATION_OFF;
  c.labels = nullptr;
  c.labels_stride = 32;
  c.critic_warmup_iters = 0;
  c.lr_decay_iters = 0;
  c.critic_lr = 0.0f;
  c.bounds_coef = 0.0f;
  c.ordered_minibatches = MMP_PPO_SHUFFLED;
  c.value_moments = nullptr;
  c.bounds_limit = 0.0f;
  return c;
}

MmpPpoBufferDims mmp_ppo_buffer_dims(int obs_actor_dim, int obs_critic_dim, int act_dim) {
  const int row = obs_actor_dim + obs_critic_dim;
  MmpPpoBufferDims d;
  d.obs_row = (row + 3) / 4 * 4;
  d.act_row = act_dim <= 12 ? 12 : 32;
  return d;
}

void* mmp_ppo_create_cfg(const MmpPpoConfig* cfg, unsigned long long seed, const void* obs, const void* rewards,
                         const void* dones, const void* time_outs, void* actions) {
  if (!cfg) return nullptr;
  CpuPpo* q = new CpuPpo();
  q->env_obs = static_cast<const float*>(obs);
  q->env_rew = static_cast<const float*>(rewards);
  q->env_done = static_cast<const uint8_t*>(dones);
  q->env_timeout = static_cast<const uint8_t*>(time_outs);
  q->env_actions = static_cast<float*>(actions);
  if (!q->init(*cfg, seed)) {
    delete q;
    return nullptr;
  }
  return q;
}

void* mmp_ppo_create(const int* ints, const float* floats, unsigned long long seed, const void* obs,
                     const void* rewards, const void* dones, const void* time_outs, void* actions) {
  MmpPpoConfig c = mmp_ppo_config_default();
  int q = 0;
  c.num_envs = ints[q++];
  c.num_steps_per_env = ints[q++];
  c.obs_actor_dim = ints[q++];
  c.obs_critic_dim = ints[q++];
  c.act_dim = ints[q++];
  c.num_actor_hidden = ints[q++];
  for (int k = 0; k < c.num_actor_hidden && k < MMP_PPO_MAX_HIDDEN; ++k) c.actor_hidden[k] = ints[q++];
  c.num_critic_hidden = ints[q++];
  for (int k = 0; k < c.num_critic_hidden && k < MMP_PPO_MAX_HIDDEN; ++k) c.critic_hidden[k] = ints[q++];
  c.epochs = ints[q++];
  c.minibatches = ints[q++];
  c.clipped_value = ints[q++];
  c.adaptive_lr = ints[q++];
  c.tf32 = ints[q++];
  c.gemm_api = ints[q++];
  c.streams = ints[q++];
  c.epi = ints[q++];
  c.bf16 = ints[q++];
  int nps = ints[q++];
  c.obs_norm_mode = nps ? MMP_PPO_NORM_PER_STEP : MMP_PPO_NORM_PER_ITER;
  c.std_mode = MMP_PPO_STD_HETEROSCEDASTIC;
  int f = 0;
  c.clip_param = floats[f++];
  c.gamma = floats[f++];
  c.lam = floats[f++];
  c.value_loss_coef = floats[f++];
  c.entropy_coef = floats[f++];
  c.learning_rate = floats[f++];
  c.max_grad_norm = floats[f++];
  c.desired_kl = floats[f++];
  c.std_min = floats[f++];
  c.std_max = floats[f++];
  return mmp_ppo_create_cfg(&c, seed, obs, rewards, dones, time_outs, actions);
}

void mmp_ppo_destroy(void* h) { delete static_cast<CpuPpo*>(h); }

int mmp_ppo_set_curriculum(void* h, const MmpPpoCurriculum* cur) {
  if (!h || !cur) return 0;
  static_cast<CpuPpo*>(h)->cur = *cur;
  return 1;
}

int mmp_ppo_set_mode(void* h, int deterministic, int update_norm) {
  if (!h) return 0;
  CpuPpo* q = static_cast<CpuPpo*>(h);
  q->deterministic = deterministic;
  q->update_norm = update_norm;
  return 1;
}

int mmp_ppo_set_activation(void* h, int activation) {
  static_cast<CpuPpo*>(h)->use_relu = (activation == MMP_PPO_ACT_RELU);
  return 1;
}

int mmp_ppo_nccl_unique_id(const char*, char*) { return 0; }
int mmp_ppo_dist_init(void*, int, int world, const char*, const char*, void*) { return world < 2 ? 1 : 0; }

int mmp_ppo_num_params(void* h) { return int(static_cast<CpuPpo*>(h)->n_params); }

int mmp_ppo_layout(void* h, long long* out) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  int k = 0;
  for (int l = 0; l < q->na.L; ++l) {
    out[k++] = static_cast<long long>(q->na.w[l]);
    out[k++] = static_cast<long long>(q->na.b[l]);
  }
  for (int l = 0; l < q->nc.L; ++l) {
    out[k++] = static_cast<long long>(q->nc.w[l]);
    out[k++] = static_cast<long long>(q->nc.b[l]);
  }
  return k;
}

int mmp_ppo_dims(void* h, int* out) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  out[0] = q->O;
  out[1] = q->OPa;
  out[2] = q->OPc;
  out[3] = q->AP;
  out[4] = q->Ar;
  out[5] = 0;
  out[6] = 1;
  out[7] = 0;
  out[8] = q->AR;
  out[9] = q->AO;
  return 10;
}

int mmp_ppo_set_params(void* h, const float* host) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(q->p.data(), host, q->n_params * sizeof(float));
  return 1;
}

int mmp_ppo_get_params(void* h, float* host) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(host, q->p.data(), q->n_params * sizeof(float));
  return 1;
}

int mmp_ppo_get_optim(void* h, float* m, float* v, float* step_lr) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(m, q->m.data(), q->n_params * sizeof(float));
  std::memcpy(v, q->v.data(), q->n_params * sizeof(float));
  step_lr[0] = q->stats[S_STEP];
  step_lr[1] = q->stats[S_LR];
  return 1;
}

int mmp_ppo_set_optim(void* h, const float* m, const float* v, const float* step_lr) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(q->m.data(), m, q->n_params * sizeof(float));
  std::memcpy(q->v.data(), v, q->n_params * sizeof(float));
  q->stats[S_STEP] = step_lr[0];
  q->stats[S_LR] = step_lr[1];
  return 1;
}

int mmp_ppo_get_moments(void* h, float* m, float* v) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(m, q->m.data(), q->n_params * sizeof(float));
  std::memcpy(v, q->v.data(), q->n_params * sizeof(float));
  return 1;
}

int mmp_ppo_get_norm(void* h, float* host, double* count) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(host, q->nrm.data(), 3 * size_t(q->O) * sizeof(float));
  *count = q->nrm_count;
  return 1;
}

int mmp_ppo_set_norm(void* h, const float* host, const double* count) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(q->nrm.data(), host, 3 * size_t(q->O) * sizeof(float));
  q->nrm_count = *count;
  return 1;
}

int mmp_ppo_plans(void*, char* buf, int len) {
  return std::snprintf(buf, size_t(len), "CPU FP32 backend (zero external dependencies)\n");
}

void* mmp_ppo_stats_ptr(void* h) { return static_cast<CpuPpo*>(h)->stats; }
void* mmp_ppo_ep_ptr(void* h) { return static_cast<CpuPpo*>(h)->ep; }

int mmp_ppo_begin_iter(void* h, void*) { return static_cast<CpuPpo*>(h)->begin_iter() ? 1 : 0; }
int mmp_ppo_act(void* h, int t, void*) { return static_cast<CpuPpo*>(h)->act(t) ? 1 : 0; }
int mmp_ppo_process(void* h, int t, void*) { return static_cast<CpuPpo*>(h)->process(t) ? 1 : 0; }
int mmp_ppo_returns(void* h, void*) { return static_cast<CpuPpo*>(h)->returns() ? 1 : 0; }
int mmp_ppo_update(void* h, void*) { return static_cast<CpuPpo*>(h)->update() ? 1 : 0; }

int mmp_ppo_read(void* h, float* stats16, float* ep4) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  std::memcpy(stats16, q->stats, S_N * sizeof(float));
  std::memcpy(ep4, q->ep, E_N * sizeof(float));
  std::memset(q->ep, 0, E_N * sizeof(float));
  return 1;
}

long long mmp_ppo_read_buf(void* h, int which, float* host) {
  CpuPpo* q = static_cast<CpuPpo*>(h);
  const size_t TN = size_t(q->T) * q->N;
  const std::vector<float>* src[10] = {&q->buf_obs, &q->buf_act, &q->buf_mu,  &q->buf_logp, &q->buf_val,
                                       &q->buf_rew, &q->buf_done, &q->buf_ret, &q->buf_adv,  &q->buf_sig};
  if (which < 0 || which > 9) return 0;
  const auto& buf = *src[which];
  std::memcpy(host, buf.data(), buf.size() * sizeof(float));
  return static_cast<long long>(buf.size());
}

}  // extern "C"
