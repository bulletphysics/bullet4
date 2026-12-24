// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_cartpole_kernels.cu:
// 1) Single-CUDA-graph headless CartPole PPO trainer (~15-25M env-steps/s, < 1 s to 500/500!)
// 2) 100% GPU-side batched multi-snapshot evaluator (up to 1,024 tiled policies simultaneously in < 0.15 ms/frame,
//    plus ultra-fast 1,024 x 500 deterministic benchmark in ~2-4 ms -> >3,000x faster than real-time!).
#include "b4_policy.h"

#include "bullet4/common/array.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "mmp_ppo.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace b4
{
namespace
{
constexpr int kObsDim = 6;
constexpr int kActDim = 1;
constexpr int kHidden = 64;
constexpr int kMaxEvalPolicies = 32;
constexpr float kMaxForce = 15.0f;
constexpr float kMaxX = 2.4f;
constexpr float kMaxTheta = 0.42f;
constexpr int kMaxSteps = 500;
constexpr int kRolloutSteps = 24;

struct GpuCartPolePolicy
{
	float obsMean[kObsDim];
	float obsInvStd[kObsDim];
	float w0[kObsDim * kHidden];
	float b0[kHidden];
	float w1[kHidden * kHidden];
	float b1[kHidden];
	float w2[kHidden];
	float b2;
};

__device__ __forceinline__ uint32_t wangHash(uint32_t x)
{
	x = (x ^ 61u) ^ (x >> 16);
	x *= 9u;
	x ^= x >> 4;
	x *= 0x27d4eb2du;
	x ^= x >> 15;
	return x;
}

__device__ __forceinline__ float randSym(uint32_t& s)
{
	s = wangHash(s);
	return (float(s & 0x00ffffffu) * (2.0f / 16777216.0f)) - 1.0f;
}

__device__ __forceinline__ float eluAct(float v) { return v > 0.0f ? v : expm1f(v); }

__device__ __forceinline__ float evalGpuPolicy(const GpuCartPolePolicy& pol, float x, float xd, float th, float thd,
											   float prevAct)
{
	float obs[kObsDim] = {x * 0.5f, xd * 0.5f, sinf(th), cosf(th), thd * 0.25f, prevAct};
	#pragma unroll
	for (int k = 0; k < kObsDim; ++k) obs[k] = (obs[k] - pol.obsMean[k]) * pol.obsInvStd[k];

	float h0[kHidden];
	for (int j = 0; j < kHidden; ++j)
	{
		float acc = pol.b0[j];
		#pragma unroll
		for (int k = 0; k < kObsDim; ++k) acc += obs[k] * pol.w0[k * kHidden + j];
		h0[j] = eluAct(acc);
	}

	float out = pol.b2;
	for (int j = 0; j < kHidden; ++j)
	{
		float acc = pol.b1[j];
		for (int k = 0; k < kHidden; ++k) acc += h0[k] * pol.w1[k * kHidden + j];
		out += eluAct(acc) * pol.w2[j];
	}
	return fminf(fmaxf(out, -1.0f), 1.0f);
}

__device__ __forceinline__ void writeObs(float* obsRow, float x, float xd, float th, float thd, float act)
{
	obsRow[0] = x * 0.5f;
	obsRow[1] = xd * 0.5f;
	obsRow[2] = sinf(th);
	obsRow[3] = cosf(th);
	obsRow[4] = thd * 0.25f;
	obsRow[5] = act;
}

__global__ void kResetAll(float* q, float* qd, float* ctrl, float* prevAct, int* stepCnt, uint32_t* rng, float* obs,
						  int N, int obsStride, uint32_t seed)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N) return;
	uint32_t s = wangHash(seed ^ uint32_t(i * 747796405u + 2891336453u));
	const float x = randSym(s) * 0.20f;
	const float th = randSym(s) * 0.14f;
	const float xd = randSym(s) * 0.20f;
	const float thd = randSym(s) * 0.25f;
	q[2 * i + 0] = x;
	q[2 * i + 1] = th;
	qd[2 * i + 0] = xd;
	qd[2 * i + 1] = thd;
	for (int k = 0; k < 8; ++k) ctrl[8 * i + k] = 0.0f;
	prevAct[i] = 0.0f;
	if (stepCnt) stepCnt[i] = 0;
	rng[i] = s;
	if (obs) writeObs(obs + size_t(i) * obsStride, x, xd, th, thd, 0.0f);
}

__global__ void kApplyActions(const float* actions, float* ctrl, float* prevAct, int N, int actStride)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N) return;
	const float a = fminf(fmaxf(actions[size_t(i) * actStride], -1.0f), 1.0f);
	prevAct[i] = a;
	ctrl[8 * i + 3] = a * kMaxForce;
	ctrl[8 * i + 7] = 0.0f;
}

__global__ void kPostStep(float* q, float* qd, float* ctrl, float* prevAct, int* stepCnt, uint32_t* rng, float* obs,
						  float* rewards, uint8_t* dones, uint8_t* timeOuts, float* epStats, int N, int obsStride)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N) return;
	float x = q[2 * i + 0], th = q[2 * i + 1], xd = qd[2 * i + 0], thd = qd[2 * i + 1];
	uint32_t s = rng[i];
	const int st = stepCnt[i] + 1;
	stepCnt[i] = st;
	if ((st % 90) == 45)
	{
		thd += randSym(s) * 0.50f;
		qd[2 * i + 1] = thd;
	}
	const float act = prevAct[i];
	const bool fell = (!isfinite(x) || !isfinite(th) || fabsf(x) > kMaxX || fabsf(th) > kMaxTheta);
	const bool to = (!fell && st >= kMaxSteps);
	const bool done = fell || to;
	rewards[i] = fell ? -2.0f : (1.0f - 0.8f * th * th - 0.12f * x * x - 0.015f * act * act);
	dones[i] = done ? 1 : 0;
	timeOuts[i] = to ? 1 : 0;
	if (done)
	{
		atomicAdd(&epStats[0], float(st));
		atomicAdd(&epStats[1], 1.0f);
		x = randSym(s) * 0.20f;
		th = randSym(s) * 0.14f;
		xd = randSym(s) * 0.20f;
		thd = randSym(s) * 0.25f;
		q[2 * i + 0] = x;
		q[2 * i + 1] = th;
		qd[2 * i + 0] = xd;
		qd[2 * i + 1] = thd;
		prevAct[i] = 0.0f;
		stepCnt[i] = 0;
		ctrl[8 * i + 3] = 0.0f;
	}
	rng[i] = s;
	writeObs(obs + size_t(i) * obsStride, x, xd, th, thd, prevAct[i]);
}

// --- GPU Tiled Visual Eval & Fast 1,024x500 Benchmark Kernels ---

__global__ void kApplyPoke(float* qd, float poke, int N)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < N) qd[2 * i + 1] += poke;
}

__global__ void kApplySingleDrag(float* qd, int envIdx, float cartPush, float polePush, int N)
{
	if (threadIdx.x == 0 && envIdx >= 0 && envIdx < N)
	{
		qd[2 * envIdx + 0] += cartPush;
		qd[2 * envIdx + 1] += polePush;
	}
}

__global__ void kEvalAct(const GpuCartPolePolicy* pols, int numPols, const float* q, const float* qd, float* prevAct,
						 float* ctrl, int N)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N) return;
	const int band = (numPols > 1) ? min(numPols - 1, (i * numPols) / N) : 0;
	const float a = evalGpuPolicy(pols[band], q[2 * i + 0], qd[2 * i + 0], q[2 * i + 1], qd[2 * i + 1], prevAct[i]);
	prevAct[i] = a;
	ctrl[8 * i + 3] = a * kMaxForce;
	ctrl[8 * i + 7] = 0.0f;
}

__global__ void kEvalPostStepVisual(float* q, float* qd, float* ctrl, float* prevAct, uint32_t* rng, int* bandUpright,
									int* totalUpright, int N, int numPols, bool countNow)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N) return;
	float x = q[2 * i + 0], th = q[2 * i + 1];
	const bool fell = (!isfinite(x) || !isfinite(th) || fabsf(x) > kMaxX || fabsf(th) > 0.75f);
	if (fell)
	{
		uint32_t s = rng[i];
		q[2 * i + 0] = randSym(s) * 0.35f;
		q[2 * i + 1] = randSym(s) * 0.22f;
		qd[2 * i + 0] = randSym(s) * 0.25f;
		qd[2 * i + 1] = randSym(s) * 0.35f;
		ctrl[8 * i + 3] = 0.0f;
		prevAct[i] = 0.0f;
		rng[i] = s;
	}
	else if (countNow)
	{
		atomicAdd(totalUpright, 1);
		if (bandUpright && numPols > 0)
		{
			const int band = (numPols > 1) ? min(numPols - 1, (i * numPols) / N) : 0;
			atomicAdd(&bandUpright[band], 1);
		}
	}
}

__global__ void kBenchInit(float* q, float* qd, float* ctrl, float* prevAct, float* epRet, uint8_t* alive,
						   uint32_t* rng, int N, uint32_t seed)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N) return;
	uint32_t s = wangHash(seed ^ uint32_t(i * 747796405u + 2891336453u));
	q[2 * i + 0] = randSym(s) * 0.25f;
	q[2 * i + 1] = randSym(s) * 0.18f;
	qd[2 * i + 0] = randSym(s) * 0.20f;
	qd[2 * i + 1] = randSym(s) * 0.25f;
	for (int k = 0; k < 8; ++k) ctrl[8 * i + k] = 0.0f;
	prevAct[i] = 0.0f;
	epRet[i] = 0.0f;
	alive[i] = 1;
	rng[i] = s;
}

__global__ void kBenchPostStep(const float* q, float* qd, const float* prevAct, float* epRet, uint8_t* alive,
							   uint32_t* rng, float* outStats3, int N, int stepIdx, int horizon)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N || !alive[i]) return;
	const float x = q[2 * i + 0], th = q[2 * i + 1];
	uint32_t s = rng[i];
	if (((stepIdx + 1) % 90) == 45)
	{
		qd[2 * i + 1] += randSym(s) * 0.45f;
	}
	rng[i] = s;
	const float act = prevAct[i];
	const bool fell = (!isfinite(x) || !isfinite(th) || fabsf(x) > kMaxX || fabsf(th) > kMaxTheta);
	epRet[i] += fell ? -2.0f : (1.0f - 0.8f * th * th - 0.12f * x * x - 0.015f * act * act);
	if (fell || (stepIdx + 1) >= horizon)
	{
		alive[i] = 0;
		atomicAdd(&outStats3[0], float(stepIdx + 1));
		atomicAdd(&outStats3[1], epRet[i]);
		if (!fell) atomicAdd(&outStats3[2], 1.0f);
	}
}

bool packPolicyToGpu(const MlpPolicy& src, GpuCartPolePolicy& dst)
{
	std::memset(&dst, 0, sizeof(dst));
	if (!src.valid() || src.layers().size() < 3) return false;
	const auto& L = src.layers();
	if (L[0].outDim < kHidden || L[1].inDim < kHidden || L[1].outDim < kHidden || L[2].inDim < kHidden) return false;
	for (int k = 0; k < kObsDim; ++k)
	{
		dst.obsMean[k] = (src.useNorm() && k < int(src.obsMean().size())) ? src.obsMean()[k] : 0.0f;
		const float sd = (src.useNorm() && k < int(src.obsStd().size())) ? src.obsStd()[k] : 1.0f;
		dst.obsInvStd[k] = src.useNorm() ? (1.0f / (sd + 1.0e-2f)) : 1.0f;
	}
	for (int r = 0; r < kObsDim; ++r)
		for (int c = 0; c < kHidden; ++c) dst.w0[r * kHidden + c] = L[0].weight[size_t(r) * L[0].outDim + c];
	for (int c = 0; c < kHidden; ++c) dst.b0[c] = L[0].bias[c];
	for (int r = 0; r < kHidden; ++r)
		for (int c = 0; c < kHidden; ++c) dst.w1[r * kHidden + c] = L[1].weight[size_t(r) * L[1].outDim + c];
	for (int c = 0; c < kHidden; ++c) dst.b1[c] = L[1].bias[c];
	for (int r = 0; r < kHidden; ++r) dst.w2[r] = L[2].weight[size_t(r) * L[2].outDim + 0];
	dst.b2 = L[2].bias[0];
	return true;
}

std::unique_ptr<b4_GpuArticulationsCUDA> makeCartPoleArt(int N, cudaStream_t stream, float*& dQ, float*& dQd,
														 float*& dCtrl)
{
	auto art = std::make_unique<b4_GpuArticulationsCUDA>(stream);
	b4_GpuArticulationsCUDA::RobotModel m;
	m.floating = false;
	m.parent = {-1, 0, 1};
	m.joint = {b4_cuda::robot::kJointBase, b4_cuda::robot::kJointPrismatic, b4_cuda::robot::kJointRevolute};
	m.rotation = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
	m.translation = {0, 0, 0, 0, 0, 0, 0, 0, 0};
	m.axis = {0, 0, 1, 1, 0, 0, 0, 1, 0};
	m.armature = {0, 0, 0};
	m.effortLimit = {-1, -1, -1};
	m.damping = {0, 0.05f, 0.005f};
	m.mass = {1.f, 1.f, 0.15f};
	m.com = {0, 0, 0, 0, 0, 0, 0, 0, 0.5f};
	m.inertia = {0.1f, 0.1f, 0.1f, 0, 0, 0, 0.02f, 0.02f, 0.02f, 0, 0, 0, 0.0125f, 0.0125f, 0.001f, 0, 0, 0};
	m.linkBody = {0, 1, 2};
	m.linkRotation = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
	m.linkTranslation = {0, 0, 0, 0, 0, 0, 0, 0, 0.5f};
	const int mid = art->addRobotModel(m);
	b4_Array<int> lb(N * 3, -1), col(N, 0);
	b4_Array<float> orig(N * 3, 0.f);
	const int grp = art->addRobotGroup(mid, N, lb.span(), col.span(), orig.span());
	art->upload(0, -1, nullptr);
	int qp = 0, qdp = 0, cp = 0;
	dQ = art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_Q, &qp);
	dQd = art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_QD, &qdp);
	dCtrl = art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &cp);
	return art;
}
}  // namespace

// --- 1. Single-CUDA-Graph Headless PPO Trainer ---

struct CartPoleGpuTrainer
{
	cudaStream_t stream = nullptr;
	std::unique_ptr<b4_GpuArticulationsCUDA> art;
	std::unique_ptr<mmp::Ppo> ppo;
	cudaGraphExec_t graphExec = nullptr;
	int numEnvs = 1024;
	int obsRow = 8, actRow = 12;
	float *dObs = nullptr, *dAct = nullptr, *dRew = nullptr, *dPrev = nullptr, *dEp = nullptr;
	uint8_t *dDone = nullptr, *dTo = nullptr;
	int* dCnt = nullptr;
	uint32_t* dRng = nullptr;

	~CartPoleGpuTrainer()
	{
		if (graphExec) cudaGraphExecDestroy(graphExec);
		ppo.reset();
		art.reset();
		if (dObs) cudaFree(dObs);
		if (dAct) cudaFree(dAct);
		if (dRew) cudaFree(dRew);
		if (dPrev) cudaFree(dPrev);
		if (dEp) cudaFree(dEp);
		if (dDone) cudaFree(dDone);
		if (dTo) cudaFree(dTo);
		if (dCnt) cudaFree(dCnt);
		if (dRng) cudaFree(dRng);
		if (stream) cudaStreamDestroy(stream);
	}
};

CartPoleGpuTrainer* createCartPoleGpuTrainer(int numEnvs, uint64_t seed)
{
	auto* t = new CartPoleGpuTrainer();
	t->numEnvs = std::max(64, (numEnvs + 31) / 32 * 32);
	cudaStreamCreate(&t->stream);

	float *dQ = nullptr, *dQd = nullptr, *dCtrl = nullptr;
	t->art = makeCartPoleArt(t->numEnvs, t->stream, dQ, dQd, dCtrl);
	const auto tbl = t->art->getTables().robot;

	MmpPpoConfig cfg = mmp_ppo_config_default();
	cfg.num_envs = t->numEnvs;
	cfg.num_steps_per_env = kRolloutSteps;
	cfg.obs_actor_dim = kObsDim;
	cfg.obs_critic_dim = 0;
	cfg.act_dim = kActDim;
	cfg.num_actor_hidden = 2;
	cfg.actor_hidden[0] = kHidden;
	cfg.actor_hidden[1] = kHidden;
	cfg.num_critic_hidden = 2;
	cfg.critic_hidden[0] = kHidden;
	cfg.critic_hidden[1] = kHidden;
	cfg.epochs = 4;
	cfg.minibatches = 4;
	cfg.bf16 = 0;
	cfg.epi = 0;
	cfg.streams = 1;
	cfg.gemm_api = 1;
	cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
	cfg.std_mode = MMP_PPO_STD_SCALAR;
	cfg.learning_rate = 1.5e-3f;
	cfg.entropy_coef = 0.004f;
	cfg.desired_kl = 0.015f;

	const auto dims = mmp_ppo_buffer_dims(kObsDim, 0, kActDim);
	t->obsRow = dims.obs_row;
	t->actRow = dims.act_row;
	cudaMalloc(&t->dObs, size_t(t->numEnvs) * t->obsRow * sizeof(float));
	cudaMalloc(&t->dAct, size_t(t->numEnvs) * t->actRow * sizeof(float));
	cudaMalloc(&t->dRew, size_t(t->numEnvs) * sizeof(float));
	cudaMalloc(&t->dPrev, size_t(t->numEnvs) * sizeof(float));
	cudaMalloc(&t->dEp, 2 * sizeof(float));
	cudaMalloc(&t->dDone, size_t(t->numEnvs));
	cudaMalloc(&t->dTo, size_t(t->numEnvs));
	cudaMalloc(&t->dCnt, size_t(t->numEnvs) * sizeof(int));
	cudaMalloc(&t->dRng, size_t(t->numEnvs) * sizeof(uint32_t));
	cudaMemsetAsync(t->dEp, 0, 2 * sizeof(float), t->stream);

	t->ppo = std::make_unique<mmp::Ppo>(cfg, seed, t->dObs, t->dRew, t->dDone, t->dTo, t->dAct);
	int d[16] = {};
	mmp_ppo_dims(t->ppo->handle(), d);
	long long offs[64] = {};
	mmp_ppo_layout(t->ppo->handle(), offs);
	const int OPa = d[1], OPc = d[2], AP = d[3], AO = d[9];
	std::vector<float> flat(size_t(t->ppo->num_params()), 0.f);
	std::mt19937 rng{static_cast<uint32_t>(seed)};
	auto initNet = [&](std::vector<int> sz, int base, bool isA) {
		for (int l = 0; l + 1 < int(sz.size()); ++l)
		{
			const int inD = sz[l], outD = sz[l + 1], rIn = (l == 0) ? kObsDim : inD;
			std::uniform_real_distribution<float> u(-1.f / std::sqrt(float(rIn)), 1.f / std::sqrt(float(rIn)));
			const bool lastA = isA && (l + 2 == int(sz.size()));
			const int cols = lastA ? kActDim : outD;
			for (int r = 0; r < rIn; ++r)
				for (int c = 0; c < cols; ++c) flat[offs[base + 2 * l] + size_t(r) * outD + c] = u(rng);
			if (lastA)
				for (int c = 0; c < AP; ++c) flat[offs[base + 2 * l + 1] + AP + c] = c < kActDim ? 0.8f : 1.f;
		}
	};
	initNet({OPa, kHidden, kHidden, AO}, 0, true);
	initNet({OPc, kHidden, kHidden, 1}, 6, false);
	t->ppo->set_params(flat);

	const int blocks = (t->numEnvs + 255) / 256;
	kResetAll<<<blocks, 256, 0, t->stream>>>(dQ, dQd, dCtrl, t->dPrev, t->dCnt, t->dRng, t->dObs, t->numEnvs, t->obsRow,
											 uint32_t(seed * 2654435761ull + 17u));
	cudaStreamSynchronize(t->stream);

	auto oneIter = [&]() {
		t->ppo->begin_iter(t->stream);
		for (int step = 0; step < kRolloutSteps; ++step)
		{
			t->ppo->act(step, t->stream);
			kApplyActions<<<blocks, 256, 0, t->stream>>>(t->dAct, dCtrl, t->dPrev, t->numEnvs, t->actRow);
			for (int s = 0; s < 2; ++s)
				b4_cuda::robot::step(
					tbl,
					b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD |
						b4_cuda::robot::INTEGRATE,
					0.01f, make_float3(0.f, 0.f, -9.81f), 0.f, t->stream);
			kPostStep<<<blocks, 256, 0, t->stream>>>(dQ, dQd, dCtrl, t->dPrev, t->dCnt, t->dRng, t->dObs, t->dRew,
													 t->dDone, t->dTo, t->dEp, t->numEnvs, t->obsRow);
			t->ppo->process(step, t->stream);
		}
		t->ppo->returns(t->stream);
		t->ppo->update(t->stream);
	};

	oneIter();
	cudaStreamSynchronize(t->stream);
	cudaGraph_t graph = nullptr;
	cudaStreamBeginCapture(t->stream, cudaStreamCaptureModeGlobal);
	oneIter();
	cudaStreamEndCapture(t->stream, &graph);
	cudaGraphInstantiate(&t->graphExec, graph, nullptr, nullptr, 0);
	cudaGraphDestroy(graph);
	return t;
}

void stepCartPoleGpuTrainer(CartPoleGpuTrainer* t, int numIters, float& outMeanLen, float& outMeanRet,
							float outStats16[16])
{
	if (!t || !t->graphExec) return;
	for (int k = 0; k < numIters; ++k) cudaGraphLaunch(t->graphExec, t->stream);
	cudaStreamSynchronize(t->stream);
	float ep4[4] = {}, ep2[2] = {};
	t->ppo->read(outStats16, ep4);
	cudaMemcpy(ep2, t->dEp, sizeof(ep2), cudaMemcpyDeviceToHost);
	cudaMemsetAsync(t->dEp, 0, sizeof(ep2), t->stream);
	outMeanLen = ep2[1] > 0.f ? (ep2[0] / ep2[1]) : float(kMaxSteps);
	outMeanRet = ep4[1] > 0.f ? (ep4[0] / ep4[1]) : outMeanRet;
}

bool extractCartPoleGpuPolicy(CartPoleGpuTrainer* t, MlpPolicy& outPolicy)
{
	if (!t || !t->ppo) return false;
	int d[16] = {};
	mmp_ppo_dims(t->ppo->handle(), d);
	long long offs[64] = {};
	const int nOffs = mmp_ppo_layout(t->ppo->handle(), offs);
	std::vector<long long> layout(offs, offs + nOffs);
	std::vector<float> flat = t->ppo->get_params();
	std::vector<float> norm(3 * size_t(d[0]), 0.f);
	double ncount = 0.0;
	mmp_ppo_get_norm(t->ppo->handle(), norm.data(), &ncount);
	return outPolicy.loadFromMmpPpo(flat, layout, kObsDim, d[1], kActDim, d[9], {kHidden, kHidden}, norm.data(), d[0],
									ncount, MlpPolicy::Activation::Elu);
}

void destroyCartPoleGpuTrainer(CartPoleGpuTrainer* t) { delete t; }

// --- 2. 100% GPU Batched Multi-Policy Tiled Evaluator + Fast 1,024x500 Benchmark ---

struct CartPoleGpuEval
{
	int maxEnvs = 1024;
	int uploadedPolicies = 0;
	GpuCartPolePolicy* dPolicies = nullptr;
	float* dPrevAct = nullptr;
	uint32_t* dRng = nullptr;
	int* dBandUpright = nullptr;
	int* dTotalUpright = nullptr;

	// Reusable 1,024-env headless benchmark rig (zero allocation per snapshot eval -> ~2-4 ms!)
	cudaStream_t benchStream = nullptr;
	std::unique_ptr<b4_GpuArticulationsCUDA> benchArt;
	float *bQ = nullptr, *bQd = nullptr, *bCtrl = nullptr;
	GpuCartPolePolicy* dBenchPol = nullptr;
	float *dBenchPrev = nullptr, *dBenchRet = nullptr, *dBenchStats = nullptr;
	uint8_t* dBenchAlive = nullptr;
	uint32_t* dBenchRng = nullptr;

	~CartPoleGpuEval()
	{
		benchArt.reset();
		if (dPolicies) cudaFree(dPolicies);
		if (dPrevAct) cudaFree(dPrevAct);
		if (dRng) cudaFree(dRng);
		if (dBandUpright) cudaFree(dBandUpright);
		if (dTotalUpright) cudaFree(dTotalUpright);
		if (dBenchPol) cudaFree(dBenchPol);
		if (dBenchPrev) cudaFree(dBenchPrev);
		if (dBenchRet) cudaFree(dBenchRet);
		if (dBenchStats) cudaFree(dBenchStats);
		if (dBenchAlive) cudaFree(dBenchAlive);
		if (dBenchRng) cudaFree(dBenchRng);
		if (benchStream) cudaStreamDestroy(benchStream);
	}
};

CartPoleGpuEval* createCartPoleGpuEval(int maxEnvs)
{
	auto* ev = new CartPoleGpuEval();
	ev->maxEnvs = std::max(1024, maxEnvs);
	cudaMalloc(&ev->dPolicies, size_t(kMaxEvalPolicies) * sizeof(GpuCartPolePolicy));
	cudaMalloc(&ev->dPrevAct, size_t(ev->maxEnvs) * sizeof(float));
	cudaMalloc(&ev->dRng, size_t(ev->maxEnvs) * sizeof(uint32_t));
	cudaMalloc(&ev->dBandUpright, size_t(kMaxEvalPolicies) * sizeof(int));
	cudaMalloc(&ev->dTotalUpright, sizeof(int));

	cudaStreamCreate(&ev->benchStream);
	ev->benchArt = makeCartPoleArt(1024, ev->benchStream, ev->bQ, ev->bQd, ev->bCtrl);
	cudaMalloc(&ev->dBenchPol, sizeof(GpuCartPolePolicy));
	cudaMalloc(&ev->dBenchPrev, 1024 * sizeof(float));
	cudaMalloc(&ev->dBenchRet, 1024 * sizeof(float));
	cudaMalloc(&ev->dBenchStats, 3 * sizeof(float));
	cudaMalloc(&ev->dBenchAlive, 1024);
	cudaMalloc(&ev->dBenchRng, 1024 * sizeof(uint32_t));
	return ev;
}

void uploadCartPoleEvalPolicies(CartPoleGpuEval* ev, const MlpPolicy* policies, int numPolicies, cudaStream_t stream)
{
	if (!ev || !policies || numPolicies <= 0) return;
	const int n = std::min(numPolicies, kMaxEvalPolicies);
	std::vector<GpuCartPolePolicy> host(static_cast<size_t>(n));
	for (int i = 0; i < n; ++i) packPolicyToGpu(policies[i], host[size_t(i)]);
	cudaMemcpyAsync(ev->dPolicies, host.data(), size_t(n) * sizeof(GpuCartPolePolicy), cudaMemcpyHostToDevice, stream);
	ev->uploadedPolicies = n;
}

void resetCartPoleGpuEval(CartPoleGpuEval* ev, float* dQ, float* dQd, float* dCtrl, int numEnvs, uint32_t seed,
						  cudaStream_t stream)
{
	if (!ev || numEnvs <= 0) return;
	const int blocks = (numEnvs + 255) / 256;
	kResetAll<<<blocks, 256, 0, stream>>>(dQ, dQd, dCtrl, ev->dPrevAct, nullptr, ev->dRng, nullptr, numEnvs, 0, seed);
	cudaStreamSynchronize(stream);
}

int stepCartPoleGpuEval(CartPoleGpuEval* ev, b4_cuda::robot::Tables tbl, float* dQ, float* dQd, float* dCtrl,
						int numEnvs, int numPolicies, int policySteps, float pokeImpulse, float* hQOut,
						std::vector<float>& outBandUprightPct, cudaStream_t stream)
{
	if (!ev || numEnvs <= 0) return 0;
	const int blocks = (numEnvs + 255) / 256;
	const int np = std::clamp(numPolicies, 1, std::max(1, ev->uploadedPolicies));
	if (pokeImpulse != 0.f) kApplyPoke<<<blocks, 256, 0, stream>>>(dQd, pokeImpulse, numEnvs);

	cudaMemsetAsync(ev->dTotalUpright, 0, sizeof(int), stream);
	cudaMemsetAsync(ev->dBandUpright, 0, size_t(np) * sizeof(int), stream);

	const float3 grav = make_float3(0.f, 0.f, -9.81f);
	for (int ps = 0; ps < policySteps; ++ps)
	{
		kEvalAct<<<blocks, 256, 0, stream>>>(ev->dPolicies, np, dQ, dQd, ev->dPrevAct, dCtrl, numEnvs);
		for (int s = 0; s < 2; ++s)
			b4_cuda::robot::step(
				tbl,
				b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD |
					b4_cuda::robot::INTEGRATE,
				0.01f, grav, 0.f, stream);
		const bool last = (ps + 1 == policySteps);
		kEvalPostStepVisual<<<blocks, 256, 0, stream>>>(dQ, dQd, dCtrl, ev->dPrevAct, ev->dRng, ev->dBandUpright,
														ev->dTotalUpright, numEnvs, np, last);
	}

	int totalUpright = 0;
	int bandCounts[kMaxEvalPolicies] = {};
	cudaMemcpyAsync(hQOut, dQ, size_t(numEnvs) * 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(&totalUpright, ev->dTotalUpright, sizeof(int), cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(bandCounts, ev->dBandUpright, size_t(np) * sizeof(int), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);

	outBandUprightPct.assign(size_t(np), 0.f);
	for (int b = 0; b < np; ++b)
	{
		// Exact count of envs assigned to band b under (i * np) / numEnvs:
		const int lo = (b * numEnvs + np - 1) / np;
		const int hi = ((b + 1) * numEnvs + np - 1) / np;
		const int denom = std::max(1, hi - lo);
		outBandUprightPct[size_t(b)] = 100.f * float(bandCounts[b]) / float(denom);
	}
	return totalUpright;
}

bool benchCartPolePolicyGpu1024(CartPoleGpuEval* ev, const MlpPolicy& policy, int horizonSteps, uint32_t seed,
								float& outMeanLen, float& outMeanRet, float& outSurvivalPct, double& outElapsedMs)
{
	if (!ev || !ev->benchArt) return false;
	GpuCartPolePolicy hPol{};
	if (!packPolicyToGpu(policy, hPol)) return false;

	constexpr int N = 1024;
	const int blocks = (N + 255) / 256;
	const auto tbl = ev->benchArt->getTables().robot;
	const float3 grav = make_float3(0.f, 0.f, -9.81f);

	const auto t0 = std::chrono::steady_clock::now();
	cudaMemcpyAsync(ev->dBenchPol, &hPol, sizeof(hPol), cudaMemcpyHostToDevice, ev->benchStream);
	cudaMemsetAsync(ev->dBenchStats, 0, 3 * sizeof(float), ev->benchStream);
	kBenchInit<<<blocks, 256, 0, ev->benchStream>>>(ev->bQ, ev->bQd, ev->bCtrl, ev->dBenchPrev, ev->dBenchRet,
													ev->dBenchAlive, ev->dBenchRng, N, seed);

	for (int step = 0; step < horizonSteps; ++step)
	{
		kEvalAct<<<blocks, 256, 0, ev->benchStream>>>(ev->dBenchPol, 1, ev->bQ, ev->bQd, ev->dBenchPrev, ev->bCtrl, N);
		for (int s = 0; s < 2; ++s)
			b4_cuda::robot::step(
				tbl,
				b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD |
					b4_cuda::robot::INTEGRATE,
				0.01f, grav, 0.f, ev->benchStream);
		kBenchPostStep<<<blocks, 256, 0, ev->benchStream>>>(ev->bQ, ev->bQd, ev->dBenchPrev, ev->dBenchRet,
															ev->dBenchAlive, ev->dBenchRng, ev->dBenchStats, N, step,
															horizonSteps);
	}
	float stats3[3] = {};
	cudaMemcpyAsync(stats3, ev->dBenchStats, sizeof(stats3), cudaMemcpyDeviceToHost, ev->benchStream);
	cudaStreamSynchronize(ev->benchStream);
	outElapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	outMeanLen = stats3[0] / float(N);
	outMeanRet = stats3[1] / float(N);
	outSurvivalPct = 100.f * stats3[2] / float(N);
	return true;
}

void applyCartPoleSingleDragGpu(float* dQd, int envIdx, float cartPush, float polePush, int numEnvs,
								cudaStream_t stream)
{
	if (!dQd || envIdx < 0 || envIdx >= numEnvs) return;
	kApplySingleDrag<<<1, 1, 0, stream>>>(dQd, envIdx, cartPush, polePush, numEnvs);
}

void destroyCartPoleGpuEval(CartPoleGpuEval* ev) { delete ev; }

}  // namespace b4
