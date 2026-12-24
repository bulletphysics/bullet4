// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_sample_cartpole.cpp: CartPole Play/Eval Demo + Integrated Headless PPO Training & TensorBoard Dashboard.
// - Launches immediately in smooth Play/Eval mode running the embedded pre-trained policy (500/500 survival!).
// - Tiled parallel rollout page scales up to 1,024 simultaneous CartPoles (32x32 grid!) evaluated 100% on GPU.
// - Press "Train Policy" to open the TensorBoard dashboard (6 live curves + regular policy snapshots with exact
//   1,024x500 GPU parallel evals + periodic live rollout previews + side-by-side "Compare All Snapshots"!).
#include "b4_cartpole_pretrained.h"
#include "b4_policy.h"
#include "b4_rl_dashboard.h"
#include "b4_sample_common.h"

#include "imgui.h"

#include "bullet4/common/array.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "mmp_ppo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace b4
{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
struct CartPoleGpuTrainer;
CartPoleGpuTrainer* createCartPoleGpuTrainer(int numEnvs, uint64_t seed);
void stepCartPoleGpuTrainer(CartPoleGpuTrainer* t, int numIters, float& outMeanLen, float& outMeanRet,
							float outStats16[16]);
bool extractCartPoleGpuPolicy(CartPoleGpuTrainer* t, MlpPolicy& outPolicy);
void destroyCartPoleGpuTrainer(CartPoleGpuTrainer* t);

struct CartPoleGpuEval;
CartPoleGpuEval* createCartPoleGpuEval(int maxEnvs);
void uploadCartPoleEvalPolicies(CartPoleGpuEval* ev, const MlpPolicy* policies, int numPolicies, cudaStream_t stream);
void resetCartPoleGpuEval(CartPoleGpuEval* ev, float* dQ, float* dQd, float* dCtrl, int numEnvs, uint32_t seed,
						  cudaStream_t stream);
int stepCartPoleGpuEval(CartPoleGpuEval* ev, b4_cuda::robot::Tables tbl, float* dQ, float* dQd, float* dCtrl,
						int numEnvs, int numPolicies, int policySteps, float pokeImpulse, float* hQOut,
						std::vector<float>& outBandUprightPct, cudaStream_t stream);
bool benchCartPolePolicyGpu1024(CartPoleGpuEval* ev, const MlpPolicy& policy, int horizonSteps, uint32_t seed,
								float& outMeanLen, float& outMeanRet, float& outSurvivalPct, double& outElapsedMs);
void applyCartPoleSingleDragGpu(float* dQd, int envIdx, float cartPush, float polePush, int numEnvs,
								cudaStream_t stream);
void destroyCartPoleGpuEval(CartPoleGpuEval* ev);
#endif

namespace
{
constexpr int kObsDim = 6;  // [x, x_dot, sin(theta), cos(theta), theta_dot, prev_act]
constexpr int kActDim = 1;
constexpr float kMaxForce = 15.0f;
constexpr float kMaxX = 2.4f;
constexpr float kMaxTheta = 0.42f;
constexpr int kMaxEpSteps = 500;
constexpr int kRolloutSteps = 24;
constexpr float kSubDt = 0.01f;
constexpr int kPpoUpdatesPerIter = 16;  // 4 epochs x 4 minibatches

MlpPolicy makePretrainedPolicy()
{
	using namespace cartpole_pretrained;
	MlpPolicy pol;
	std::vector<float> flat;
	std::vector<long long> offs;
	auto pushF16 = [&](const uint16_t* src, size_t n) {
		offs.push_back(static_cast<long long>(flat.size()));
		for (size_t i = 0; i < n; ++i) flat.push_back(MlpPolicy::fp16ToFp32(src[i]));
	};
	auto pushF32 = [&](const float* src, size_t n) {
		offs.push_back(static_cast<long long>(flat.size()));
		flat.insert(flat.end(), src, src + n);
	};
	pushF16(kW0, 6 * 64);
	pushF32(kB0, 64);
	pushF16(kW1, 64 * 64);
	pushF32(kB1, 64);
	pushF16(kW2, 64);
	pushF32(kB2, 1);

	float norm3O[3 * kObsDim] = {};
	for (int i = 0; i < kObsDim; ++i)
	{
		norm3O[i] = kObsMean[i];
		norm3O[2 * kObsDim + i] = kObsStd[i];
	}
	pol.loadFromMmpPpo(flat, offs, kObsDim, kObsDim, kActDim, kActDim, {64, 64}, norm3O, kObsDim, 1.0,
					   MlpPolicy::Activation::Elu);
	return pol;
}

class CartPoleSample final : public Example
{
public:
	~CartPoleSample() override { cleanup(); }

	void defineParams(ParamList& p) override
	{
		p.addFloat("Eval Speed", 1.0f, 0.25f, 8.0f, false, "Rollout playback speed multiplier (1x = real-time)");
		p.addButton("Poke Left (-)", "Apply a sideways angular impulse to test policy recovery (or Left arrow)");
		p.addButton("Poke Right (+)", "Apply a sideways angular impulse to test policy recovery (or Right arrow)");
		p.addButton("Randomize Poses", "Reset all tiled carts to fresh tilted initial states");
	}

	void setup(ExampleContext& ctx) override
	{
		if (!m_initializedOnce)
		{
			m_activePolicy = makePretrainedPolicy();
			m_policyLabel = "Pre-trained (500/500)";
			m_initializedOnce = true;
		}
		rebuildPlayScene(*ctx.scene);
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (!m_art) return;

		if (ctx.params->consumeButton("Randomize Poses")) resetPlayEnvs();

		// 1. Headless training burst interleaved with periodic live tiled rollout previews!
		if (m_dash.phase() == RlDashboard::Phase::TrainingBurst)
		{
			tickHeadlessBurst();
			ctx.bodyCount = m_trainEnvs * 2;
			ctx.contactCount = 0;
			const auto& lm = m_dash.latest();
			char buf[192];
			std::snprintf(buf, sizeof(buf),
						  "TRAINING HEADLESS: iter %d/%d | len %.0f/%d | %.1fM steps/s | %d snaps", lm.iter,
						  m_dash.targetIters(), lm.meanLen, kMaxEpSteps, lm.stepsPerSec * 1e-6,
						  int(m_dash.snapshots().size()));
			ctx.statusText = buf;
			return;
		}

		// 2. Rollout / Play stepping (runs in IdlePlay, Paused, and periodic RolloutPreview!).
		if (m_dash.phase() == RlDashboard::Phase::RolloutPreview)
		{
			m_previewElapsed += dt;
			if (m_previewElapsed >= m_dash.previewSec())
			{
				if (m_trainIter < m_dash.targetIters())
					m_dash.setPhase(RlDashboard::Phase::TrainingBurst);
				else
					finishTraining(false);
			}
		}

		float poke = 0.f;
		if (ctx.params->consumeButton("Poke Left (-)") || ctx.isKeyDown(0xFF51)) poke -= 1.3f;
		if (ctx.params->consumeButton("Poke Right (+)") || ctx.isKeyDown(0xFF53)) poke += 1.3f;

		// Interactive right-mouse grab/pull on any individual tiled CartPole!
		if (m_pickedEnv >= 0 && m_pickedEnv < m_numPlay)
		{
			const Vec3 o = m_gridOrigins[size_t(m_pickedEnv)];
			const float x = m_hQ[size_t(m_pickedEnv) * 2 + 0];
			const float th = m_hQ[size_t(m_pickedEnv) * 2 + 1];
			const Vec3 cartPos(o.x + x, o.y, o.z);
			const Quat poleQ = quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), th);
			const Vec3 tipOff = quatRotate(poleQ, Vec3(0.f, 0.f, 1.0f));
			const Vec3 tipPos(cartPos.x + tipOff.x, cartPos.y + tipOff.y, cartPos.z + tipOff.z);
			const float dx = std::clamp(m_pickTarget.x - tipPos.x, -1.8f, 1.8f);
			const float cartPush = dx * 0.45f;
			const float polePush = dx * 1.15f;
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
			applyCartPoleSingleDragGpu(m_dQd, m_pickedEnv, cartPush, polePush, m_numPlay, m_stream);
#else
			m_hQd[size_t(m_pickedEnv) * 2 + 0] += cartPush;
			m_hQd[size_t(m_pickedEnv) * 2 + 1] += polePush;
			cudaMemcpyAsync(m_dQd, m_hQd.data(), m_hQd.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
#endif
			if (ctx.solver->showDebugLines)
				ctx.scene->drawLine(tipPos, m_pickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}

		const float speedMult = ctx.params->getFloat("Eval Speed", 1.0f);
		const int policySteps = std::clamp(int(std::lround(speedMult)), 1, 8);
		const int upright = stepTiledRollout(policySteps, poke);
		m_dash.setLiveRolloutStats(upright, m_numPlay, m_bandUprightPct);

		syncPlayVisuals(*ctx.scene);
		ctx.bodyCount = m_numPlay * 2;
		ctx.contactCount = 0;

		const bool comparing =
			(m_dash.tileEvalMode() == RlTileEvalMode::CompareSnapshots && !m_dash.snapshots().empty());
		char buf[192];
		if (m_dash.phase() == RlDashboard::Phase::RolloutPreview)
		{
			std::snprintf(buf, sizeof(buf), "ROLLOUT PREVIEW (iter %d) | %d/%d upright (%d tiled)", m_trainIter,
						  upright, m_numPlay, m_numPlay);
		}
		else if (comparing)
		{
			std::snprintf(buf, sizeof(buf), "COMPARE %d SNAPSHOTS across %d tiled envs | %d upright",
						  int(m_dash.snapshots().size()), m_numPlay, upright);
		}
		else
		{
			std::snprintf(buf, sizeof(buf), "PLAY (%s) | %d/%d upright (%d tiled)", m_policyLabel.c_str(), upright,
						  m_numPlay, m_numPlay);
		}
		ctx.statusText = buf;
	}

	void drawGui(ExampleContext& ctx) override
	{
		const auto act = m_dash.drawInspectorControls(m_policyLabel, float(kMaxEpSteps));
		if (act.startNewRun) startTrainingRun();
		if (act.resumeRun) m_dash.setPhase(RlDashboard::Phase::TrainingBurst);
		if (act.stopRun) finishTraining(true);
		if (act.restorePretrained)
		{
			m_activePolicy = makePretrainedPolicy();
			m_policyLabel = "Pre-trained (500/500)";
			m_dash.setTileEvalMode(RlTileEvalMode::SelectedPolicy);
			m_evalPoliciesDirty = true;
			resetPlayEnvs();
		}
		if (act.triggerRolloutNow && m_dash.isRunning())
		{
			captureSnapshotAndStartPreview();
		}
		if (act.runFastEvalNow)
		{
			m_dash.setLastEval(runFastDeterministicEval(m_activePolicy));
		}
		if (act.selectedSnapshot >= 0 && act.selectedSnapshot < int(m_dash.snapshots().size()))
		{
			const auto& sn = m_dash.snapshots()[size_t(act.selectedSnapshot)];
			m_activePolicy = sn.policy;
			m_policyLabel = "Snapshot: " + sn.label;
			m_evalPoliciesDirty = true;
			resetPlayEnvs();
		}
		if (act.evalModeChanged)
		{
			m_evalPoliciesDirty = true;
			resetPlayEnvs();
		}
		if (act.gridSizeChanged)
		{
			ctx.scene->clear();
			rebuildPlayScene(*ctx.scene);
		}
		if (act.cameraPreset >= 0) applyCameraPreset(*ctx.scene, act.cameraPreset);
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (m_numPlay <= 0 || m_gridOrigins.empty()) return false;
		int bestEnv = -1;
		float bestT = 1e9f;
		for (int i = 0; i < m_numPlay; ++i)
		{
			const Vec3 o = m_gridOrigins[size_t(i)];
			const float x = m_hQ[size_t(i) * 2 + 0];
			const float th = m_hQ[size_t(i) * 2 + 1];
			const Quat poleQ = quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), th);
			const Vec3 midOff = quatRotate(poleQ, Vec3(0.f, 0.f, 0.5f));
			const Vec3 center(o.x + x + midOff.x, o.y + midOff.y, o.z + midOff.z);
			const Vec3 oc(center.x - ro.x, center.y - ro.y, center.z - ro.z);
			const float t = oc.x * rd.x + oc.y * rd.y + oc.z * rd.z;
			if (t <= 0.05f || t >= bestT) continue;
			const float px = ro.x + rd.x * t - center.x;
			const float py = ro.y + rd.y * t - center.y;
			const float pz = ro.z + rd.z * t - center.z;
			if (px * px + py * py + pz * pz <= 0.65f * 0.65f)
			{
				bestT = t;
				bestEnv = i;
			}
		}
		if (bestEnv < 0) return false;
		m_pickedEnv = bestEnv;
		hitDist = bestT;
		m_pickTarget = Vec3(ro.x + rd.x * bestT, ro.y + rd.y * bestT, ro.z + rd.z * bestT);
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (m_pickedEnv < 0) return;
		m_pickTarget = Vec3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
	}

	void onRelease(ExampleContext&) override { m_pickedEnv = -1; }

	void teardown(ExampleContext&) override
	{
		m_pickedEnv = -1;
		cleanup();
		m_initializedOnce = false;
	}

	const char* helpText() const override
	{
		return "Right-drag ANY tiled pole to yank & test policy recovery! Left/Right pokes all; click 'Train Policy' for TensorBoard + Snapshots.";
	}

private:
	void cleanup()
	{
		stopTrainers();
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_gpuEval)
		{
			destroyCartPoleGpuEval(m_gpuEval);
			m_gpuEval = nullptr;
		}
#endif
		m_art.reset();
		if (m_stream) cudaStreamDestroy(m_stream);
		m_stream = nullptr;
	}

	void stopTrainers()
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_gpuTrainer)
		{
			destroyCartPoleGpuTrainer(m_gpuTrainer);
			m_gpuTrainer = nullptr;
		}
#else
		m_cpuPpo.reset();
		m_cpuArt.reset();
#endif
	}

	void applyCameraPreset(ExampleScene& scene, int preset)
	{
		const int cols = int(std::ceil(std::sqrt(float(m_numPlay))));
		const int rows = (m_numPlay + cols - 1) / cols;
		const float span = std::max(cols * 5.2f, rows * 2.2f);
		if (preset == 1)
		{
			// Close-up framing a CartPole in the middle of the field, surrounded by neighboring rows
			const int midRow = rows / 2;
			const int midCol = cols / 2;
			const int focusIdx = m_gridOrigins.empty() ? 0 : std::min(m_numPlay - 1, midRow * cols + midCol);
			const Vec3 c = m_gridOrigins.empty() ? Vec3(0.f, 0.f, 0.72f) : m_gridOrigins[size_t(focusIdx)];
			scene.setCamera(Vec3(c.x, c.y, c.z + 0.42f), 2.85f, 16.f, -15.f, 2, 0.05f, std::max(300.f, span * 6.f));
			scene.setCameraFov(50.f);
			scene.setShadowMapWorldSize(18.f);
		}
		else
		{
			// Full tiled overview framing all N envs cleanly
			scene.setCamera(Vec3(0.f, 0.f, 1.0f), std::max(8.5f, span * 0.85f), 28.f, -30.f, 2, 0.1f,
							std::max(300.f, span * 6.f));
			scene.setCameraFov(0.f);
			scene.setShadowMapWorldSize(std::max(22.f, span * 1.35f));
		}
	}

	void rebuildPlayScene(ExampleScene& scene)
	{
		m_art.reset();
		if (!m_stream) cudaStreamCreate(&m_stream);
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (!m_gpuEval) m_gpuEval = createCartPoleGpuEval(1024);
#endif

		m_numPlay = m_dash.tileCount();
		scene.reserveInstances(m_numPlay * 5 + 32);

		m_art = std::make_unique<b4_GpuArticulationsCUDA>(m_stream);
		b4_GpuArticulationsCUDA::RobotModel m;
		m.floating = false;
		m.parent = {-1, 0, 1};
		m.joint = {b4_cuda::robot::kJointBase, b4_cuda::robot::kJointPrismatic, b4_cuda::robot::kJointRevolute};
		m.rotation = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
		m.translation = {0, 0, 0, 0, 0, 0, 0, 0, 0};
		m.axis = {0, 0, 1, 1, 0, 0, 0, 1, 0};
		m.armature = {0.f, 0.f, 0.f};
		m.effortLimit = {-1.f, -1.f, -1.f};
		m.damping = {0.f, 0.05f, 0.005f};
		m.mass = {1.f, 1.f, 0.15f};
		m.com = {0, 0, 0, 0, 0, 0, 0, 0, 0.5f};
		m.inertia = {
			0.1f, 0.1f, 0.1f, 0, 0, 0,
			0.02f, 0.02f, 0.02f, 0, 0, 0,
			0.0125f, 0.0125f, 0.001f, 0, 0, 0,
		};
		m.linkBody = {0, 1, 2};
		m.linkRotation = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
		m.linkTranslation = {0, 0, 0, 0, 0, 0, 0, 0, 0.5f};
		const int modelId = m_art->addRobotModel(m);

		b4_Array<int> linkBodies(m_numPlay * 3, -1);
		b4_Array<int> colours(m_numPlay, 0);
		b4_Array<float> origins(m_numPlay * 3, 0.f);
		const int grp = m_art->addRobotGroup(modelId, m_numPlay, linkBodies.span(), colours.span(), origins.span());
		m_art->upload(0, -1, nullptr);

		int qPer = 0, qdPer = 0, ctrlPer = 0;
		m_dQ = m_art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_Q, &qPer);
		m_dQd = m_art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_QD, &qdPer);
		m_dCtrl = m_art->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &ctrlPer);

		m_hQ.assign(size_t(m_numPlay) * 2, 0.f);
		m_hQd.assign(size_t(m_numPlay) * 2, 0.f);
		m_hCtrl.assign(size_t(m_numPlay) * 8, 0.f);
		m_prevAct.assign(size_t(m_numPlay), 0.f);
		m_evalPoliciesDirty = true;
		resetPlayEnvs();

		const int cols = int(std::ceil(std::sqrt(float(m_numPlay))));
		const int rows = (m_numPlay + cols - 1) / cols;
		const float spacingX = 5.2f, spacingY = 2.2f;
		const float floorHalf = std::max(20.f, 0.58f * std::max(cols * spacingX, rows * spacingY) + 8.f);
		scene.addMarbleFloor(floorHalf, 4.f, 0.5f, 2);

		const int railShape = scene.registerBox(2.55f, 0.04f, 0.04f);
		const int cartShape = scene.registerBox(0.24f, 0.14f, 0.10f);
		const int poleShape = scene.registerCapsule(0.036f, 0.48f, 2);
		const int bobShape = scene.registerSphere(0.082f);
		scene.setShapeMaterial(railShape, MaterialType::Metal, 0.25f);
		scene.setShapeMaterial(cartShape, MaterialType::Metal, 0.18f);
		scene.setShapeMaterial(bobShape, MaterialType::Metal, 0.12f);

		m_gridOrigins.resize(size_t(m_numPlay));
		m_cartInst.resize(size_t(m_numPlay));
		m_poleInst.resize(size_t(m_numPlay));
		m_bobInst.resize(size_t(m_numPlay));
		for (int i = 0; i < m_numPlay; ++i)
		{
			const int r = i / cols, c = i % cols;
			const float ox = (float(c) - 0.5f * float(cols - 1)) * spacingX;
			const float oy = (float(r) - 0.5f * float(rows - 1)) * spacingY;
			const float oz = 0.72f;
			m_gridOrigins[i] = Vec3(ox, oy, oz);
			scene.addInstance(railShape, Vec3(ox, oy, oz), Quat(), Vec3(0.55f, 0.58f, 0.64f));
			m_cartInst[i] = scene.addInstance(cartShape, Vec3(ox, oy, oz), Quat(), Vec3(0.24f, 0.58f, 0.90f));
			m_poleInst[i] = scene.addInstance(poleShape, Vec3(ox, oy, oz + 0.5f), Quat(), paletteColor(i));
			m_bobInst[i] = scene.addInstance(bobShape, Vec3(ox, oy, oz + 1.0f), Quat(), Vec3(0.95f, 0.72f, 0.22f));
		}

		syncPlayVisuals(scene);
		applyCameraPreset(scene, 1);
	}

	void resetOnePlayEnv(int i)
	{
		std::uniform_real_distribution<float> u(-1.f, 1.f);
		m_hQ[size_t(i) * 2 + 0] = u(m_rng) * 0.35f;
		m_hQ[size_t(i) * 2 + 1] = u(m_rng) * 0.22f;
		m_hQd[size_t(i) * 2 + 0] = u(m_rng) * 0.25f;
		m_hQd[size_t(i) * 2 + 1] = u(m_rng) * 0.35f;
		for (int k = 0; k < 8; ++k) m_hCtrl[size_t(i) * 8 + k] = 0.f;
		m_prevAct[i] = 0.f;
	}

	void resetPlayEnvs()
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_gpuEval)
		{
			resetCartPoleGpuEval(m_gpuEval, m_dQ, m_dQd, m_dCtrl, m_numPlay, ++m_evalResetSeed * 2654435761u + 7u,
								 m_stream);
			cudaMemcpyAsync(m_hQ.data(), m_dQ, m_hQ.size() * sizeof(float), cudaMemcpyDeviceToHost, m_stream);
			cudaStreamSynchronize(m_stream);
			return;
		}
#endif
		for (int i = 0; i < m_numPlay; ++i) resetOnePlayEnv(i);
		cudaMemcpyAsync(m_dQ, m_hQ.data(), m_hQ.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		cudaMemcpyAsync(m_dQd, m_hQd.data(), m_hQd.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		cudaMemcpyAsync(m_dCtrl, m_hCtrl.data(), m_hCtrl.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		cudaStreamSynchronize(m_stream);
	}

	int stepTiledRollout(int policySteps, float pokeImpulse)
	{
		const auto& snaps = m_dash.snapshots();
		const bool compareMode = (m_dash.tileEvalMode() == RlTileEvalMode::CompareSnapshots && !snaps.empty());
		const int numSnaps = int(snaps.size());

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_gpuEval)
		{
			if (m_evalPoliciesDirty)
			{
				if (compareMode)
				{
					std::vector<MlpPolicy> list;
					list.reserve(size_t(numSnaps));
					for (const auto& s : snaps) list.push_back(s.policy);
					uploadCartPoleEvalPolicies(m_gpuEval, list.data(), int(list.size()), m_stream);
				}
				else
				{
					uploadCartPoleEvalPolicies(m_gpuEval, &m_activePolicy, 1, m_stream);
				}
				m_evalPoliciesDirty = false;
			}
			const int numPols = compareMode ? numSnaps : 1;
			return stepCartPoleGpuEval(m_gpuEval, m_art->getTables().robot, m_dQ, m_dQd, m_dCtrl, m_numPlay, numPols,
									   policySteps, pokeImpulse, m_hQ.data(), m_bandUprightPct, m_stream);
		}
#endif

		// CPU / WebAssembly fallback path:
		if (pokeImpulse != 0.f)
		{
			for (int i = 0; i < m_numPlay; ++i) m_hQd[size_t(i) * 2 + 1] += pokeImpulse;
			cudaMemcpyAsync(m_dQd, m_hQd.data(), m_hQd.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
		}
		int upright = 0;
		const int numPols = compareMode ? numSnaps : 1;
		std::vector<int> bandUp(size_t(numPols), 0), bandTot(size_t(numPols), 0);

		for (int ps = 0; ps < policySteps; ++ps)
		{
			for (int i = 0; i < m_numPlay; ++i)
			{
				const float x = m_hQ[size_t(i) * 2 + 0];
				const float th = m_hQ[size_t(i) * 2 + 1];
				const float xd = m_hQd[size_t(i) * 2 + 0];
				const float thd = m_hQd[size_t(i) * 2 + 1];
				const float obs[kObsDim] = {x * 0.5f, xd * 0.5f, std::sin(th), std::cos(th), thd * 0.25f, m_prevAct[i]};
				const MlpPolicy& pol =
					compareMode ? snaps[size_t((i * numSnaps) / m_numPlay)].policy : m_activePolicy;
				float act = 0.f;
				pol.eval(obs, &act);
				act = std::clamp(act, -1.f, 1.f);
				m_prevAct[i] = act;
				m_hCtrl[size_t(i) * 8 + 3] = act * kMaxForce;
				m_hCtrl[size_t(i) * 8 + 7] = 0.f;
			}
			cudaMemcpyAsync(m_dCtrl, m_hCtrl.data(), m_hCtrl.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);

			const auto tbl = m_art->getTables().robot;
			const float3 grav = make_float3(0.f, 0.f, -9.81f);
			for (int s = 0; s < 2; ++s)
				b4_cuda::robot::step(
					tbl,
					b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD |
						b4_cuda::robot::INTEGRATE,
					kSubDt, grav, 0.f, m_stream);

			cudaMemcpyAsync(m_hQ.data(), m_dQ, m_hQ.size() * sizeof(float), cudaMemcpyDeviceToHost, m_stream);
			cudaMemcpyAsync(m_hQd.data(), m_dQd, m_hQd.size() * sizeof(float), cudaMemcpyDeviceToHost, m_stream);
			cudaStreamSynchronize(m_stream);

			bool anyReset = false;
			upright = 0;
			std::fill(bandUp.begin(), bandUp.end(), 0);
			std::fill(bandTot.begin(), bandTot.end(), 0);
			for (int i = 0; i < m_numPlay; ++i)
			{
				const int band = compareMode ? ((i * numSnaps) / m_numPlay) : 0;
				++bandTot[size_t(band)];
				const float x = m_hQ[size_t(i) * 2 + 0];
				const float th = m_hQ[size_t(i) * 2 + 1];
				if (!std::isfinite(x) || !std::isfinite(th) || std::fabs(x) > kMaxX || std::fabs(th) > 0.75f)
				{
					resetOnePlayEnv(i);
					anyReset = true;
				}
				else
				{
					++upright;
					++bandUp[size_t(band)];
				}
			}
			if (anyReset)
			{
				cudaMemcpyAsync(m_dQ, m_hQ.data(), m_hQ.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
				cudaMemcpyAsync(m_dQd, m_hQd.data(), m_hQd.size() * sizeof(float), cudaMemcpyHostToDevice, m_stream);
			}
		}
		m_bandUprightPct.assign(size_t(numPols), 0.f);
		for (int b = 0; b < numPols; ++b)
			m_bandUprightPct[size_t(b)] = 100.f * float(bandUp[size_t(b)]) / float(std::max(1, bandTot[size_t(b)]));
		return upright;
	}

	RlEvalResult runFastDeterministicEval(const MlpPolicy& pol)
	{
		RlEvalResult res;
		res.horizon = kMaxEpSteps;
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		if (m_gpuEval)
		{
			res.numEnvs = 1024;
			benchCartPolePolicyGpu1024(m_gpuEval, pol, kMaxEpSteps, 997u + uint32_t(++m_benchSeed), res.meanLen,
									   res.meanRet, res.survivalPct, res.wallMs);
			const double simEnvSec = double(res.numEnvs) * double(kMaxEpSteps) * 0.02;
			res.realtimeFactor = (res.wallMs > 1e-4) ? (simEnvSec / (res.wallMs * 1e-3)) : 0.0;
			return res;
		}
#endif
		// Lightweight deterministic CPU benchmark (32 parallel envs x 300 steps -> ~15 ms)
		constexpr int N = 32;
		constexpr int H = 300;
		res.numEnvs = N;
		res.horizon = H;
		const auto t0 = std::chrono::steady_clock::now();
		auto evalArt = std::make_unique<b4_GpuArticulationsCUDA>(nullptr);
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
		const int mid = evalArt->addRobotModel(m);
		b4_Array<int> lb(N * 3, -1), col(N, 0);
		b4_Array<float> orig(N * 3, 0.f);
		const int grp = evalArt->addRobotGroup(mid, N, lb.span(), col.span(), orig.span());
		evalArt->upload(0, -1, nullptr);
		int qp = 0, qdp = 0, cp = 0;
		float* q = evalArt->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_Q, &qp);
		float* qd = evalArt->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_QD, &qdp);
		float* ctrl = evalArt->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &cp);
		std::mt19937 rng{997u + uint32_t(++m_benchSeed)};
		std::uniform_real_distribution<float> u(-1.f, 1.f);
		std::vector<float> prev(N, 0.f), ret(N, 0.f);
		std::vector<uint8_t> alive(N, 1);
		for (int i = 0; i < N; ++i)
		{
			q[2 * i] = u(rng) * 0.25f;
			q[2 * i + 1] = u(rng) * 0.18f;
			qd[2 * i] = u(rng) * 0.20f;
			qd[2 * i + 1] = u(rng) * 0.25f;
			for (int k = 0; k < 8; ++k) ctrl[8 * i + k] = 0.f;
		}
		float sumLen = 0.f, sumRet = 0.f;
		int survived = 0;
		const auto tbl = evalArt->getTables().robot;
		const float3 grav = make_float3(0.f, 0.f, -9.81f);
		for (int st = 0; st < H; ++st)
		{
			for (int i = 0; i < N; ++i)
			{
				if (!alive[i]) continue;
				const float obs[kObsDim] = {q[2 * i] * 0.5f, qd[2 * i] * 0.5f, std::sin(q[2 * i + 1]),
											std::cos(q[2 * i + 1]), qd[2 * i + 1] * 0.25f, prev[i]};
				float a = 0.f;
				pol.eval(obs, &a);
				a = std::clamp(a, -1.f, 1.f);
				prev[i] = a;
				ctrl[8 * i + 3] = a * kMaxForce;
			}
			for (int s = 0; s < 2; ++s)
				b4_cuda::robot::step(
					tbl,
					b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD |
						b4_cuda::robot::INTEGRATE,
					kSubDt, grav, 0.f, nullptr);
			for (int i = 0; i < N; ++i)
			{
				if (!alive[i]) continue;
				const float x = q[2 * i], th = q[2 * i + 1];
				const bool fell =
					!std::isfinite(x) || !std::isfinite(th) || std::fabs(x) > kMaxX || std::fabs(th) > kMaxTheta;
				ret[i] += fell ? -2.f : (1.f - 0.8f * th * th - 0.12f * x * x - 0.015f * prev[i] * prev[i]);
				if (fell || st + 1 == H)
				{
					alive[i] = 0;
					sumLen += float(st + 1);
					sumRet += ret[i];
					if (!fell) ++survived;
				}
			}
		}
		res.wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		res.meanLen = sumLen / float(N);
		res.meanRet = sumRet / float(N);
		res.survivalPct = 100.f * float(survived) / float(N);
		res.realtimeFactor = (res.wallMs > 1e-4) ? ((double(N) * H * 0.02) / (res.wallMs * 1e-3)) : 0.0;
		return res;
	}

	void startTrainingRun()
	{
		stopTrainers();
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		m_trainEnvs = 1024;
		m_dash.resetRun(m_dash.targetIters(), m_trainEnvs, m_dash.rolloutEvery(), m_dash.previewSec());
		m_gpuTrainer = createCartPoleGpuTrainer(m_trainEnvs, 42ull + uint64_t(++m_trainSeed));
#else
		m_trainEnvs = 64;
		m_dash.resetRun(m_dash.targetIters(), m_trainEnvs, m_dash.rolloutEvery(), m_dash.previewSec());
		initCpuTrainer(m_trainEnvs, 42ull + uint64_t(++m_trainSeed));
#endif
		m_trainIter = 0;
		m_nextSnapshotIter = m_dash.rolloutEvery();
		m_trainWallSec = 0.0;

		// Capture iter-0 untrained baseline snapshot + fast 1,024-env GPU eval!
		MlpPolicy pol0;
		if (extractCurrentTrainerPolicy(pol0))
		{
			const RlEvalResult ev0 = runFastDeterministicEval(pol0);
			m_dash.addSnapshot(0, 0, ev0.meanLen, ev0.meanRet, ev0, std::move(pol0));
			m_evalPoliciesDirty = true;
		}
	}

	void tickHeadlessBurst()
	{
		const auto t0 = std::chrono::steady_clock::now();
		const int remainingToTarget = std::max(0, m_dash.targetIters() - m_trainIter);
		const int remainingToSnap = std::max(1, m_nextSnapshotIter - m_trainIter);
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		// 4 iters per UI frame -> ~4-5 ms/frame = smooth 150+ FPS live animated TensorBoard curves!
		const int batch = std::min({4, remainingToTarget, remainingToSnap});
		float stats16[16] = {};
		float meanLen = m_dash.latest().meanLen, meanRet = m_dash.latest().meanRet;
		stepCartPoleGpuTrainer(m_gpuTrainer, batch, meanLen, meanRet, stats16);
#else
		const int batch = std::min({2, remainingToTarget, remainingToSnap});
		float stats16[16] = {};
		float meanLen = m_dash.latest().meanLen, meanRet = m_dash.latest().meanRet;
		for (int k = 0; k < batch; ++k) runOneCpuPpoIter(meanLen, meanRet, stats16);
#endif
		const double dtBurst = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		m_trainWallSec += dtBurst;
		m_trainIter += batch;

		RlMetrics met;
		met.iter = m_trainIter;
		met.totalEnvSteps = static_cast<long long>(m_trainIter) * m_trainEnvs * kRolloutSteps;
		met.wallSec = m_trainWallSec;
		met.stepsPerSec = (m_trainWallSec > 1e-5) ? (double(met.totalEnvSteps) / m_trainWallSec) : 0.0;
		met.meanLen = meanLen;
		met.meanRet = meanRet;
		met.lr = stats16[0];
		met.surrLoss = stats16[1] / float(kPpoUpdatesPerIter);
		met.valueLoss = stats16[2] / float(kPpoUpdatesPerIter);
		met.entropy = stats16[3] / float(kPpoUpdatesPerIter);
		met.stdVal = stats16[5];
		met.kl = stats16[7] / float(kPpoUpdatesPerIter);
		m_dash.recordMetrics(met);

		if (m_trainIter >= m_nextSnapshotIter || m_trainIter >= m_dash.targetIters())
		{
			m_nextSnapshotIter = m_trainIter + m_dash.rolloutEvery();
			captureSnapshotAndStartPreview();
		}
	}

	void captureSnapshotAndStartPreview()
	{
		MlpPolicy snap;
		if (extractCurrentTrainerPolicy(snap))
		{
			const auto& lm = m_dash.latest();
			const RlEvalResult ev = runFastDeterministicEval(snap);
			const int idx = m_dash.addSnapshot(lm.iter, lm.totalEnvSteps, lm.meanLen, lm.meanRet, ev, snap);
			m_activePolicy = m_dash.snapshots()[size_t(idx)].policy;
			m_policyLabel = "Snapshot: " + m_dash.snapshots()[size_t(idx)].label;
			m_evalPoliciesDirty = true;
			resetPlayEnvs();
		}
		m_previewElapsed = 0.f;
		m_dash.setPhase(RlDashboard::Phase::RolloutPreview);
	}

	void finishTraining(bool captureFinal)
	{
		if (captureFinal)
		{
			MlpPolicy snap;
			if (extractCurrentTrainerPolicy(snap))
			{
				const auto& lm = m_dash.latest();
				const RlEvalResult ev = runFastDeterministicEval(snap);
				const int idx = m_dash.addSnapshot(lm.iter, lm.totalEnvSteps, lm.meanLen, lm.meanRet, ev, snap);
				m_activePolicy = m_dash.snapshots()[size_t(idx)].policy;
				m_policyLabel = "Trained: " + m_dash.snapshots()[size_t(idx)].label;
				m_evalPoliciesDirty = true;
				resetPlayEnvs();
			}
		}
		stopTrainers();
		m_dash.setPhase(RlDashboard::Phase::IdlePlay);
	}

	bool extractCurrentTrainerPolicy(MlpPolicy& out)
	{
#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
		return extractCartPoleGpuPolicy(m_gpuTrainer, out);
#else
		return extractCpuPolicy(out);
#endif
	}

#if defined(B4_CPU) || defined(__EMSCRIPTEN__)
	void initCpuTrainer(int N, uint64_t seed)
	{
		m_cpuArt = std::make_unique<b4_GpuArticulationsCUDA>(m_stream);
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
		const int mid = m_cpuArt->addRobotModel(m);
		b4_Array<int> lb(N * 3, -1), col(N, 0);
		b4_Array<float> orig(N * 3, 0.f);
		const int grp = m_cpuArt->addRobotGroup(mid, N, lb.span(), col.span(), orig.span());
		m_cpuArt->upload(0, -1, nullptr);
		int qp = 0, qdp = 0, cp = 0;
		m_cQ = m_cpuArt->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_Q, &qp);
		m_cQd = m_cpuArt->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_QD, &qdp);
		m_cCtrl = m_cpuArt->getRobotArray(grp, b4_GpuArticulationsCUDA::ROBOT_CONTROL, &cp);

		MmpPpoConfig cfg = mmp_ppo_config_default();
		cfg.num_envs = N;
		cfg.num_steps_per_env = kRolloutSteps;
		cfg.obs_actor_dim = kObsDim;
		cfg.obs_critic_dim = 0;
		cfg.act_dim = kActDim;
		cfg.num_actor_hidden = 2;
		cfg.actor_hidden[0] = 64;
		cfg.actor_hidden[1] = 64;
		cfg.num_critic_hidden = 2;
		cfg.critic_hidden[0] = 64;
		cfg.critic_hidden[1] = 64;
		cfg.epochs = 4;
		cfg.minibatches = 4;
		cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
		cfg.std_mode = MMP_PPO_STD_SCALAR;
		cfg.learning_rate = 2.5e-3f;
		cfg.entropy_coef = 0.005f;
		cfg.desired_kl = 0.015f;

		const auto dims = mmp_ppo_buffer_dims(kObsDim, 0, kActDim);
		m_cObsRow = dims.obs_row;
		m_cActRow = dims.act_row;
		m_cObs.assign(size_t(N) * m_cObsRow, 0.f);
		m_cAct.assign(size_t(N) * m_cActRow, 0.f);
		m_cRew.assign(size_t(N), 0.f);
		m_cPrev.assign(size_t(N), 0.f);
		m_cDone.assign(size_t(N), 0);
		m_cTo.assign(size_t(N), 0);
		m_cCnt.assign(size_t(N), 0);

		m_cpuPpo = std::make_unique<mmp::Ppo>(cfg, seed, m_cObs.data(), m_cRew.data(), m_cDone.data(), m_cTo.data(),
											  m_cAct.data());
		int d[16] = {};
		mmp_ppo_dims(m_cpuPpo->handle(), d);
		long long offs[64] = {};
		mmp_ppo_layout(m_cpuPpo->handle(), offs);
		std::vector<float> flat(size_t(m_cpuPpo->num_params()), 0.f);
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
					for (int c = 0; c < d[3]; ++c) flat[offs[base + 2 * l + 1] + d[3] + c] = c < kActDim ? 0.8f : 1.f;
			}
		};
		initNet({d[1], 64, 64, d[9]}, 0, true);
		initNet({d[2], 64, 64, 1}, 6, false);
		m_cpuPpo->set_params(flat);

		std::uniform_real_distribution<float> u(-1.f, 1.f);
		for (int i = 0; i < N; ++i)
		{
			m_cQ[2 * i + 0] = u(m_rng) * 0.15f;
			m_cQ[2 * i + 1] = u(m_rng) * 0.10f;
			m_cQd[2 * i + 0] = u(m_rng) * 0.10f;
			m_cQd[2 * i + 1] = u(m_rng) * 0.15f;
			for (int k = 0; k < 8; ++k) m_cCtrl[8 * i + k] = 0.f;
			float* r = m_cObs.data() + size_t(i) * m_cObsRow;
			r[0] = m_cQ[2 * i] * 0.5f;
			r[1] = m_cQd[2 * i] * 0.5f;
			r[2] = std::sin(m_cQ[2 * i + 1]);
			r[3] = std::cos(m_cQ[2 * i + 1]);
			r[4] = m_cQd[2 * i + 1] * 0.25f;
			r[5] = 0.f;
		}
	}

	void runOneCpuPpoIter(float& outMeanLen, float& outMeanRet, float outStats16[16])
	{
		const int N = m_trainEnvs;
		const auto tbl = m_cpuArt->getTables().robot;
		const float3 grav = make_float3(0.f, 0.f, -9.81f);
		std::uniform_real_distribution<float> u(-1.f, 1.f);
		m_cpuPpo->begin_iter(nullptr);
		for (int t = 0; t < kRolloutSteps; ++t)
		{
			m_cpuPpo->act(t, nullptr);
			for (int i = 0; i < N; ++i)
			{
				const float a = std::clamp(m_cAct[size_t(i) * m_cActRow], -1.f, 1.f);
				m_cPrev[i] = a;
				m_cCtrl[8 * i + 3] = a * kMaxForce;
				m_cCtrl[8 * i + 7] = 0.f;
			}
			for (int s = 0; s < 2; ++s)
				b4_cuda::robot::step(
					tbl,
					b4_cuda::robot::KINEMATICS | b4_cuda::robot::DYNAMICS | b4_cuda::robot::APPLY_QDD |
						b4_cuda::robot::INTEGRATE,
					kSubDt, grav, 0.f, nullptr);
			for (int i = 0; i < N; ++i)
			{
				float x = m_cQ[2 * i], th = m_cQ[2 * i + 1], xd = m_cQd[2 * i], thd = m_cQd[2 * i + 1];
				const int st = ++m_cCnt[i];
				const bool fell =
					!std::isfinite(x) || !std::isfinite(th) || std::fabs(x) > kMaxX || std::fabs(th) > kMaxTheta;
				const bool to = !fell && st >= kMaxEpSteps;
				const bool done = fell || to;
				m_cRew[i] = fell ? -2.f : (1.f - 0.8f * th * th - 0.12f * x * x - 0.015f * m_cPrev[i] * m_cPrev[i]);
				m_cDone[i] = done ? 1 : 0;
				m_cTo[i] = to ? 1 : 0;
				if (done)
				{
					x = u(m_rng) * 0.15f;
					th = u(m_rng) * 0.10f;
					xd = u(m_rng) * 0.10f;
					thd = u(m_rng) * 0.15f;
					m_cQ[2 * i] = x;
					m_cQ[2 * i + 1] = th;
					m_cQd[2 * i] = xd;
					m_cQd[2 * i + 1] = thd;
					m_cPrev[i] = 0.f;
					m_cCnt[i] = 0;
				}
				float* r = m_cObs.data() + size_t(i) * m_cObsRow;
				r[0] = x * 0.5f;
				r[1] = xd * 0.5f;
				r[2] = std::sin(th);
				r[3] = std::cos(th);
				r[4] = thd * 0.25f;
				r[5] = m_cPrev[i];
			}
			m_cpuPpo->process(t, nullptr);
		}
		m_cpuPpo->returns(nullptr);
		m_cpuPpo->update(nullptr);
		float ep4[4] = {};
		m_cpuPpo->read(outStats16, ep4);
		if (ep4[1] > 0.f)
		{
			outMeanRet = ep4[0] / ep4[1];
			outMeanLen = ep4[2] / ep4[1];
		}
	}

	bool extractCpuPolicy(MlpPolicy& outPolicy)
	{
		if (!m_cpuPpo) return false;
		int d[16] = {};
		mmp_ppo_dims(m_cpuPpo->handle(), d);
		long long offs[64] = {};
		const int nOffs = mmp_ppo_layout(m_cpuPpo->handle(), offs);
		std::vector<long long> layout(offs, offs + nOffs);
		std::vector<float> flat = m_cpuPpo->get_params();
		std::vector<float> norm(3 * size_t(d[0]), 0.f);
		double ncount = 0.0;
		mmp_ppo_get_norm(m_cpuPpo->handle(), norm.data(), &ncount);
		return outPolicy.loadFromMmpPpo(flat, layout, kObsDim, d[1], kActDim, d[9], {64, 64}, norm.data(), d[0], ncount,
										MlpPolicy::Activation::Elu);
	}
#endif

	void syncPlayVisuals(ExampleScene& scene)
	{
		const auto& snaps = m_dash.snapshots();
		const bool compareMode = (m_dash.tileEvalMode() == RlTileEvalMode::CompareSnapshots && !snaps.empty());
		const int numSnaps = int(snaps.size());

		for (int i = 0; i < m_numPlay; ++i)
		{
			const Vec3 o = m_gridOrigins[i];
			const float x = m_hQ[size_t(i) * 2 + 0];
			const float th = m_hQ[size_t(i) * 2 + 1];
			const Vec3 cartPos(o.x + x, o.y, o.z);
			const Quat poleQ = quatFromAxisAngle(Vec3(0.f, 1.f, 0.f), th);
			const Vec3 mid = quatRotate(poleQ, Vec3(0.f, 0.f, 0.5f));
			const Vec3 tip = quatRotate(poleQ, Vec3(0.f, 0.f, 1.0f));
			scene.setTransform(m_cartInst[i], cartPos, Quat());
			scene.setTransform(m_poleInst[i], Vec3(cartPos.x + mid.x, cartPos.y + mid.y, cartPos.z + mid.z), poleQ);
			scene.setTransform(m_bobInst[i], Vec3(cartPos.x + tip.x, cartPos.y + tip.y, cartPos.z + tip.z), poleQ);

			if (compareMode)
			{
				const int band = (i * numSnaps) / m_numPlay;
				scene.setColor(m_poleInst[i], paletteColor(band));
			}
			else
			{
				const float bad = std::clamp(std::fabs(th) / 0.35f, 0.f, 1.f);
				scene.setColor(m_poleInst[i], Vec3(0.24f + 0.72f * bad, 0.82f - 0.52f * bad, 0.42f - 0.18f * bad));
			}
		}
		scene.commitTransforms();
	}

	bool m_initializedOnce = false;
	cudaStream_t m_stream = nullptr;
	std::unique_ptr<b4_GpuArticulationsCUDA> m_art;
	int m_numPlay = 256;
	float *m_dQ = nullptr, *m_dQd = nullptr, *m_dCtrl = nullptr;
	std::vector<float> m_hQ, m_hQd, m_hCtrl, m_prevAct;
	std::vector<float> m_bandUprightPct;
	std::mt19937 m_rng{123u};
	uint32_t m_evalResetSeed = 1u;
	int m_benchSeed = 0;
	bool m_evalPoliciesDirty = true;

	std::vector<Vec3> m_gridOrigins;
	std::vector<int> m_cartInst, m_poleInst, m_bobInst;
	int m_pickedEnv = -1;
	Vec3 m_pickTarget;

	MlpPolicy m_activePolicy;
	std::string m_policyLabel = "Pre-trained (500/500)";
	RlDashboard m_dash;

	int m_trainEnvs = 1024, m_trainIter = 0, m_nextSnapshotIter = 20, m_trainSeed = 0;
	double m_trainWallSec = 0.0;
	float m_previewElapsed = 0.f;

#if !defined(B4_CPU) && !defined(__EMSCRIPTEN__)
	CartPoleGpuTrainer* m_gpuTrainer = nullptr;
	CartPoleGpuEval* m_gpuEval = nullptr;
#else
	std::unique_ptr<b4_GpuArticulationsCUDA> m_cpuArt;
	std::unique_ptr<mmp::Ppo> m_cpuPpo;
	float *m_cQ = nullptr, *m_cQd = nullptr, *m_cCtrl = nullptr;
	int m_cObsRow = 8, m_cActRow = 12;
	std::vector<float> m_cObs, m_cAct, m_cRew, m_cPrev;
	std::vector<uint8_t> m_cDone, m_cTo;
	std::vector<int> m_cCnt;
#endif
};

}  // namespace

void registerCartPoleSample()
{
	ExampleRegistry::global().add(
		"Robotics", "CartPole",
		"Pre-trained CartPole policy (up to 1,024 tiled rollouts on GPU) + headless PPO training, TensorBoard curves & policy snapshots",
		[]() -> std::unique_ptr<Example> { return std::make_unique<CartPoleSample>(); });
}

}  // namespace b4
