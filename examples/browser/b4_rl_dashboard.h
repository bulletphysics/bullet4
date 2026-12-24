// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_rl_dashboard.h: Reusable TensorBoard-style RL Training Dashboard, Policy Snapshot Timeline,
// and Tiled Parallel Rollout Controller for Bullet 4 Example Browser robotics demos.
// Training is a button inside any Play/Eval demo — never a separate demo.
#pragma once

#include "b4_policy.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace b4
{
struct RlMetrics
{
	int iter = 0;
	long long totalEnvSteps = 0;
	double wallSec = 0.0;
	double stepsPerSec = 0.0;
	float meanLen = 0.f;
	float meanRet = 0.f;
	float surrLoss = 0.f;
	float valueLoss = 0.f;
	float entropy = 0.f;
	float kl = 0.f;
	float lr = 0.f;
	float stdVal = 0.f;
};

struct RlEvalResult
{
	int numEnvs = 0;
	int horizon = 0;
	float meanLen = 0.f;
	float meanRet = 0.f;
	float survivalPct = 0.f;  // % of envs surviving full horizon
	double wallMs = 0.0;
	double realtimeFactor = 0.0;  // simulated env-seconds / wall-seconds
};

struct RlSnapshot
{
	int iter = 0;
	long long totalEnvSteps = 0;
	float trainLen = 0.f;
	float trainRet = 0.f;
	RlEvalResult eval;
	float liveUprightPct = 0.f;  // live % upright in Compare All Snapshots viewport
	std::string label;
	MlpPolicy policy;
};

enum class RlTileEvalMode : int
{
	SelectedPolicy = 0,    // All N tiled envs run the currently selected policy / snapshot
	CompareSnapshots = 1,  // Tiled grid splits into color-coded bands, one per captured snapshot side-by-side!
};

class RlDashboard
{
public:
	enum class Phase
	{
		IdlePlay,        // Running Play/Eval with active policy (pre-trained or selected snapshot)
		TrainingBurst,   // Executing headless PPO training iterations at full GPU/CPU speed
		RolloutPreview,  // Periodic visual rollout preview of the newest policy snapshot during training
		Paused,          // Training paused mid-run (user can scrub snapshots or resume)
	};

	struct Actions
	{
		bool startNewRun = false;
		bool resumeRun = false;
		bool stopRun = false;
		bool restorePretrained = false;
		bool triggerRolloutNow = false;
		bool runFastEvalNow = false;
		bool gridSizeChanged = false;
		bool evalModeChanged = false;
		int cameraPreset = -1;      // 0 = Overview (All N), 1 = Close-Up (Center)
		int selectedSnapshot = -1;  // >= 0 if user clicked a snapshot in the timeline
	};

	// Matches b4::paletteColor(idx) RGB table so UI swatches match 3D pole colors 1:1.
	static ImVec4 snapshotColor(int idx)
	{
		static const float kPal[][3] = {
			{0.23f, 0.56f, 0.88f}, {0.93f, 0.45f, 0.18f}, {0.20f, 0.72f, 0.42f}, {0.86f, 0.25f, 0.32f},
			{0.58f, 0.36f, 0.84f}, {0.92f, 0.72f, 0.15f}, {0.16f, 0.70f, 0.76f}, {0.82f, 0.38f, 0.68f},
		};
		const int k = ((idx % 8) + 8) % 8;
		return ImVec4(kPal[k][0], kPal[k][1], kPal[k][2], 1.f);
	}

	void resetRun(int targetIters, int numTrainEnvs, int rolloutEvery, float previewSec)
	{
		m_targetIters = std::max(10, targetIters);
		m_trainEnvs = std::max(1, numTrainEnvs);
		m_rolloutEvery = std::max(1, rolloutEvery);
		m_previewSec = std::max(0.25f, previewSec);
		m_lastIter = 0;
		m_bestLen = 0.f;
		m_bestRet = -1e9f;
		m_bestEvalPct = 0.f;
		m_latest = RlMetrics{};
		m_lenHist.clear();
		m_retHist.clear();
		m_evalSurvHist.clear();
		m_vlossHist.clear();
		m_surrHist.clear();
		m_entHist.clear();
		m_klHist.clear();
		m_lrHist.clear();
		m_stdHist.clear();
		m_snapshots.clear();
		m_activeSnapshot = -1;
		m_phase = Phase::TrainingBurst;
		m_open = true;
	}

	void recordMetrics(const RlMetrics& m)
	{
		m_latest = m;
		m_lastIter = m.iter;
		if (m.meanLen > m_bestLen) m_bestLen = m.meanLen;
		if (m.meanRet > m_bestRet) m_bestRet = m.meanRet;
		m_lenHist.push_back(m.meanLen);
		m_retHist.push_back(m.meanRet);
		m_vlossHist.push_back(m.valueLoss);
		m_surrHist.push_back(m.surrLoss);
		m_entHist.push_back(m.entropy);
		m_klHist.push_back(m.kl);
		m_lrHist.push_back(m.lr);
		m_stdHist.push_back(m.stdVal);
	}

	int addSnapshot(int iter, long long envSteps, float trainLen, float trainRet, const RlEvalResult& evalRes,
					MlpPolicy pol)
	{
		RlSnapshot snap;
		snap.iter = iter;
		snap.totalEnvSteps = envSteps;
		snap.trainLen = trainLen;
		snap.trainRet = trainRet;
		snap.eval = evalRes;
		if (evalRes.numEnvs > 0)
		{
			m_lastEval = evalRes;
			m_evalSurvHist.push_back(evalRes.survivalPct);
			if (evalRes.survivalPct > m_bestEvalPct) m_bestEvalPct = evalRes.survivalPct;
		}
		char lbl[64];
		if (evalRes.numEnvs > 0)
			std::snprintf(lbl, sizeof(lbl), "iter %d (%.0f%%)", iter, evalRes.survivalPct);
		else
			std::snprintf(lbl, sizeof(lbl), "iter %d (%.0f)", iter, trainLen);
		snap.label = lbl;
		snap.policy = std::move(pol);
		m_snapshots.push_back(std::move(snap));
		m_activeSnapshot = int(m_snapshots.size()) - 1;
		return m_activeSnapshot;
	}

	void setLastEval(const RlEvalResult& ev)
	{
		m_lastEval = ev;
		if (ev.survivalPct > m_bestEvalPct) m_bestEvalPct = ev.survivalPct;
	}

	void setLiveRolloutStats(int upright, int total, const std::vector<float>& bandUprightPct)
	{
		m_liveUpright = upright;
		m_liveTotal = std::max(1, total);
		const size_t n = std::min(m_snapshots.size(), bandUprightPct.size());
		for (size_t i = 0; i < n; ++i) m_snapshots[i].liveUprightPct = bandUprightPct[i];
	}

	void setOpen(bool open) { m_open = open; }
	bool isOpen() const { return m_open; }
	void setPhase(Phase p) { m_phase = p; }
	Phase phase() const { return m_phase; }
	bool isRunning() const { return m_phase == Phase::TrainingBurst || m_phase == Phase::RolloutPreview; }

	int targetIters() const { return m_targetIters; }
	int rolloutEvery() const { return m_rolloutEvery; }
	float previewSec() const { return m_previewSec; }
	int tileCountIdx() const { return m_tileCountIdx; }
	void setTileCountIdx(int idx) { m_tileCountIdx = std::clamp(idx, 0, 3); }
	int tileCount() const
	{
		static const int kCounts[4] = {16, 64, 256, 1024};
		return kCounts[std::clamp(m_tileCountIdx, 0, 3)];
	}
	RlTileEvalMode tileEvalMode() const { return m_tileMode; }
	void setTileEvalMode(RlTileEvalMode mode) { m_tileMode = mode; }

	const std::vector<RlSnapshot>& snapshots() const { return m_snapshots; }
	int activeSnapshot() const { return m_activeSnapshot; }
	void setActiveSnapshot(int idx) { m_activeSnapshot = idx; }
	const RlMetrics& latest() const { return m_latest; }
	const RlEvalResult& lastEval() const { return m_lastEval; }
	float bestLen() const { return m_bestLen; }
	float bestRet() const { return m_bestRet; }

	// Inline controls rendered inside the right-hand Example Inspector panel.
	Actions drawInspectorControls(const std::string& activePolicyLabel, float maxEpLen)
	{
		Actions act{};
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::Text("Active Policy: %s", activePolicyLabel.c_str());

		if (!isRunning() && m_phase != Phase::Paused)
		{
			ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.50f, 0.30f, 1.f));
			ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.62f, 0.38f, 1.f));
			if (ImGui::Button("Train Policy (Headless + TensorBoard)", ImVec2(-1.f, 0.f)))
			{
				m_open = true;
				act.startNewRun = true;
			}
			ImGui::PopStyleColor(2);
		}
		else
		{
			if (ImGui::Button(m_open ? "Hide Training Dashboard" : "Show Training Dashboard", ImVec2(-1.f, 0.f)))
				m_open = !m_open;
		}

		if (!isRunning() && !m_open && (!m_snapshots.empty() || m_lastEval.numEnvs > 0))
		{
			if (ImGui::Button("Open TensorBoard / Snapshots", ImVec2(-1.f, 0.f))) m_open = true;
		}
		if (ImGui::Button("Fast Eval 1,024 Envs x 500 Steps", ImVec2(-1.f, 0.f)))
		{
			act.runFastEvalNow = true;
		}
		if (activePolicyLabel.find("Pre-trained") == std::string::npos)
		{
			if (ImGui::Button("Restore Pre-trained Policy", ImVec2(-1.f, 0.f))) act.restorePretrained = true;
		}

		// Tiled parallel rollout page selector (16 -> 1,024 envs!)
		const char* tileOpts[] = {"16 envs (4x4)", "64 envs (8x8)", "256 envs (16x16)", "1,024 envs (32x32)"};
		if (ImGui::Combo("Tiled Page", &m_tileCountIdx, tileOpts, 4)) act.gridSizeChanged = true;

		if (!m_snapshots.empty())
		{
			int modeInt = int(m_tileMode);
			const char* modes[] = {"Single Policy (All Envs)", "Compare All Snapshots (Bands)"};
			if (ImGui::Combo("Eval View", &modeInt, modes, 2))
			{
				m_tileMode = static_cast<RlTileEvalMode>(modeInt);
				act.evalModeChanged = true;
			}
		}

		if (ImGui::Button("Cam: Overview")) act.cameraPreset = 0;
		ImGui::SameLine();
		if (ImGui::Button("Cam: Close-Up")) act.cameraPreset = 1;

		if (m_lastEval.numEnvs > 0)
		{
			ImGui::Text("Last %d-env Eval: %.0f/%.0f (%.1f%% ok)", m_lastEval.numEnvs, m_lastEval.meanLen,
						float(m_lastEval.horizon), m_lastEval.survivalPct);
			ImGui::TextDisabled("  Ret %.1f | %.2f ms (%.0fx real-time)", m_lastEval.meanRet, m_lastEval.wallMs,
								m_lastEval.realtimeFactor);
		}

		// Draw full TensorBoard-style floating dashboard window when open.
		if (m_open) drawDashboardWindow(act, maxEpLen);
		return act;
	}

private:
	static void plotMetric(const char* id, const char* title, const std::vector<float>& vals, float yMin, float yMax,
						   ImVec4 color, float height = 72.f)
	{
		ImGui::PushStyleColor(ImGuiCol_PlotLines, color);
		if (vals.empty())
		{
			float z = 0.f;
			ImGui::PlotLines(id, &z, 1, 0, title, yMin, yMax, ImVec2(-1.f, height));
		}
		else
		{
			float lo = yMin, hi = yMax;
			if (lo >= hi)
			{
				lo = hi = vals[0];
				for (float v : vals)
				{
					lo = std::min(lo, v);
					hi = std::max(hi, v);
				}
				const float pad = std::max(1e-4f, 0.12f * (hi - lo));
				lo -= pad;
				hi += pad;
			}
			ImGui::PlotLines(id, vals.data(), int(vals.size()), 0, title, lo, hi, ImVec2(-1.f, height));
		}
		ImGui::PopStyleColor();
	}

	void drawDashboardWindow(Actions& act, float maxEpLen)
	{
		const ImVec2 disp = ImGui::GetIO().DisplaySize;
		const float winW = std::min(820.f, std::max(480.f, disp.x * 0.50f));
		const float winH = std::min(590.f, std::max(390.f, disp.y * 0.62f));
		ImGui::SetNextWindowPos(ImVec2(std::max(310.f, 0.5f * (disp.x - winW)), std::max(34.f, disp.y - winH - 14.f)),
								ImGuiCond_FirstUseEver);
		ImGui::SetNextWindowSize(ImVec2(winW, winH), ImGuiCond_FirstUseEver);
		ImGui::SetNextWindowBgAlpha(0.94f);

		if (!ImGui::Begin("RL Training Dashboard (TensorBoard + Policy Snapshots)", &m_open))
		{
			ImGui::End();
			return;
		}

		// 1. Status badge + Progress + KPI strip
		const char* phaseName = "IDLE / PLAY";
		ImVec4 phaseCol(0.35f, 0.72f, 0.96f, 1.f);
		if (m_phase == Phase::TrainingBurst)
		{
			phaseName = "TRAINING (HEADLESS)";
			phaseCol = ImVec4(0.30f, 0.88f, 0.48f, 1.f);
		}
		else if (m_phase == Phase::RolloutPreview)
		{
			phaseName = "LIVE ROLLOUT PREVIEW";
			phaseCol = ImVec4(0.98f, 0.76f, 0.24f, 1.f);
		}
		else if (m_phase == Phase::Paused)
		{
			phaseName = "PAUSED";
			phaseCol = ImVec4(0.85f, 0.55f, 0.30f, 1.f);
		}

		ImGui::TextColored(phaseCol, "[%s]", phaseName);
		ImGui::SameLine();
		ImGui::Text("  Iter %d/%d  |  %.2fM steps  |  %.1fM steps/s  |  %.1fs  |  Best Eval %.0f%%", m_lastIter,
					m_targetIters, double(m_latest.totalEnvSteps) * 1e-6, m_latest.stepsPerSec * 1e-6, m_latest.wallSec,
					m_bestEvalPct);

		const float frac = m_targetIters > 0 ? std::clamp(float(m_lastIter) / float(m_targetIters), 0.f, 1.f) : 0.f;
		char pBuf[96];
		std::snprintf(pBuf, sizeof(pBuf), "%.0f%%  (%d snapshots  |  Viewport %d/%d upright)", frac * 100.f,
					  int(m_snapshots.size()), m_liveUpright, m_liveTotal);
		ImGui::ProgressBar(frac, ImVec2(-1.f, 0.f), pBuf);

		// 2. Transport & Schedule Controls
		if (isRunning())
		{
			if (ImGui::Button("Pause")) m_phase = Phase::Paused;
			ImGui::SameLine();
			if (ImGui::Button("Stop")) act.stopRun = true;
			ImGui::SameLine();
			if (ImGui::Button("Rollout Now")) act.triggerRolloutNow = true;
		}
		else if (m_phase == Phase::Paused)
		{
			if (ImGui::Button("Resume")) act.resumeRun = true;
			ImGui::SameLine();
			if (ImGui::Button("Stop")) act.stopRun = true;
			ImGui::SameLine();
			if (ImGui::Button("New Run")) act.startNewRun = true;
		}
		else
		{
			if (ImGui::Button("Start New Run")) act.startNewRun = true;
		}
		ImGui::SameLine();
		if (ImGui::Button("Fast Eval 1024")) act.runFastEvalNow = true;
		ImGui::SameLine();
		ImGui::SetNextItemWidth(82.f);
		ImGui::InputInt("Iters##tb", &m_targetIters, 20, 40);
		m_targetIters = std::clamp(m_targetIters, 20, 2000);
		ImGui::SameLine();
		ImGui::SetNextItemWidth(76.f);
		ImGui::InputInt("Snap##tb", &m_rolloutEvery, 5, 10);
		m_rolloutEvery = std::clamp(m_rolloutEvery, 5, 200);
		ImGui::SameLine();
		ImGui::SetNextItemWidth(62.f);
		ImGui::DragFloat("Prev(s)##tb", &m_previewSec, 0.1f, 0.3f, 6.0f, "%.1f");

		// 3. Tiled Parallel Rollout Page Controls (16 / 64 / 256 / 1,024 + Single vs Compare All + Camera!)
		ImGui::Separator();
		ImGui::Text("Tiled Page:");
		static const char* kTileBtns[4] = {"16", "64", "256", "1,024"};
		for (int i = 0; i < 4; ++i)
		{
			ImGui::SameLine();
			const bool sel = (m_tileCountIdx == i);
			if (sel) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.52f, 0.88f, 1.f));
			if (ImGui::SmallButton(kTileBtns[i]) && !sel)
			{
				m_tileCountIdx = i;
				act.gridSizeChanged = true;
			}
			if (sel) ImGui::PopStyleColor();
		}
		ImGui::SameLine();
		ImGui::Text(" |");
		ImGui::SameLine();
		int modeInt = int(m_tileMode);
		if (ImGui::RadioButton("Single Policy", &modeInt, 0))
		{
			m_tileMode = RlTileEvalMode::SelectedPolicy;
			act.evalModeChanged = true;
		}
		ImGui::SameLine();
		if (ImGui::RadioButton("Compare All Snapshots", &modeInt, 1))
		{
			m_tileMode = RlTileEvalMode::CompareSnapshots;
			act.evalModeChanged = true;
		}
		ImGui::SameLine();
		if (ImGui::SmallButton("Overview")) act.cameraPreset = 0;
		ImGui::SameLine();
		if (ImGui::SmallButton("Close-Up")) act.cameraPreset = 1;

		// 4. TensorBoard 2x3 Metric Curves Grid
		ImGui::Separator();
		if (ImGui::BeginTable("##tb_charts", 2, ImGuiTableFlags_SizingStretchSame))
		{
			char lbl[112];

			ImGui::TableNextColumn();
			std::snprintf(lbl, sizeof(lbl), "train/episode_len: %.1f / %.0f", m_latest.meanLen, maxEpLen);
			plotMetric("##m_len", lbl, m_lenHist, 0.f, maxEpLen * 1.05f, ImVec4(0.30f, 0.88f, 0.48f, 1.f));

			ImGui::TableNextColumn();
			std::snprintf(lbl, sizeof(lbl), "train/episode_return: %.1f (best %.1f)", m_latest.meanRet,
						  m_bestRet > -1e8f ? m_bestRet : 0.f);
			plotMetric("##m_ret", lbl, m_retHist, 0.f, 0.f, ImVec4(0.36f, 0.74f, 0.98f, 1.f));

			ImGui::TableNextColumn();
			if (m_lastEval.numEnvs > 0)
				std::snprintf(lbl, sizeof(lbl), "eval/%d-env_survival: %.1f%% (%.1f ms, %.0fx RT)", m_lastEval.numEnvs,
							  m_lastEval.survivalPct, m_lastEval.wallMs, m_lastEval.realtimeFactor);
			else
				std::snprintf(lbl, sizeof(lbl), "eval/1024-env_survival: --");
			plotMetric("##m_eval", lbl, m_evalSurvHist, 0.f, 105.f, ImVec4(0.98f, 0.78f, 0.24f, 1.f));

			ImGui::TableNextColumn();
			std::snprintf(lbl, sizeof(lbl), "loss/value: %.4f", m_latest.valueLoss);
			plotMetric("##m_vl", lbl, m_vlossHist, 0.f, 0.f, ImVec4(0.96f, 0.56f, 0.24f, 1.f));

			ImGui::TableNextColumn();
			std::snprintf(lbl, sizeof(lbl), "loss/surrogate: %.4f  |  ent: %.3f", m_latest.surrLoss, m_latest.entropy);
			plotMetric("##m_sl", lbl, m_surrHist, 0.f, 0.f, ImVec4(0.76f, 0.50f, 0.96f, 1.f));

			ImGui::TableNextColumn();
			std::snprintf(lbl, sizeof(lbl), "policy/kl: %.4f  |  std: %.3f  |  lr: %.1e", m_latest.kl, m_latest.stdVal,
						  m_latest.lr);
			plotMetric("##m_kl", lbl, m_klHist, 0.f, 0.f, ImVec4(0.95f, 0.42f, 0.36f, 1.f));

			ImGui::EndTable();
		}

		// 5. Color-Coded Policy Snapshot Timeline (click to time-travel, or compare all bands side-by-side!)
		ImGui::Separator();
		if (m_tileMode == RlTileEvalMode::CompareSnapshots && !m_snapshots.empty())
		{
			ImGui::Text("Snapshot Bands (%d bands across %d tiled envs — color matches 3D poles; click to solo):",
						int(m_snapshots.size()), tileCount());
		}
		else
		{
			ImGui::Text("Policy Snapshots (%d) — click any checkpoint to inspect live on %d tiled envs:",
						int(m_snapshots.size()), tileCount());
		}

		if (!m_snapshots.empty())
		{
			ImGui::BeginChild("##snap_strip", ImVec2(0.f, 52.f), false, ImGuiWindowFlags_HorizontalScrollbar);
			for (int i = 0; i < int(m_snapshots.size()); ++i)
			{
				if (i > 0) ImGui::SameLine();
				const auto& sn = m_snapshots[size_t(i)];
				const bool active = (i == m_activeSnapshot && m_tileMode == RlTileEvalMode::SelectedPolicy);
				const ImVec4 bandCol = snapshotColor(i);

				if (m_tileMode == RlTileEvalMode::CompareSnapshots)
				{
					ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(bandCol.x * 0.65f, bandCol.y * 0.65f, bandCol.z * 0.65f, 1.f));
					ImGui::PushStyleColor(ImGuiCol_ButtonHovered, bandCol);
				}
				else if (active)
				{
					ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.52f, 0.88f, 1.f));
					ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.62f, 0.96f, 1.f));
				}

				char btn[96];
				if (m_tileMode == RlTileEvalMode::CompareSnapshots)
					std::snprintf(btn, sizeof(btn), "iter %d | live %.0f%%##sn%d", sn.iter, sn.liveUprightPct, i);
				else
					std::snprintf(btn, sizeof(btn), "%s##sn%d", sn.label.c_str(), i);

				if (ImGui::Button(btn))
				{
					m_activeSnapshot = i;
					m_tileMode = RlTileEvalMode::SelectedPolicy;
					act.selectedSnapshot = i;
					act.evalModeChanged = true;
				}
				if (ImGui::IsItemHovered())
				{
					ImGui::BeginTooltip();
					ImGui::TextColored(bandCol, "Snapshot #%d  (iter %d)", i, sn.iter);
					ImGui::Text("Env Steps: %.2fM", double(sn.totalEnvSteps) * 1e-6);
					ImGui::Text("Train Len / Ret: %.1f / %.1f", sn.trainLen, sn.trainRet);
					if (sn.eval.numEnvs > 0)
					{
						ImGui::Text("Deterministic %d-Env Eval: %.1f / %d  (%.1f%% survived)", sn.eval.numEnvs,
									sn.eval.meanLen, sn.eval.horizon, sn.eval.survivalPct);
						ImGui::Text("Eval Return: %.1f  (%.2f ms, %.0fx RT)", sn.eval.meanRet, sn.eval.wallMs,
									sn.eval.realtimeFactor);
					}
					if (m_tileMode == RlTileEvalMode::CompareSnapshots)
						ImGui::Text("Live Band Upright: %.1f%%", sn.liveUprightPct);
					ImGui::EndTooltip();
				}
				if (m_tileMode == RlTileEvalMode::CompareSnapshots || active) ImGui::PopStyleColor(2);
			}
			ImGui::EndChild();
		}
		else
		{
			ImGui::TextDisabled("No snapshots captured yet — start training to record checkpoints.");
		}

		ImGui::End();
	}

	bool m_open = false;
	Phase m_phase = Phase::IdlePlay;
	int m_targetIters = 160;
	int m_trainEnvs = 1024;
	int m_rolloutEvery = 20;
	float m_previewSec = 1.6f;
	int m_lastIter = 0;
#if defined(__EMSCRIPTEN__)
	int m_tileCountIdx = 0;  // 16 (4x4) on Web
#elif defined(B4_CPU)
	int m_tileCountIdx = 1;  // 64 (8x8) on CPU
#else
	int m_tileCountIdx = 2;  // 256 (16x16) default on CUDA (1-click up to 1,024 32x32!)
#endif
	RlTileEvalMode m_tileMode = RlTileEvalMode::SelectedPolicy;

	RlMetrics m_latest;
	RlEvalResult m_lastEval;
	int m_liveUpright = 0;
	int m_liveTotal = 1;
	float m_bestLen = 0.f;
	float m_bestRet = -1e9f;
	float m_bestEvalPct = 0.f;
	std::vector<float> m_lenHist, m_retHist, m_evalSurvHist, m_vlossHist, m_surrHist, m_entHist, m_klHist, m_lrHist,
		m_stdHist;
	std::vector<RlSnapshot> m_snapshots;
	int m_activeSnapshot = -1;
};

}  // namespace b4
