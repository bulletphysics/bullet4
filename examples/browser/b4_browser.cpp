// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "b4_browser.h"
#include "b4_dump_player.h"

#include "imgui.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

namespace b4
{
namespace
{
double nowSeconds()
{
	using Clock = std::chrono::steady_clock;
	static const auto t0 = Clock::now();
	return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::string toLower(const std::string& s)
{
	std::string out = s;
	for (char& c : out) c = char(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

bool containsCaseInsensitive(const std::string& haystack, const std::string& needle)
{
	if (needle.empty()) return true;
	return toLower(haystack).find(toLower(needle)) != std::string::npos;
}

void drawTooltip(const std::string& tip)
{
	if (tip.empty()) return;
	if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
	{
		ImGui::BeginTooltip();
		ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.f);
		ImGui::TextUnformatted(tip.c_str());
		ImGui::PopTextWrapPos();
		ImGui::EndTooltip();
	}
}

void applyStudioDarkPalette(ImGuiStyle& style)
{
	ImGui::StyleColorsDark(&style);
	ImVec4* c = style.Colors;
	c[ImGuiCol_Text] = ImVec4(0.90f, 0.91f, 0.93f, 1.00f);
	c[ImGuiCol_TextDisabled] = ImVec4(0.55f, 0.58f, 0.64f, 1.00f);
	c[ImGuiCol_WindowBg] = ImVec4(0.11f, 0.12f, 0.14f, 0.95f);
	c[ImGuiCol_ChildBg] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
	c[ImGuiCol_PopupBg] = ImVec4(0.13f, 0.14f, 0.17f, 0.98f);
	c[ImGuiCol_Border] = ImVec4(0.22f, 0.24f, 0.28f, 0.85f);
	c[ImGuiCol_BorderShadow] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
	c[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.17f, 0.20f, 1.00f);
	c[ImGuiCol_FrameBgHovered] = ImVec4(0.21f, 0.23f, 0.27f, 1.00f);
	c[ImGuiCol_FrameBgActive] = ImVec4(0.25f, 0.28f, 0.34f, 1.00f);
	c[ImGuiCol_TitleBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
	c[ImGuiCol_TitleBgActive] = ImVec4(0.11f, 0.12f, 0.15f, 1.00f);
	c[ImGuiCol_MenuBarBg] = ImVec4(0.09f, 0.10f, 0.12f, 0.98f);
	c[ImGuiCol_ScrollbarBg] = ImVec4(0.09f, 0.10f, 0.12f, 0.50f);
	c[ImGuiCol_ScrollbarGrab] = ImVec4(0.26f, 0.28f, 0.33f, 0.85f);
	c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.35f, 0.38f, 0.44f, 0.95f);
	c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.42f, 0.46f, 0.54f, 1.00f);
	c[ImGuiCol_CheckMark] = ImVec4(0.36f, 0.62f, 0.98f, 1.00f);
	c[ImGuiCol_SliderGrab] = ImVec4(0.32f, 0.56f, 0.92f, 0.90f);
	c[ImGuiCol_SliderGrabActive] = ImVec4(0.42f, 0.66f, 1.00f, 1.00f);
	c[ImGuiCol_Button] = ImVec4(0.18f, 0.20f, 0.24f, 1.00f);
	c[ImGuiCol_ButtonHovered] = ImVec4(0.24f, 0.27f, 0.33f, 1.00f);
	c[ImGuiCol_ButtonActive] = ImVec4(0.25f, 0.48f, 0.84f, 1.00f);
	c[ImGuiCol_Header] = ImVec4(0.18f, 0.20f, 0.24f, 0.90f);
	c[ImGuiCol_HeaderHovered] = ImVec4(0.24f, 0.36f, 0.56f, 0.85f);
	c[ImGuiCol_HeaderActive] = ImVec4(0.25f, 0.48f, 0.84f, 1.00f);
	c[ImGuiCol_Separator] = ImVec4(0.22f, 0.24f, 0.28f, 0.75f);
	c[ImGuiCol_Tab] = ImVec4(0.14f, 0.15f, 0.18f, 1.00f);
	c[ImGuiCol_TabHovered] = ImVec4(0.24f, 0.36f, 0.56f, 0.85f);
	c[ImGuiCol_TabSelected] = ImVec4(0.22f, 0.42f, 0.74f, 1.00f);
	c[ImGuiCol_PlotLines] = ImVec4(0.40f, 0.72f, 0.98f, 1.00f);
	c[ImGuiCol_PlotLinesHovered] = ImVec4(0.95f, 0.65f, 0.25f, 1.00f);
}

void applyStudioLightPalette(ImGuiStyle& style)
{
	ImGui::StyleColorsLight(&style);
	ImVec4* c = style.Colors;
	c[ImGuiCol_Text] = ImVec4(0.12f, 0.14f, 0.18f, 1.00f);
	c[ImGuiCol_TextDisabled] = ImVec4(0.46f, 0.50f, 0.56f, 1.00f);
	c[ImGuiCol_WindowBg] = ImVec4(0.95f, 0.96f, 0.97f, 0.95f);
	c[ImGuiCol_ChildBg] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
	c[ImGuiCol_PopupBg] = ImVec4(0.98f, 0.98f, 0.99f, 0.98f);
	c[ImGuiCol_Border] = ImVec4(0.80f, 0.83f, 0.88f, 0.90f);
	c[ImGuiCol_FrameBg] = ImVec4(1.00f, 1.00f, 1.00f, 1.00f);
	c[ImGuiCol_FrameBgHovered] = ImVec4(0.91f, 0.94f, 0.98f, 1.00f);
	c[ImGuiCol_FrameBgActive] = ImVec4(0.84f, 0.90f, 0.98f, 1.00f);
	c[ImGuiCol_MenuBarBg] = ImVec4(0.92f, 0.93f, 0.95f, 0.98f);
	c[ImGuiCol_Button] = ImVec4(0.89f, 0.91f, 0.94f, 1.00f);
	c[ImGuiCol_ButtonHovered] = ImVec4(0.82f, 0.87f, 0.94f, 1.00f);
	c[ImGuiCol_ButtonActive] = ImVec4(0.24f, 0.50f, 0.90f, 0.90f);
	c[ImGuiCol_Header] = ImVec4(0.88f, 0.90f, 0.94f, 0.95f);
	c[ImGuiCol_HeaderHovered] = ImVec4(0.76f, 0.85f, 0.97f, 0.90f);
	c[ImGuiCol_HeaderActive] = ImVec4(0.24f, 0.50f, 0.90f, 0.85f);
	c[ImGuiCol_CheckMark] = ImVec4(0.18f, 0.46f, 0.88f, 1.00f);
	c[ImGuiCol_SliderGrab] = ImVec4(0.22f, 0.48f, 0.88f, 0.85f);
	c[ImGuiCol_SliderGrabActive] = ImVec4(0.16f, 0.42f, 0.84f, 1.00f);
	c[ImGuiCol_Separator] = ImVec4(0.82f, 0.84f, 0.88f, 0.85f);
	c[ImGuiCol_PlotLines] = ImVec4(0.18f, 0.48f, 0.88f, 1.00f);
}
}  // namespace

ExampleBrowser::ExampleBrowser() = default;

ExampleBrowser::~ExampleBrowser() { shutdown(); }

void ExampleBrowser::addBuiltinExamples()
{
	for (const auto& e : ExampleRegistry::global().entries()) m_entries.push_back(e);
}

int ExampleBrowser::addExample(const std::string& category, const std::string& name, const std::string& description,
							   ExampleFactory factory)
{
	m_entries.push_back(ExampleEntry{category, name, description, std::move(factory)});
	return int(m_entries.size()) - 1;
}

void ExampleBrowser::addPlugin(std::unique_ptr<BrowserPlugin> plugin)
{
	if (!plugin) return;
	BrowserPlugin* raw = plugin.get();
	m_plugins.push_back(std::move(plugin));
	raw->onRegister(*this);
}

int ExampleBrowser::openB4File(const std::string& path)
{
	if (path.empty()) return -1;
	// Extract clean filename for display in the Explorer tree
	const size_t slash = path.find_last_of("/\\");
	const std::string label = (slash == std::string::npos) ? path : path.substr(slash + 1);
	const int idx = addExample(
		"Loaded .b4 Dumps", label, "Physics-free .b4 FlatBuffers dump/replay: " + path,
		[path]() -> std::unique_ptr<Example> { return std::make_unique<DumpPlayerExample>(path); });
	if (m_initialized)
		selectExample(idx);
	else
		m_pendingIndex = idx;
	return idx;
}

std::string ExampleBrowser::openFile(const std::string& path)
{
	if (path.empty()) return "Empty path";
	if (m_fileOpenHandler)
	{
		std::string res = m_fileOpenHandler(path);
		m_ioFeedback = res.empty() ? ("Opened: " + path) : res;
		return m_ioFeedback;
	}
	// Built-in .b4rec deterministic repro trace loader
	if (path.size() >= 6 && toLower(path.substr(path.size() - 6)) == ".b4rec")
	{
		const bool ok = startReplay(path);
		m_ioFeedback = ok ? ("Replaying: " + path) : ("Failed to replay: " + path);
		return m_ioFeedback;
	}
	// Built-in zero-physics C++ .b4 loader fallback
	const int idx = openB4File(path);
	m_ioFeedback = (idx >= 0) ? ("Opened .b4: " + path) : ("Failed to open: " + path);
	return m_ioFeedback;
}

std::string ExampleBrowser::saveFile(const std::string& path, const std::string& format)
{
	if (path.empty()) return "Empty output path";
	if (!m_fileSaveHandler)
	{
		m_ioFeedback = "Save/Export requires a File I/O plugin (run via Metamorphysics Studio)";
		return m_ioFeedback;
	}
	m_ioFeedback = m_fileSaveHandler(path, format);
	return m_ioFeedback;
}

bool ExampleBrowser::init(const BrowserOptions& opts)
{
	if (m_initialized) return true;
	m_opts = opts;
	m_mobileLayout = opts.mobileLayout;
	m_showUI = m_mobileLayout ? false : opts.showUI;
	m_fontScale = std::clamp(opts.fontScale, 0.5f, 4.0f);
	const float initPanelScale = std::clamp(m_fontScale / 1.45f, 0.75f, 1.35f);
	m_leftPanelWidth = 310.f * initPanelScale;
	m_rightPanelWidth = 365.f * initPanelScale;
	m_theme = std::clamp(opts.theme, 0, 1);
	if (opts.broadphase >= 0)
	{
#ifdef B4_CPU
		m_solver.broadphase = std::clamp(opts.broadphase, 0, 2);
#else
		m_solver.broadphase = std::clamp(opts.broadphase, 0, 1);
#endif
	}
	m_appliedFontScale = 0.f;
	m_appliedTheme = -1;
	m_frameCount = 0;

	if (m_entries.empty()) addBuiltinExamples();

	m_host = createBrowserHost();
	if (!m_host || !m_host->init(opts))
	{
		std::fprintf(stderr, "b4::ExampleBrowser: failed to initialize host\n");
		return false;
	}
	if (m_mobileLayout)
	{
		m_flyUserOverride = true;
		m_host->setMouseLook(false);  // 1-finger drag orbits smoothly on touch screens
	}

	m_ctx.scene = &m_host->scene();
	m_ctx.params = &m_params;
	m_ctx.solver = &m_solver;
	m_ctx.dataDir = opts.dataDir;
	m_ctx.assetsDir = opts.assetsDir;
	m_ctx.offline = opts.offline || opts.headless;
	m_ctx.keyDownFn = [this](int key) { return m_host ? m_host->isKeyDown(key) : false; };
	m_ctx.setVsyncFn = [this](bool enabled) {
		if (!m_host || m_vsyncUserOverride) return;
		if (m_check != GraphicsCheck::Off) m_checkVsync = enabled;
		else m_host->setVsync(enabled);
	};
	m_ctx.getVsyncFn = [this]() { return m_host ? m_host->vsync() : false; };

	BrowserHost::Callbacks cb;
	cb.onKey = [this](int key, bool down) { handleKey(key, down); };
	cb.onPick = [this](Vec3 ro, Vec3 rd, float& hitDist) -> bool {
		if (!m_example || m_replaying) return false;
		m_pickActive = m_example->onPick(m_ctx, ro, rd, hitDist);
		if (m_pickActive && m_recording)
		{
			RecEvent ev;
			ev.step = m_ctx.stepCount;
			ev.kind = RecEvent::Kind::Pick;
			ev.ro = ro;
			ev.rd = rd;
			ev.fval = hitDist;
			recordEvent(ev);
		}
		return m_pickActive;
	};
	cb.onDrag = [this](Vec3 ro, Vec3 rd, float hitDist) {
		if (m_example && m_pickActive && !m_replaying)
		{
			m_example->onDrag(m_ctx, ro, rd, hitDist);
			if (m_recording)
			{
				RecEvent ev;
				ev.step = m_ctx.stepCount;
				ev.kind = RecEvent::Kind::Drag;
				ev.ro = ro;
				ev.rd = rd;
				ev.fval = hitDist;
				recordEvent(ev);
			}
		}
	};
	cb.onRelease = [this]() {
		if (m_example && m_pickActive && !m_replaying)
		{
			m_example->onRelease(m_ctx);
			if (m_recording)
			{
				RecEvent ev;
				ev.step = m_ctx.stepCount;
				ev.kind = RecEvent::Kind::Release;
				recordEvent(ev);
			}
		}
		m_pickActive = false;
	};
	cb.onMouse = [this](float x, float y, int button, int state) {
		return m_example && !m_replaying && m_example->onMouse(m_ctx, x, y, button, state);
	};
	m_host->setCallbacks(std::move(cb));

	if (m_host->supportsPathTracer())
	{
		if (opts.pathTracer)
		{
			m_host->setPathTracerEnabled(true);
		}
		else if (opts.autoPathTracer)
		{
			m_host->setPathTracerEnabled(true);  // (activateExample benchmarks it)
		}
	}
	applySkyPreset();

	m_lastWallSec = nowSeconds();
	m_initialized = true;

	if (!opts.replayFile.empty())
	{
		if (startReplay(opts.replayFile))
		{
			m_replayAutoExit = opts.headless && opts.steps <= 0;
		}
		else
		{
			std::fprintf(stderr, "b4::ExampleBrowser: failed to load replay '%s'\n", opts.replayFile.c_str());
			return false;
		}
	}
	else if (!opts.b4File.empty())
	{
		const int idx = openB4File(opts.b4File);
		if (idx >= 0)
		{
			m_pendingIndex = -1;
			activateExample(idx, false);
		}
	}
	else if (!m_entries.empty())
	{
		if (!opts.startSample.empty() && selectExampleByName(opts.startSample))
		{
			// selected by name
		}
		else
		{
			activateExample(0, false);
		}
	}
	if (!opts.recordFile.empty() && opts.replayFile.empty())
	{
		startRecording(opts.recordFile);
	}
	return true;
}

void ExampleBrowser::shutdown()
{
	if (!m_initialized) return;
	if (m_recording) stopRecording();
	m_replaying = false;
	if (m_example)
	{
		m_example->teardown(m_ctx);
		m_example.reset();
	}
	m_plugins.clear();
	if (m_host)
	{
		m_host->shutdown();
		m_host.reset();
	}
	m_initialized = false;
}

bool ExampleBrowser::shouldClose() const
{
	if (!m_initialized || !m_host) return true;
	if (m_opts.steps > 0 && m_frameCount >= m_opts.steps) return true;
	return m_host->shouldClose();
}

void ExampleBrowser::selectExample(int index)
{
	if (index >= 0 && index < int(m_entries.size()))
	{
		m_pendingIndex = index;
		m_pendingRestart = false;
		m_pendingPreserveParams = false;
	}
}

bool ExampleBrowser::selectExampleByName(const std::string& query)
{
	auto equalsCaseInsensitive = [](const std::string& a, const std::string& b) {
		if (a.size() != b.size()) return false;
		for (size_t i = 0; i < a.size(); ++i)
			if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
				return false;
		return true;
	};
	int match = -1;
	for (int i = 0; i < int(m_entries.size()); ++i)
	{
		const std::string full = m_entries[i].category + "/" + m_entries[i].name;
		if (equalsCaseInsensitive(m_entries[i].name, query) || equalsCaseInsensitive(full, query))
		{
			match = i;
			break;
		}
		if (match < 0 && containsCaseInsensitive(full, query)) match = i;
	}
	if (match < 0) return false;
	if (m_initialized)
		activateExample(match, false);
	else
		m_pendingIndex = match;
	return true;
}

void ExampleBrowser::nextExample()
{
	if (m_entries.empty()) return;
	selectExample((m_currentIndex + 1) % int(m_entries.size()));
}

void ExampleBrowser::prevExample()
{
	if (m_entries.empty()) return;
	selectExample((m_currentIndex - 1 + int(m_entries.size())) % int(m_entries.size()));
}

void ExampleBrowser::restartExample()
{
	if (m_currentIndex >= 0)
	{
		m_pendingRestart = true;
		m_pendingPreserveParams = true;
	}
}

void ExampleBrowser::activateExample(int index, bool preserveParams)
{
	if (index < 0 || index >= int(m_entries.size())) return;
	if (m_example)
	{
		if (m_pickActive)
		{
			m_example->onRelease(m_ctx);
			m_pickActive = false;
		}
		m_example->teardown(m_ctx);
		m_example.reset();
	}

	m_host->scene().clear();
	applySkyPreset();
	m_ctx.statusText.clear();
	m_ctx.simTime = 0.0;
	m_ctx.stepCount = 0;
	m_ctx.bodyCount = 0;
	m_ctx.contactCount = 0;
	m_ctx.lastStepMs = 0.f;
	m_ctx.requestRestart = false;
	m_ctx.captureWasd = false;
	m_ctx.defaultFlyCamera = true;
	m_ctx.preferPathTracer = false;
	m_ctx.fullView = false;
	if (!m_vsyncUserOverride) m_host->setVsync(m_opts.vsync);
	const bool starts = m_checkOnStart || index != m_currentIndex;
	m_checkOnStart = false;

	m_currentIndex = index;
	m_example = m_entries[index].factory();
	if (!preserveParams)
	{
		m_params.clear();
		if (m_example) m_example->defineParams(m_params);
		for (const auto& kv : m_opts.paramOverrides)
		{
			if (Param* pr = m_params.find(kv.first))
			{
				if (pr->type == Param::Type::Float)
					pr->floatVal = float(std::atof(kv.second.c_str()));
				else if (pr->type == Param::Type::Bool)
					pr->boolVal = (kv.second == "1" || kv.second == "true" || kv.second == "on");
				else if (pr->type == Param::Type::Int || pr->type == Param::Type::Combo)
					pr->intVal = std::atoi(kv.second.c_str());
			}
		}
	}
	if (m_example) m_example->setup(m_ctx);
	if (m_ctx.fullView != m_fullView)
	{
		m_fullView = m_ctx.fullView;
		if (m_fullView)
		{
			m_leftBeforeFullView = m_showLeftPanel;
			m_rightBeforeFullView = m_showRightPanel;
			m_showLeftPanel = m_showRightPanel = false;
		}
		else
		{
			m_showLeftPanel = m_leftBeforeFullView;
			m_showRightPanel = m_rightBeforeFullView;
		}
	}
	if (!m_flyUserOverride) m_host->setMouseLook(m_ctx.defaultFlyCamera);
#ifndef __EMSCRIPTEN__
	if (m_host->supportsPathTracer() && !m_ptUserOverride)
	{
		if (m_ctx.preferPathTracer)
		{
			endGraphicsCheck();
			m_host->setPathTracerEnabled(true);
		}
		else if (!m_opts.pathTracer && !m_opts.autoPathTracer)
		{
			m_host->setPathTracerEnabled(false);
		}
		else if (starts)
		{
			beginGraphicsCheck();
		}
	}
#endif

	// If recording is active when the user resets (R) or changes a scene preset, cleanly re-anchor the
	// recording at step 0 with the new sample/params so the saved .b4rec always replays the clean run!
	if (m_recording)
	{
		m_recSampleName = m_entries[m_currentIndex].name;
		m_recSolver = m_solver;
		m_recInitParams.clear();
		for (const auto& p : m_params.items())
		{
			if (p.type == Param::Type::Int || p.type == Param::Type::Combo)
				m_recInitParams.push_back(RecParamSnapshot{0, p.name, p.intVal, 0.f, false});
			else if (p.type == Param::Type::Float)
				m_recInitParams.push_back(RecParamSnapshot{1, p.name, 0, p.floatVal, false});
			else if (p.type == Param::Type::Bool)
				m_recInitParams.push_back(RecParamSnapshot{2, p.name, 0, 0.f, p.boolVal});
		}
		m_recEvents.clear();
		m_recStartStep = 0;
		std::fprintf(stderr, "[b4_repro] Re-anchored recording '%s' at step 0 -> %s\n", m_recSampleName.c_str(),
					 m_recPath.c_str());
	}
}

void ExampleBrowser::beginGraphicsCheck()
{
	endGraphicsCheck();
	if (!m_opts.autoPathTracer || m_opts.pathTracer || m_ptUserOverride || !m_host->supportsPathTracer()) return;
	m_host->setPathTracerEnabled(true);
	m_checkVsync = m_host->vsync();
	m_host->setVsync(false);
	m_check = GraphicsCheck::PathTracer;
	m_ptProbeWarmup = 0;
	m_checkResult = "Graphics benchmark...";
}

void ExampleBrowser::endGraphicsCheck()
{
	if (m_check == GraphicsCheck::Off) return;
	m_check = GraphicsCheck::Off;
	if (!m_host->vsync()) m_host->setVsync(m_checkVsync);  // (else the user has just switched it on)
}

void ExampleBrowser::chooseRenderer(bool pathTracer)
{
	endGraphicsCheck();
	m_ptUserOverride = true;
	m_checkResult.clear();
	if (m_host->supportsPathTracer()) m_host->setPathTracerEnabled(pathTracer);
}

// Once a frame. A renderer's first 4 frames do not count (kernels and BVHs), nor those before the automatic upscaling has
// settled.
void ExampleBrowser::updateGraphicsCheck()
{
	if (m_check == GraphicsCheck::Off) return;
	const bool tracer = m_check == GraphicsCheck::PathTracer;
	const double now = nowSeconds();
	if (m_ptProbeWarmup < 4)
	{
		if (++m_ptProbeWarmup < 4) return;
		m_ptProbeStartSec = m_ptProbeSinceSec = now;
		m_ptProbeFrames = 0;
		m_ptProbeScale = m_host->traceScale();
		return;
	}
	++m_ptProbeFrames;
	if (tracer && m_host->traceScale() != m_ptProbeScale)
	{
		m_ptProbeScale = m_host->traceScale();
		m_ptProbeSinceSec = now;
		m_ptProbeFrames = 0;
	}
	const double total = now - m_ptProbeStartSec, same = now - m_ptProbeSinceSec;
	const double seconds = tracer ? std::max(0.25, double(m_opts.pathTracerProbeSeconds)) : 0.5;
	if (total < seconds || ((same < 0.4 || m_ptProbeFrames < 3) && total < seconds + 1.0)) return;
	const float fps = float(m_ptProbeFrames / std::max(same, 1e-4));
	char text[160];
	if (tracer)
	{
		m_ptProbeFps = fps;
		if (fps < m_opts.minPathTracerFps)  // too slow: is the rasterizer faster?
		{
			m_host->setPathTracerEnabled(false);
			m_check = GraphicsCheck::Rasterizer;
			m_ptProbeWarmup = 0;
			return;
		}
		std::snprintf(text, sizeof(text), "Benchmark: path tracer %.0f FPS", fps);
	}
	else
	{
		const bool back = fps <= m_ptProbeFps;
		if (back) m_host->setPathTracerEnabled(true);
		std::snprintf(text, sizeof(text), "Benchmark: path tracer %.0f FPS, OpenGL %.0f FPS%s", m_ptProbeFps, fps,
					  back ? "" : " -> OpenGL (P: path tracer)");
	}
	m_checkResult = text;
	std::fprintf(stderr, "[b4_browser] %s: %s\n", m_entries[m_currentIndex].name.c_str(), text);
	endGraphicsCheck();
}

void ExampleBrowser::handleKey(int key, bool down)
{
	const int lc = (key >= 0 && key < 128) ? std::tolower(key) : key;
	if (m_example && !m_replaying && m_example->onKeyFirst(m_ctx, key, down)) return;
	if (down)
	{
		if (key == 27)  // ESC
		{
			m_host->requestClose();
			return;
		}
		if (key == 9 || key == 158)  // Tab / TINY_KEY_TAB
		{
			m_showUI = !m_showUI;
			return;
		}
		if (lc == ' ' && !m_ctx.captureWasd)
		{
			m_paused = !m_paused;
			return;
		}
		if (lc == '.')
		{
			m_paused = true;
			m_singleSteps++;
			return;
		}
		if (lc == 'r')
		{
			restartExample();
			return;
		}
		if (lc == ']')
		{
			nextExample();
			return;
		}
		if (lc == '[')
		{
			prevExample();
			return;
		}
		if (lc == 'p' && m_host->supportsPathTracer())
		{
			chooseRenderer(!m_host->pathTracerEnabled());
			return;
		}
		if (lc == 't' && !m_ctx.captureWasd && m_host->supportsPathTracer() && m_host->pathTracerEnabled())
		{
			m_host->setAutoScale(!m_host->autoScale());
			return;
		}
		if (lc == 'l')
		{
			m_showUI = true;
			m_showLeftPanel = !m_showLeftPanel;
			return;
		}
		if (lc == 'i')
		{
			m_showUI = true;
			m_showRightPanel = !m_showRightPanel;
			return;
		}
		if (lc == 'm')
		{
			m_theme = (m_theme == 0) ? 1 : 0;
			return;
		}
		if (lc == 'g')
		{
			m_solver.showGrid = !m_solver.showGrid;
			return;
		}
#ifndef __EMSCRIPTEN__
		if (lc == 'v')
		{
			m_vsyncUserOverride = true;
			m_host->setVsync(!m_host->vsync());
			return;
		}
#endif
		if (lc == 'f' && !m_ctx.captureWasd)
		{
			m_flyUserOverride = true;
			m_host->setMouseLook(!m_host->mouseLook());
			return;
		}
		if (key == '+' || key == '=')
		{
			static constexpr float kSteps[] = {1.0f, 1.25f, 1.5f, 2.0f, 2.5f, 3.0f, 4.0f};
			for (float s : kSteps)
			{
				if (s > m_fontScale + 0.05f)
				{
					m_fontScale = s;
					return;
				}
			}
			m_fontScale = 4.0f;
			return;
		}
		if (key == '-' || key == '_')
		{
			static constexpr float kSteps[] = {4.0f, 3.0f, 2.5f, 2.0f, 1.5f, 1.25f, 1.0f, 0.75f};
			for (float s : kSteps)
			{
				if (s < m_fontScale - 0.05f)
				{
					m_fontScale = s;
					return;
				}
			}
			m_fontScale = 0.75f;
			return;
		}
		if (key == '0')
		{
			m_fontScale = std::clamp(m_opts.fontScale, 0.75f, 4.0f);
			return;
		}
		if (key >= '1' && key <= '4')
		{
			m_fontScale = float(key - '0');
			return;
		}
	}
	if (m_example)
	{
		if (m_recording && !m_replaying)
		{
			RecEvent ev;
			ev.step = m_ctx.stepCount;
			ev.kind = RecEvent::Kind::Key;
			ev.ival = key;
			ev.bval = down;
			recordEvent(ev);
		}
		m_example->onKey(m_ctx, key, down);
	}
}

namespace
{
std::string sanitizeFilename(const std::string& s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
	{
		if (std::isalnum(static_cast<unsigned char>(c)))
			out.push_back(c);
		else if (!out.empty() && out.back() != '_')
			out.push_back('_');
	}
	while (!out.empty() && out.back() == '_') out.pop_back();
	return out.empty() ? std::string("scene") : out;
}
}  // namespace

void ExampleBrowser::recordEvent(const RecEvent& ev)
{
	if (!m_recording) return;
	// Coalesce multiple Drag callbacks that occur within the same simulation step.
	if (ev.kind == RecEvent::Kind::Drag && !m_recEvents.empty() && m_recEvents.back().kind == RecEvent::Kind::Drag &&
		m_recEvents.back().step == ev.step)
	{
		m_recEvents.back() = ev;
		return;
	}
	m_recEvents.push_back(ev);
}

bool ExampleBrowser::startRecording(const std::string& path)
{
	if (!m_initialized || m_currentIndex < 0 || m_currentIndex >= int(m_entries.size())) return false;
	if (m_replaying) stopReplay();
	if (m_recording) stopRecording();

	// Restart cleanly from frame 0 preserving current parameters so replay is 100% deterministic.
	activateExample(m_currentIndex, true);
	m_paused = false;

	m_recSampleName = m_entries[m_currentIndex].name;
	m_recSolver = m_solver;
	m_recInitParams.clear();
	for (const auto& p : m_params.items())
	{
		if (p.type == Param::Type::Int || p.type == Param::Type::Combo)
			m_recInitParams.push_back(RecParamSnapshot{0, p.name, p.intVal, 0.f, false});
		else if (p.type == Param::Type::Float)
			m_recInitParams.push_back(RecParamSnapshot{1, p.name, 0, p.floatVal, false});
		else if (p.type == Param::Type::Bool)
			m_recInitParams.push_back(RecParamSnapshot{2, p.name, 0, 0.f, p.boolVal});
	}
	m_recEvents.clear();
	m_recStartStep = m_ctx.stepCount;
	m_recPath = path.empty() ? ("/tmp/b4_repro_" + sanitizeFilename(m_recSampleName) + ".b4rec") : path;
	m_recording = true;
	m_recFeedback = "Recording -> " + m_recPath;
	std::fprintf(stderr, "[b4_repro] Recording '%s' to %s (reset to step 0)\n", m_recSampleName.c_str(),
				 m_recPath.c_str());
	return true;
}

void ExampleBrowser::stopRecording()
{
	if (!m_recording) return;
	m_recording = false;
	const int endStep = std::max(1, m_ctx.stepCount - m_recStartStep);

	std::ofstream out(m_recPath);
	if (!out)
	{
		m_recFeedback = "Failed to write " + m_recPath;
		std::fprintf(stderr, "[b4_repro] ERROR: failed to write %s\n", m_recPath.c_str());
		return;
	}
	out << "B4REC 1\n";
	out << "sample " << m_recSampleName << "\n";
	out << "solver " << m_recSolver.substeps << " " << m_recSolver.pushIterations << " " << m_recSolver.relaxIterations
		<< " " << m_recSolver.broadphase << " " << (m_recSolver.nesterov ? 1 : 0) << " " << m_recSolver.gravity << " "
		<< m_recSolver.timeScale << "\n";
	for (const auto& p : m_recInitParams)
	{
		if (p.type == 0)
			out << "init_int " << p.ival << " " << p.name << "\n";
		else if (p.type == 1)
			out << "init_float " << p.fval << " " << p.name << "\n";
		else if (p.type == 2)
			out << "init_bool " << (p.bval ? 1 : 0) << " " << p.name << "\n";
	}
	for (const auto& ev : m_recEvents)
	{
		const int s = std::max(0, ev.step - m_recStartStep);
		switch (ev.kind)
		{
			case RecEvent::Kind::Pick:
				out << "pick " << s << " " << ev.ro.x << " " << ev.ro.y << " " << ev.ro.z << " " << ev.rd.x << " "
					<< ev.rd.y << " " << ev.rd.z << "\n";
				break;
			case RecEvent::Kind::Drag:
				out << "drag " << s << " " << ev.ro.x << " " << ev.ro.y << " " << ev.ro.z << " " << ev.rd.x << " "
					<< ev.rd.y << " " << ev.rd.z << " " << ev.fval << "\n";
				break;
			case RecEvent::Kind::Release:
				out << "release " << s << "\n";
				break;
			case RecEvent::Kind::Key:
				out << "key " << s << " " << ev.ival << " " << (ev.bval ? 1 : 0) << "\n";
				break;
			case RecEvent::Kind::ParamInt:
				out << "param_int " << s << " " << ev.ival << " " << ev.name << "\n";
				break;
			case RecEvent::Kind::ParamFloat:
				out << "param_float " << s << " " << ev.fval << " " << ev.name << "\n";
				break;
			case RecEvent::Kind::ParamBool:
				out << "param_bool " << s << " " << (ev.bval ? 1 : 0) << " " << ev.name << "\n";
				break;
			case RecEvent::Kind::Button:
				out << "button " << s << " " << ev.name << "\n";
				break;
		}
	}
	out << "end " << endStep << "\n";
	out.close();

	m_lastRecPath = m_recPath;
	m_recFeedback = "Saved " + std::to_string(endStep) + " steps (" + std::to_string(m_recEvents.size()) +
					" events) -> " + m_lastRecPath;
	std::fprintf(stderr, "[b4_repro] Saved %d steps (%zu events) to %s\n", endStep, m_recEvents.size(),
				 m_lastRecPath.c_str());
	std::fprintf(stderr, "[b4_repro] Replay headless: bullet4_example_browser --replay %s --headless\n",
				 m_lastRecPath.c_str());
}

bool ExampleBrowser::startReplay(const std::string& path)
{
	if (!m_initialized || path.empty()) return false;
	if (m_recording) stopRecording();
	stopReplay();

	std::ifstream in(path);
	if (!in) return false;

	std::string sampleName;
	SolverSettings recSolver = m_solver;
	std::vector<RecParamSnapshot> initParams;
	std::vector<RecEvent> events;
	int endStep = 0;

	std::string line;
	while (std::getline(in, line))
	{
		if (line.empty() || line[0] == '#') continue;
		std::istringstream ss(line);
		std::string tag;
		ss >> tag;
		if (tag == "B4REC")
		{
			continue;
		}
		else if (tag == "sample")
		{
			std::getline(ss >> std::ws, sampleName);
		}
		else if (tag == "solver")
		{
			int nest = 0;
			ss >> recSolver.substeps >> recSolver.pushIterations >> recSolver.relaxIterations >> recSolver.broadphase >>
				nest >> recSolver.gravity >> recSolver.timeScale;
			recSolver.nesterov = (nest != 0);
#ifdef B4_CPU
			recSolver.broadphase = std::clamp(recSolver.broadphase, 0, 2);
#else
			recSolver.broadphase = std::clamp(recSolver.broadphase, 0, 1);
#endif
		}
		else if (tag == "init_int")
		{
			int v = 0;
			std::string name;
			ss >> v;
			std::getline(ss >> std::ws, name);
			initParams.push_back(RecParamSnapshot{0, name, v, 0.f, false});
		}
		else if (tag == "init_float")
		{
			float v = 0.f;
			std::string name;
			ss >> v;
			std::getline(ss >> std::ws, name);
			initParams.push_back(RecParamSnapshot{1, name, 0, v, false});
		}
		else if (tag == "init_bool")
		{
			int v = 0;
			std::string name;
			ss >> v;
			std::getline(ss >> std::ws, name);
			initParams.push_back(RecParamSnapshot{2, name, 0, 0.f, v != 0});
		}
		else if (tag == "pick")
		{
			RecEvent ev;
			ev.kind = RecEvent::Kind::Pick;
			ss >> ev.step >> ev.ro.x >> ev.ro.y >> ev.ro.z >> ev.rd.x >> ev.rd.y >> ev.rd.z;
			events.push_back(ev);
		}
		else if (tag == "drag")
		{
			RecEvent ev;
			ev.kind = RecEvent::Kind::Drag;
			ss >> ev.step >> ev.ro.x >> ev.ro.y >> ev.ro.z >> ev.rd.x >> ev.rd.y >> ev.rd.z >> ev.fval;
			events.push_back(ev);
		}
		else if (tag == "release")
		{
			RecEvent ev;
			ev.kind = RecEvent::Kind::Release;
			ss >> ev.step;
			events.push_back(ev);
		}
		else if (tag == "key")
		{
			RecEvent ev;
			int down = 0;
			ev.kind = RecEvent::Kind::Key;
			ss >> ev.step >> ev.ival >> down;
			ev.bval = (down != 0);
			events.push_back(ev);
		}
		else if (tag == "param_int")
		{
			RecEvent ev;
			ev.kind = RecEvent::Kind::ParamInt;
			ss >> ev.step >> ev.ival;
			std::getline(ss >> std::ws, ev.name);
			events.push_back(ev);
		}
		else if (tag == "param_float")
		{
			RecEvent ev;
			ev.kind = RecEvent::Kind::ParamFloat;
			ss >> ev.step >> ev.fval;
			std::getline(ss >> std::ws, ev.name);
			events.push_back(ev);
		}
		else if (tag == "param_bool")
		{
			RecEvent ev;
			int v = 0;
			ev.kind = RecEvent::Kind::ParamBool;
			ss >> ev.step >> v;
			std::getline(ss >> std::ws, ev.name);
			ev.bval = (v != 0);
			events.push_back(ev);
		}
		else if (tag == "button")
		{
			RecEvent ev;
			ev.kind = RecEvent::Kind::Button;
			ss >> ev.step;
			std::getline(ss >> std::ws, ev.name);
			events.push_back(ev);
		}
		else if (tag == "end")
		{
			ss >> endStep;
		}
	}

	int targetIdx = m_currentIndex;
	if (!sampleName.empty())
	{
		for (int i = 0; i < int(m_entries.size()); ++i)
		{
			if (containsCaseInsensitive(m_entries[i].category + "/" + m_entries[i].name, sampleName))
			{
				targetIdx = i;
				break;
			}
		}
	}
	if (targetIdx < 0 || targetIdx >= int(m_entries.size())) return false;

	m_solver = recSolver;
	// First activate to populate default ParamList, then apply recorded initial params, then rebuild scene with them.
	activateExample(targetIdx, false);
	bool anyParamSet = false;
	for (const auto& sp : initParams)
	{
		for (auto& p : m_params.items())
		{
			if (p.name != sp.name) continue;
			if (sp.type == 0 && (p.type == Param::Type::Int || p.type == Param::Type::Combo))
			{
				p.intVal = sp.ival;
				anyParamSet = true;
			}
			else if (sp.type == 1 && p.type == Param::Type::Float)
			{
				p.floatVal = sp.fval;
				anyParamSet = true;
			}
			else if (sp.type == 2 && p.type == Param::Type::Bool)
			{
				p.boolVal = sp.bval;
				anyParamSet = true;
			}
		}
	}
	if (anyParamSet) activateExample(targetIdx, true);

	m_recEvents = std::move(events);
	m_replayCursor = 0;
	m_replayEndStep = (endStep > 0) ? endStep : (m_recEvents.empty() ? 120 : m_recEvents.back().step + 30);
	m_replayHitDist = 1.f;
	m_lastRecPath = path;
	m_replaying = true;
	m_paused = false;
	m_recFeedback = "Replaying " + path + " (0/" + std::to_string(m_replayEndStep) + ")";
	std::fprintf(stderr, "[b4_repro] Replaying '%s' from %s (%d steps, %zu events)\n",
				 m_entries[targetIdx].name.c_str(), path.c_str(), m_replayEndStep, m_recEvents.size());
	return true;
}

void ExampleBrowser::stopReplay()
{
	if (!m_replaying) return;
	if (m_example && m_pickActive)
	{
		m_example->onRelease(m_ctx);
		m_pickActive = false;
	}
	m_replaying = false;
}

void ExampleBrowser::applyReplayEventsForStep(int step)
{
	if (!m_replaying || !m_example) return;
	while (m_replayCursor < m_recEvents.size() && m_recEvents[m_replayCursor].step <= step)
	{
		const RecEvent& ev = m_recEvents[m_replayCursor++];
		switch (ev.kind)
		{
			case RecEvent::Kind::Pick:
			{
				float dist = 1.f;
				m_pickActive = m_example->onPick(m_ctx, ev.ro, ev.rd, dist);
				if (m_pickActive) m_replayHitDist = dist;
				break;
			}
			case RecEvent::Kind::Drag:
				if (m_pickActive)
				{
					const float d = (ev.fval > 0.f) ? ev.fval : m_replayHitDist;
					m_example->onDrag(m_ctx, ev.ro, ev.rd, d);
				}
				break;
			case RecEvent::Kind::Release:
				if (m_pickActive)
				{
					m_example->onRelease(m_ctx);
					m_pickActive = false;
				}
				break;
			case RecEvent::Kind::Key:
				m_example->onKey(m_ctx, ev.ival, ev.bval);
				break;
			case RecEvent::Kind::ParamInt:
				for (auto& p : m_params.items())
					if (p.name == ev.name)
					{
						p.intVal = ev.ival;
						p.changed = true;
					}
				break;
			case RecEvent::Kind::ParamFloat:
				for (auto& p : m_params.items())
					if (p.name == ev.name)
					{
						p.floatVal = ev.fval;
						p.changed = true;
					}
				break;
			case RecEvent::Kind::ParamBool:
				for (auto& p : m_params.items())
					if (p.name == ev.name)
					{
						p.boolVal = ev.bval;
						p.changed = true;
					}
				break;
			case RecEvent::Kind::Button:
				for (auto& p : m_params.items())
					if (p.name == ev.name) p.clicked = true;
				break;
		}
	}
}

void ExampleBrowser::applySkyPreset()
{
	if (!m_host) return;
	if (m_skyPreset == 0)
		m_host->scene().setBackgroundColor(0.74f, 0.83f, 0.93f);  // Bright Microduck studio sky blue
	else if (m_skyPreset == 1)
		m_host->scene().setBackgroundColor(0.88f, 0.91f, 0.95f);  // Light studio
	else
		m_host->scene().setBackgroundColor(0.13f, 0.15f, 0.19f);  // Dark slate
}

void ExampleBrowser::applyStudioTheme()
{
	if (m_appliedTheme == m_theme && std::fabs(m_appliedFontScale - m_fontScale) < 1e-4f) return;
	ImGuiStyle& style = ImGui::GetStyle();
	style = ImGuiStyle();
	if (m_theme == 1)
		applyStudioLightPalette(style);
	else
		applyStudioDarkPalette(style);

	style.WindowRounding = 0.f;  // Flush docked Studio edges
	style.ChildRounding = 3.f;
	style.PopupRounding = 4.f;
	style.FrameRounding = 3.f;
	style.GrabRounding = 3.f;
	style.TabRounding = 3.f;
	style.ScrollbarRounding = 3.f;
	style.WindowBorderSize = 1.f;
	style.FrameBorderSize = 1.f;
	style.WindowPadding = ImVec2(10.f, 8.f);
	style.FramePadding = ImVec2(7.f, 4.f);
	style.ItemSpacing = ImVec2(7.f, 5.f);
	style.ScrollbarSize = 11.f;
	const float sizeRatio = std::clamp(m_fontScale / 1.45f, 0.75f, 2.4f);
	style.ScaleAllSizes(sizeRatio);
	style.FontScaleMain = m_fontScale;
	if (m_appliedFontScale > 0.f && std::fabs(m_appliedFontScale - m_fontScale) > 1e-4f)
	{
		const float k = m_fontScale / m_appliedFontScale;
		m_leftPanelWidth *= k;
		m_rightPanelWidth *= k;
	}

	m_appliedTheme = m_theme;
	m_appliedFontScale = m_fontScale;
}

void ExampleBrowser::drawMainMenuBar(float& menuBarH)
{
	menuBarH = 0.f;
	if (!ImGui::BeginMainMenuBar()) return;
	menuBarH = ImGui::GetWindowSize().y;

	if (ImGui::BeginMenu("File"))
	{
		if (ImGui::MenuItem("Open / Import (.b4, .xml, .urdf)...")) m_showOpenB4Popup = true;
		if (ImGui::MenuItem("Save / Export As..."))
		{
			if (!m_savePathBuf[0]) std::snprintf(m_savePathBuf, sizeof(m_savePathBuf), "scene_dump.b4");
			m_showSavePopup = true;
		}
		ImGui::Separator();
		if (ImGui::BeginMenu("Examples"))
		{
			std::vector<std::string> cats;
			std::map<std::string, std::vector<int>> grouped;
			for (int i = 0; i < int(m_entries.size()); ++i)
			{
				if (grouped.find(m_entries[i].category) == grouped.end()) cats.push_back(m_entries[i].category);
				grouped[m_entries[i].category].push_back(i);
			}
			for (const auto& cat : cats)
			{
				if (ImGui::BeginMenu(cat.c_str()))
				{
					for (int idx : grouped[cat])
					{
						if (ImGui::MenuItem(m_entries[idx].name.c_str(), nullptr, idx == m_currentIndex))
							selectExample(idx);
					}
					ImGui::EndMenu();
				}
			}
			ImGui::EndMenu();
		}
		ImGui::Separator();
		if (ImGui::MenuItem("Reset Scene", "R")) restartExample();
		if (ImGui::MenuItem("Previous Example", "[")) prevExample();
		if (ImGui::MenuItem("Next Example", "]")) nextExample();
		ImGui::Separator();
		if (ImGui::MenuItem("Quit", "Esc")) m_host->requestClose();
		ImGui::EndMenu();
	}

	if (ImGui::BeginMenu("Simulation"))
	{
		if (ImGui::MenuItem(m_paused ? "Play" : "Pause", "Space")) m_paused = !m_paused;
		if (ImGui::MenuItem("Single Step", "."))
		{
			m_paused = true;
			m_singleSteps++;
		}
		if (ImGui::MenuItem("Reset", "R")) restartExample();
		ImGui::Separator();
		if (ImGui::MenuItem(m_recording ? "Stop Recording Repro" : "Record Repro Trace (.b4rec)"))
		{
			if (m_recording)
				stopRecording();
			else
				startRecording();
		}
		if (!m_lastRecPath.empty())
		{
			if (ImGui::MenuItem(m_replaying ? "Stop Replay" : "Replay Last Repro"))
			{
				if (m_replaying)
					stopReplay();
				else
					startReplay(m_lastRecPath);
			}
		}
		ImGui::Separator();
		if (ImGui::BeginMenu("Time Scale"))
		{
			for (float s : {0.25f, 0.5f, 1.0f, 2.0f})
			{
				char lbl[16];
				std::snprintf(lbl, sizeof(lbl), "%.2gx", s);
				if (ImGui::MenuItem(lbl, nullptr, std::fabs(m_solver.timeScale - s) < 1e-3f)) m_solver.timeScale = s;
			}
			ImGui::EndMenu();
		}
		ImGui::EndMenu();
	}

	if (ImGui::BeginMenu("View"))
	{
		ImGui::MenuItem("Explorer Panel (Left)", "L", &m_showLeftPanel);
		ImGui::MenuItem("Inspector Panel (Right)", "I", &m_showRightPanel);
		if (ImGui::MenuItem("Hide All UI", "Tab")) m_showUI = false;
		ImGui::Separator();
		if (ImGui::BeginMenu("Theme (M)"))
		{
			if (ImGui::MenuItem("Studio Dark", nullptr, m_theme == 0)) m_theme = 0;
			if (ImGui::MenuItem("Studio Light", nullptr, m_theme == 1)) m_theme = 1;
			ImGui::EndMenu();
		}
		if (ImGui::BeginMenu("Sky"))
		{
			if (ImGui::MenuItem("Studio Sky Blue", nullptr, m_skyPreset == 0))
			{
				m_skyPreset = 0;
				applySkyPreset();
			}
			if (ImGui::MenuItem("Light Studio", nullptr, m_skyPreset == 1))
			{
				m_skyPreset = 1;
				applySkyPreset();
			}
			if (ImGui::MenuItem("Dark Slate", nullptr, m_skyPreset == 2))
			{
				m_skyPreset = 2;
				applySkyPreset();
			}
			ImGui::EndMenu();
		}
		ImGui::Separator();
		ImGui::MenuItem("Reference Grid", "G", &m_solver.showGrid);
		ImGui::MenuItem("Debug Lines", nullptr, &m_solver.showDebugLines);
#ifndef __EMSCRIPTEN__
		bool vs = m_host->vsync();
		if (ImGui::MenuItem("VSync", "V", &vs))
		{
			m_vsyncUserOverride = true;
			m_host->setVsync(vs);
		}
#endif
		ImGui::Separator();
		if (ImGui::BeginMenu("UI Scale (+/-/0/1-4)"))
		{
			for (float s : {1.0f, 1.5f, 2.0f, 3.0f, 4.0f})
			{
				char lbl[16];
				std::snprintf(lbl, sizeof(lbl), "%.2gx", s);
				if (ImGui::MenuItem(lbl, nullptr, std::fabs(m_fontScale - s) < 0.05f)) m_fontScale = s;
			}
			ImGui::EndMenu();
		}
		ImGui::EndMenu();
	}

	if (ImGui::BeginMenu("Render"))
	{
		const bool pt = m_host->supportsPathTracer() && m_host->pathTracerEnabled();
#ifdef __EMSCRIPTEN__
		if (ImGui::MenuItem("WebGL 2 (Real-Time)", nullptr, !pt))
		{
			chooseRenderer(false);
		}
		if (m_host->supportsPathTracer())
		{
			if (ImGui::MenuItem("WebGPU Path Tracer", "P", pt))
			{
				chooseRenderer(true);
			}
		}
#else
		if (ImGui::MenuItem("OpenGL 3 (Real-Time)", nullptr, !pt))
		{
			chooseRenderer(false);
		}
		if (m_host->supportsPathTracer())
		{
			if (ImGui::MenuItem("CUDA / Metal Path Tracer", "P", pt))
			{
				chooseRenderer(true);
			}
		}
#endif
		ImGui::EndMenu();
	}

	if (ImGui::BeginMenu("Plugins"))
	{
		if (m_plugins.empty())
		{
			ImGui::TextDisabled("No external plugins loaded");
			ImGui::TextDisabled("(Use --compare for Newton STEEL / MuJoCo-Warp)");
		}
		else
		{
			for (auto& p : m_plugins)
			{
				bool en = p->enabled();
				if (ImGui::MenuItem(p->name(), nullptr, &en)) p->setEnabled(en);
				if (p->description() && p->description()[0]) drawTooltip(p->description());
			}
		}
		ImGui::EndMenu();
	}

	if (ImGui::BeginMenu("Help"))
	{
		ImGui::TextDisabled("Camera: Left-drag Look (Fly) / Orbit | Middle Pan | Wheel Zoom | Right Grab");
		ImGui::TextDisabled("Fly:    WASD + Q/E Inertial Fly (Shift boost) | F Toggle Fly / Orbit");
		ImGui::TextDisabled("Sim:    Space Pause | . Step | R Reset | [ / ] Prev/Next Example");
		ImGui::TextDisabled("UI:     Tab Hide/Show | L Left | I Inspector | M Dark/Light | G Grid | V VSync");
		ImGui::TextDisabled("Scale:  + / - Step UI Scale | 0 Reset | 1 / 2 / 3 / 4 Direct Scale | P Path Tracer | T Auto Upscale");
		ImGui::EndMenu();
	}

	// Right-aligned live brand + scene + telemetry strip + quick VSync & panel toggles inside the Studio top bar
	const float fps = m_avgFrameMs > 0.f ? 1000.f / m_avgFrameMs : 0.f;
	const char* exName = (m_currentIndex >= 0 && m_currentIndex < int(m_entries.size()))
							 ? m_entries[m_currentIndex].name.c_str()
							 : "";
	const char* brandLabel = "Metamorphysics";
	char titlePart[128];
	if (exName[0])
		std::snprintf(titlePart, sizeof(titlePart), " | %s", exName);
	else
		titlePart[0] = '\0';
	char statsPart[96];
	std::snprintf(statsPart, sizeof(statsPart), "  |  %.0f FPS  |  sim %.2f ms  |  t=%.2fs", fps, m_ctx.lastStepMs,
				  m_ctx.simTime);
	const float brandW = ImGui::CalcTextSize(brandLabel).x;
	const float titleW = ImGui::CalcTextSize(titlePart).x;
	const float statsW = ImGui::CalcTextSize(statsPart).x;
#ifndef __EMSCRIPTEN__
	const bool vsTop = m_host->vsync();
	const char* vsLabel = vsTop ? "VSync: ON##top" : "VSync: OFF##top";
	const float vsW = ImGui::CalcTextSize("VSync: OFF").x + 18.f;
#else
	const float vsW = 0.f;
#endif
	const bool flyTop = m_host->mouseLook();
	const char* flyLabel = flyTop ? "Cam: Fly##top" : "Cam: Orbit##top";
	const float flyW = ImGui::CalcTextSize("Cam: Orbit").x + 18.f;
	char recBtnBuf[40];
	if (m_recording)
		std::snprintf(recBtnBuf, sizeof(recBtnBuf), "Stop Rec (%d)##top", std::max(0, m_ctx.stepCount - m_recStartStep));
	else
		std::snprintf(recBtnBuf, sizeof(recBtnBuf), "Rec##top");
	const float recW = ImGui::CalcTextSize(m_recording ? "Stop Rec (9999)" : "Rec").x + 18.f;
	const bool showReplayBtn = m_replaying || !m_lastRecPath.empty();
	const char* replayLabel = m_replaying ? "Stop Rep##top" : "Replay##top";
	const float replayW = showReplayBtn ? (ImGui::CalcTextSize("Stop Rep").x + 22.f) : 0.f;
	const float btnsW = recW + replayW + flyW + vsW + ImGui::CalcTextSize("L").x + ImGui::CalcTextSize("R").x +
						ImGui::CalcTextSize("Hide").x + 70.f;
	const float fullBadgeW = brandW + titleW + statsW;
	const float compactBadgeW = brandW + titleW;
	const float avail = ImGui::GetContentRegionAvail().x;
	const ImVec4 brandAccent = (m_theme == 1) ? ImVec4(0.12f, 0.38f, 0.78f, 1.f) : ImVec4(0.52f, 0.80f, 1.00f, 1.f);
	if (avail > fullBadgeW + btnsW + 18.f)
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - (fullBadgeW + btnsW + 18.f));
		ImGui::TextColored(brandAccent, "%s", brandLabel);
		ImGui::SameLine(0.f, 0.f);
		if (titlePart[0])
		{
			ImGui::TextUnformatted(titlePart);
			ImGui::SameLine(0.f, 0.f);
		}
		ImGui::TextDisabled("%s", statsPart);
		ImGui::SameLine(0.f, 10.f);
	}
	else if (avail > compactBadgeW + btnsW + 18.f)
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - (compactBadgeW + btnsW + 18.f));
		ImGui::TextColored(brandAccent, "%s", brandLabel);
		ImGui::SameLine(0.f, 0.f);
		if (titlePart[0]) ImGui::TextUnformatted(titlePart);
		ImGui::SameLine(0.f, 10.f);
	}
	else if (avail > brandW + btnsW + 18.f)
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - (brandW + btnsW + 18.f));
		ImGui::TextColored(brandAccent, "%s", brandLabel);
		ImGui::SameLine(0.f, 10.f);
	}
	else if (avail > btnsW)
	{
		ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - btnsW);
	}
	if (m_recording)
	{
		ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.14f, 0.14f, 0.95f));
		ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.22f, 0.22f, 1.00f));
		ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.00f, 0.96f, 0.96f, 1.00f));
	}
	if (ImGui::SmallButton(recBtnBuf))
	{
		if (m_recording)
			stopRecording();
		else
			startRecording();
	}
	if (m_recording) ImGui::PopStyleColor(3);
	drawTooltip(m_recording
					? ("Stop recording deterministic repro trace (" + m_recPath + ")")
					: (m_recFeedback.empty()
						   ? "Record deterministic repro trace (.b4rec): resets scene & captures all picks/drags/keys"
						   : m_recFeedback));
	ImGui::SameLine(0.f, 5.f);
	if (showReplayBtn)
	{
		if (m_replaying)
		{
			ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.50f, 0.12f, 0.95f));
			ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.60f, 0.18f, 1.00f));
			ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.00f, 0.98f, 0.94f, 1.00f));
		}
		if (ImGui::SmallButton(replayLabel))
		{
			if (m_replaying)
				stopReplay();
			else
				startReplay(m_lastRecPath);
		}
		if (m_replaying) ImGui::PopStyleColor(3);
		drawTooltip("Replay deterministic repro trace: " + m_lastRecPath);
		ImGui::SameLine(0.f, 5.f);
	}
	if (flyTop)
	{
		ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.72f, 0.90f));
		ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.54f, 0.86f, 1.00f));
		ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.96f, 0.98f, 1.00f, 1.00f));
	}
	if (ImGui::SmallButton(flyLabel))
	{
		m_flyUserOverride = true;
		m_host->setMouseLook(!flyTop);
	}
	if (flyTop) ImGui::PopStyleColor(3);
	drawTooltip("Toggle Camera Mode (F): Fly (WASD + Mouse Look) vs Orbit (Left-drag Orbit)");
	ImGui::SameLine(0.f, 5.f);
#ifndef __EMSCRIPTEN__
	if (vsTop)
	{
		ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.52f, 0.32f, 0.90f));
		ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.62f, 0.38f, 1.00f));
		ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.96f, 0.98f, 0.97f, 1.00f));
	}
	if (ImGui::SmallButton(vsLabel))
	{
		m_vsyncUserOverride = true;
		m_host->setVsync(!vsTop);
	}
	if (vsTop) ImGui::PopStyleColor(3);
	drawTooltip("Toggle VSync (V) — ON caps frame rate to display refresh for smooth real-time playback");
	ImGui::SameLine(0.f, 6.f);
#endif
	if (ImGui::SmallButton(m_showLeftPanel ? "L##tog_l" : "+L##tog_l")) m_showLeftPanel = !m_showLeftPanel;
	drawTooltip("Toggle Left Explorer Panel");
	ImGui::SameLine(0.f, 4.f);
	if (ImGui::SmallButton(m_showRightPanel ? "R##tog_r" : "+R##tog_r")) m_showRightPanel = !m_showRightPanel;
	drawTooltip("Toggle Right Inspector Panel");
	ImGui::SameLine(0.f, 4.f);
	if (ImGui::SmallButton("Hide")) m_showUI = false;
	drawTooltip("Hide all UI into floating minimal pill (Tab)");

	ImGui::EndMainMenuBar();
}

void ExampleBrowser::drawExampleTreeContent(bool closeOnSelect)
{
	// Build a hierarchical folder tree by splitting category on '/' while preserving registration order.
	struct TreeNode
	{
		std::string name;
		std::vector<std::string> childOrder;
		std::map<std::string, TreeNode> children;
		std::vector<int> items;
	};
	TreeNode root;
	const std::string filter(m_searchBuf);
	for (int i = 0; i < int(m_entries.size()); ++i)
	{
		const auto& e = m_entries[i];
		if (!filter.empty() && !containsCaseInsensitive(e.category + " " + e.name + " " + e.description, filter))
			continue;
		TreeNode* node = &root;
		size_t start = 0;
		while (start < e.category.size())
		{
			const size_t slash = e.category.find('/', start);
			std::string part =
				(slash == std::string::npos) ? e.category.substr(start) : e.category.substr(start, slash - start);
			while (!part.empty() && part.front() == ' ') part.erase(part.begin());
			while (!part.empty() && part.back() == ' ') part.pop_back();
			if (!part.empty())
			{
				if (node->children.find(part) == node->children.end())
				{
					node->childOrder.push_back(part);
					node->children[part].name = part;
				}
				node = &node->children[part];
			}
			if (slash == std::string::npos) break;
			start = slash + 1;
		}
		node->items.push_back(i);
	}

	std::function<void(const TreeNode&, int)> drawNode = [&](const TreeNode& node, int depth) {
		for (const auto& cname : node.childOrder)
		{
			const TreeNode& child = node.children.at(cname);
			if (!filter.empty()) ImGui::SetNextItemOpen(true, ImGuiCond_Always);
			ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth;
			if (depth == 0 || !filter.empty()) flags |= ImGuiTreeNodeFlags_DefaultOpen;
			const bool open = ImGui::TreeNodeEx(child.name.c_str(), flags);
			if (open)
			{
				drawNode(child, depth + 1);
				ImGui::TreePop();
			}
		}
		for (int idx : node.items)
		{
			const bool selected = (idx == m_currentIndex);
			if (ImGui::Selectable(m_entries[idx].name.c_str(), selected))
			{
				selectExample(idx);
				if (closeOnSelect) m_showUI = false;
			}
			if (!m_entries[idx].description.empty()) drawTooltip(m_entries[idx].description);
		}
	};
	drawNode(root, 0);
}

void ExampleBrowser::drawSolverControlsContent()
{
	ImGui::PushItemWidth(-ImGui::GetFontSize() * 6.5f);
	ImGui::SliderInt("Substeps", &m_solver.substeps, 1, 16);
	ImGui::SliderInt("Push iters", &m_solver.pushIterations, 1, 8);
	ImGui::SliderInt("Relax iters", &m_solver.relaxIterations, 0, 8);
#if defined(__EMSCRIPTEN__)
	const char* bps[] = {"SAP", "DBVH (CPU)"};
	int bpIdx = (m_solver.broadphase == 0) ? 0 : 1;
	if (ImGui::Combo("Broadphase", &bpIdx, bps, 2))
	{
		m_solver.broadphase = (bpIdx == 0) ? 0 : 2;
		restartExample();
	}
#elif defined(B4_CPU)
	const char* bps[] = {"SAP", "LBVH", "DBVH (CPU)"};
	if (ImGui::Combo("Broadphase", &m_solver.broadphase, bps, 3)) restartExample();
#else
	const char* bps[] = {"SAP", "LBVH"};
	if (ImGui::Combo("Broadphase", &m_solver.broadphase, bps, 2)) restartExample();
#endif
	ImGui::Checkbox("Nesterov", &m_solver.nesterov);
	ImGui::SameLine();
	ImGui::TextDisabled("| %.2gx", m_solver.timeScale);
	ImGui::SliderFloat("Gravity", &m_solver.gravity, 0.f, 25.f, "%.2f");
	ImGui::PopItemWidth();
}

void ExampleBrowser::drawLeftDockedPanel(float topY)
{
	const ImVec2 disp = ImGui::GetIO().DisplaySize;
	const float panelH = std::max(160.f, disp.y - topY);
	m_leftPanelWidth = std::clamp(m_leftPanelWidth, 210.f, std::max(260.f, disp.x * 0.42f));

	ImGui::SetNextWindowPos(ImVec2(0.f, topY), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(m_leftPanelWidth, panelH), ImGuiCond_Always);

	const ImGuiWindowFlags flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
								   ImGuiWindowFlags_NoTitleBar;
	if (!ImGui::Begin("##b4_left_dock", nullptr, flags))
	{
		ImGui::End();
		return;
	}

	// Compact Studio transport strip
	const float btnW = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 4.f) / 5.f;
	if (ImGui::Button("Prev", ImVec2(btnW, 0.f))) prevExample();
	drawTooltip("Previous example ( [ )");
	ImGui::SameLine();
	if (ImGui::Button("Next", ImVec2(btnW, 0.f))) nextExample();
	drawTooltip("Next example ( ] )");
	ImGui::SameLine();
	if (ImGui::Button(m_paused ? "Play" : "Pause", ImVec2(btnW, 0.f))) m_paused = !m_paused;
	drawTooltip("Play / Pause (Space)");
	ImGui::SameLine();
	if (ImGui::Button("Step", ImVec2(btnW, 0.f)))
	{
		m_paused = true;
		m_singleSteps++;
	}
	drawTooltip("Single step ( . )");
	ImGui::SameLine();
	if (ImGui::Button("Reset", ImVec2(btnW, 0.f))) restartExample();
	drawTooltip("Restart current example ( R )");

	ImGui::Spacing();
	if (ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O, false)) m_focusSearch = true;
	if (m_focusSearch)
	{
		ImGui::SetKeyboardFocusHere();
		m_focusSearch = false;
	}
	ImGui::SetNextItemWidth(-1.f);
	ImGui::InputTextWithHint("##search", "Filter examples... (Ctrl+O)", m_searchBuf, sizeof(m_searchBuf));
	ImGui::Separator();

	const float solverReserve = ImGui::GetFrameHeightWithSpacing() * 8.2f;
	ImGui::BeginChild("##example_list", ImVec2(0.f, -solverReserve), false);
	drawExampleTreeContent(false);
	ImGui::EndChild();

	ImGui::Separator();
	if (ImGui::CollapsingHeader("Physics & Solver", ImGuiTreeNodeFlags_DefaultOpen)) drawSolverControlsContent();

	ImGui::End();

	// Invisible draggable splitter on the right edge of the docked left panel
	ImGui::SetNextWindowPos(ImVec2(m_leftPanelWidth - 3.f, topY), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(6.f, panelH), ImGuiCond_Always);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
	ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
	ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0, 0, 0, 0));
	if (ImGui::Begin("##b4_left_split", nullptr,
					 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
						 ImGuiWindowFlags_NoBringToFrontOnFocus))
	{
		ImGui::InvisibleButton("##lsplit_btn", ImVec2(6.f, panelH));
		if (ImGui::IsItemHovered() || ImGui::IsItemActive()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
		if (ImGui::IsItemActive()) m_leftPanelWidth += ImGui::GetIO().MouseDelta.x;
	}
	ImGui::End();
	ImGui::PopStyleColor(2);
	ImGui::PopStyleVar();
}

void ExampleBrowser::drawInspectorContent(bool compact)
{
	// Telemetry header + always-visible VSync toggle + sparkline
	const float fps = m_avgFrameMs > 0.f ? 1000.f / m_avgFrameMs : 0.f;
	ImGui::Text("%.1f FPS (%.2f ms)  |  sim %.2f ms", fps, m_avgFrameMs, m_ctx.lastStepMs);
#ifndef __EMSCRIPTEN__
	if (!compact)
	{
		bool vs = m_host->vsync();
		const float cbW = ImGui::CalcTextSize("VSync").x + ImGui::GetFrameHeight() + 10.f;
		const float rightX = ImGui::GetWindowContentRegionMax().x - cbW;
		if (rightX > ImGui::GetCursorPosX())
		{
			ImGui::SameLine(rightX);
		}
		if (ImGui::Checkbox("VSync##hdr", &vs))
		{
			m_vsyncUserOverride = true;
			m_host->setVsync(vs);
		}
		drawTooltip("Toggle VSync (V)");
	}
#endif
	if (m_ctx.bodyCount > 0 || m_ctx.contactCount > 0)
		ImGui::TextDisabled("Bodies: %d  |  Contacts: %d  |  t = %.2f s", m_ctx.bodyCount, m_ctx.contactCount,
							m_ctx.simTime);
	else
		ImGui::TextDisabled("Step: %d  |  t = %.2f s", m_ctx.stepCount, m_ctx.simTime);

	if (!m_ctx.statusText.empty())
	{
		const ImVec4 accent = (m_theme == 1) ? ImVec4(0.12f, 0.38f, 0.78f, 1.f) : ImVec4(0.54f, 0.82f, 1.0f, 1.f);
		ImGui::TextColored(accent, "%s", m_ctx.statusText.c_str());
	}

	float maxMs = 16.f;
	for (float v : m_stepMs) maxMs = std::max(maxMs, v * 1.35f);
	char overlay[48];
	std::snprintf(overlay, sizeof(overlay), "step %.2f ms", m_ctx.lastStepMs);
	ImGui::PlotLines("##step_hist", m_stepMs, 180, m_histIdx, overlay, 0.f, maxMs, ImVec2(-1.f, compact ? 34.f : 46.f));

	ImGui::Spacing();
#ifdef __EMSCRIPTEN__
	if (!compact)
	{
		drawWebBackendControls(false);
		ImGui::Spacing();
	}
#endif

	// 1. Example Parameters section
	if (ImGui::CollapsingHeader("Example", ImGuiTreeNodeFlags_DefaultOpen))
	{
		if (m_currentIndex >= 0 && m_currentIndex < int(m_entries.size()) && !m_entries[m_currentIndex].description.empty())
		{
			ImGui::TextWrapped("%s", m_entries[m_currentIndex].description.c_str());
			ImGui::Spacing();
		}

		ImGui::PushItemWidth(-ImGui::GetFontSize() * (compact ? 7.5f : 9.0f));
		bool needRestart = false;
		for (auto& p : m_params.items())
		{
			p.changed = false;
			switch (p.type)
			{
				case Param::Type::Float:
					if (ImGui::SliderFloat(p.name.c_str(), &p.floatVal, p.floatMin, p.floatMax, "%.3g"))
					{
						p.changed = true;
						if (m_recording)
						{
							RecEvent ev;
							ev.step = m_ctx.stepCount;
							ev.kind = RecEvent::Kind::ParamFloat;
							ev.fval = p.floatVal;
							ev.name = p.name;
							recordEvent(ev);
						}
					}
					if (p.triggersRestart && ImGui::IsItemDeactivatedAfterEdit()) needRestart = true;
					break;
				case Param::Type::Int:
					if (ImGui::SliderInt(p.name.c_str(), &p.intVal, p.intMin, p.intMax))
					{
						p.changed = true;
						if (m_recording)
						{
							RecEvent ev;
							ev.step = m_ctx.stepCount;
							ev.kind = RecEvent::Kind::ParamInt;
							ev.ival = p.intVal;
							ev.name = p.name;
							recordEvent(ev);
						}
					}
					if (p.triggersRestart && ImGui::IsItemDeactivatedAfterEdit()) needRestart = true;
					break;
				case Param::Type::Bool:
					if (ImGui::Checkbox(p.name.c_str(), &p.boolVal))
					{
						p.changed = true;
						if (m_recording)
						{
							RecEvent ev;
							ev.step = m_ctx.stepCount;
							ev.kind = RecEvent::Kind::ParamBool;
							ev.bval = p.boolVal;
							ev.name = p.name;
							recordEvent(ev);
						}
						if (p.triggersRestart) needRestart = true;
					}
					break;
				case Param::Type::Combo:
				{
					const char* preview =
						(p.intVal >= 0 && p.intVal < int(p.items.size())) ? p.items[p.intVal].c_str() : "";
					if (ImGui::BeginCombo(p.name.c_str(), preview))
					{
						for (int k = 0; k < int(p.items.size()); ++k)
						{
							if (ImGui::Selectable(p.items[k].c_str(), k == p.intVal))
							{
								if (p.intVal != k)
								{
									p.intVal = k;
									p.changed = true;
									if (m_recording)
									{
										RecEvent ev;
										ev.step = m_ctx.stepCount;
										ev.kind = RecEvent::Kind::ParamInt;
										ev.ival = p.intVal;
										ev.name = p.name;
										recordEvent(ev);
									}
									if (p.triggersRestart) needRestart = true;
								}
							}
						}
						ImGui::EndCombo();
					}
					break;
				}
				case Param::Type::Button:
					if (ImGui::Button(p.name.c_str(), ImVec2(-1.f, 0.f)))
					{
						p.clicked = true;
						if (m_recording)
						{
							RecEvent ev;
							ev.step = m_ctx.stepCount;
							ev.kind = RecEvent::Kind::Button;
							ev.name = p.name;
							recordEvent(ev);
						}
					}
					break;
				case Param::Type::Separator:
					ImGui::Separator();
					break;
			}
			drawTooltip(p.tooltip);
		}
		if (needRestart)
		{
			m_checkOnStart = true;  // (another scene, perhaps much larger)
			restartExample();
		}
		ImGui::PopItemWidth();

		if (m_example) m_example->drawGui(m_ctx);
	}

	// 2. Renderer & View section
	const ImGuiTreeNodeFlags renderFlags =
		(!compact && m_host->supportsPathTracer() && m_host->pathTracerEnabled()) ? ImGuiTreeNodeFlags_DefaultOpen : 0;
	if (ImGui::CollapsingHeader("Renderer & View", renderFlags))
	{
		ImGui::PushItemWidth(-ImGui::GetFontSize() * 7.5f);
		if (m_host->supportsPathTracer())
		{
			int rendIdx = m_host->pathTracerEnabled() ? 1 : 0;
#if defined(__EMSCRIPTEN__)
			const char* rends[] = {"WebGL 2", "WebGPU Path Tracer"};
#elif defined(__APPLE__)
			const char* rends[] = {"OpenGL 3", "Metal Path Tracer"};
#else
			const char* rends[] = {"OpenGL 3", "CUDA Path Tracer"};
#endif
			if (ImGui::Combo("Renderer", &rendIdx, rends, 2))
			{
				chooseRenderer(rendIdx == 1);
			}
			if (!m_checkResult.empty()) ImGui::TextDisabled("%s", m_checkResult.c_str());
			if (rendIdx == 1) m_host->drawPathTracerSettingsGui();
		}
		const char* skies[] = {"Studio Sky Blue", "Light Studio", "Dark Slate"};
		if (ImGui::Combo("Sky", &m_skyPreset, skies, 3)) applySkyPreset();
		const char* themes[] = {"Studio Dark", "Studio Light"};
		ImGui::Combo("UI Theme", &m_theme, themes, 2);
		ImGui::SliderFloat("UI Scale", &m_fontScale, 0.75f, 4.0f, "%.2fx");
		ImGui::Checkbox("Grid", &m_solver.showGrid);
		ImGui::SameLine();
		ImGui::Checkbox("Debug lines", &m_solver.showDebugLines);
		if (compact)
		{
			bool fly = m_host->mouseLook();
			if (ImGui::Checkbox("Fly camera (uncheck for Orbit)", &fly))
			{
				m_flyUserOverride = true;
				m_host->setMouseLook(fly);
			}
		}
#ifndef __EMSCRIPTEN__
		bool vs = m_host->vsync();
		ImGui::SameLine();
		if (ImGui::Checkbox("VSync", &vs))
		{
			m_vsyncUserOverride = true;
			m_host->setVsync(vs);
		}
		ImGui::TextDisabled("Sync: %s", m_host->scene().hasCudaGlInterop() ? "CUDA-GL zero-copy" : "CPU readback");
		if (const int capacity = m_host->scene().instanceCapacity())
		{
			int wanted = capacity;
			if (ImGui::InputInt("Max Instances", &wanted, 65536, 1 << 20, ImGuiInputTextFlags_EnterReturnsTrue) &&
				wanted > capacity)
				m_host->scene().reserveInstances(wanted);
			drawTooltip("Room for instances (64 bytes each). It grows by itself when a scene needs more.");
			ImGui::TextDisabled("Instances: %d", m_host->scene().instanceCount());
		}
#endif
		ImGui::PopItemWidth();
	}

	// 3. Plugins section (shown whenever plugins are registered)
	if (!m_plugins.empty() && ImGui::CollapsingHeader("Plugins", ImGuiTreeNodeFlags_DefaultOpen))
	{
		for (auto& p : m_plugins)
		{
			bool en = p->enabled();
			if (ImGui::Checkbox(p->name(), &en)) p->setEnabled(en);
			if (p->description() && p->description()[0]) drawTooltip(p->description());
			if (en)
			{
				const char* st = p->statusText();
				if (st && st[0])
				{
					ImGui::Indent(14.f);
					ImGui::TextWrapped("%s", st);
					ImGui::Unindent(14.f);
				}
				p->drawInspector(m_ctx);
			}
		}
	}

	// 4. Help section (collapsed by default)
	if (ImGui::CollapsingHeader("Controls & Help"))
	{
		if (compact)
		{
			ImGui::BulletText("1-finger drag: Orbit camera");
			ImGui::BulletText("2-finger pinch / drag: Zoom & Pan");
			ImGui::BulletText("Tap outside panel: Hide menu");
		}
		else
		{
			ImGui::BulletText("Left-drag: Mouse Look (Fly) / Orbit | Middle: Pan");
			ImGui::BulletText("WASD + Q/E: Inertial Fly (Shift boost) | F: Fly/Orbit");
			ImGui::BulletText("Scroll: Zoom  |  Right-drag: Grab body");
			ImGui::BulletText("Space / . / R: Pause / Step / Reset");
			ImGui::BulletText("[ / ] / P / T: Prev/Next / Path Tracer / Auto Upscale");
			ImGui::BulletText("Tab / L / I / M / G / V: Hide / Left / Right / Theme / Grid / VSync");
			ImGui::BulletText("+ / - / 0 / 1-4: UI Scale (1x..4x)");
		}
		if (m_example && m_example->helpText() && m_example->helpText()[0])
		{
			ImGui::Separator();
			ImGui::TextWrapped("%s", m_example->helpText());
		}
	}
}

void ExampleBrowser::drawRightDockedPanel(float topY)
{
	const ImVec2 disp = ImGui::GetIO().DisplaySize;
	const float panelH = std::max(160.f, disp.y - topY);
	m_rightPanelWidth = std::clamp(m_rightPanelWidth, 250.f, std::max(300.f, disp.x * 0.44f));

	ImGui::SetNextWindowPos(ImVec2(disp.x - m_rightPanelWidth, topY), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(m_rightPanelWidth, panelH), ImGuiCond_Always);

	const ImGuiWindowFlags flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
								   ImGuiWindowFlags_NoTitleBar;
	if (!ImGui::Begin("##b4_right_dock", nullptr, flags))
	{
		ImGui::End();
		return;
	}

	drawInspectorContent(false);

	ImGui::End();

	// Invisible draggable splitter on the left edge of the docked right panel
	ImGui::SetNextWindowPos(ImVec2(disp.x - m_rightPanelWidth - 3.f, topY), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(6.f, panelH), ImGuiCond_Always);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
	ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
	ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0, 0, 0, 0));
	if (ImGui::Begin("##b4_right_split", nullptr,
					 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
						 ImGuiWindowFlags_NoBringToFrontOnFocus))
	{
		ImGui::InvisibleButton("##rsplit_btn", ImVec2(6.f, panelH));
		if (ImGui::IsItemHovered() || ImGui::IsItemActive()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
		if (ImGui::IsItemActive()) m_rightPanelWidth -= ImGui::GetIO().MouseDelta.x;
	}
	ImGui::End();
	ImGui::PopStyleColor(2);
	ImGui::PopStyleVar();
}

void ExampleBrowser::drawMinimalHud()
{
	// Sleek floating pill HUD (inspired by metamorphysics.ai/microduck): works seamlessly on desktop & mobile/touch.
	if (m_fullView)  // (a game has its score up there)
		ImGui::SetNextWindowPos(ImVec2(14.f, ImGui::GetIO().DisplaySize.y - 14.f), ImGuiCond_Always, ImVec2(0.f, 1.f));
	else
		ImGui::SetNextWindowPos(ImVec2(14.f, 14.f), ImGuiCond_Always);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 18.f);
	ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 12.f);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.f, 6.f));
	ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.08f, 0.10f, 0.14f, 0.68f));
	ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.92f, 0.94f, 0.97f, 1.00f));
	ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(1.f, 1.f, 1.f, 0.10f));
	ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(1.f, 1.f, 1.f, 0.22f));
	ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(1.f, 1.f, 1.f, 0.16f));

	if (ImGui::Begin("##b4_min_hud", nullptr,
					 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
						 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing))
	{
		if (ImGui::SmallButton("UI")) m_showUI = true;
		drawTooltip("Show Studio panels (Tab)");
		ImGui::SameLine();
		if (ImGui::SmallButton("<")) prevExample();
		ImGui::SameLine(0.f, 3.f);
		if (ImGui::SmallButton(">")) nextExample();
		if (m_fullView)  // (no more: it would cover what the game writes)
		{
			ImGui::SameLine(0.f, 8.f);
			ImGui::TextColored(ImVec4(0.54f, 0.82f, 1.0f, 1.0f), "Metamorphysics");
			ImGui::SameLine(0.f, 6.f);
			ImGui::Text("%.0f FPS", m_avgFrameMs > 0.f ? 1000.f / m_avgFrameMs : 0.f);
			ImGui::End();
			ImGui::PopStyleColor(5);
			ImGui::PopStyleVar(3);
			return;
		}
		ImGui::SameLine();
		if (ImGui::SmallButton(m_paused ? "Play" : "Pause")) m_paused = !m_paused;
		ImGui::SameLine(0.f, 3.f);
		if (ImGui::SmallButton("Reset")) restartExample();
		ImGui::SameLine(0.f, 4.f);
		{
			const bool fly = m_host->mouseLook();
			if (fly) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.72f, 0.85f));
			if (ImGui::SmallButton(fly ? "Fly" : "Orbit"))
			{
				m_flyUserOverride = true;
				m_host->setMouseLook(!fly);
			}
			if (fly) ImGui::PopStyleColor();
			drawTooltip("Toggle Fly (WASD + Mouse Look) / Orbit (F)");
		}
#ifndef __EMSCRIPTEN__
		ImGui::SameLine(0.f, 4.f);
		{
			const bool vs = m_host->vsync();
			if (vs) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.56f, 0.34f, 0.85f));
			if (ImGui::SmallButton(vs ? "VSync:ON" : "VSync:OFF"))
			{
				m_vsyncUserOverride = true;
				m_host->setVsync(!vs);
			}
			if (vs) ImGui::PopStyleColor();
			drawTooltip("Toggle VSync (V)");
		}
#endif
		ImGui::SameLine(0.f, 8.f);
		const char* name = (m_currentIndex >= 0 && m_currentIndex < int(m_entries.size()))
							   ? m_entries[m_currentIndex].name.c_str()
							   : "";
		ImGui::TextColored(ImVec4(0.54f, 0.82f, 1.0f, 1.0f), "Metamorphysics");
		if (name[0])
		{
			ImGui::SameLine(0.f, 0.f);
			ImGui::Text(" | %s", name);
		}
		ImGui::SameLine(0.f, 8.f);
		ImGui::TextColored(ImVec4(0.68f, 0.72f, 0.78f, 1.0f), "%.0f FPS",
						   m_avgFrameMs > 0.f ? 1000.f / m_avgFrameMs : 0.f);
	}
	ImGui::End();
	ImGui::PopStyleColor(5);
	ImGui::PopStyleVar(3);
}

bool ExampleBrowser::isMobileLayout() const
{
	if (m_mobileLayout) return true;
#ifdef __EMSCRIPTEN__
	const ImVec2 disp = ImGui::GetIO().DisplaySize;
	return disp.x > 0.f && disp.x < 900.f;
#else
	return false;
#endif
}

void ExampleBrowser::drawWebBackendControls(bool compact)
{
#ifdef __EMSCRIPTEN__
	const bool isWuji = (std::strcmp(currentExampleName(), "Wuji Hand 2") == 0);
	const bool gpuPhysSupported =
		EM_ASM_INT({ return (window.B4WujiGPU && window.B4WujiGPU.isSupported()) ? 1 : 0; }) != 0;
	const bool gpuPhysEnabled =
		EM_ASM_INT({ return (window.B4WujiGPU && window.B4WujiGPU.isEnabled()) ? 1 : 0; }) != 0;
	const bool gpuPhysCompiling =
		EM_ASM_INT({ return (window.B4WujiGPU && window.B4WujiGPU.isCompiling()) ? 1 : 0; }) != 0;
	const int gpuHands = EM_ASM_INT({ return window.B4WujiGPU ? window.B4WujiGPU.numHands() : 16; });

	const bool ptSupported = m_host && m_host->supportsPathTracer();
	const bool ptEnabled = ptSupported && m_host->pathTracerEnabled();
	const bool ptCompiling = EM_ASM_INT({ return (window.B4PT && window.B4PT.isCompiling()) ? 1 : 0; }) != 0;

	const ImVec4 activeBg = (m_theme == 1) ? ImVec4(0.16f, 0.44f, 0.84f, 1.0f) : ImVec4(0.88f, 0.90f, 0.94f, 1.0f);
	const ImVec4 activeBgHov = (m_theme == 1) ? ImVec4(0.20f, 0.50f, 0.90f, 1.0f) : ImVec4(0.95f, 0.97f, 1.0f, 1.0f);
	const ImVec4 activeTxt = (m_theme == 1) ? ImVec4(1.0f, 1.0f, 1.0f, 1.0f) : ImVec4(0.06f, 0.08f, 0.12f, 1.0f);

	auto segButton = [&](const char* label, bool active, bool disabled, float w, const char* tip) -> bool {
		if (disabled) ImGui::BeginDisabled(true);
		if (active)
		{
			ImGui::PushStyleColor(ImGuiCol_Button, activeBg);
			ImGui::PushStyleColor(ImGuiCol_ButtonHovered, activeBgHov);
			ImGui::PushStyleColor(ImGuiCol_ButtonActive, activeBg);
			ImGui::PushStyleColor(ImGuiCol_Text, activeTxt);
		}
		const bool clicked = ImGui::Button(label, ImVec2(w, 0.f));
		if (active) ImGui::PopStyleColor(4);
		if (disabled) ImGui::EndDisabled();
		if (tip && tip[0]) drawTooltip(tip);
		return clicked;
	};

	const float labelW = ImGui::CalcTextSize("Rendering").x + (compact ? 14.f : 12.f);
	const float availW = std::max(120.f, ImGui::GetContentRegionAvail().x - labelW);
	const float gap = ImGui::GetStyle().ItemSpacing.x;

	// Row 1: Physics (CPU vs WebGPU)
	ImGui::AlignTextToFramePadding();
	ImGui::TextDisabled("Physics");
	ImGui::SameLine(labelW);
	const float physW = (availW - gap) * 0.5f;
	const bool physGpuActive = isWuji && gpuPhysEnabled && gpuPhysSupported;
	if (segButton("CPU##phys_cpu", !physGpuActive, false, physW, "Bullet 4 / TDS CPU engine in WebAssembly"))
	{
		EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.setEnabled(0); });
	}
	ImGui::SameLine();
	const bool gpuPhysDisabled = !gpuPhysSupported || !isWuji;
	const char* gpuPhysTip = !gpuPhysSupported
								 ? "Requires WebGPU with >= 9 storage buffers per shader stage"
								 : (isWuji ? "Wuji Hand 2 CUDA kernels ported to WebGPU (1-64 parallel hands)"
										   : "WebGPU physics is available on Wuji Hand 2");
	if (segButton(gpuPhysCompiling ? "WebGPU...##phys_gpu" : "WebGPU##phys_gpu", physGpuActive, gpuPhysDisabled, physW,
				  gpuPhysTip))
	{
		EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.setEnabled(1); });
	}

	// Row 2: Hands count (shown when WebGPU physics is active on Wuji Hand 2)
	if (physGpuActive)
	{
		ImGui::AlignTextToFramePadding();
		ImGui::TextDisabled("Hands");
		ImGui::SameLine(labelW);
		static constexpr int kHands[4] = {1, 4, 16, 64};
		const float hw = (availW - gap * 3.f) * 0.25f;
		for (int i = 0; i < 4; ++i)
		{
			if (i > 0) ImGui::SameLine();
			char lbl[24];
			std::snprintf(lbl, sizeof(lbl), "%d##wgpu_h%d", kHands[i], kHands[i]);
			if (segButton(lbl, gpuHands == kHands[i], false, hw, "Number of parallel Wuji Hand 2 worlds on WebGPU"))
			{
				EM_ASM({ if (window.B4WujiGPU) window.B4WujiGPU.setHands($0); }, kHands[i]);
			}
		}
	}

	// Row 3: Rendering (WebGL2 vs WebGPU Path Tracer — independent of Physics, works on all examples!)
	ImGui::AlignTextToFramePadding();
	ImGui::TextDisabled("Rendering");
	ImGui::SameLine(labelW);
	const float minGlW = ImGui::CalcTextSize("WebGL2").x + ImGui::GetStyle().FramePadding.x * 2.f + 8.f;
	const float glW = std::min(availW * 0.42f, std::max(minGlW, availW * 0.34f));
	const float ptW = std::max(60.f, availW - glW - gap);
	if (segButton("WebGL2##ren_gl", !ptEnabled, false, glW, "Real-time WebGL2 rasterizer"))
	{
		chooseRenderer(false);
	}
	ImGui::SameLine();
	const bool fitsFullPt = (ImGui::CalcTextSize("WebGPU (Path Tracer)").x + ImGui::GetStyle().FramePadding.x * 2.f + 4.f) <= ptW;
	const char* ptLabel = ptCompiling ? "Path Tracer...##ren_pt"
									  : (fitsFullPt ? "WebGPU (Path Tracer)##ren_pt" : "WebGPU Path Tracer##ren_pt");
	if (!ptCompiling && !fitsFullPt &&
		(ImGui::CalcTextSize("WebGPU Path Tracer").x + ImGui::GetStyle().FramePadding.x * 2.f + 4.f) > ptW)
	{
		ptLabel = "Path Tracer##ren_pt";
	}
	const char* ptTip = ptSupported ? "Real-time WebGPU TinyPathTracer (SVGF + TAAU + SHARC GI)"
									: "Requires hardware WebGPU (Chrome/Edge on Windows/Mac, Safari 26+, or ?cpu=1)";
	if (segButton(ptLabel, ptEnabled, !ptSupported, ptW, ptTip))
	{
		chooseRenderer(true);
	}
#else
	(void)compact;
#endif
}

void ExampleBrowser::drawMobileDrawer()
{
	// Single stacked mobile pane (inspired by pybullet.org/metamorphysics):
	// Portrait phones -> bottom sheet (58% height, top 42% stays open for the 3D scene).
	// Landscape phones / narrow viewports -> single left drawer (<= 380 px wide).
	const ImVec2 disp = ImGui::GetIO().DisplaySize;
	const bool portrait = disp.x <= 640.f || disp.y > disp.x;
	const float pad = portrait ? 0.f : 10.f;
	const float panelW = portrait ? disp.x : std::min(380.f, disp.x * 0.82f);
	const float panelH = portrait ? std::clamp(disp.y * 0.58f, 260.f, disp.y - 72.f) : std::max(200.f, disp.y - 2.f * pad);
	const ImVec2 pos = portrait ? ImVec2(0.f, disp.y - panelH) : ImVec2(pad, pad);

	ImGui::SetNextWindowPos(pos, ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(panelW, panelH), ImGuiCond_Always);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, portrait ? 16.f : 12.f);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.f, 10.f));
	ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.f, 7.f));
	ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.f, 7.f));
	ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, 22.f);
	ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 12.f);

	const ImGuiWindowFlags flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
								   ImGuiWindowFlags_NoTitleBar;
	if (ImGui::Begin("##b4_mobile_drawer", nullptr, flags))
	{
		// Grabber bar on portrait bottom sheet
		if (portrait)
		{
			const float gx = (ImGui::GetWindowWidth() - 42.f) * 0.5f;
			const ImVec2 p0 = ImGui::GetWindowPos();
			ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(p0.x + gx, p0.y + 6.f),
													  ImVec2(p0.x + gx + 42.f, p0.y + 10.f),
													  IM_COL32(255, 255, 255, 96), 2.5f);
			ImGui::Dummy(ImVec2(0.f, 6.f));
		}

		// Header: Metamorphysics + current sample name + large Close button
		const char* title = currentExampleName();
		const float closeW = 36.f;
		const ImVec4 brandAccent = (m_theme == 1) ? ImVec4(0.12f, 0.38f, 0.78f, 1.f) : ImVec4(0.54f, 0.82f, 1.0f, 1.f);
		ImGui::AlignTextToFramePadding();
		ImGui::TextColored(brandAccent, "Metamorphysics");
		if (title[0])
		{
			ImGui::SameLine(0.f, 0.f);
			ImGui::Text(" | %s", title);
		}
		ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.f, ImGui::GetWindowContentRegionMax().x - closeW));
		if (ImGui::Button("X##mob_close", ImVec2(closeW, 0.f))) m_showUI = false;

		// Up-front independent Physics & Rendering selectors (matching pybullet.org/metamorphysics)
		drawWebBackendControls(true);

		// Touch-friendly 4-button transport strip
		const float btnW = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 3.f) / 4.f;
		if (ImGui::Button("Prev", ImVec2(btnW, 0.f))) prevExample();
		ImGui::SameLine();
		if (ImGui::Button("Next", ImVec2(btnW, 0.f))) nextExample();
		ImGui::SameLine();
		if (ImGui::Button(m_paused ? "Play" : "Pause", ImVec2(btnW, 0.f))) m_paused = !m_paused;
		ImGui::SameLine();
		if (ImGui::Button("Reset", ImVec2(btnW, 0.f))) restartExample();

		ImGui::Separator();

		// Stacked Left + Right panels inside one smooth scrollable body
		if (ImGui::CollapsingHeader("Examples", ImGuiTreeNodeFlags_DefaultOpen))
		{
			ImGui::SetNextItemWidth(-1.f);
			ImGui::InputTextWithHint("##mob_search", "Filter examples...", m_searchBuf, sizeof(m_searchBuf));
			ImGui::Spacing();
			drawExampleTreeContent(true);
		}

		ImGui::Spacing();
		drawInspectorContent(true);

		ImGui::Spacing();
		if (ImGui::CollapsingHeader("Physics & Solver")) drawSolverControlsContent();

		ImGui::Dummy(ImVec2(0.f, 14.f));
	}
	ImGui::End();
	ImGui::PopStyleVar(6);
}

void ExampleBrowser::drawBrowserUi()
{
	const bool mobile = isMobileLayout();
	// Responsive auto-collapse on narrow/mobile viewports on first frame.
	if (m_frameCount == 0 && mobile)
	{
		m_showUI = false;
		if (!m_flyUserOverride && m_host)
		{
			m_flyUserOverride = true;
			m_host->setMouseLook(false);  // orbit by default on touch screens
		}
	}
	applyStudioTheme();
	if (mobile)
	{
		m_menuBarHeight = 0.f;
		if (m_showUI)
		{
			drawMobileDrawer();
		}
		else
		{
#ifndef __EMSCRIPTEN__
			drawMinimalHud();
#endif
		}
		return;
	}
	if (m_showUI)
	{
		float menuBarH = 0.f;
		drawMainMenuBar(menuBarH);
		m_menuBarHeight = menuBarH;
		if (m_showLeftPanel) drawLeftDockedPanel(menuBarH);
		if (m_showRightPanel) drawRightDockedPanel(menuBarH);
		if (m_showOpenB4Popup)
		{
			ImGui::OpenPopup("Open / Import Scene");
			m_showOpenB4Popup = false;
		}
		if (ImGui::BeginPopupModal("Open / Import Scene", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
		{
			ImGui::TextUnformatted("Local path or URL (.b4, MuJoCo .xml, .urdf, or github:org/repo/branch/path.xml):");
			ImGui::SetNextItemWidth(520.f);
			const bool enter = ImGui::InputText("##b4_path", m_openB4Buf, sizeof(m_openB4Buf),
												ImGuiInputTextFlags_EnterReturnsTrue);
			if (enter || ImGui::Button("Open / Import"))
			{
				if (m_openB4Buf[0]) openFile(m_openB4Buf);
				ImGui::CloseCurrentPopup();
			}
			ImGui::SameLine();
			if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
			if (!m_ioFeedback.empty())
			{
				ImGui::Separator();
				ImGui::TextWrapped("%s", m_ioFeedback.c_str());
			}
			ImGui::EndPopup();
		}

		if (m_showSavePopup)
		{
			ImGui::OpenPopup("Save / Export Scene");
			m_showSavePopup = false;
		}
		if (ImGui::BeginPopupModal("Save / Export Scene", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
		{
			static const char* kFormats[] = {"b4_snapshot", "b4_replay", "mujoco_xml", "urdf", "lerobot_v3"};
			static const char* kFormatLabels[] = {
				"Bullet 4 Scene Snapshot (.b4)",
				"Bullet 4 Episode Replay Dump (.b4, 120 frames)",
				"MuJoCo XML (.xml)",
				"URDF (.urdf)",
				"LeRobot v3.0 Dataset (folder/)",
			};
			static const char* kDefaultPaths[] = {
				"scene_snapshot.b4",
				"episode_replay.b4",
				"exported_scene.xml",
				"exported_scene.urdf",
				"lerobot_dataset",
			};
			ImGui::SetNextItemWidth(420.f);
			if (ImGui::Combo("Format", &m_saveFormatIdx, kFormatLabels, 5))
			{
				std::snprintf(m_savePathBuf, sizeof(m_savePathBuf), "%s", kDefaultPaths[m_saveFormatIdx]);
			}
			ImGui::SetNextItemWidth(420.f);
			const bool enter = ImGui::InputText("Output Path", m_savePathBuf, sizeof(m_savePathBuf),
												ImGuiInputTextFlags_EnterReturnsTrue);
			if (enter || ImGui::Button("Save / Export"))
			{
				if (m_savePathBuf[0]) saveFile(m_savePathBuf, kFormats[m_saveFormatIdx]);
				ImGui::CloseCurrentPopup();
			}
			ImGui::SameLine();
			if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
			ImGui::EndPopup();
		}
	}
	else
	{
		drawMinimalHud();
	}
}

bool ExampleBrowser::tick()
{
	if (!m_initialized || !m_host) return false;

	if (m_pendingIndex >= 0)
	{
		const int idx = m_pendingIndex;
		m_pendingIndex = -1;
		activateExample(idx, false);
	}
	else if (m_pendingRestart || m_ctx.requestRestart)
	{
		m_pendingRestart = false;
		m_ctx.requestRestart = false;
		activateExample(m_currentIndex, m_pendingPreserveParams);
		m_pendingPreserveParams = false;
	}

	const double now = nowSeconds();
	const float wallDt = float(std::clamp(now - m_lastWallSec, 1e-4, 0.1));
	m_lastWallSec = now;

	m_frameMs[m_histIdx] = wallDt * 1000.f;
	float sum = 0.f;
	int cnt = 0;
	for (int k = 0; k < 30; ++k)
	{
		const float v = m_frameMs[(m_histIdx - k + 180) % 180];
		if (v > 0.f)
		{
			sum += v;
			++cnt;
		}
	}
	m_avgFrameMs = cnt > 0 ? sum / float(cnt) : 16.6f;

	m_ctx.frameSeconds = (m_opts.headless || m_opts.steps > 0) ? 1.f / 60.f : wallDt;
	m_ctx.pathTracing = m_host->pathTracerEnabled();
	m_ctx.windowWidth = m_host->width();
	m_ctx.windowHeight = m_host->height();

	// Physics step
	const bool runStep = (!m_paused) || (m_singleSteps > 0);
	if (m_singleSteps > 0) m_singleSteps--;

	if (m_example && runStep)
	{
		if (m_replaying) applyReplayEventsForStep(m_ctx.stepCount);
		const float simDt = (1.f / 60.f) * std::clamp(m_solver.timeScale, 0.05f, 4.f);
		const double t0 = nowSeconds();
		m_example->step(m_ctx, simDt);
		for (auto& p : m_plugins)
			if (p->enabled()) p->onAfterStep(m_ctx, simDt);
		m_ctx.lastStepMs = float((nowSeconds() - t0) * 1000.0);
		m_ctx.simTime += simDt;
		m_ctx.stepCount++;
		if (m_replaying && m_ctx.stepCount >= m_replayEndStep && m_replayCursor >= m_recEvents.size())
		{
			stopReplay();
			m_recFeedback = "Replay finished (" + std::to_string(m_ctx.stepCount) + " steps)";
			if (m_replayAutoExit) m_host->requestClose();
		}
	}
	m_stepMs[m_histIdx] = m_ctx.lastStepMs;
	m_histIdx = (m_histIdx + 1) % 180;

	// Render scene + Dear ImGui overlay
	m_host->beginFrame(wallDt);
	m_host->updateFlyCamera(wallDt, !m_ctx.captureWasd);
	m_host->renderScene(m_solver.showGrid);
	if (!m_opts.headless)
	{
		drawBrowserUi();
		m_ctx.viewX = (m_showUI && m_showLeftPanel) ? m_leftPanelWidth : 0.f;
		m_ctx.viewY = m_showUI ? m_menuBarHeight : 0.f;
		m_ctx.viewWidth = std::max(1.f, float(m_ctx.windowWidth) - m_ctx.viewX - ((m_showUI && m_showRightPanel) ? m_rightPanelWidth : 0.f));
		m_ctx.viewHeight = std::max(1.f, float(m_ctx.windowHeight) - m_ctx.viewY);
		if (m_example) m_example->drawOverlay(m_ctx);
	}
	++m_frameCount;
	const bool doShot = !m_opts.screenshot.empty() && ((m_opts.steps > 0 && m_frameCount == m_opts.steps) ||
													   (m_opts.steps <= 0 && m_frameCount == 3));
	m_host->endFrame(doShot ? m_opts.screenshot : std::string());

	updateGraphicsCheck();

	return !shouldClose();
}

int ExampleBrowser::run(const BrowserOptions& opts)
{
	if (!init(opts)) return 1;
#ifdef __EMSCRIPTEN__
	emscripten_set_main_loop_arg(
		[](void* arg) {
			auto* self = static_cast<ExampleBrowser*>(arg);
			self->tick();
		},
		this, 0, false);
	return 0;
#else
	double simMsSum = 0.0;
	while (true)
	{
		const bool cont = tick();
		if (opts.headless) simMsSum += double(m_ctx.lastStepMs);
		if (!cont) break;
	}
	if (opts.headless && m_currentIndex >= 0 && m_currentIndex < int(m_entries.size()))
	{
		const char* bpName = (m_solver.broadphase == 2) ? "DBVH" : (m_solver.broadphase == 1) ? "LBVH" : "SAP";
		const double perStep = (m_ctx.stepCount > 0) ? (simMsSum / double(m_ctx.stepCount)) : 0.0;
		std::printf("[b4_browser] %s (%s): %d steps in %.2f ms (%.3f ms/step) | bodies=%d contacts=%d%s%s\n",
					m_entries[m_currentIndex].name.c_str(), bpName, m_ctx.stepCount, simMsSum, perStep,
					m_ctx.bodyCount, m_ctx.contactCount, m_ctx.statusText.empty() ? "" : " | ",
					m_ctx.statusText.c_str());
	}
	shutdown();
	return 0;
#endif
}

}  // namespace b4
