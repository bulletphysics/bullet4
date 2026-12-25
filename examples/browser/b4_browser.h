// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Reusable Dear ImGui 1.92+ Bullet 4 Example Browser (Native OpenGL3/PathTracer + WebAssembly/WebGL2).
// Polling-friendly (init / tick / shouldClose / shutdown) so C++, Python, and Emscripten can drive it cleanly.
#pragma once

#include "b4_example.h"

#include <memory>
#include <string>
#include <vector>

namespace b4
{
struct BrowserOptions
{
	std::string title = "Metamorphysics - Bullet 4 Example Browser";
	int width = 1600;
	int height = 960;
	std::string startSample;  // substring match, e.g. "Box Pile" or "NIST"
	std::string b4File;       // optional .b4 dump/replay file to open directly (zero physics!)
	std::string recordFile;   // optional .b4rec path to record this session automatically from frame 0
	std::string replayFile;   // optional .b4rec deterministic input/pick repro trace to replay
	std::string dataDir;      // optional path to bullet4/examples root for sample assets
	std::string assetsDir;    // optional local override for runtime asset packs (~/.cache/bullet4_assets)
	bool offline = false;     // disable runtime network fetches (automatically true when headless=true)
	bool pathTracer = false;
	// A short graphics benchmark when a demo starts: the path tracer if it reaches minPathTracerFps (after pathTracerProbeSeconds),
	// else the faster of it and the rasterizer. None once the user has chosen a renderer: that choice stays.
	bool autoPathTracer = false;
	float minPathTracerFps = 40.0f;
	float pathTracerProbeSeconds = 1.5f;
	float traceScale = 1.0f;       // path tracer: the fraction of the window's resolution traced (< 1: upscaled over time)
	bool autoScale = true;         // choose it, so that the GPU keeps up with targetFps (T key or --target-fps)
	float targetFps = 60.0f;
	float minTraceScale = 0.33f;   // autoScale goes no lower
#ifdef __EMSCRIPTEN__
	float fontScale = 1.15f;  // CSS pixels already scale by devicePixelRatio in WebHost
#else
	float fontScale = 2.0f;
#endif
	int theme = 0;  // 0 = Studio Dark, 1 = Studio Light
	bool vsync = true;
	int maxInstances = 128 * 1024;  // room for instances at startup (64 bytes each); grows when a scene needs more
	bool showUI = true;
	bool mobileLayout = false;  // single stacked hamburger drawer + edge prev/next nav (auto on narrow web viewports)
	bool headless = false;
	int steps = -1;  // >0 stops after N frames
	int broadphase = -1;  // -1 = backend default (DBVH on CPU, LBVH on CUDA), 0 = SAP, 1 = LBVH, 2 = DBVH
	std::string screenshot;
	std::vector<std::pair<std::string, std::string>> paramOverrides;  // --param Name=Value applied before setup()
};

// Internal platform host interface (implemented in b4_host_native.cpp and b4_host_web.cpp).
class BrowserHost
{
public:
	virtual ~BrowserHost() = default;
	virtual bool init(const BrowserOptions& opts) = 0;
	virtual void shutdown() = 0;
	virtual bool shouldClose() const = 0;
	virtual void requestClose() = 0;
	virtual ExampleScene& scene() = 0;

	virtual void beginFrame(float dt) = 0;
	virtual void updateFlyCamera(float /*dt*/, bool /*allowFly*/) {}
	virtual void renderScene(bool showGrid) = 0;
	virtual void endFrame(const std::string& screenshotPath = "") = 0;

	virtual int width() const = 0;
	virtual int height() const = 0;
	virtual float dpiScale() const = 0;
	virtual bool isKeyDown(int key) const = 0;

	// Path tracer & display hooks (no-op on WebAssembly).
	virtual bool supportsPathTracer() const { return false; }
	virtual bool pathTracerEnabled() const { return false; }
	virtual void setPathTracerEnabled(bool /*enabled*/) {}
	virtual void drawPathTracerSettingsGui() {}
	virtual float traceScale() const { return 1.f; }
	virtual bool autoScale() const { return false; }  // path tracer: the traced resolution follows the frame rate
	virtual void setAutoScale(bool /*enabled*/) {}
	virtual bool vsync() const { return false; }
	virtual void setVsync(bool /*enabled*/) {}
	virtual bool mouseLook() const { return false; }
	virtual void setMouseLook(bool /*enabled*/) {}

	// Browser event hooks invoked by the host when not captured by ImGui.
	struct Callbacks
	{
		std::function<void(int key, bool down)> onKey;
		std::function<bool(Vec3 rayOrigin, Vec3 rayDir, float& hitDist)> onPick;
		std::function<void(Vec3 rayOrigin, Vec3 rayDir, float hitDist)> onDrag;
		std::function<void()> onRelease;
		std::function<bool(float x, float y, int button, int state)> onMouse;  // before the camera; true: not for the camera
	};
	virtual void setCallbacks(Callbacks cb) = 0;
};

std::unique_ptr<BrowserHost> createBrowserHost();

class ExampleBrowser
{
public:
	ExampleBrowser();
	~ExampleBrowser();

	// Register all built-in Bullet 4 examples (from ExampleRegistry::global()).
	void addBuiltinExamples();

	// Add an external example (from C++ or Python in Metamorphysics).
	int addExample(const std::string& category, const std::string& name, const std::string& description,
				   ExampleFactory factory);

	// Register an optional plugin (physics backend suite, profiler, custom tool).
	void addPlugin(std::unique_ptr<BrowserPlugin> plugin);

	// Register and select a physics-free .b4 scene/replay dump file.
	int openB4File(const std::string& path);

	// Optional pluggable file import/export hooks (used by Python/C++ plugins for .xml, .urdf, .b4, LeRobot v3).
	using FileOpenHandler = std::function<std::string(const std::string& path)>;  // returns "" on ok, or error msg
	using FileSaveHandler =
		std::function<std::string(const std::string& path, const std::string& format)>;  // returns status/msg
	void setFileOpenHandler(FileOpenHandler fn) { m_fileOpenHandler = std::move(fn); }
	void setFileSaveHandler(FileSaveHandler fn) { m_fileSaveHandler = std::move(fn); }
	std::string openFile(const std::string& path);
	std::string saveFile(const std::string& path, const std::string& format);

	const std::vector<ExampleEntry>& examples() const { return m_entries; }

	// Polling lifecycle (native C++, Python, Emscripten).
	bool init(const BrowserOptions& opts = BrowserOptions{});
	bool tick();  // runs one frame; returns false when finished / closed
	bool shouldClose() const;
	void shutdown();

	// Blocking convenience runner (native while-loop; Emscripten main loop).
	int run(const BrowserOptions& opts = BrowserOptions{});

	void selectExample(int index);
	bool selectExampleByName(const std::string& query);
	void nextExample();
	void prevExample();
	void restartExample();

	int currentExampleIndex() const { return m_currentIndex; }
	const char* currentExampleName() const
	{
		return (m_currentIndex >= 0 && m_currentIndex < int(m_entries.size())) ? m_entries[m_currentIndex].name.c_str()
																			   : "";
	}
	bool isUiVisible() const { return m_showUI; }
	void setUiVisible(bool show) { m_showUI = show; }
	bool isMobileLayout() const;
	ExampleContext& context() { return m_ctx; }
	SolverSettings& solverSettings() { return m_solver; }
	ParamList& params() { return m_params; }

	// Deterministic repro recorder / replay (.b4rec: sample, params, solver, per-step pick/drag/release/key events).
	bool startRecording(const std::string& path = "");
	void stopRecording();
	bool startReplay(const std::string& path);
	void stopReplay();
	bool isRecording() const { return m_recording; }
	bool isReplaying() const { return m_replaying; }
	const std::string& lastRecordPath() const { return m_lastRecPath; }

private:
	void activateExample(int index, bool preserveParams);
	void drawBrowserUi();
	void drawMainMenuBar(float& menuBarH);
	void drawLeftDockedPanel(float topY);
	void drawRightDockedPanel(float topY);
	void drawExampleTreeContent(bool closeOnSelect);
	void drawSolverControlsContent();
	void drawInspectorContent(bool compact);
	void drawWebBackendControls(bool compact);
	void drawMobileDrawer();
	void drawMinimalHud();
	void applyStudioTheme();
	void applySkyPreset();
	void handleKey(int key, bool down);

	BrowserOptions m_opts;
	std::vector<ExampleEntry> m_entries;
	std::vector<std::unique_ptr<BrowserPlugin>> m_plugins;
	std::unique_ptr<BrowserHost> m_host;
	std::unique_ptr<Example> m_example;
	ParamList m_params;
	SolverSettings m_solver;
	ExampleContext m_ctx;

	int m_currentIndex = -1;
	int m_pendingIndex = -1;
	bool m_pendingRestart = false;
	bool m_pendingPreserveParams = false;
	bool m_paused = false;
	int m_singleSteps = 0;
	bool m_showUI = true;
	bool m_mobileLayout = false;
	bool m_showLeftPanel = true;
	bool m_showRightPanel = true;
	float m_leftPanelWidth = 310.f;
	float m_rightPanelWidth = 365.f;
	float m_menuBarHeight = 0.f;
	bool m_fullView = false;  // the example has the window (ExampleContext::fullView); how the panels were before:
	bool m_leftBeforeFullView = true, m_rightBeforeFullView = true;
	int m_theme = 0;        // 0 = Studio Dark, 1 = Studio Light
	int m_appliedTheme = -1;
	int m_skyPreset = 0;    // 0 = Microduck Sky Blue, 1 = Light Studio, 2 = Dark Slate
	bool m_initialized = false;
	bool m_pickActive = false;
	int m_frameCount = 0;
	float m_fontScale = 2.0f;
	float m_appliedFontScale = 0.f;
	char m_searchBuf[128]{};
	bool m_focusSearch = false;
	char m_openB4Buf[512]{};
	char m_savePathBuf[512]{};
	int m_saveFormatIdx = 0;
	bool m_showOpenB4Popup = false;
	bool m_showSavePopup = false;
	std::string m_ioFeedback;
	FileOpenHandler m_fileOpenHandler;
	FileSaveHandler m_fileSaveHandler;

	double m_lastWallSec = 0.0;
	float m_frameMs[180]{};
	float m_stepMs[180]{};
	int m_histIdx = 0;
	// The graphics benchmark of a demo that starts (BrowserOptions::autoPathTracer), VSync off meanwhile
	enum class GraphicsCheck
	{
		Off,
		PathTracer,
		Rasterizer
	};
	void beginGraphicsCheck();
	void updateGraphicsCheck();
	void endGraphicsCheck();
	void chooseRenderer(bool pathTracer);  // the user's choice: kept, no more benchmarks
	GraphicsCheck m_check = GraphicsCheck::Off;
	bool m_checkVsync = true;     // VSync, once it is over
	bool m_checkOnStart = true;   // the next activation is a demo's start (not a reset)
	std::string m_checkResult;
	float m_ptProbeFps = 0.f, m_ptProbeScale = 1.f;
	double m_ptProbeSinceSec = 0.0;
	bool m_ptUserOverride = false;
	bool m_vsyncUserOverride = false;
	bool m_flyUserOverride = false;
	int m_ptProbeWarmup = 0;
	int m_ptProbeFrames = 0;
	double m_ptProbeStartSec = 0.0;
	float m_avgFrameMs = 16.6f;

	// Deterministic repro recording & replay state (.b4rec).
	struct RecEvent
	{
		enum class Kind { Pick, Drag, Release, Key, ParamInt, ParamFloat, ParamBool, Button };
		int step = 0;
		Kind kind = Kind::Release;
		Vec3 ro;
		Vec3 rd;
		float fval = 0.f;  // hitDist for Drag, floatVal for ParamFloat
		int ival = 0;      // key for Key, intVal for ParamInt/Bool
		bool bval = false; // down for Key, boolVal for ParamBool
		std::string name;  // param/button name
	};
	void applyReplayEventsForStep(int step);
	void recordEvent(const RecEvent& ev);
	bool m_recording = false;
	bool m_replaying = false;
	bool m_replayAutoExit = false;
	std::string m_recPath;
	std::string m_lastRecPath;
	std::string m_recFeedback;
	std::vector<RecEvent> m_recEvents;
	size_t m_replayCursor = 0;
	int m_replayEndStep = 0;
	int m_recStartStep = 0;
	float m_replayHitDist = 1.f;
	std::string m_recSampleName;
	SolverSettings m_recSolver;
	struct RecParamSnapshot
	{
		int type = 0;  // 0=int/combo, 1=float, 2=bool
		std::string name;
		int ival = 0;
		float fval = 0.f;
		bool bval = false;
	};
	std::vector<RecParamSnapshot> m_recInitParams;
};

}  // namespace b4
