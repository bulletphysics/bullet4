// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Microduck downhill ski: the game of https://metamorphysics.ai, with its simulation, policy, hills, rules, meshes and
// shared top 10, drawn by the browser's OpenGL 3 rasterizer or path tracer (P). See microduck_ski/README.md.
#include "../b4_asset_cache.h"
#include "../b4_example.h"
#include "imgui.h"
#include "microduck_ski/ski_game.h"
#include "microduck_ski/ski_json.h"
#include "microduck_ski/ski_scene.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace b4
{
namespace
{
constexpr const char* kPaper = "https://arxiv.org/abs/2612.29337";

std::string fromEnvironment(const char* name, const std::string& otherwise)
{
	const char* v = std::getenv(name);
	return v ? v : otherwise;
}

class MicroduckSkiExample final : public Example
{
public:
	void defineParams(ParamList& params) override
	{
		params.addInt("Hill (0: this week's)", 0, 0, 9999, true, "Every number is another hill. Only this week's counts for the shared top 10");
		params.addBool("Shared Top 10", true, true, "The table of metamorphysics.ai: good runs are sent there, with your three letters");
		params.addBool("Computer Plays", false, true, "Its runs are never sent");
	}

	void setup(ExampleContext& ctx) override
	{
		ctx.fullView = true;
		ctx.captureWasd = true;
		ctx.defaultFlyCamera = false;
		m_problem.clear();
		if (!loadData(ctx)) return;
		if (!m_assets.tryLoadLocal({"models.json", "models.bin"}, ctx.dataDir, ctx.assetsDir) && ctx.scene->nativeApp())
			m_assets.startDownload({"models.json", "models.bin"}, ctx.offline, ctx.dataDir, ctx.assetsDir);
		begin(ctx);
	}

	void step(ExampleContext& ctx, float) override
	{
		if (!m_game) begin(ctx);
		if (!m_game) return;
		m_game->frame(ctx.frameSeconds, ctx.windowWidth, ctx.windowHeight, ctx.pathTracing);
		const ski::Rules& r = m_game->run().rules;
		ctx.bodyCount = 18;
		ctx.statusText = (m_game->demo() ? "demo, " : "") + std::to_string(r.far) + " m, " + std::to_string(r.score()) + " points";
	}

	void teardown(ExampleContext&) override
	{
		m_game.reset();
		m_scene.reset();
	}

	bool onKeyFirst(ExampleContext&, int key, bool down) override { return m_game && m_game->key(key, down); }

	bool onMouse(ExampleContext&, float x, float y, int button, int state) override
	{
		if (!m_game || m_scale <= 0 || (state && button != 0)) return false;
		return m_game->mouse((x - m_x) / m_scale, (y - m_y) / m_scale, state);
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		ImDrawList* list = ImGui::GetBackgroundDrawList();
		ski::Page wait;
		const ski::Page* page = &wait;
		if (m_game) page = &m_game->paint(ctx.viewWidth / ctx.viewHeight, ImGui::GetTime());
		else
		{
			wait.clear(720.0 * ctx.viewWidth / ctx.viewHeight, 720);
			const std::string s = !m_problem.empty() ? m_problem : m_assets.statusMessage().empty() ? "LOADING ..." : m_assets.statusMessage();
			ski::hud::said(wait, s, wait.wide / 2, 340, 2, ski::kCyan);
		}
		m_x = ctx.viewX, m_y = ctx.viewY;
		m_scale = ctx.viewWidth / page->wide;
		const float k = float(m_scale), x = float(m_x), y = float(m_y);
		const ImDrawListFlags flags = list->Flags;
		list->Flags &= ~ImDrawListFlags_AntiAliasedFill;  // (square pixels, without seams)
		for (const ski::Rect& r : page->rects)
			list->AddRectFilled(ImVec2(x + k * r.x0, y + k * r.y0), ImVec2(x + k * r.x1, y + k * r.y1), IM_COL32(r.rgba[0], r.rgba[1], r.rgba[2], r.rgba[3]));
		list->Flags = flags;
	}

	const char* helpText() const override
	{
		return "Arrows or WASD: carve and brake. Space: hold, let go to jump. In the air: Up/Down flip, Q/E spin. F: snowball. "
			   "Shift: boost, with a present. R: restart. N: another hill. M: one fall. C: camera. T: music. Esc: demo. P: path tracer. Tab: panels.";
	}

private:
	bool loadData(const ExampleContext& ctx)
	{
		std::vector<std::string> folders;
		if (!ctx.dataDir.empty()) folders.push_back(ctx.dataDir + "/browser/samples/microduck_ski/data/");
#ifdef B4_MICRODUCK_SKI_DATA
		folders.push_back(B4_MICRODUCK_SKI_DATA "/");
#endif
		const auto read = [](const std::string& file) {
			std::ifstream in(file, std::ios::binary);
			return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
		};
		for (const std::string& folder : folders)
		{
			const auto policy = read(folder + "policy.bin"), cpu = read(folder + "cpu.json"), board = read(folder + "board.json");
			if (policy.empty()) continue;
			ski::Json first, address;
			if (!m_sim.setPolicy(policy) || !ski::Json::parse(std::string(cpu.begin(), cpu.end()), first)) break;
			m_options = ski::Options();
			m_options.build = first["build"].string;
			m_options.first = ski::readTables(first["rows"]);
			if (ski::Json::parse(std::string(board.begin(), board.end()), address)) m_options.board = address["url"].string;
			return true;
		}
		m_problem = "THE GAME'S DATA IS MISSING: SAMPLES/MICRODUCK_SKI/DATA";
		std::fprintf(stderr, "[microduck_ski] %s\n", m_problem.c_str());
		return false;
	}

	void begin(ExampleContext& ctx)
	{
		if (!m_problem.empty()) return;
		if (ctx.scene->nativeApp())
		{
			if (m_assets.state() == AssetFetcher::State::Failed) m_problem = "NO MESHES: " + m_assets.statusMessage();
			std::vector<uint8_t> json, bin;
			if (m_assets.state() != AssetFetcher::State::Ready || !m_assets.getFileBytes("models.json", json) || !m_assets.getFileBytes("models.bin", bin)) return;
			ModelBundle models;
			if (!models.parse(std::string(json.begin(), json.end()), bin))
			{
				m_problem = "THE MESHES CANNOT BE READ";
				return;
			}
			m_scene = std::make_unique<ski::Scene>(*ctx.scene, models);
		}
		ski::Options o = m_options;
		const int hill = ctx.params->getInt("Hill (0: this week's)", 0);
		o.seed = hill > 0 ? hill : -1;
		o.pilot = ctx.params->getBool("Computer Plays", false);
		// MICRODUCK_SKI_BOARD: another table (a stand-in on this computer, for tests); empty: none
		o.board = ctx.offline || !ctx.params->getBool("Shared Top 10", true) ? "" : fromEnvironment("MICRODUCK_SKI_BOARD", o.board);
#ifdef _WIN32
		const std::string base = fromEnvironment("LOCALAPPDATA", fromEnvironment("APPDATA", fromEnvironment("USERPROFILE", "")));
		o.store = base.empty() || ctx.offline ? "" : base + "/bullet4/microduck_ski_top10.json";
#else
		const std::string home = fromEnvironment("XDG_DATA_HOME", fromEnvironment("HOME", ""));
		const std::string folder = std::getenv("XDG_DATA_HOME") ? home : home + "/.local/share";
		o.store = home.empty() || ctx.offline ? "" : folder + "/bullet4/microduck_ski_top10.json";
#endif
		o.store = fromEnvironment("MICRODUCK_SKI_STORE", o.store);
		m_game = std::make_unique<ski::Game>(m_sim, m_scene.get(), std::move(o));
		m_game->openPaper = [] {
#if defined(__APPLE__)
			const std::string cmd = std::string("open ") + kPaper + " >/dev/null 2>&1 &";
#elif defined(_WIN32)
			const std::string cmd = std::string("start ") + kPaper;
#else
			const std::string cmd = std::string("xdg-open ") + kPaper + " >/dev/null 2>&1 &";
#endif
			if (std::system(cmd.c_str()) != 0) std::printf("%s\n", kPaper);
		};
	}

	ski::Sim m_sim;
	ski::Options m_options;
	AssetFetcher m_assets;
	std::unique_ptr<ski::Scene> m_scene;
	std::unique_ptr<ski::Game> m_game;
	std::string m_problem;
	double m_x = 0, m_y = 0, m_scale = 0;
};
}  // namespace

void registerMicroduckSkiSample()
{
	ExampleRegistry::global().add("Games", "Microduck Downhill Ski",
								  "The game of metamorphysics.ai with its shared top 10: gates, ramps, flips, snowballs, a policy on skis",
								  [] { return std::make_unique<MicroduckSkiExample>(); });
}
}  // namespace b4
