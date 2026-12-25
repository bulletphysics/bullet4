// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "b4_browser.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <string>

namespace b4
{
void registerBuiltinExamples();
}

#ifdef __EMSCRIPTEN__
namespace
{
b4::ExampleBrowser* g_webBrowser = nullptr;
}  // namespace

extern "C"
{
EMSCRIPTEN_KEEPALIVE void b4_prev_example()
{
	if (g_webBrowser) g_webBrowser->prevExample();
}
EMSCRIPTEN_KEEPALIVE void b4_next_example()
{
	if (g_webBrowser) g_webBrowser->nextExample();
}
EMSCRIPTEN_KEEPALIVE void b4_toggle_drawer()
{
	if (g_webBrowser) g_webBrowser->setUiVisible(!g_webBrowser->isUiVisible());
}
EMSCRIPTEN_KEEPALIVE void b4_set_drawer(int open)
{
	if (g_webBrowser) g_webBrowser->setUiVisible(open != 0);
}
EMSCRIPTEN_KEEPALIVE int b4_is_drawer_open()
{
	return (g_webBrowser && g_webBrowser->isUiVisible()) ? 1 : 0;
}
EMSCRIPTEN_KEEPALIVE int b4_is_mobile()
{
	return (g_webBrowser && g_webBrowser->isMobileLayout()) ? 1 : 0;
}
EMSCRIPTEN_KEEPALIVE const char* b4_current_sample_name()
{
	return g_webBrowser ? g_webBrowser->currentExampleName() : "";
}
}
#endif

int main(int argc, char** argv)
{
	b4::registerBuiltinExamples();
#ifdef __EMSCRIPTEN__
	// Keep ExampleBrowser alive after main() returns to the Emscripten rAF loop
	// (under -fwasm-exceptions, stack unwinding destroys locals in main()).
	if (!g_webBrowser) g_webBrowser = new b4::ExampleBrowser();
	b4::ExampleBrowser& browser = *g_webBrowser;
#else
	b4::ExampleBrowser browser;
#endif
	browser.addBuiltinExamples();

	b4::BrowserOptions opts;
	opts.title = "Bullet 4 Example Browser";
	opts.pathTracer = false;
	opts.autoPathTracer = false;  // start with fast OpenGL 3 rasterization; user enables Path Tracer manually (P or UI)
	opts.minPathTracerFps = 40.0f;
	opts.pathTracerProbeSeconds = 1.5f;
	// Resolve examples/ root from __FILE__ for sample assets (e.g. nist_nutbolt/data).
	const std::string f = __FILE__;
	const size_t p = f.find("browser");
	if (p != std::string::npos) opts.dataDir = f.substr(0, p - 1);

	for (int i = 1; i < argc; ++i)
	{
		const std::string a = argv[i];
		auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
		if (a == "--sample" || a == "-s")
			opts.startSample = next();
		else if (a == "--b4")
			opts.b4File = next();
		else if (a == "--record")
			opts.recordFile = next();
		else if (a == "--replay")
			opts.replayFile = next();
		else if (a == "--viewer")
		{
			const std::string v = next();
			opts.pathTracer = (v == "pathtracer");
			opts.autoPathTracer = (v == "auto");
		}
		else if (a == "--scale")
		{
			opts.traceScale = float(std::atof(next().c_str()));
			opts.autoScale = false;
		}
		else if (a == "--target-fps")
		{
			opts.autoScale = true;
			opts.targetFps = float(std::atof(next().c_str()));
		}
		else if (a == "--font-scale")
			opts.fontScale = float(std::atof(next().c_str()));
		else if (a == "--width")
			opts.width = std::atoi(next().c_str());
		else if (a == "--height")
			opts.height = std::atoi(next().c_str());
		else if (a == "--max-instances")
			opts.maxInstances = std::atoi(next().c_str());
		else if (a == "--headless")
			opts.headless = true;
		else if (a == "--offline")
			opts.offline = true;
		else if (a == "--assets-dir")
			opts.assetsDir = next();
		else if (a == "--steps")
			opts.steps = std::atoi(next().c_str());
		else if (a == "--broadphase")
		{
			const std::string bp = next();
			if (bp == "sap")
				opts.broadphase = 0;
			else if (bp == "lbvh")
				opts.broadphase = 1;
			else if (bp == "dbvh")
			{
#ifdef B4_CPU
				opts.broadphase = 2;
#else
				std::fprintf(stderr, "--broadphase dbvh is only available in CPU builds (-DB4_CPU=ON)\n");
				return 2;
#endif
			}
			else
			{
				std::fprintf(stderr, "unknown --broadphase '%s' (expected sap, lbvh, or dbvh)\n", bp.c_str());
				return 2;
			}
		}
		else if (a == "--screenshot")
		{
			opts.screenshot = next();
			if (opts.steps < 0) opts.steps = 5;
		}
		else if (a == "--param")
		{
			const std::string kv = next();
			const size_t eq = kv.find('=');
			if (eq != std::string::npos) opts.paramOverrides.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
		}
		else if (a == "--vsync")
			opts.vsync = true;
		else if (a == "--no-vsync")
			opts.vsync = false;
		else if (a == "--no-ui")
			opts.showUI = false;
		else if (a == "--mobile")
			opts.mobileLayout = true;
		else if (a == "--list")
		{
			for (size_t k = 0; k < browser.examples().size(); ++k)
			{
				const auto& e = browser.examples()[k];
				std::printf("%2zu. %s / %s  -  %s\n", k, e.category.c_str(), e.name.c_str(), e.description.c_str());
			}
			return 0;
		}
		else
		{
			std::printf(
				"usage: bullet4_example_browser [--sample NAME] [--b4 DUMP.b4] [--record OUT.b4rec] [--replay TRACE.b4rec] [--viewer auto|tiny|pathtracer] [--scale S] [--target-fps F]\n"
				"                               [--width W] [--height H] [--font-scale F] [--no-ui] [--offline] [--assets-dir DIR]\n"
				"                               [--max-instances N]\n"
				"                               [--headless] [--steps N] [--broadphase sap|lbvh|dbvh] [--screenshot FILE.png] [--list]\n");
			return 2;
		}
	}

	return browser.run(opts);
}
