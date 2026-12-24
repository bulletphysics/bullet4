// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The game: the demo until somebody plays, runs against the clock, the top 10 with its letters, watching a run, sending
// it to the table that everybody shares. The C++ twin of main.js and input.js (with "Whoops, Snow!" music).
// The simulation goes on in steps of 20 ms, whatever the screen does.
#pragma once

#include "ski_board.h"
#include "ski_page.h"
#include "ski_sim.h"

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace b4
{
namespace ski
{
class Scene;
class Sound;

struct Options
{
	std::string build;       // of the policy, the simulation and the rules together
	Tables first;            // the computer's runs, where nobody is yet
	std::string store;       // this computer's table; empty: this visit only
	std::string board;       // the shared table's address; empty: none
	int seed = -1;           // < 0: this week's hill (without the shared table: hill 5)
	int stage = 1;
	bool pilot = false;      // the computer plays: its runs are never sent (but to a stand-in on this computer, for tests)
};

class Game
{
public:
	Game(Sim& sim, Scene* scene, Options options);  // scene: null without a window
	~Game();

	// name: left, right, up, down, jump, boost, throw, q, e, quit, enter, back, restart, new, camera, mode, initials; or
	// a letter while you enter yours. False: the game has no use for it now
	bool key(int code, bool down);
	bool mouse(double x, double y, int state);  // in the page's units; state: 1 down, 0 moved, -1 up
	void letGo();                               // of all keys: the window lost them
	void frame(double passed, int width, int height, bool traced);
	const Page& paint(double aspect, double seconds);  // what is written over the picture

	bool demo() const { return m_demo; }
	const Run& run() const { return *m_run; }
	const Board* board() const { return m_board.get(); }
	const std::string& note() const { return m_note; }
	const Top10& top() const { return m_top; }
	std::function<void()> openPaper;

private:
	struct Last  // the last run, to send and to watch
	{
		RowPtr row;
		bool sent = false;
	};
	std::string which() const { return m_demo ? m_passing : m_picked; }
	std::vector<hud::Tab> tabs() const;
	Rows table(const std::string& mode) const;
	void join();
	void send();
	void fetch(const std::string& id);
	void start(const RowPtr& watch = nullptr);
	void say(const std::string& text, double seconds = 1.6);
	void step();
	void vanish();
	void end();
	void entered();
	void commands();
	void hints(double low, double x);
	double calm() const;
	bool pressed(const char* k) const;

	Sim& m_sim;
	Scene* m_scene;
	Options m_options;
	Top10 m_top;
	std::unique_ptr<Board> m_board;
	std::unique_ptr<Sound> m_sound;
	std::shared_ptr<int> m_alive = std::make_shared<int>(0);  // answers from the net that come too late find it gone
	bool m_shared = false;                                    // the shared table is there
	std::string m_picked = "week", m_passing = "week", m_mode, m_boardMode;
	int m_turn = -1, m_view = 0, m_attempt = 0, m_stage = 1, m_runCount = 0;
	uint32_t m_home = 5, m_seed = 5;
	double m_clock = 0, m_held = 0, m_ahead = 0;
	bool m_demo = true, m_shown = false;

	std::unique_ptr<Run> m_run;
	std::unique_ptr<Pilot> m_pilot;
	std::string m_hillNow;
	RowPtr m_watching, m_row;
	Last m_last;
	std::unique_ptr<Initials> m_entry;
	std::vector<float> m_now, m_before, m_mid;
	int m_pack[5] = {};
	std::string m_message, m_added, m_note;
	double m_messageUntil = 0, m_addedUntil = 0, m_noteUntil = 0, m_finished = -1, m_speed = 0, m_x = 0;

	std::set<std::string> m_down;
	std::vector<std::string> m_pressed;
	Page m_page;
	Buttons m_buttons;
	double m_panelTop = 0;
};

}  // namespace ski
}  // namespace b4
