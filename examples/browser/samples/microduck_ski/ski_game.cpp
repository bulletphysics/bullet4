// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ski_game.h"

#include "ski_json.h"
#include "ski_scene.h"
#include "ski_sound.h"

#include <algorithm>
#include <cmath>
#include <ctime>

namespace b4
{
namespace ski
{
namespace
{
constexpr double kIdle = 25;  // [s] until the demo comes back
constexpr double kPi = 3.14159265358979323846;
const char* const kRegular = kModes[0];
const char* const kOneFall = kModes[1];

int trickOf(const std::string& k)
{
	static const char* const names[] = {"q", "e", "up", "down", "boost", "throw"};
	for (int i = 0; i < 6; ++i)
		if (k == names[i]) return i + 1;
	return 0;
}
bool plays(const std::string& k) { return k == "left" || k == "right" || k == "jump" || k == "enter" || trickOf(k); }
bool starts(const std::string& s, const char* with) { return s.rfind(with, 0) == 0; }
std::string upper(std::string s)
{
	for (char& c : s)
		if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
	return s;
}
std::string today()
{
	const std::time_t t = std::time(nullptr);
	std::tm d{};
#ifdef _WIN32
	gmtime_s(&d, &t);
#else
	gmtime_r(&t, &d);
#endif
	char s[32];
	std::strftime(s, sizeof(s), "%Y-%m-%d", &d);
	return s;
}
const char* special(int code)  // the keys that are no letters (TINY_KEY_*)
{
	switch (code)
	{
		case 143: return "left";
		case 144: return "right";
		case 145: return "up";
		case 146: return "down";
		case 154: return "boost";
		case ' ': return "jump";
		case 27: return "quit";
		case 13: case 157: return "enter";
		case 8: case 153: return "back";
		default: return nullptr;
	}
}
const char* letterKey(int c)
{
	switch (c)
	{
		case 'a': return "left";
		case 'd': return "right";
		case 'w': return "up";
		case 's': return "down";
		case 'q': return "q";
		case 'e': return "e";
		case 'f': return "throw";
		case 'b': return "boost";
		case 'r': return "restart";
		case 'n': return "new";
		case 'c': return "camera";
		case 'm': return "mode";
		case 'i': return "initials";
		case 't': return "tune";
		default: return nullptr;
	}
}
}  // namespace

Game::Game(Sim& sim, Scene* scene, Options options)
	: m_sim(sim), m_scene(scene), m_options(std::move(options)), m_top(m_options.first, m_options.store), m_mode(kRegular), m_boardMode(kRegular)
{
	if (m_options.seed >= 0) m_home = uint32_t(m_options.seed);
	m_seed = m_home;
	m_stage = std::max(1, m_options.stage);
	m_sound = std::make_unique<Sound>(m_scene != nullptr);
	start();
	if (!m_options.board.empty())
	{
		m_board = std::make_unique<Board>(m_options.board, m_options.build);
		if (m_board->valid()) join();
		else m_board.reset();
	}
}

Game::~Game() = default;

// ---- the table of all players -----------------------------------------------------------------------------------------

void Game::join()
{
	std::weak_ptr<int> alive = m_alive;
	m_board->load([this, alive](bool on) {
		if (alive.expired() || !on) return;
		m_shared = true;
		if (m_options.seed < 0)  // (this week's hill)
		{
			m_home = m_board->seed;
			if (m_demo) m_seed = m_home, start();
		}
	});
}
std::vector<hud::Tab> Game::tabs() const
{
	if (!m_shared) return {};
	std::vector<hud::Tab> t = {{"THIS WEEK", "week"}};
	if (m_board->hasEver) t.push_back({"ALL TIME", "ever"});
	t.push_back({"MINE", "mine"});
	return t;
}
Rows Game::table(const std::string& mode) const
{
	if (m_shared && which() != "mine") return m_board->table(mode, m_options.first, which() == "ever");
	const auto it = m_top.rows.find(mode);
	return it == m_top.rows.end() ? Rows() : it->second;
}
void Game::send()  // the last run, once: with the letters it has now
{
	if (!m_shared || !m_last.row || m_last.sent || !m_board->counts(*m_run)) return;
	if (m_options.pilot && !m_board->local()) return;
	m_last.sent = true;
	const int run = m_runCount;
	const auto tell = [this, run](const std::string& s, double seconds) {
		if (m_runCount == run) m_note = s, m_noteUntil = m_run->t() + seconds;
	};
	const int score = m_run->rules.score();
	int place = 1;
	for (const RowPtr& r : m_board->table(m_run->rules.mode, m_options.first)) place += r->score >= score;
	if (place > 10 || !score) return;
	tell("SENDING YOUR RUN ...", 60);
	std::weak_ptr<int> alive = m_alive;
	const std::string mode = m_run->rules.mode;
	const RowPtr row = m_last.row;
	m_board->send(*m_run, row->name, row->keys, [this, alive, tell, mode, row](bool reached, const Json& r) {
		if (alive.expired()) return;
		if (!reached) return tell("THE SHARED TABLE DOES NOT ANSWER", 8);
		if (!r["ok"].isTrue()) return tell("NOT IN THE TABLE: " + upper(r["why"].string), 8);
		if (!(r["place"].type == Json::Type::Number && r["place"].number > 0)) return tell("SENT!", 8);
		row->id = r["id"].string;
		m_board->load([this, alive, tell, mode, row](bool) {
			if (alive.expired()) return;
			const auto at = [&](bool ever) {
				const Rows t = m_board->table(mode, m_options.first, ever);
				for (size_t k = 0; k < t.size(); ++k)
					if (!row->id.empty() && t[k]->id == row->id) return int(k) + 1;
				return 0;
			};
			const int week = at(false), ever = m_board->hasEver ? at(true) : 0;
			tell(!week ? "SENT!" : "NUMBER " + std::to_string(week) + " THIS WEEK" + (ever ? ", " + std::to_string(ever) + " OF ALL TIME!" : "!"), 8);
		});
	});
}
void Game::fetch(const std::string& id)  // somebody's run, to watch it
{
	std::weak_ptr<int> alive = m_alive;
	const int run = m_runCount;
	m_board->run(id, [this, alive, run](bool reached, const Json& r) {
		if (alive.expired()) return;
		if (!reached)
		{
			m_note = "THE SHARED TABLE DOES NOT ANSWER", m_noteUntil = m_run->t() + 5;
			return;
		}
		std::vector<uint8_t> keys;
		if (m_runCount != run || !r["ok"].isTrue() || r["build"].string != m_options.build || !r["seed"].isWhole(0, 4294967295.0) || !r["hill"].isWhole(1, 99) ||
			(r["mode"].string != kRegular && r["mode"].string != kOneFall) || !decode(r["keys"].string, keys))
			return;  // (skied on meanwhile)
		auto row = std::make_shared<Row>();
		row->name = r["name"].string.substr(0, 3), row->seed = uint32_t(r["seed"].number), row->hill = int64_t(r["hill"].number);
		row->mode = r["mode"].string, row->keys = r["keys"].string;
		m_demo = false;
		m_entry.reset();
		start(row);
	});
}

// ---- a run ------------------------------------------------------------------------------------------------------------

void Game::say(const std::string& text, double seconds) { m_message = text, m_messageUntil = m_run->t() + seconds; }

void Game::start(const RowPtr& watch)
{
	std::vector<uint8_t> keys;
	const bool watching = watch && decode(watch->keys, keys);
	m_watching = watching ? watch : nullptr;  // a row of the top 10
	const uint32_t seed = watching ? watch->seed : m_seed;
	const int stage = watching ? int(watch->hill) : m_stage;
	const std::string mode = watching ? watch->mode : m_demo ? kRegular : m_mode;
	m_pilot.reset();
	m_run = std::make_unique<Run>(m_sim, seed, stage, mode);
	if (watching) m_run->watch(std::move(keys));
	++m_runCount;
	const std::string hill = std::to_string(seed) + "/" + std::to_string(stage);
	if (m_scene)
	{
		if (m_hillNow != hill) m_scene->newHill(m_run->hill);
		else m_scene->sameHill(m_run->hill);
	}
	m_hillNow = hill;
	if (!m_demo && !watching) ++m_attempt;
	m_now.assign(m_sim.links(), m_sim.links() + 7 * kLinks);
	m_before = m_mid = m_now;
	std::copy(m_sim.pack(), m_sim.pack() + 5, m_pack);
	say(stage == 1 ? "Go!" : "Hill " + std::to_string(stage) + ".  Go!", 1.5);
	m_added.clear(), m_note.clear();
	m_addedUntil = m_noteUntil = 0;
	m_entry.reset(), m_row.reset();
	m_finished = -1, m_speed = 0, m_x = 0;
	if (m_demo || (m_options.pilot && !watching)) m_pilot = std::make_unique<Pilot>(m_sim, m_run->hill);
}

void Game::step()
{
	Run& run = *m_run;
	Want want;
	if (m_finished < 0 && !m_watching)
	{
		if (m_pilot) want = m_pilot->keys(run.t());
		else
		{
			int trick = 0;
			for (const std::string& k : m_pressed)
				if (trickOf(k) && (k != "down" || run.air)) trick = trickOf(k);
			want.steer = int(m_down.count("left")) - int(m_down.count("right"));
			want.jump = int(m_down.count("jump"));
			want.trick = trick;
			want.brake = m_down.count("down") && !run.air;
		}
	}
	m_pressed.erase(std::remove_if(m_pressed.begin(), m_pressed.end(), [](const std::string& k) { return trickOf(k) || k == "left" || k == "right" || k == "jump"; }), m_pressed.end());
	const Say said = run.step(want);
	std::swap(m_before, m_now);
	m_now.assign(m_sim.links(), m_sim.links() + 7 * kLinks);
	double most = 0;
	for (size_t c = 0; c < 3; ++c) most = std::max(most, std::fabs(double(m_now[c]) - m_before[c]));
	if (most > 0.4) m_before = m_now;  // (put back on its skis)
	m_speed = std::hypot(m_sim.state()[25], m_sim.state()[26]), m_x = m_sim.state()[4];
	if (m_scene) m_scene->ride(m_now.data(), m_sim.turn(), m_sim.phase());
	vanish();
	if (said) say(said.text, said.seconds);
	if (!run.rules.added.empty()) m_added = run.rules.added, m_addedUntil = run.t() + 1.3;
	if (run.rules.over && m_finished < 0) end();
}
void Game::vanish()  // bunnies that are gone since the last step, in a puff of snow
{
	const int* now = m_sim.pack();
	for (int w = 3; w < 5; ++w)
	{
		uint32_t n = uint32_t(now[w]) & ~uint32_t(m_pack[w]);
		for (int b = 0; n; n >>= 1, ++b)
		{
			const int k = 32 * (w - 3) + b;
			double q[4];
			if (n & 1 && m_scene && m_run->hill.bunny(k >> 1, k & 1, m_run->t(), q))
				m_scene->puff({q[0], q[1], m_run->hill.height(q[0], q[1]) + 0.1}, {0, 0, 0.5}, 160, 0.8, 0.05);
		}
	}
	std::copy(now, now + 5, m_pack);
}
void Game::end()
{
	const Run& run = *m_run;
	const Rules& r = run.rules;
	m_finished = run.t();
	if (r.madeIt && !m_demo && m_sound) m_sound->click("done");
	if (m_demo || m_watching) return;
	auto row = std::make_shared<Row>();
	row->name = m_top.hasName ? m_top.name : "AAA";
	row->seed = run.seed, row->hill = run.stage, row->mode = r.mode, row->keys = encode(run.keys), row->score = r.score();
	row->metres = r.far, row->finished = r.madeIt, row->day = today(), row->build = m_options.build;
	m_last = {std::make_shared<Row>(*row), false};
	m_row = row;
	if (!m_top.add(m_mode, m_row)) m_row.reset();  // (at once, with your last letters)
	else if (!m_top.hasName || m_mode != kOneFall)
	{
		m_entry = std::make_unique<Initials>(m_row->name);
		return;
	}
	if (m_top.hasName) send();
}
double Game::calm() const { return m_run->rules.madeIt ? 2.6 : m_mode == kOneFall ? 0.9 : 1.5; }
void Game::entered()
{
	m_top.rename(m_mode, m_row, m_entry->name());
	m_last.row->name = m_row->name;
	m_entry.reset();
	letGo();
	send();
}

// ---- what you ask for -------------------------------------------------------------------------------------------------

void Game::letGo() { m_down.clear(), m_pressed.clear(); }

bool Game::key(int code, bool down)
{
	const int lower = code >= 'A' && code <= 'Z' ? code - 'A' + 'a' : code;
	const char* name = special(code);
	if (m_entry)
	{
		std::string k;
		if (code == 27) k = "enter";
		else if (code == ' ') k = " ";
		else if (name && code != 154) k = name;
		else if (lower >= 'a' && lower <= 'z') k = std::string(1, char(lower - 'a' + 'A'));
		else if (code >= '0' && code <= '9') k = std::string(1, char(code));
		else return false;
		m_down.clear();
		if (m_run->t() > m_finished + calm())
		{
			m_entry->key(k, down);  // (not what you still held from skiing)
			if (down && m_sound && (k == "left" || k == "right" || k == "enter"))
				m_sound->click(k == "enter" ? "done" : "lock");
		}
		return true;
	}
	if (!name) name = letterKey(lower);
	if (!name) return false;
	if (code == 27 && m_demo) return false;  // (nothing to leave: the browser may close)
	if (!down) m_down.erase(name);
	else if (m_down.insert(name).second) m_pressed.push_back(name);
	return true;
}
bool Game::mouse(double x, double y, int state)
{
	if (m_entry)
	{
		if (m_run->t() > m_finished + calm())
		{
			const bool wasDone = m_entry->done;
			m_entry->touch(x - m_page.wide / 2, y - m_panelTop, m_clock, state);
			if (!wasDone && m_entry->done && m_sound) m_sound->click("done");
		}
		return true;
	}
	if (state <= 0) return false;
	for (const auto& b : m_buttons)
		if (b.second.has(x, y))
		{
			if (b.first == "paper")
			{
				if (openPaper) openPaper();
			}
			else
				m_pressed.push_back(b.first);
			return true;
		}
	if (m_demo || m_watching) return m_pressed.push_back(m_demo ? "enter" : "quit"), true;
	return false;
}
bool Game::pressed(const char* k) const { return std::find(m_pressed.begin(), m_pressed.end(), k) != m_pressed.end(); }

void Game::commands()
{
	const double t = m_run->t();
	if (m_entry)
	{
		m_pressed.clear();
		if (!m_entry->done && t < m_finished + 90)
		{
			if (m_entry->still() && m_entry->name() != m_row->name) m_top.rename(m_mode, m_row, m_entry->name());  // (kept as you turn them)
			return;
		}
		entered();
	}
	if (m_watching)  // a run you look at: anything ends it
	{
		if (std::any_of(m_pressed.begin(), m_pressed.end(), [](const std::string& k) { return k != "tune" && k != "camera"; }) || (m_finished >= 0 && t > m_finished + 4))
		{
			m_pressed.clear();
			m_demo = true;
			start();
			return;
		}
	}
	else
	{
		const bool mode = pressed("mode"), regular = pressed("regular");
		if (mode) m_mode = m_demo || m_mode == kRegular ? kOneFall : kRegular, m_attempt = 0;
		if (regular) m_mode = kRegular, m_attempt = 0;
		const bool out = m_mode == kOneFall && m_finished >= 0 && !m_run->rules.madeIt && !m_demo, again = m_demo || (out && t > m_finished + 0.5);
		if (mode || regular || (again && std::any_of(m_pressed.begin(), m_pressed.end(), [](const std::string& k) { return plays(k) || k == "restart"; })))
		{
			if (m_demo) m_seed = m_home, m_stage = std::max(1, m_options.stage);  // (always the same hill to begin with)
			m_demo = false;
			m_pressed.erase(std::remove_if(m_pressed.begin(), m_pressed.end(), [](const std::string& k) { return k != "camera"; }), m_pressed.end());
			start();  // your turn, on this hill, from the top
		}
		if (m_finished >= 0 && m_run->t() > m_finished + (m_demo ? 4 : kIdle)) m_demo = true, m_pressed.push_back("new");
	}
	std::vector<std::string> left, now;
	now.swap(m_pressed);
	for (const std::string& k : now)
	{
		if (starts(k, "watch"))
		{
			const Rows rows = table(m_boardMode);
			const size_t n = size_t(std::max(0, std::atoi(k.c_str() + 5)));
			if (n >= rows.size()) continue;
			if (!rows[n]->id.empty())
			{
				fetch(rows[n]->id);
				break;
			}
			if (!rows[n]->keys.empty())
			{
				m_demo = false;
				left.clear();
				start(rows[n]);
				break;
			}
		}
		else if (k == "initials")
		{
			if (m_row && m_finished >= 0) m_entry = std::make_unique<Initials>(m_row->name);
		}
		else if (k == "tune")
		{
			if (m_sound) m_sound->setOn(!m_sound->on());
		}
		else if (k == "week" || k == "ever" || k == "mine")
		{
			if (m_demo) m_passing = k, m_held = m_clock + 15;  // (in the demo: that table stays for a while)
			else m_picked = k;
		}
		else if (k == "restart") start();
		else if (k == "camera") m_view = (m_view + 1) % 3;
		else if (k == "quit")
		{
			if (!m_demo) m_demo = true, start();
		}
		else if (k == "new")
		{
			m_stage = m_demo ? 1 : m_stage + int(m_run->rules.madeIt);
			++m_seed;
			m_attempt = 0;
			start();
		}
		else if (k != "enter" && k != "back")
			left.push_back(k);
	}
	m_pressed = std::move(left);
}

// ---- the picture ------------------------------------------------------------------------------------------------------

void Game::frame(double passed, int width, int height, bool traced)
{
	passed = std::min(std::max(passed, 0.0), 0.1);
	m_clock += passed;
	if (m_board) m_board->poll();
	commands();
	if (m_entry && m_entry->step(std::max(passed, 0.001)) && m_sound) m_sound->click("click");
	m_ahead += passed;
	while (m_ahead >= 0.02) step(), m_ahead -= 0.02;
	if (!m_scene) return;

	const double blend = m_ahead / 0.02;  // between the last two steps: smooth at any rate
	for (size_t k = 0; k < m_mid.size(); k += 7)
	{
		double dot = 0, n = 0;
		for (size_t c = 0; c < 3; ++c) m_mid[k + c] = float(m_before[k + c] + blend * (m_now[k + c] - m_before[k + c]));
		for (size_t c = 3; c < 7; ++c) dot += double(m_before[k + c]) * m_now[k + c];
		for (size_t c = 3; c < 7; ++c)
		{
			const double q = m_before[k + c] + blend * ((dot < 0 ? -1 : 1) * double(m_now[k + c]) - m_before[k + c]);
			m_mid[k + c] = float(q), n += q * q;
		}
		n = 1 / std::sqrt(n);
		for (size_t c = 3; c < 7; ++c) m_mid[k + c] = float(m_mid[k + c] * n);
	}
	const double views[3][3] = {{0, 1.25, 0.36}, {0.75, 1.0, 0.24}, {kPi, 1.2, 0.22}};
	const double* v = views[m_view];
	Scene::Picture p;
	p.links = m_mid.data();
	p.camera = m_scene->follow(m_mid.data(), m_sim.turn(), m_sim.phase(), passed, v[1], v[0], v[2]);
	p.time = m_run->t() + (blend - 1) * 0.02;
	p.pack = m_pack;
	p.ball = m_sim.ballTime() > 0 ? m_sim.ball() : nullptr;
	p.storm = std::min(1.0, std::max(0.0, m_x / m_run->hill.length));
	p.cheer = m_finished >= 0 && m_run->rules.madeIt ? m_run->t() - m_finished : -1;
	p.width = width, p.height = height, p.traced = traced;
	m_scene->draw(p);
	if (m_sound)
		m_sound->tell(m_x / m_run->hill.length, m_sim.phase() != 0, m_run->rules.left * 0.02, m_finished >= 0, true);
}

const Page& Game::paint(double aspect, double seconds)
{
	Page& page = m_page;
	const Run& run = *m_run;
	const Rules& r = run.rules;
	const double t = run.t();
	const bool shown = m_shown;
	const double wide = aspect >= 1.25 ? 720 * aspect : std::max(540.0, 900 * std::min(aspect, 1.0));
	page.clear(wide, wide / aspect);
	const double x = wide / 2, low = page.high;
	const bool narrow = page.narrow();
	m_buttons.clear();
	m_shown = false;
	std::vector<hud::Word> right;
	if (m_pack[1]) right.push_back({"BOOST!", kWhite});
	else if (m_pack[0]) right.push_back({(narrow ? "" : "PRESENT ") + std::string(size_t(std::max(0, m_pack[0])), '*'), kRed});
	if (run.stage > 1) right.push_back({"HILL " + std::to_string(run.stage), kCyan});
	if (m_demo) right.push_back({"DEMO", kCyan});
	else if (m_watching) right.push_back({m_watching->name, kCyan});
	else if (m_mode == kOneFall) right.push_back({(narrow ? "TRY " : "ONE FALL, TRY ") + std::to_string(m_attempt), kCyan});
	const double seconds_ = r.left * 0.02;
	const double under = hud::bar(page, r.score(), r.far, 3.6 * m_speed, m_finished >= 0 ? nullptr : &seconds_, right);
	const double said = std::max(under + 90, page.high * 0.2);
	const std::string total = std::to_string(r.far) + "M + " + std::to_string(r.points) + " POINTS = " + std::to_string(r.score());
	const double top = m_panelTop = narrow ? std::max(under + 20, (page.high - 700) / 2) : std::max(60.0, under + 8);
	if (t < m_addedUntil && m_finished < 0) hud::said(page, m_added, x, under + 14, 2, kCyan);
	const bool board = m_finished >= 0 && !m_demo && !m_watching && t > m_finished + calm();
	if (board && m_entry)
	{
		hud::panel(page, top, top + 510);
		hud::title(page, m_message, x, top + 22, 5, t);
		page.middle(total, x, top + 78, narrow ? 2 : 3, kWhite);
		const Rows& rows = m_top.rows[m_mode];
		const int place = 1 + int(std::find(rows.begin(), rows.end(), m_row) - rows.begin());
		page.middle("NUMBER " + std::to_string(place) + " IN THE TOP 10!", x, top + 122, narrow ? 2.5 : 3, kYellow);
		hud::letters(page, *m_entry, t, top);
		hud::said(page, "UP / DOWN: SPIN   LEFT / RIGHT: NEXT LETTER   SPACE: NONE   ENTER: DONE", x, top + 536, 2, kCyan);
	}
	else if (board)
	{
		m_boardMode = m_mode;
		m_buttons = hud::top10(page, m_mode, table(m_mode), t, m_options.build, m_shared && which() != "mine" ? m_last.row.get() : m_row.get(), top, tabs(), which());
		std::vector<hud::Tab> names = {{"R: RETRY", "restart"}, {r.madeIt ? "N: HARDER HILL!" : "N: OTHER HILL", "new"}};
		if (m_row) names.push_back({"I: LETTERS", "initials"});
		const Buttons more = hud::buttons(page, top + 512, names, false);
		m_buttons.insert(m_buttons.end(), more.begin(), more.end());
		hud::said(page, t < m_noteUntil ? m_note : m_message + "  " + total, x, narrow || low < top + 640 ? top - 26 : low - 34, 2, kYellow);
	}
	else if (m_demo && (std::fmod(t, 20) < 9 || m_clock < m_held) && m_finished < 0)  // (the top 10s come and go while nobody plays)
	{
		const int shows = m_shared && m_board->hasEver ? 2 : 1;
		if (!shown && m_clock >= m_held)
		{
			++m_turn;
			m_boardMode = kModes[m_turn / shows % 2];
			m_passing = m_turn % shows ? "ever" : "week";
		}
		m_shown = true;
		m_buttons = hud::top10(page, m_boardMode, table(m_boardMode), t, m_options.build, nullptr, top, tabs(), which());
	}
	else if (m_finished >= 0)
	{
		hud::said(page, m_message, x, said, 5, kYellow);
		hud::said(page, total, x, said + 76, 3, kWhite);
	}
	else if (t < m_messageUntil)
		hud::said(page, m_message, x, said, 4, kYellow);
	if (m_demo)
	{
		const double y = std::min(low - 60, std::max(top + 540, page.high * 0.80));
		if (std::fmod(seconds, 1.2) < 0.8) hud::said(page, "PRESS SPACE OR AN ARROW TO SKI", x, y - 34, 3, kWhite);
		const std::string tuneLabel = std::string("T: MUSIC ") + ((m_sound && m_sound->on()) ? "ON" : "OFF");
		const Buttons more = hud::buttons(page, y + 14, {{"M: ONE FALL AND YOU'RE OUT", "mode"}, {tuneLabel, "tune"}}, false);
		m_buttons.insert(m_buttons.end(), more.begin(), more.end());
	}
	else if (m_watching)
		hud::said(page, "ANY KEY: BACK", x, low - 40, 2, kCyan);
	else if (m_finished < 0)
		hints(low, x);
	return page;
}
void Game::hints(double low, double x)
{
	if (m_run->t() >= 9 || m_attempt >= 4) return;
	const char* const lines[4] = {"SKI BETWEEN THE FLAGS: EVERY GATE ADDS TIME", "ARROWS: CARVE   DOWN: BRAKE   SPACE: HOLD, LET GO TO JUMP",
								  "IN THE AIR: UP / DOWN FLIP, Q / E SPIN", "F: SNOWBALL   SHIFT: BOOST, WITH A PRESENT   R: RESTART"};
	for (int k = 0; k < 4; ++k) hud::said(m_page, lines[k], x, low - 28 * 4 - 12 + 28 * k, 2, kCyan);
}

}  // namespace ski
}  // namespace b4
