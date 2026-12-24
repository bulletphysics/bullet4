// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ski_page.h"

#include "ski_font.h"
#include "ski_json.h"
#include "ski_sim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace b4
{
namespace ski
{
namespace
{
Color hex(double r, double g, double b) { return {uint8_t(jsRound(255 * r)), uint8_t(jsRound(255 * g)), uint8_t(jsRound(255 * b))}; }
int mod(int a, int n) { return ((a % n) + n) % n; }
}  // namespace

const Color kNight = hex(0.020, 0.030, 0.110), kCyan = hex(0, 1, 1), kDim = hex(0, 0.52, 0.55), kWhite = {255, 255, 255},
			kRed = hex(1, 0.30, 0.30), kYellow = hex(1, 0.92, 0.35);
const Color kRows[10] = {hex(1, 1, 1), hex(1, 0.95, 0.45), hex(1, 0.80, 0.30), hex(1, 0.62, 0.35), hex(1, 0.48, 0.48),
						 hex(0.95, 0.45, 0.70), hex(0.80, 0.48, 0.90), hex(0.62, 0.55, 1), hex(0.45, 0.65, 1), hex(0.35, 0.78, 1)};

// ---- the letters: each as few rectangles (left, top, right, bottom in pixels of the font) ------------------------------
namespace
{
struct Glyphs
{
	std::vector<std::array<int, 4>> of[128];
	Glyphs()
	{
		std::istringstream in(kFont);
		std::string line, names;
		std::vector<std::string> rows[16];
		auto finish = [&]() {
			for (size_t k = 0; k < names.size() && k < 16; ++k) of[names[k] & 127] = blocks(rows[k]), rows[k].clear();
			names.clear();
		};
		while (std::getline(in, line))
		{
			if (line.empty()) finish();
			else if (names.empty()) names = line;
			else
			{
				std::istringstream cells(line);
				std::string c;
				for (int k = 0; k < 16 && cells >> c; ++k) rows[k].push_back(c);
			}
		}
		finish();
	}
	static std::vector<std::array<int, 4>> blocks(std::vector<std::string> rows)
	{
		std::vector<std::array<int, 4>> out;
		std::map<std::pair<int, int>, int> open;  // (left, right) of a run of pixels -> the row it began in
		rows.push_back(".......");
		for (int y = 0; y < int(rows.size()); ++y)
		{
			std::vector<std::pair<int, int>> runs;
			const std::string& r = rows[y];
			for (int a = 0; a < int(r.size());)
			{
				int b = a;
				while (b < int(r.size()) && r[b] == '#') ++b;
				if (b > a) runs.push_back({a, b});
				a = std::max(b, a + 1);
			}
			for (auto it = open.begin(); it != open.end();)
				if (std::find(runs.begin(), runs.end(), it->first) == runs.end())
				{
					out.push_back({it->first.first, it->second, it->first.second, y});
					it = open.erase(it);
				}
				else
					++it;
			for (const auto& q : runs) open.emplace(q, y);
		}
		return out;
	}
};
}  // namespace

void Page::box(double x0, double y0, double x1, double y1, Color c, double alpha)
{
	if (rects.size() >= 12000) return;
	rects.push_back({float(x0), float(y0), float(x1), float(y1), {c.r, c.g, c.b, uint8_t(255 * alpha)}});
}
double Page::text(const std::string& s, double x, double y, double size, Color c, const double* clip)
{
	static const Glyphs glyphs;
	for (unsigned char ch : s)
	{
		if (ch >= 'a' && ch <= 'z') ch = uint8_t(ch - 'a' + 'A');
		if (ch < 128)
			for (const auto& g : glyphs.of[ch])
			{
				double t = y + g[1] * size, u = y + g[3] * size;
				if (clip) t = std::max(t, clip[0]), u = std::min(u, clip[1]);
				if (u > t) box(x + g[0] * size, t, x + g[2] * size, u, c);
			}
		x += 8 * size;
	}
	return x;
}
void Page::middle(const std::string& s, double x, double y, double size, Color c)
{
	text(s, x - 4 * size * double(s.size()) + size / 2, y, size, c);
}
void Page::frame(double x0, double y0, double x1, double y1, double w, Color c)
{
	box(x0, y0, x1, y0 + w, c);
	box(x0, y1 - w, x1, y1, c);
	box(x0, y0, x0 + w, y1, c);
	box(x1 - w, y0, x1, y1, c);
}

// ---- three letters on wheels that spin on after you let go -------------------------------------------------------------
namespace
{
const std::string kLetters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ";  // (one step back from A: the space)
constexpr double kCoast = 0.32, kStep = 0.055, kTop = 16;  // [s] to run out after a spin, after a step; [letters/s] of a held key
constexpr double kWheelY = 266, kWheelGap = 132, kWheelHigh = 84, kFlick = 60;  // below the panel's top, from its middle
constexpr Box kSubmit = {-110, 430, 110, 492};
}  // namespace

Wheel::Wheel(char letter) { at = goal = double(std::max<int>(0, int(kLetters.find(letter)))); }
char Wheel::letter() const { return kLetters[mod(int(jsRound(goal)), int(kLetters.size()))]; }
void Wheel::press(int way)
{
	if (held == way) return;
	goal = jsRound(goal) + way;
	tau = kStep, held = way, since = 0;
}
void Wheel::release()
{
	if (held && since > 0.28) letGo(speed);
	held = 0;
}
void Wheel::letGo(double v) { goal = jsRound(at + v * kCoast), tau = kCoast, speed = v; }
void Wheel::drag(double letters) { at += letters, goal = at, held = 0; }
void Wheel::turnTo(char letter)
{
	const int n = int(kLetters.size()), here = int(jsRound(at)), h = n / 2;
	goal = here + mod(int(kLetters.find(letter)) - here + h, n) - h;
	tau = 0.09, held = 0;
}
int Wheel::step(double dt)
{
	const double was = jsRound(at);
	if (held) since += dt;
	if (held && since > 0.28)
	{
		speed += (held * kTop - speed) * (1 - std::exp(-dt / 0.25));
		at += speed * dt;
		goal = at;
	}
	else
	{
		const double d = at - goal, k = std::min(tau, 0.045 + 0.55 * std::fabs(d)), to = goal + d * std::exp(-dt / k);  // (the last half letter snaps into place)
		speed = (to - at) / dt;
		at = std::fabs(to - goal) < 0.01 ? goal : to;
	}
	return int(std::fabs(jsRound(at) - was));
}

Initials::Initials(const std::string& name)
{
	const std::string three = (name + "   ").substr(0, 3);
	for (char c : three) wheels.emplace_back(kLetters.find(c) != std::string::npos ? c : ' ');
}
std::string Initials::name() const
{
	const std::string s = {wheels[0].letter(), wheels[1].letter(), wheels[2].letter()};
	return s == "   " ? "AAA" : s;
}
bool Initials::still() const
{
	return !m_finger && std::all_of(wheels.begin(), wheels.end(), [](const Wheel& w) { return w.still(); });
}
void Initials::key(const std::string& name, bool down)
{
	Wheel& w = wheels[std::min(on, 2)];
	if (name == "up" || name == "down")
	{
		if (!down) w.release();
		else if (on < 3) w.press(name == "up" ? 1 : -1);
		return;
	}
	if (!down) return;
	w.release();
	if (name == "enter") done = true;
	else if (name == "left" || name == "back") on = std::max(on - 1, 0);
	else if (name == "right") on = std::min(on + 1, 3);
	else if (name.size() == 1 && kLetters.find(name[0]) != std::string::npos && on < 3) w.turnTo(name[0]), ++on;
}
void Initials::touch(double x, double y, double t, int state)
{
	if (state > 0)
	{
		const int k = int(jsRound(x / kWheelGap)) + 1;
		if (x >= kSubmit.x0 - 10 && x <= kSubmit.x1 + 10 && y >= kSubmit.y0 - 10 && y <= kSubmit.y1 + 10)
			done = true;
		else if (k >= 0 && k <= 2 && y - kWheelY > -100 && y - kWheelY < kWheelHigh + 70)
		{
			on = k, m_finger = true, m_y = m_start = y;
			m_trail = {{t, y}};
			m_seen = int(jsRound(wheels[k].at));
			wheels[k].drag(0);
		}
	}
	else if (m_finger)
	{
		Wheel& w = wheels[on];
		w.drag((m_y - y) / kFlick);
		m_y = y;
		m_trail.erase(std::remove_if(m_trail.begin(), m_trail.end(), [t](const std::array<double, 2>& p) { return t - p[0] >= 0.10; }), m_trail.end());
		m_trail.push_back({t, y});
		if (state < 0)
		{
			const auto &a = m_trail.front(), &b = m_trail.back();
			if (std::fabs(y - m_start) < 6 && !(y - kWheelY >= 0 && y - kWheelY <= kWheelHigh))  // (a click on an arrow)
				w.press(y < kWheelY ? 1 : -1), w.release();
			else
				w.letGo(std::max(-40.0, std::min(40.0, (a[1] - b[1]) / kFlick / std::max(b[0] - a[0], 0.02))));
			m_finger = false;
		}
	}
}
int Initials::step(double dt)
{
	int n = 0;
	for (int k = 0; k < 3; ++k)
		if (!m_finger || k != on) n += wheels[k].step(dt);
	if (m_finger)
	{
		const int now = int(jsRound(wheels[on].at));
		n += std::abs(now - m_seen);
		m_seen = now;
	}
	return n;
}

// ---- this computer's table --------------------------------------------------------------------------------------------
namespace
{
constexpr size_t kMost = 10;
void order(Rows& rows)
{
	std::stable_sort(rows.begin(), rows.end(), [](const RowPtr& a, const RowPtr& b) { return a->score > b->score; });
	if (rows.size() > kMost) rows.resize(kMost);
}
}  // namespace

Tables readTables(const Json& j)
{
	Tables out;
	for (const auto& mode : j.members)
	{
		Rows& rows = out[mode.first];
		for (const Json& r : mode.second.items)
		{
			if (r["name"].type != Json::Type::String || !r["score"].isWhole(0, 1e9) || !r["metres"].isWhole(0, 1e6) || !r["hill"].isWhole(1, 99) ||
				r["finished"].type != Json::Type::Bool)
				continue;
			auto row = std::make_shared<Row>();
			row->name = r["name"].string.substr(0, 3);
			row->score = int64_t(r["score"].number), row->metres = int64_t(r["metres"].number), row->hill = int64_t(r["hill"].number);
			row->finished = r["finished"].boolean;
			row->mode = r["mode"].string.empty() ? mode.first : r["mode"].string;
			row->seed = r["seed"].isWhole(0, 4294967295.0) ? uint32_t(r["seed"].number) : 0;
			row->keys = r["keys"].string, row->day = r["day"].string, row->build = r["build"].string, row->id = r["id"].string;
			rows.push_back(std::move(row));
		}
		order(rows);
	}
	return out;
}

Top10::Top10(Tables first, std::string file) : rows(std::move(first)), m_file(std::move(file)) { read(); }

void Top10::read()
{
	if (m_file.empty()) return;
	std::ifstream in(m_file, std::ios::binary);
	Json j;
	if (!in || !Json::parse(std::string(std::istreambuf_iterator<char>(in), {}), j)) return;
	Tables t = readTables(j["rows"]);
	if (t.empty()) return;
	rows = std::move(t);
	hasName = j["name"].type == Json::Type::String;
	name = j["name"].string;
}
void Top10::save() const
{
	if (m_file.empty()) return;
	std::ostringstream o;
	o << "{\"name\":" << (hasName ? Json::quote(name) : "null") << ",\"rows\":{";
	const char* comma = "";
	for (const auto& t : rows)
	{
		o << comma << Json::quote(t.first) << ":[";
		const char* c = "";
		for (const RowPtr& r : t.second)
		{
			o << c << "\n{\"name\":" << Json::quote(r->name) << ",\"score\":" << r->score << ",\"metres\":" << r->metres << ",\"hill\":" << r->hill
			  << ",\"finished\":" << (r->finished ? "true" : "false") << ",\"seed\":" << r->seed << ",\"mode\":" << Json::quote(r->mode)
			  << ",\"keys\":" << Json::quote(r->keys) << ",\"day\":" << Json::quote(r->day) << ",\"build\":" << Json::quote(r->build) << "}";
			c = ",";
		}
		o << "]";
		comma = ",";
	}
	o << "}}\n";
	namespace fs = std::filesystem;
	std::error_code ec;
	fs::create_directories(fs::path(m_file).parent_path(), ec);
	const std::string tmp = m_file + ".new";
	{
		std::ofstream out(tmp, std::ios::binary);
		if (!(out << o.str())) return;
	}
	fs::rename(tmp, m_file, ec);
}
int Top10::place(const std::string& mode, int64_t score) const
{
	const auto it = rows.find(mode);
	int k = 1;
	if (it != rows.end())
		for (const RowPtr& r : it->second) k += r->score >= score;
	return k <= int(kMost) && score > 0 ? k : 0;
}
int Top10::add(const std::string& mode, const RowPtr& row)
{
	read();
	const int k = place(mode, row->score);
	if (k)
	{
		Rows& t = rows[mode];
		t.insert(t.begin() + (k - 1), row);
		if (t.size() > kMost) t.resize(kMost);
		save();
	}
	return k;
}
void Top10::rename(const std::string& mode, const RowPtr& row, const std::string& to)
{
	read();
	for (RowPtr& r : rows[mode])
		if (*r == *row)
		{
			r = row;
			break;
		}
	row->name = name = to;
	hasName = true;
	save();
}

// ---- the head-up display ----------------------------------------------------------------------------------------------
namespace hud
{
const char* const kCredit[2] = {"MICRODUCK SKI, MADE WITH METAMORPHYSICS.", "ROBOT: POLLEN ROBOTICS, CC BY-NC-SA 4.0"};
namespace
{
double fit(const Page& page, const std::string& s, double size, double margin = 24)
{
	return std::min(size, (page.wide - margin) / (8 * double(s.size()) + 6));
}
std::string padded(int64_t v, size_t n)
{
	const std::string s = std::to_string(v);
	return s.size() < n ? std::string(n - s.size(), ' ') + s : s;
}
void button(Page& page, const std::string& s, double x0, double y0, double x1, double y1, bool bright = true, double size = 2)
{
	page.box(x0, y0, x1, y1, kNight, 0.92);
	page.frame(x0, y0, x1, y1, 3, bright ? kCyan : kDim);
	page.middle(s, (x0 + x1) / 2, (y0 + y1) / 2 - 3.5 * size, size, bright ? kCyan : kDim);
}
}  // namespace

void said(Page& page, const std::string& s, double x, double y, double size, Color c, double alpha)  // on a dark plate
{
	size = fit(page, s, size);
	const double w = 4 * size * double(s.size()) + 3 * size;
	page.box(x - w, y - 3 * size, x + w, y + 10 * size, kNight, alpha);
	page.middle(s, x, y, size, c);
}
double bar(Page& page, int score, int metres, double speed, const double* left, const std::vector<Word>& right)
{
	const double w = page.wide, x0 = 20;
	const bool narrow = page.narrow();
	const double high = narrow ? 78 : 48;
	page.box(0, 0, w, high, kNight, 0.85);
	page.box(0, high, w, high + 3, kDim);
	double x = page.text(std::to_string(score), x0, 13, 3, kYellow);
	const std::string far = std::to_string(metres) + "M  " + toFixed(speed, 0) + " KM/H";
	if (narrow) page.text(far, x0, 50, 2, kCyan);
	else page.text(far, std::max(x + 30, x0 + 180), 17, 2, kCyan);
	if (left) page.middle(toFixed(*left, 1), w / 2, 10, 4, *left < 6 && std::fmod(*left * 4, 1) < 0.7 ? kRed : kWhite);
	x = w - 20;
	for (size_t k = 0; k < right.size(); ++k)
	{
		const Word& q = right[right.size() - 1 - k];
		if (narrow)
		{
			page.text(q.text, x - 16.0 * double(q.text.size()), 17 + 33.0 * double(k), 2, q.color);
			continue;
		}
		x -= 16.0 * double(q.text.size());
		page.text(q.text, x, 17, 2, q.color);
		x -= 32;
	}
	return high + 3;
}
Buttons buttons(Page& page, double y, const std::vector<Tab>& names, bool big)  // side by side, in as many rows as they need
{
	const double size = big ? 3 : 2, high = big ? 62 : 42, gap = big ? 16 : 24, room = page.wide - 16;
	std::vector<double> wide;
	for (const Tab& n : names) wide.push_back(8 * size * double(n.text.size()) + (big ? 40 : 36));
	std::vector<std::vector<size_t>> rows(1);
	double x = 0;
	for (size_t k = 0; k < names.size(); ++k)
	{
		if (x && x + wide[k] > room) rows.emplace_back(), x = 0;
		rows.back().push_back(k);
		x += wide[k] + gap;
	}
	Buttons out;
	for (const auto& row : rows)
	{
		double all = gap * (double(row.size()) - 1);
		for (size_t k : row) all += wide[k];
		double at = (page.wide - all) / 2;
		for (size_t k : row)
		{
			button(page, names[k].text, at, y, at + wide[k], y + high, true, size);
			out.push_back({names[k].key, {at - gap / 2, y - 6, at + wide[k] + gap / 2, y + high + 6}});
			at += wide[k] + gap;
		}
		y += high + 12;
	}
	return out;
}
void panel(Page& page, double y0, double y1)
{
	const double wide = std::min(880.0, page.wide - 12), x = page.wide / 2;
	page.box(x - wide / 2, y0, x + wide / 2, y1, kNight, 0.96);
	page.frame(x - wide / 2, y0, x + wide / 2, y1, 4, kDim);
}
void title(Page& page, const std::string& s, double x, double y, double size, double t)  // every letter in the next color, and the colors walk on
{
	size = fit(page, s, size, 60);
	x -= 4 * size * double(s.size());
	for (int k = 0; k < int(s.size()); ++k) page.text(s.substr(size_t(k), 1), x + 8 * size * k, y, size, kRows[mod(k - int(std::floor(6 * t)), 10)]);
}
Buttons top10(Page& page, const std::string& mode, const Rows& rows, double t, const std::string& build, const Row* mine, double y,
			  const std::vector<Tab>& tabs, const std::string& which)
{
	const bool narrow = page.narrow();
	const double x = page.wide / 2, left = narrow ? x - 250 : x - 396;
	Buttons out;
	panel(page, y, y + 500);
	if (!tabs.empty())  // whose: a tab for each table
	{
		title(page, mode == kModes[1] ? "ONE FALL TOP 10" : "TOP 10", x, y + 20, 6, t);
		const double wide = narrow ? 160 : 200, gap = 10, x0 = x - (double(tabs.size()) * (wide + gap) - gap) / 2;
		for (size_t k = 0; k < tabs.size(); ++k)
		{
			const double a = x0 + double(k) * (wide + gap);
			if (tabs[k].key == which)
			{
				page.box(a, y + 76, a + wide, y + 112, kCyan);
				page.middle(tabs[k].text, a + wide / 2, y + 87, 2, kNight);
			}
			else
				button(page, tabs[k].text, a, y + 76, a + wide, y + 112, false);
			out.push_back({tabs[k].key, {a - gap / 2, y + 66, a + wide + gap / 2, y + 118}});
		}
	}
	else
	{
		title(page, "TOP 10", x, y + 26, 6, t);
		page.middle(mode == kModes[1] ? "ONE FALL AND YOU'RE OUT" : "REGULAR", x, y + 86, 2, kCyan);
	}
	for (int k = 0; k < 10; ++k)
	{
		const Row* r = k < int(rows.size()) ? rows[size_t(k)].get() : nullptr;
		const double at = y + 126 + 36 * k;
		Color color = kRows[k];
		if (r && mine && (r == mine || (!r->id.empty() && r->id == mine->id))) color = std::fmod(t * 3, 1) < 0.6 ? kWhite : kCyan;
		page.text(padded(k + 1, 2), left, at, 3, color);
		if (!r)
		{
			page.text("...", left + (narrow ? 62 : 78), at, 3, kDim);
			continue;
		}
		page.text(r->name, left + (narrow ? 62 : 78), at, 3, color);
		page.text(padded(r->score, 7), left + (narrow ? 134 : 168), at, 3, color);
		page.text(padded(r->metres, 4) + "M", left + (narrow ? 316 : 358), at, 3, color);
		const std::string more = std::string(r->finished ? narrow ? "*" : "FINISH!" : "") + (r->hill > 1 ? (narrow ? "H" : "  HILL ") + std::to_string(r->hill) : "");
		page.text(more, left + (narrow ? 446 : 504), at + 4, 2, color);
		if (!r->id.empty() || (!r->keys.empty() && r->build == build))
		{
			out.push_back({"watch" + std::to_string(k), {left - 20, at - 8, x + (narrow ? 250 : 396), at + 28}});
			if (!narrow && more.size() < 8) page.text("WATCH", left + 644, at + 4, 2, kDim);
		}
	}
	if (narrow && out.size() > tabs.size()) page.text("CLICK A ROW TO WATCH THAT RUN", left, y + 480, 1.5, kDim);
	const std::string s = narrow ? "ARXIV PAPER" : "PAPER: ARXIV 2612.29337";
	const double size = narrow ? 1.5 : 2, wide = 8 * size * double(s.size()), from = narrow ? x + 250 - wide : x - wide / 2;
	page.text(s, from, y + (narrow ? 480 : 477), size, kDim);
	out.push_back({"paper", {from - 12, y + 472, from + wide + 12, y + 506}});
	return out;
}
void letters(Page& page, const Initials& entry, double t, double top)  // as on wheels behind small windows
{
	const double m = page.wide / 2, y = top + kWheelY, clip[2] = {y - 12, y + kWheelHigh + 12};
	for (int k = 0; k < 3; ++k)
	{
		const Wheel& w = entry.wheels[size_t(k)];
		const double x = m + (k - 1) * kWheelGap;
		const bool on = k == entry.on;
		for (int i = int(std::floor(w.at)); i <= int(std::floor(w.at)) + 1; ++i)
			page.text(std::string(1, kLetters[size_t(mod(i, int(kLetters.size())))]), x - 42, y + (i - w.at) * 108, 12, on ? kCyan : kDim, clip);
		if (on)
		{
			page.text("^", x - 17.5, y - 54, 5, kCyan);
			page.text("~", x - 17.5, y + kWheelHigh + 22, 5, kCyan);
		}
		else
			page.box(x - 57, y + kWheelHigh + 22, x + 57, y + kWheelHigh + 31, kDim);
	}
	button(page, "SUBMIT", m + kSubmit.x0, top + kSubmit.y0, m + kSubmit.x1, top + kSubmit.y1, entry.on == 3 || std::fmod(t * 2, 1) < 0.7, 3);
}
}  // namespace hud

}  // namespace ski
}  // namespace b4
