// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Everything on the screen that is not the hill: big square pixels, cyan on night blue. The C++ twin of retro.js, hud.js
// and top10.js. A page is a list of rectangles, drawn in one go over the 3D picture.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace b4
{
namespace ski
{
struct Color
{
	uint8_t r, g, b;
};
extern const Color kNight, kCyan, kDim, kWhite, kRed, kYellow, kRows[10];

struct Rect
{
	float x0, y0, x1, y1;
	uint8_t rgba[4];
};
struct Box
{
	double x0, y0, x1, y1;
	bool has(double x, double y) const { return x >= x0 && x <= x1 && y >= y0 && y <= y1; }
};
using Buttons = std::vector<std::pair<std::string, Box>>;  // what it is called, where

class Page  // `wide` x `high` units, whatever the screen has
{
public:
	void clear(double wide_, double high_) { rects.clear(), wide = wide_, high = high_; }
	bool narrow() const { return wide < 900; }
	void box(double x0, double y0, double x1, double y1, Color c, double alpha = 1);
	double text(const std::string& s, double x, double y, double size, Color c, const double* clip = nullptr);
	void middle(const std::string& s, double x, double y, double size, Color c);
	void frame(double x0, double y0, double x1, double y1, double w, Color c);

	std::vector<Rect> rects;
	double wide = 1280, high = 720;
};

struct Row  // of a top 10; keys: the run itself, to watch it
{
	std::string name, mode = "regular", keys, day, build, id;
	int64_t score = 0, metres = 0, hill = 1;
	uint32_t seed = 0;
	bool finished = false;
	bool operator==(const Row& o) const
	{
		return name == o.name && mode == o.mode && keys == o.keys && day == o.day && build == o.build && id == o.id && score == o.score &&
			   metres == o.metres && hill == o.hill && seed == o.seed && finished == o.finished;
	}
};
using RowPtr = std::shared_ptr<Row>;
using Rows = std::vector<RowPtr>;
using Tables = std::map<std::string, Rows>;  // by mode
class Json;
Tables readTables(const Json& rows);

class Wheel  // at: which letter is in front, in letters (2.5: between C and D)
{
public:
	explicit Wheel(char letter = 'A');
	void press(int way);
	void release();
	void letGo(double speed);
	void drag(double letters);
	void turnTo(char letter);
	int step(double dt);  // how many letters clicked past
	bool still() const { return at == goal && !held; }
	char letter() const;

	double at = 0, goal = 0;

private:
	double speed = 0, tau = 0.055, since = 0;
	int held = 0;
};

class Initials  // the three wheels and the button after them (on: 0, 1, 2 or 3), by keys or mouse
{
public:
	explicit Initials(const std::string& name);
	std::string name() const;
	bool still() const;
	void key(const std::string& name, bool down);  // up, down, left, right, enter, back, or a letter
	void touch(double x, double y, double t, int state);  // from the panel's middle and top; state: 1 down, 0 moved, -1 up
	int step(double dt);

	std::vector<Wheel> wheels;
	int on = 0;
	bool done = false;

private:
	bool m_finger = false;
	double m_y = 0, m_start = 0;
	int m_seen = 0;
	std::vector<std::array<double, 2>> m_trail;
};

class Top10  // this computer's own table, kept in a file. Several browsers may have it open: every change reads it first
{
public:
	Top10(Tables first, std::string file);
	int place(const std::string& mode, int64_t score) const;  // 0: too low
	int add(const std::string& mode, const RowPtr& row);
	void rename(const std::string& mode, const RowPtr& row, const std::string& name);

	Tables rows;
	std::string name;
	bool hasName = false;

private:
	void read();
	void save() const;
	std::string m_file;
};

namespace hud
{
struct Word
{
	std::string text;
	Color color;
};
struct Tab
{
	std::string text, key;
};
extern const char* const kCredit[2];
void said(Page& page, const std::string& s, double x, double y, double size, Color c, double alpha = 0.80);
double bar(Page& page, int score, int metres, double speed, const double* left, const std::vector<Word>& right);
Buttons buttons(Page& page, double y, const std::vector<Tab>& names, bool big);
void panel(Page& page, double y0, double y1);
void title(Page& page, const std::string& s, double x, double y, double size, double t);
Buttons top10(Page& page, const std::string& mode, const Rows& rows, double t, const std::string& build, const Row* mine, double y,
			  const std::vector<Tab>& tabs, const std::string& which);
void letters(Page& page, const Initials& entry, double t, double top);
}  // namespace hud

}  // namespace ski
}  // namespace b4
