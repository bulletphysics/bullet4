// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ski_sim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

// core/ski_core.cpp and core/gen/hill.inc
extern "C"
{
	float* web_policy();
	int web_policy_size();
	int web_obs_size();
	float* web_state();
	int web_state_size();
	float* web_links();
	float* web_command();
	float* web_logs();
	int* web_env(int what);
	void web_reset(unsigned start, unsigned seed, float slope, float bump, float kick, float wind, float hard);
	void web_step();
	void web_heights(const float* p5, unsigned seed, int n, const float* xy, float* out, int ramps);
	void ski_kicker(const float* p5, unsigned seed, int cell, float* out5);
	void ski_course(const float* p5, unsigned seed, int n, const float* x, float* out3);
	int ski_pine(const float* p5, unsigned seed, int i, int side, float* out3);
	void ski_lane(const float* p5, unsigned seed, int n, const float* x, float* d);
	int ski_gate(const float* p5, unsigned seed, int i, float* out5);
	int ski_stone(const float* p5, unsigned seed, int i, int j, float* out3);
	int ski_bunny(const float* p5, unsigned seed, int i, int j, float t, float* out4);
	float ski_length();
	int ski_gift(const float* p5, unsigned seed, int i, float* out2);
}

namespace b4
{
namespace ski
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
double wrap(double a) { return a - 2 * kPi * std::floor(a / (2 * kPi) + 0.5); }
double clip(double x, double a, double b) { return std::min(b, std::max(a, x)); }
template <int N>
bool give(int there, const float (&v)[N], double* out)
{
	if (!there) return false;
	for (int i = 0; i < N; ++i) out[i] = v[i];
	return true;
}
}  // namespace

double jsRound(double x)
{
	const double r = std::floor(x);
	return x - r >= 0.5 ? r + 1 : r;
}

std::string toFixed(double x, int digits)
{
	char s[64];
	double p = 1;
	for (int i = 0; i < digits; ++i) p *= 10;
	const double up = std::floor(x * p) + 0.5;
	if (x * p == up && std::fma(x, p, -up) == 0.0) x = (up + 0.5) / p;  // (JavaScript rounds an exact half up, printf to even)
	std::snprintf(s, sizeof(s), "%.*f", digits, x);
	return s;
}

HillShape hillOf(int stage)
{
	HillShape h;
	h.hard = float(std::min(1.0 + 0.25 * (stage - 1), 1.75));
	return h;
}

// ---- the hill -------------------------------------------------------------------------------------------------------

Hill::Hill(const HillShape& s, uint32_t seed_) : length(ski_length()), seed(seed_)
{
	const float v[5] = {s.slope, s.bump, s.kick, s.wind, s.hard};
	std::memcpy(m_p5, v, sizeof(v));
}
void Hill::heights(int n, const float* xy, float* out3, bool ramps) const { web_heights(m_p5, seed, n, xy, out3, ramps); }
double Hill::height(double x, double y) const
{
	const float xy[2] = {float(x), float(y)};
	float h[3];
	heights(1, xy, h);
	return h[0];
}
void Hill::course(double x, double out3[3]) const
{
	const float at = float(x);
	float o[3];
	ski_course(m_p5, seed, 1, &at, o);
	give(1, o, out3);
}
double Hill::courseY(double x) const
{
	double c[3];
	course(x, c);
	return c[0];
}
double Hill::courseSlope(double x) const
{
	double c[3];
	course(x, c);
	return c[1];
}
double Hill::lane(double x) const
{
	const float at = float(x);
	float d;
	ski_lane(m_p5, seed, 1, &at, &d);
	return d;
}
void Hill::kicker(int cell, double out5[5]) const
{
	float v[5];
	ski_kicker(m_p5, seed, cell, v);
	give(1, v, out5);
}
bool Hill::pine(int i, int side, double out3[3]) const
{
	float v[3];
	return give(ski_pine(m_p5, seed, i, side, v), v, out3);
}
bool Hill::gate(int i, double out5[5]) const
{
	float v[5];
	return give(ski_gate(m_p5, seed, i, v), v, out5);
}
bool Hill::stone(int i, int j, double out3[3]) const
{
	float v[3];
	return give(ski_stone(m_p5, seed, i, j, v), v, out3);
}
bool Hill::gift(int i, double out2[2]) const
{
	float v[2];
	return give(ski_gift(m_p5, seed, i, v), v, out2);
}
bool Hill::bunny(int i, int j, double t, double out4[4]) const
{
	float v[4];
	return give(ski_bunny(m_p5, seed, i, j, float(t), v), v, out4);
}

// ---- the duck -------------------------------------------------------------------------------------------------------

int Sim::policyBytes() { return 4 * (web_policy_size() + 2 * web_obs_size()); }
bool Sim::setPolicy(const std::vector<uint8_t>& bytes)
{
	if (int(bytes.size()) != policyBytes()) return false;
	std::memcpy(web_policy(), bytes.data(), bytes.size());
	return true;
}
Hill Sim::reset(const HillShape& s, uint32_t seed)
{
	web_reset(1, seed, s.slope, s.bump, s.kick, s.wind, s.hard);
	return Hill(s, seed);
}
void Sim::step(int steer, int jump, int trick, int brake)
{
	float* c = web_command();
	c[0] = float(steer), c[1] = float(jump), c[2] = float(trick), c[3] = 0.f, c[4] = float(brake);
	web_step();
}
const float* Sim::state() const { return web_state(); }
int Sim::stateSize() const { return web_state_size(); }
const float* Sim::links() const { return web_links(); }
const float* Sim::logs() const { return web_logs(); }
int Sim::phase() const { return *web_env(0); }
double Sim::turn() const { return *reinterpret_cast<const float*>(web_env(1)); }
const int* Sim::contact() const { return web_env(2); }
double Sim::want() const { return *reinterpret_cast<const float*>(web_env(3)); }
const int* Sim::pack() const { return web_env(4); }
const float* Sim::ball() const { return reinterpret_cast<const float*>(web_env(5)); }
int Sim::ballTime() const { return web_env(5)[6]; }

// ---- the rules: the clock, the gates, the points --------------------------------------------------------------------

const char* const kModes[2] = {"regular", "one fall"};
namespace
{
constexpr double kStartTime = 20.0, kGateTime[2] = {4.0, 2.2};
constexpr int kSpin = 300, kFlip = 500, kBunny = 150, kFinish = 5000, kSecondLeft = 100, kMostInARow = 5;
}  // namespace

Rules::Rules(const Hill& hill, const std::string& mode_) : mode(mode_), left(int(jsRound(50 * kStartTime))), m_length(hill.length)
{
	Gate g;
	for (int i = 0; i <= int(std::floor(hill.length / 5)); ++i)
		if (hill.gate(i, g.v)) m_gates.push_back(g);
}

Say Rules::step(double x, double y, const double* now)
{
	if (over) return {};
	const double wasX = m_hasAt ? m_at[0] : x, wasY = m_hasAt ? m_at[1] : y;
	m_at[0] = x, m_at[1] = y, m_hasAt = true;
	++steps;
	Say say = events(now);
	far = std::max(far, int(std::trunc(std::min(x, m_length))));
	through(wasX, wasY, x, y);
	--left;
	if (mode == kModes[1] && falls)
	{
		over = true;
		say = {"Out!  " + std::to_string(int(std::trunc(100 * far / m_length))) + "%", 1e9};
	}
	else if (x > m_length || left <= 0)
	{
		over = true;
		madeIt = x > m_length;
		if (madeIt) points += kFinish + kSecondLeft * int(std::floor(left / 50.0));
		say = {madeIt ? "FINISH!!!" : "Time's up!", 1e9};
	}
	return say;
}

void Rules::through(double wasX, double wasY, double x, double y)
{
	added.clear();
	while (m_gate < int(m_gates.size()))
	{
		const double *g = m_gates[m_gate].v, gx = g[0], gy = g[1], c = g[2], s = g[3], half = g[4];
		const double a = (wasX - gx) * c + (wasY - gy) * s, b = (x - gx) * c + (y - gy) * s;
		if (b < 0) return;
		const double f = a < 0 ? a / (a - b) : 1.0;
		const double side = -(wasX + f * (x - wasX) - gx) * s + (wasY + f * (y - wasY) - gy) * c;
		++m_gate;
		if (std::fabs(side) <= half)
		{
			const int more = int(jsRound(50 * (kGateTime[0] + (kGateTime[1] - kGateTime[0]) * gx / m_length)));
			++m_combo;
			++m_passed;
			const int won = 100 * std::min(m_combo, kMostInARow);
			left += more;
			points += won;
			added = "+" + toFixed(more * 0.02, 1) + " s   +" + std::to_string(won) +
					(m_combo > 1 ? "   " + std::to_string(m_combo) + " in a row" : "");
		}
		else
		{
			m_combo = 0;
			added = "missed the gate";
		}
	}
}

Say Rules::events(const double* n)
{
	Say say;
	if (n[kBoosts] > 0) say = {"Whoosh!", 0.8};
	if (n[kGifts] > 0) say = {"A present!", 1.2};
	if (n[kHits] > 0)
	{
		points += kBunny;
		say = {"Bunny gone!  +" + std::to_string(kBunny), 1.0};
	}
	if (n[kEpisodes] > 0)
		say = {"Back on the track!", 1.6};
	else if (n[kFalls] > 0)
	{
		++falls;
		say = {n[kBunnies] > 0 ? "Bunny!" : n[kStones] > 0 ? "Ouch, a stone!" : n[kCrashes] > 0 ? "Into the pine!" : "Wipeout!", 1.6};
	}
	else if (n[kRisen] > 0)
		say = {"Up again!", 0.8};
	else if (n[kSpinsLanded] > 0)
	{
		points += kSpin;
		say = {"Spin landed  +" + std::to_string(kSpin), 1.6};
	}
	else if (n[kFlipsLanded] > 0)
	{
		points += kFlip;
		say = {"Flip landed  +" + std::to_string(kFlip), 1.6};
	}
	else if (n[kAirs] > 0 && n[kAirtime] >= 0.4)
	{
		const int won = int(jsRound(100 * n[kAirtime]));
		points += won;
		say = {"Air " + toFixed(n[kAirtime], 1) + " s  +" + std::to_string(won), 1.0};
	}
	return say;
}

// ---- a run as a short text: one byte a step, run lengths, base64 -----------------------------------------------------

uint8_t packKeys(const Want& w) { return uint8_t((w.steer + 1) | (w.jump ? 4 : 0) | w.trick << 3 | (w.brake ? 64 : 0)); }
Want unpackKeys(uint8_t b)
{
	Want w;
	w.steer = (b & 3) - 1, w.jump = b >> 2 & 1, w.trick = b >> 3 & 7, w.brake = b >> 6 & 1;
	return w;
}

static const char kBase64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string encode(const std::vector<uint8_t>& keys)
{
	std::vector<uint8_t> raw;
	for (size_t i = 0; i < keys.size();)
	{
		size_t j = i;
		while (j < keys.size() && keys[j] == keys[i]) ++j;
		raw.push_back(keys[i]);
		size_t n = j - i;
		for (; n > 127; n >>= 7) raw.push_back(uint8_t((n & 127) | 128));
		raw.push_back(uint8_t(n));
		i = j;
	}
	std::string out;
	for (size_t i = 0; i < raw.size(); i += 3)
	{
		const size_t n = std::min<size_t>(3, raw.size() - i);
		const uint32_t v = raw[i] << 16 | (n > 1 ? raw[i + 1] << 8 : 0) | (n > 2 ? raw[i + 2] : 0);
		for (size_t k = 0; k <= n; ++k) out += kBase64[v >> (18 - 6 * k) & 63];
	}
	return out;
}

bool decode(const std::string& text, std::vector<uint8_t>& keys, int limit)
{
	keys.clear();
	std::vector<uint8_t> raw;
	uint32_t v = 0;
	int bits = 0;
	std::string s = text;
	while (!s.empty() && s.back() == '=') s.pop_back();
	if (s.size() % 4 == 1) return false;
	for (char c : s)
	{
		const char* p = std::strchr(kBase64, c);
		if (!c || !p) return false;
		v = v << 6 | uint32_t(p - kBase64);
		if ((bits += 6) >= 8) raw.push_back(uint8_t(v >> (bits -= 8)));
	}
	for (size_t i = 0; i < raw.size();)
	{
		const uint8_t b = raw[i++];
		uint32_t n = 0;
		int shift = 0;
		uint8_t q;
		do
		{
			if (i >= raw.size()) return false;
			q = raw[i++];
			n |= uint32_t(q & 127) << shift;
			shift += 7;
		} while (q > 127 && shift < 28);
		if ((b & 3) == 3 || (b >> 3 & 7) > 6 || b > 127 || n == 0 || keys.size() + n > size_t(limit)) return false;
		keys.insert(keys.end(), n, b);
	}
	return !keys.empty();
}

// ---- one run ---------------------------------------------------------------------------------------------------------

Run::Run(Sim& sim, uint32_t seed_, int stage_, const std::string& mode) : seed(seed_), stage(stage_), m_sim(sim)
{
	hill = sim.reset(hillOf(stage), seed);
	rules = Rules(hill, mode);
}

Say Run::step(Want k)
{
	if (m_watching) k = unpackKeys(keys.size() < m_watch.size() ? m_watch[keys.size()] : 1);
	const bool over = rules.over;
	if (over)
		k = Want();
	else
		keys.push_back(packKeys(k));
	m_sim.step(k.steer, k.jump, k.trick, k.brake);
	const float* state = m_sim.state();
	if (!over)
		for (int i = 0; i < m_sim.stateSize(); ++i)
		{
			uint32_t bits;
			std::memcpy(&bits, state + i, 4);
			m_sum = (m_sum ^ bits) * 16777619u;
		}
	++steps;
	if (!over && state[4] >= trail.size() / 2 + 1.0)
	{
		trail.push_back(steps);
		trail.push_back(int(jsRound(100.0 * state[5])));
	}
	air = !m_sim.contact()[0] && !m_sim.contact()[1];
	double now[kNumLogs];
	const float* logs = m_sim.logs();
	for (int i = 0; i < kNumLogs; ++i)
	{
		now[i] = double(logs[i]) - double(m_logs[i]);
		m_logs[i] = logs[i];
	}
	return rules.step(state[4], state[5], now);
}

std::string Run::print() const
{
	char s[16];
	std::snprintf(s, sizeof(s), "%08x", m_sum);
	return s;
}

// ---- the computer player ----------------------------------------------------------------------------------------------

const std::vector<double>& Pilot::ramp(int cell)
{
	auto it = m_ramps.find(cell);
	if (it == m_ramps.end())
	{
		it = m_ramps.emplace(cell, std::vector<double>(5)).first;
		m_hill.kicker(cell, it->second.data());
	}
	return it->second;
}

Pilot::Line Pilot::line(double t, double x, double y, double speed, double course, bool onRamp, double ramp)
{
	const int* pack = m_sim.pack();
	const double v = std::max(speed, 1.0), c = std::cos(course);
	double xs[19], ys[19], head[18], bend[15], m[3];
	for (int k = 0; k < 19; ++k)
	{
		const double q = x + c * 0.2 * k;
		m_hill.course(q, m);
		xs[k] = q;
		ys[k] = m[0] + m_hill.lane(q) * std::sqrt(1 + m[1] * m[1]);
	}
	for (int k = 0; k < 18; ++k) head[k] = std::atan2(ys[k + 1] - ys[k], xs[k + 1] - xs[k]);
	for (int k = 0; k < 15; ++k)
		bend[k] = (std::fabs(head[k + 1] - head[k]) + std::fabs(head[k + 2] - head[k + 1]) + std::fabs(head[k + 3] - head[k + 2])) / 3 / 0.2;
	const double fast = std::sqrt((m_sloppy ? 7.5 : 5.5) / std::max(*std::max_element(bend, bend + 12), 0.12));
	const double near = *std::max_element(bend, bend + 8);
	const double ahead = !onRamp ? std::max(0.9, 0.40 + 0.40 * v) : clip(ramp + 1.6 + 0.75 * v, 1.2, 5.5);
	const double xa = x + ahead * c;
	double at[3];
	m_hill.course(xa, at);
	const double ya = at[0], da = at[1];
	double d = m_hill.lane(xa) + m_sloppy * (std::sin(0.9 * t) + 0.6 * std::sin(2.3 * t));
	int act = 0;
	const double vx = std::max(speed * c, 1.0);
	const int here = int(std::trunc(x / 10));
	for (int cell = here; cell <= here + 1; ++cell)
		for (int j = 0; j < 2; ++j)
		{
			const int k = 2 * cell + j;
			double b[4], late[4] = {};
			if (!(k >= 0 && k < 64 && !(uint32_t(pack[3 + (k >> 5)]) >> (k & 31) & 1)) || !m_hill.bunny(cell, j, t, b)) continue;
			if (!(b[0] - x > 0.2 && b[0] - x < (m_sloppy ? 2.5 : 5.0))) continue;
			m_hill.bunny(cell, j, t + (b[0] - x) / vx, late);
			m_hill.course(b[0], m);
			if (std::fabs((late[1] - m[0]) / std::sqrt(1 + m[1] * m[1]) - m_hill.lane(b[0])) < 0.42)
			{
				if (t - m_threw > 0.7)
					act = 6, m_threw = t;
				else if (b[0] - x < 2.5)
					d -= 0.45 * late[3];
			}
		}
	if (!act && pack[0] > 0 && pack[1] == 0 && near < 0.12 && speed < 3.6 && x < 0.6 * m_hill.length) act = 5;
	return {std::atan2(ya + d * std::sqrt(1 + da * da) - y, xa - x), act, !onRamp && v > fast + 0.15};
}

Want Pilot::keys(double t)
{
	static const int kTricks[4] = {3, 1, 4, 2};
	const float* s = m_sim.state();
	const double x = s[4], y = s[5], vx = s[25], vy = s[26], course = std::atan2(vy, vx), speed = std::hypot(vx, vy);
	int cell = int(std::floor(x / 10));
	double along = -99, side = 0;
	const double* k = nullptr;
	for (int c = cell, last = cell + 1; c <= last; ++c)
	{
		const std::vector<double>& q = ramp(c);
		const double a = (x - q[0]) * q[2] + (y - q[1]) * q[3];
		if (q[4] > 0 && a < 2.4)
		{
			k = q.data(), cell = c, along = a, side = -(x - q[0]) * q[3] + (y - q[1]) * q[2];
			break;
		}
	}
	double to;
	Want w;
	if (along > -2.2 && std::fabs(side) < 1.2)
	{
		if (cell != m_last) m_last = cell, ++m_count;
		const double way = std::atan2(k[3], k[2]);
		to = way - (along < 0 ? clip(1.3 * side / std::max(-along, 0.8), -0.6, 0.6) : 0);
		if (std::fabs(side) < 0.7) to = way + clip(wrap(line(t, x, y, speed, course, true, -along).to - way), -0.30, 0.30);
		w.jump = along > -0.6 && along < 1.42 ? 1 : 0;
		w.trick = along > 1.5 ? kTricks[m_count % 4] : 0;
	}
	else
	{
		const Line l = line(t, x, y, speed, course, false, 0);
		to = l.to, w.trick = l.act, w.brake = l.brake;
	}
	const double d = wrap(to - m_sim.want());
	w.steer = std::fabs(d) > 0.10 ? (d > 0 ? 1 : -1) : 0;
	return w;
}

}  // namespace ski
}  // namespace b4
