// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The skiing Microduck without any drawing: the simulation, the hill, the rules, one run, its replay as text and the
// computer player. The C++ twin of core.js, rules.js, run.js, replay.js and pilot.js on https://metamorphysics.ai.
//
// core/ is the web game's own source: the original CUDA code (ski.cu: gen/device.inc, gen/hill.inc) and tds_bake's
// kernels, compiled as C++. The server of the shared top 10 plays every run again with the same source and takes it only
// if every bit of every step is the same, so do not change anything in core/, the policy or the rules.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace b4
{
namespace ski
{
// What the simulation counts (the order of its log)
enum Log
{
	kFalls, kTimeouts, kEpisodes, kSteps, kHeading, kSpeed, kAir, kJumps, kPop, kLanded, kAirs, kReward, kHeight, kAirtime,
	kSpins, kSpinsLanded, kFlips, kFlipsLanded, kRises, kRisen, kRiseTime, kDown, kLean, kTurning, kTurn, kCrashes, kStones,
	kBunnies, kGifts, kBoosts, kThrown, kHits, kNumLogs
};
constexpr int kLinks = 18, kSkiLeft = 6, kSkiRight = 17;

struct HillShape
{
	float slope = 0.30f, bump = 0.010f, kick = 1.0f, wind = 0.95f, hard = 1.0f;
};
HillShape hillOf(int stage);  // harder with every finish

// As the simulation sees it: heights, the course, ramps, pines, gates, stones, bunnies, presents
class Hill
{
public:
	Hill() = default;
	Hill(const HillShape& shape, uint32_t seed_);
	double height(double x, double y) const;
	void heights(int n, const float* xy, float* out3, bool ramps = true) const;  // height and slopes at n places
	void course(double x, double out3[3]) const;  // y of the middle line, its slope, its curvature
	double courseY(double x) const;
	double courseSlope(double x) const;
	double lane(double x) const;  // the free line's distance from the middle line, + to the left
	void kicker(int cell, double out5[5]) const;  // x, y, cos, sin, height
	bool pine(int i, int side, double out3[3]) const;
	bool gate(int i, double out5[5]) const;
	bool stone(int i, int j, double out3[3]) const;
	bool gift(int i, double out2[2]) const;
	bool bunny(int i, int j, double t, double out4[4]) const;  // x, y, its hop's height, +1 looks left

	double length = 0.0;
	uint32_t seed = 0;

private:
	float m_p5[5] = {};
};

// The one duck (the core keeps its state in static memory)
class Sim
{
public:
	bool setPolicy(const std::vector<uint8_t>& bytes);
	static int policyBytes();
	Hill reset(const HillShape& shape, uint32_t seed);
	void step(int steer, int jump, int trick, int brake);
	const float* state() const;
	int stateSize() const;
	const float* links() const;  // 7 numbers each: x y z, qx qy qz qw
	const float* logs() const;
	int phase() const;
	double turn() const;
	const int* contact() const;
	double want() const;
	const int* pack() const;  // presents, boost, last present, bunnies gone (2 words)
	const float* ball() const;
	int ballTime() const;
};

struct Say
{
	std::string text;
	double seconds = 0.0;
	explicit operator bool() const { return !text.empty(); }
};

extern const char* const kModes[2];  // "regular", "one fall"

class Rules
{
public:
	Rules() = default;
	Rules(const Hill& hill, const std::string& mode_);
	int score() const { return 10 * far + points; }
	Say step(double x, double y, const double* now);  // after a step: where the duck is and what happened

	std::string mode, added;
	int left = 0, steps = 0, points = 0, falls = 0, far = 0;
	bool over = false, madeIt = false;

private:
	struct Gate
	{
		double v[5];
	};
	void through(double wasX, double wasY, double x, double y);
	Say events(const double* now);
	double m_length = 0.0, m_at[2] = {};
	bool m_hasAt = false;
	std::vector<Gate> m_gates;
	int m_gate = 0, m_combo = 0, m_passed = 0;
};

struct Want
{
	int steer = 0, jump = 0, trick = 0, brake = 0;
};
uint8_t packKeys(const Want& w);
Want unpackKeys(uint8_t b);
std::string encode(const std::vector<uint8_t>& keys);  // run lengths, base64
bool decode(const std::string& text, std::vector<uint8_t>& keys, int limit = 60 * 50 * 10);

// One run down one hill: the simulation, the rules and the keys
class Run
{
public:
	Run(Sim& sim, uint32_t seed_, int stage_ = 1, const std::string& mode = kModes[0]);
	void watch(std::vector<uint8_t> keys) { m_watch = std::move(keys), m_watching = true; }
	Say step(Want want);  // the next 20 ms
	std::string print() const;  // a fingerprint of every state up to the end
	double t() const { return steps * 0.02; }

	uint32_t seed;
	int stage;
	Hill hill;
	Rules rules;
	std::vector<uint8_t> keys;
	std::vector<int> trail;  // at every whole metre: the step it got there, how far to the side [cm]
	bool air = false;
	int steps = 0;

private:
	Sim& m_sim;
	std::vector<uint8_t> m_watch;
	bool m_watching = false;
	float m_logs[kNumLogs] = {};
	uint32_t m_sum = 0x811c9dc5u;
};

// The computer player: follows the free line through the gates, takes the ramps, throws, boosts, brakes
class Pilot
{
public:
	Pilot(const Sim& sim, const Hill& hill, double sloppy = 0.0) : m_sim(sim), m_hill(hill), m_sloppy(sloppy) {}
	Want keys(double t);

private:
	struct Line
	{
		double to;
		int act;
		bool brake;
	};
	const std::vector<double>& ramp(int cell);
	Line line(double t, double x, double y, double speed, double course, bool onRamp, double ramp);
	const Sim& m_sim;
	Hill m_hill;
	double m_sloppy;
	int m_count = -1, m_last = -1;
	double m_threw = -99.0;
	std::map<int, std::vector<double>> m_ramps;
};

double jsRound(double x);                      // Math.round
std::string toFixed(double x, int digits);     // Number.toFixed

}  // namespace ski
}  // namespace b4
