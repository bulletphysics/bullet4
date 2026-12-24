// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Is it still the web game, to the last bit? The computer player's runs, and those of the first table, have to come out as
// they do on https://metamorphysics.ai: the server of the shared top 10 plays every run again and compares.
#include "ski_json.h"
#include "ski_page.h"
#include "ski_sim.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

using namespace b4::ski;

namespace
{
std::string all(const std::string& file)
{
	std::ifstream in(file, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(in), {});
}
struct Known  // made here, and played again by the web page's own code with the same result
{
	uint32_t seed;
	int stage, oneFall;
	double sloppy;
	int score;
	const char* print;
};
const Known kKnown[] = {
	{100, 1, 0, 0, 7090, "d1ed8891"},
	{104, 1, 1, 0.35, 7050, "9d32bc21"},
	{101, 2, 0, 0, 10340, "2c501a6b"},
	{129, 2, 1, 0.35, 8420, "da3469f6"},
	{102, 3, 0, 0.2, 12340, "e15b777f"},
	{114, 3, 1, 0.5, 760, "69177da2"},
	{103, 4, 0, 0.2, 12750, "b6b18add"},
	{119, 4, 1, 0.2, 2520, "abf3e9fc"},
	{148, 1, 0, 0, 26100, "3c5ac22e"},
};
}  // namespace

int main(int argc, char** argv)
{
	const std::string data = argc > 1 ? argv[1] : "data";
	const std::string policy = all(data + "/policy.bin");
	Sim sim;
	Json cpu;
	if (!sim.setPolicy({policy.begin(), policy.end()}) || !Json::parse(all(data + "/cpu.json"), cpu)) return std::printf("no data in %s\n", data.c_str()), 1;
	int bad = 0, runs = 0;
	for (const Known& k : kKnown)
	{
		Run r(sim, k.seed, k.stage, kModes[k.oneFall]);
		Pilot pilot(sim, r.hill, k.sloppy);
		while (!r.rules.over && r.steps < 30000) r.step(pilot.keys(r.t()));
		const bool ok = r.rules.score() == k.score && r.print() == k.print;
		std::printf("%s hill %u, stage %d, %s: score %d, print %s\n", ok ? "same " : "OTHER", k.seed, k.stage, kModes[k.oneFall], r.rules.score(), r.print().c_str());
		++runs, bad += !ok;
	}
	for (const auto& t : readTables(cpu["rows"]))
		for (const RowPtr& row : t.second)
		{
			std::vector<uint8_t> keys;
			bool ok = decode(row->keys, keys);
			Run r(sim, row->seed, int(row->hill), row->mode);
			r.watch(keys);
			while (ok && !r.rules.over && r.steps < 30000) r.step(Want());
			ok = ok && r.rules.score() == row->score && r.rules.far == row->metres && r.rules.madeIt == row->finished;
			if (!ok) std::printf("OTHER %s, %s: score %d, not %lld\n", row->mode.c_str(), row->name.c_str(), r.rules.score(), static_cast<long long>(row->score));
			++runs, bad += !ok;
		}
	std::printf("%d of %d runs as on the web page\n", runs - bad, runs);
	return bad != 0;
}
