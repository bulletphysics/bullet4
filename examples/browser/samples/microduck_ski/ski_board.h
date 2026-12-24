// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The top 10 that everybody shares, on the web page and here: a server that plays every run again before it counts.
// The C++ twin of board.js. Asks in the background with the system's curl; without a net the game goes on alone.
#pragma once

#include "ski_page.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace b4
{
namespace ski
{
class Json;
class Run;

class Board
{
public:
	using Answer = std::function<void(bool reached, const Json& answer)>;  // called from poll()

	// http(s)://...; plain http only for a stand-in on this computer. An address with anything unusual in it is refused.
	Board(const std::string& url, const std::string& build);
	bool valid() const { return !m_url.empty(); }
	bool local() const;  // a stand-in on this computer, for tests

	void load(std::function<void(bool on)> then);
	void send(const Run& run, const std::string& name, const std::string& keys, Answer then);
	void run(const std::string& id, Answer then);
	void poll();  // once a frame, on the game's thread
	bool busy() const;

	bool counts(const Run& run) const;  // is it on this week's hill (or, after a finish, the one after it)?
	Rows table(const std::string& mode, const Tables& first, bool ever = false) const;
	static std::string upload(const Run& run, const std::string& name, const std::string& build, const std::string& keys);

	bool on = false, hasEver = false;
	uint32_t seed = 0;

private:
	struct Mail  // outlives the board if a request is still on its way
	{
		std::mutex mutex;
		std::vector<std::function<void()>> arrived;
		int waiting = 0;
	};
	void ask(const std::string& query, const std::string& body, Answer then);
	std::string m_url, m_build;
	Tables m_rows, m_ever;
	std::shared_ptr<Mail> m_mail = std::make_shared<Mail>();
};

}  // namespace ski
}  // namespace b4
