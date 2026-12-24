// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ski_board.h"

#include "ski_json.h"
#include "ski_sim.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

namespace b4
{
namespace ski
{
namespace
{
constexpr size_t kLargest = 4 << 20;

bool startsWith(const std::string& s, const char* what) { return s.compare(0, std::strlen(what), what) == 0; }
bool isLocal(const std::string& url) { return startsWith(url, "http://localhost:") || startsWith(url, "http://127.0.0.1:"); }
bool plain(const std::string& url)  // nothing a shell could take for more than text
{
	return url.size() < 500 && std::all_of(url.begin(), url.end(), [](unsigned char c) { return std::isalnum(c) || std::strchr(":/._-?=&~", c); });
}

// The address is checked above, the run is in a file of its own: no text from anywhere else gets into the command
bool fetch(const std::string& url, const std::string& body, std::string& out)
{
	namespace fs = std::filesystem;
	std::error_code ec;
	fs::path file;
	std::string cmd = "curl -sSfL --connect-timeout 15 --max-time 45 --max-redirs 5 ";
	cmd += isLocal(url) ? "--proto =http,https " : "--proto =https ";
	if (!body.empty())
	{
		static std::atomic<int> count{0};
		const auto now = std::chrono::system_clock::now().time_since_epoch().count();
		file = fs::temp_directory_path(ec) / ("microduck_ski_" + std::to_string(now) + "_" + std::to_string(count++) + ".txt");
		if (ec || !(std::ofstream(file, std::ios::binary) << body)) return false;
		cmd += "-H \"Content-Type: text/plain;charset=UTF-8\" --data-binary \"@" + file.string() + "\" ";
	}
	cmd += "\"" + url + "\"";
#ifdef _WIN32
	FILE* pipe = popen(("curl.exe" + cmd.substr(4) + " 2>nul").c_str(), "rb");
#else
	FILE* pipe = popen((cmd + " 2>/dev/null").c_str(), "r");
#endif
	bool ok = pipe != nullptr;
	if (pipe)
	{
		char part[4096];
		size_t n;
		while ((n = std::fread(part, 1, sizeof(part), pipe)) > 0)
			if (out.size() < kLargest) out.append(part, n);
		ok = pclose(pipe) == 0 && out.size() < kLargest;
	}
	if (!file.empty()) fs::remove(file, ec);
	return ok;
}
}  // namespace

Board::Board(const std::string& url, const std::string& build) : m_build(build)
{
	if (plain(url) && (startsWith(url, "https://") || isLocal(url))) m_url = url;
}
bool Board::local() const { return isLocal(m_url); }

void Board::ask(const std::string& query, const std::string& body, Answer then)
{
	const std::string url = m_url + (query.empty() ? "" : (m_url.find('?') == std::string::npos ? "?" : "&") + query);
	auto mail = m_mail;
	{
		std::lock_guard<std::mutex> lock(mail->mutex);
		++mail->waiting;
	}
	std::thread([mail, url, body, then]() {
		std::string text;
		auto answer = std::make_shared<Json>();
		const bool reached = fetch(url, body, text) && Json::parse(text, *answer);
		std::lock_guard<std::mutex> lock(mail->mutex);
		mail->arrived.push_back([reached, answer, then]() { then(reached, *answer); });
	}).detach();  // (whoever closes the window does not wait for the net)
}
void Board::poll()
{
	std::vector<std::function<void()>> now;
	{
		std::lock_guard<std::mutex> lock(m_mail->mutex);
		now.swap(m_mail->arrived);
		m_mail->waiting -= int(now.size());
	}
	for (auto& f : now) f();
}
bool Board::busy() const
{
	std::lock_guard<std::mutex> lock(m_mail->mutex);
	return m_mail->waiting > 0;
}

void Board::load(std::function<void(bool)> then)
{
	ask("what=top", "", [this, then](bool reached, const Json& d) {
		if (reached)
		{
			on = d["ok"].isTrue() && d["build"].string == m_build && d["seed"].isWhole(0, 4294967295.0);  // (another version of the game has its own table)
			if (on)
			{
				seed = uint32_t(d["seed"].number);
				m_rows = readTables(d["rows"]);
				hasEver = d["ever"].type == Json::Type::Object;
				m_ever = readTables(d["ever"]);
			}
		}
		if (then) then(reached && on);
	});
}
bool Board::counts(const Run& run) const { return on && run.seed == seed + uint32_t(run.stage) - 1; }

std::string Board::upload(const Run& run, const std::string& name, const std::string& build, const std::string& keys)
{
	return "{\"v\":1,\"build\":" + Json::quote(build) + ",\"seed\":" + std::to_string(run.seed) + ",\"stage\":" + std::to_string(run.stage) +
		   ",\"mode\":" + Json::quote(run.rules.mode) + ",\"keys\":" + Json::quote(keys) + ",\"name\":" + Json::quote(name) +
		   ",\"score\":" + std::to_string(run.rules.score()) + ",\"print\":" + Json::quote(run.print()) + "}";
}
void Board::send(const Run& run, const std::string& name, const std::string& keys, Answer then) { ask("", upload(run, name, m_build, keys), std::move(then)); }

void Board::run(const std::string& id, Answer then)
{
	if (id.empty() || id.size() > 100 || !std::all_of(id.begin(), id.end(), [](unsigned char c) { return std::isalnum(c) || c == '_' || c == '-'; }))
		return then(false, Json());
	ask("what=run&id=" + id, "", std::move(then));
}

Rows Board::table(const std::string& mode, const Tables& first, bool ever) const  // with the computer's runs where nobody is yet
{
	Rows out;
	for (const Tables* t : {ever ? &m_ever : &m_rows, &first})
	{
		const auto it = t->find(mode);
		if (it != t->end()) out.insert(out.end(), it->second.begin(), it->second.end());
	}
	std::stable_sort(out.begin(), out.end(), [](const RowPtr& a, const RowPtr& b) { return a->score > b->score; });
	if (out.size() > 10) out.resize(10);
	return out;
}

}  // namespace ski
}  // namespace b4
