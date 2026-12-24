// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native frontend to TDS world_codegen, kernel_loader and KernelBatch.
#include "WorldInput.h"
#include "utils/kernel_batch.hpp"
#include "utils/kernel_loader.hpp"
#include "utils/kernel_nvrtc.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <set>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

void generateWorld(const std::string& world, const std::string& directory, int segmentKB);

namespace
{
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Options
{
	std::string command, input, solver;
	fs::path output;
	std::vector<std::string> backends, precisions;
	std::vector<int> worlds;
	int frames = 100, segmentKB = 256, device = 0;
	bool sources = false, force = false, json = false, fixed = false;
	bool nesterov = false;
};

void usage()
{
	std::cout << R"(tds_bake bake MODEL [--output DIR] [--sources-only] [--force] [--max-segment-kb N]
tds_bake info MODEL [--json]
tds_bake bench MODEL [--num-worlds N ...] [--frames N]
tds_bake example ROBOT.urdf [--fixed-base] [--solver external|tds]
tds_bake list

MODEL is a URDF, a TDS world JSON file, or a directory of generated kernels.
A URDF defaults to a floating base and external contacts. Use example to
print an editable JSON world, or pass --fixed-base or --solver directly.
--nesterov enables projected momentum for solver tds at bake time.
bake and bench accept --backend cuda|serial|openmp and --precision float|double
(one or more values each). Defaults are cuda and float. --device N selects a GPU.
--sources-only writes kernels.json, kernels_cpu.cpp and kernels_cuda.cu.
)";
}

Options parse(int argc, char** argv)
{
	Options o;
	if (argc<2 || std::string(argv[1])=="--help" || std::string(argv[1])=="-h")
	{
		usage();
		std::exit(0);
	}
	o.command = argv[1];
	if (o.command=="list" && argc==2) return o;
	if (o.command!="example" && o.command!="bake" && o.command!="info" && o.command!="bench")
		throw std::invalid_argument("expected bake, info, bench, example or list (see --help)");
	if (argc<3) throw std::invalid_argument("supply a URDF, a world JSON file or a baked directory");
	o.input = argv[2];
	for (int i=3; i<argc; ++i)
	{
		std::string a = argv[i];
		auto next = [&]() -> std::string {
			if (++i>=argc) throw std::invalid_argument("missing value for "+a);
			return argv[i];
		};
		auto more = [&]() { return i+1<argc && argv[i+1][0]!='-'; };
		auto number = [&](int minimum=1) {
			auto s = next();
			int n;
			auto end = s.data()+s.size();
			auto result = std::from_chars(s.data(),end,n);
			if (result.ec!=std::errc() || result.ptr!=end || n<minimum)
				throw std::invalid_argument("invalid number for "+a);
			return n;
		};
		if (a=="--output") o.output = next();
		else if (a=="--sources-only" && o.command=="bake") o.sources = true;
		else if (a=="--json" && o.command=="info") o.json = true;
		else if (a=="--force") o.force = true;
		else if (a=="--fixed-base") o.fixed = true;
		else if (a=="--nesterov") o.nesterov = true;
		else if (a=="--solver") o.solver = next();
		else if (a=="--max-segment-kb") o.segmentKB = number(0);
		else if (a=="--device") o.device = number(0);
		else if (a=="--frames" && o.command=="bench") o.frames = number();
		else if (a=="--num-worlds" && o.command=="bench")
		{
			do o.worlds.push_back(number()); while (more());
		}
		else if (a=="--backend")
		{
			do
			{
				auto b = next();
				tds::kernel_backend_from_string(b);
				o.backends.push_back(b);
			} while (more());
		}
		else if (a=="--precision")
		{
			do
			{
				auto p = next();
				if (p!="float" && p!="double") throw std::invalid_argument("expected float or double");
				o.precisions.push_back(p);
			} while (more());
		}
		else throw std::invalid_argument("unexpected option "+a);
	}
	if (o.backends.empty()) o.backends.push_back("cuda");
	if (o.precisions.empty()) o.precisions.push_back("float");
	if (o.worlds.empty()) o.worlds.push_back(1024);
	return o;
}

fs::path cache()
{
	if (auto* path = std::getenv("TDS_BAKE_CACHE")) return fs::path(path)/"native";
	auto* home = std::getenv("HOME");
	return (home ? fs::path(home)/".cache" : fs::temp_directory_path())/"tds_bake"/"native";
}

fs::path locate(const fs::path& file, const fs::path& base)
{
	std::vector<fs::path> roots{base, base/"data", fs::current_path()};
	if (auto* path = std::getenv("TDS_DATA_PATH")) roots.emplace_back(path);
	roots.emplace_back(B4_ASSETS);
	roots.emplace_back(TDS_DATA_DIR);
	for (auto& root : roots)
		if (fs::is_regular_file(root/file)) return fs::canonical(root/file);
	throw std::runtime_error("cannot find "+file.string());
}

Json world(const Options& o)
{
	auto path = locate(o.input,fs::current_path());
	Json spec;
	if (path.extension()==".urdf")
	{
		std::string name = path.stem().string();
		Json body = {{"name",name},{"urdf",path.string()},{"floating",!o.fixed}};
		spec = {{"format","tds_world"},{"version",1},{"name",name},
				{"solver",o.solver.empty() ? "external" : o.solver},
				{"dt",1./360},{"substeps",1},{"bodies",Json::array({body})}};
	}
	else
	{
		if (o.fixed || !o.solver.empty()) throw std::invalid_argument("set floating and solver in the world JSON");
		spec = Json::parse(std::ifstream(path));
		if (spec.value("format","tds_world")!="tds_world" || spec.value("version",1)!=1)
			throw std::invalid_argument("expected a tds_world version 1 file");
	}
	auto solver = spec.value("solver","tds");
	if (o.nesterov) spec["contact"]["nesterov"] = true;
	if (solver!="tds" && spec.contains("contact") && spec.at("contact").value("nesterov",false))
		throw std::invalid_argument("Nesterov requires solver tds");
	if (solver=="external" || solver=="slots") spec["ground"] = nullptr;
	if (spec.contains("ground") && spec["ground"].is_object() && spec["ground"].contains("friction")
		&& spec["ground"]["friction"].is_null()) spec["ground"].erase("friction");
	if (spec.value("up_axis","z")=="y" && !spec.contains("gravity")) spec["gravity"] = {0,-9.81,0};
	if (!spec.contains("name")) spec["name"] = path.stem().string();
	if (!spec.at("bodies").is_array()) throw std::invalid_argument("expected an array of bodies");
	std::set<std::string> names;
	for (auto& body : spec.at("bodies"))
	{
		if (!names.insert(body.at("name").get<std::string>()).second)
			throw std::invalid_argument("body names must be unique");
		if (body.contains("friction") && body["friction"].is_null()) body.erase("friction");
		if (body.contains("urdf")==body.contains("shape"))
			throw std::invalid_argument("each body needs one URDF or primitive shape");
		if (body.contains("urdf"))
		{
			body["urdf"] = locate(body.at("urdf").get<std::string>(),path.parent_path()).string();
			bake::resolveJoints(body);
		}
	}
	return spec;
}

std::string read(const fs::path& path)
{
	return tds::kernel_loader::read_file(path.string());
}

void write(const fs::path& path, const std::string& data)
{
	std::ofstream file;
	file.exceptions(std::ios::badbit | std::ios::failbit);
	file.open(path,std::ios::binary);
	file << data;
	file.close();
}

fs::path generate(const Options& o, Json spec)
{
	// Include URDF content, so editing a joint invalidates the cached bake.
	uint64_t hash = 14695981039346656037ULL;
	auto mix = [&](const std::string& data) {
		for (unsigned char c : data) hash = (hash ^ c)*1099511628211ULL;
	};
	mix(spec.dump());
	mix(std::to_string(o.segmentKB));
	for (auto& b : spec.at("bodies"))
		if (b.contains("urdf")) mix(read(b.at("urdf").get<std::string>()));
	std::ostringstream key;
	key << std::hex << hash;
	auto name = spec.value("name","world");
	for (char& c : name) if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
	auto dir = o.output.empty() ? cache()/(name+"-"+key.str()) : fs::absolute(o.output);
	fs::create_directories(dir);
	if (!o.force && fs::exists(dir/"native.key") && read(dir/"native.key")==key.str() &&
		fs::is_regular_file(dir/"resolved.json") && fs::is_regular_file(dir/"kernels.json") &&
		fs::is_regular_file(dir/"kernels_cpu.cpp") &&
		fs::is_regular_file(dir/"kernels_cuda.cu")) return dir;
	write(dir/"native.key","");
	int index = 0;
	for (auto& body : spec.at("bodies"))
		if (body.contains("shape"))
		{
			auto path = dir/("shape_"+std::to_string(index++)+".urdf");
			write(path,bake::primitive(body));
			body.erase("shape");
			body["urdf"] = fs::absolute(path).string();
			body["control"] = {{"mode","none"}};
		}
	// TDS uses both printf and cout for progress. Keep stdout clean for info --json.
	struct Redirect
	{
#ifdef _WIN32
		int saved = _dup(1);
		Redirect() { if (saved<0 || _dup2(2,1)<0) throw std::runtime_error("cannot redirect stdout"); }
		~Redirect() { std::fflush(stdout); _dup2(saved,1); _close(saved); }
#else
		int saved = dup(STDOUT_FILENO);
		Redirect() { if (saved<0 || dup2(STDERR_FILENO,STDOUT_FILENO)<0) throw std::runtime_error("cannot redirect stdout"); }
		~Redirect() { std::fflush(stdout); dup2(saved,STDOUT_FILENO); close(saved); }
#endif
	} redirect;
	generateWorld(spec.dump(),dir.string(),o.segmentKB);
	write(dir/"resolved.json",spec.dump(2)+"\n");
	write(dir/"native.key",key.str());
	return dir;
}

// Pass paths as individual arguments so model filenames never enter a shell.
void compileCpu(const fs::path& source, const fs::path& output, const std::string& define)
{
#ifdef _MSC_VER
	std::vector<std::string> args{TDS_BAKE_CXX,"/nologo","/LD","/O2","/std:c++17",define,
								  source.string(),"/Fe"+output.string()};
#else
	std::vector<std::string> args{TDS_BAKE_CXX,"-std=c++17","-O2","-shared","-fPIC",define,
								  source.string(),"-o",output.string()};
#endif
	std::vector<char*> argv;
	for (auto& arg : args) argv.push_back(arg.data());
	argv.push_back(nullptr);
#ifdef _WIN32
	if (_spawnv(_P_WAIT,argv[0],argv.data())==0) return;
#else
	pid_t pid;
	int status;
	if (posix_spawn(&pid,argv[0],nullptr,nullptr,argv.data(),environ)==0 &&
		waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==0) return;
#endif
	throw std::runtime_error("CPU compilation failed");
}

std::shared_ptr<tds::KernelModel> compile(const Options& o, const fs::path& dir,
										 const std::string& backend, const std::string& precision)
{
	const auto manifest = (dir/"kernels.json").string();
	const std::string define = precision=="float" ? "-DTDS_KERNELS_FLOAT" : "-DTDS_KERNELS_DOUBLE";
	auto stale = [&](const fs::path& bin, const fs::path& src) {
		return o.force || !fs::is_regular_file(bin) || fs::last_write_time(bin)<fs::last_write_time(src);
	};
	if (backend=="cuda")
	{
		int cc = tds::CudaDriver::get(o.device).compute_capability();
		auto source = dir/"kernels_cuda.cu";
		auto image = dir/("native_sm_"+std::to_string(cc)+"_"+precision+".bin");
		if (stale(image,source))
		{
			const auto& nvrtc = tds::Nvrtc::get();
			auto result = nvrtc.compile(read(source),"kernels_cuda.cu",cc,{define});
			write(image,result.image);
		}
		return tds::load_kernel_model(manifest,{},{{precision,{image.string()}}},o.device);
	}
#ifndef _OPENMP
	if (backend=="openmp") throw std::runtime_error("OpenMP was unavailable at configure time");
#endif
	auto source = dir/"kernels_cpu.cpp";
	auto library = dir/("native_cpu_"+precision+TDS_BAKE_LIBRARY_SUFFIX);
	if (stale(library,source)) compileCpu(source,library,define);
	return tds::load_kernel_model(manifest,{{precision,library.string()}},{});
}

template <typename Float>
void bench(const tds::KernelModel& model, const Json& m, const std::string& backend, int count, int frames)
{
	tds::KernelBatch<Float> batch(model,count,tds::kernel_backend_from_string(backend));
	for (std::string name : {"state","control","params"})
		if (batch.has_array(name) && batch.dim(name)>0)
		{
			batch.fill(name,m.at("default_"+name).get<std::vector<Float>>());
			batch.upload(name);
		}
	const int substeps = m.at("substeps");
	const bool external = m.at("solver")=="external", slots = m.at("solver")=="slots";
	const bool split = m.at("split");
	auto step = [&]() {
		for (int i=0; i<substeps; ++i)
		{
			if (external)
			{
				// No contact engine is attached during an isolated benchmark.
				batch.launch("predict");
				batch.launch("advance");
			}
			else if (slots && m.value("step_rows",false))
			{
				if (!i) batch.launch("prepare");
				batch.launch("step");
				batch.copy("impulses","impulses_next");
			}
			else if (split)
			{
				batch.launch("contact");
				batch.launch("pgs");
				batch.launch("integrate");
			}
			else
			{
				batch.launch("step");
				if (slots) batch.copy("impulses","impulses_next");
			}
			batch.copy("state","next_state");
		}
	};
	step();
	batch.synchronize();
	auto start = std::chrono::steady_clock::now();
	for (int i=0; i<frames; ++i) step();
	batch.synchronize();
	double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
	std::printf("%s %s, %d worlds: %.3f ms/frame, %.3g world-steps/s\n",backend.c_str(),
				sizeof(Float)==4 ? "float" : "double",count,1000*seconds/frames,double(count)*substeps*frames/seconds);
}

void run(const Options& o)
{
	if (o.command=="list")
	{
		if (fs::is_directory(cache()))
			for (auto& entry : fs::directory_iterator(cache()))
				if (fs::exists(entry.path()/"kernels.json")) std::cout << entry.path().string() << '\n';
		return;
	}
	if (o.command=="example")
	{
		std::cout << world(o).dump(2) << '\n';
		return;
	}
	fs::path dir;
	if (fs::is_directory(o.input))
	{
		if (!o.output.empty() || o.fixed || !o.solver.empty() || o.nesterov)
			throw std::invalid_argument("use a URDF or world file to change the bake settings");
		dir = fs::canonical(o.input);
	}
	else dir = generate(o,world(o));
	const auto manifest = Json::parse(read(dir/"kernels.json"));
	const auto& meta = manifest.at("metadata");
	if (o.json)
	{
		std::cout << meta.dump(2) << '\n';
		return;
	}
	std::cout << manifest.at("name").get<std::string>() << " (" << meta.at("solver").get<std::string>()
			  << (meta.value("nesterov",false) ? " + Nesterov" : "")
			  << "), " << meta.at("num_links") << " links, " << meta.at("num_contacts") << " contacts\n";
	for (auto& b : meta.at("bodies"))
		std::cout << "  " << b.at("name").get<std::string>() << "  " << b.at("qd_dim") << " velocity DOFs\n";
	for (auto& f : manifest.at("functions"))
		std::cout << "  " << f.at("name").get<std::string>() << "  " << f.at("num_operations") << " operations\n";
	std::cout << "directory: " << dir.string() << std::endl;
	if (o.command=="info" || o.sources) return;
	for (auto& precision : o.precisions)
		for (auto& backend : o.backends)
		{
			auto model = compile(o,dir,backend,precision);
			if (o.command=="bench")
				for (int n : o.worlds)
				{
					if (precision=="float") bench<float>(*model,meta,backend,n,o.frames);
					else bench<double>(*model,meta,backend,n,o.frames);
				}
			else std::cout << "loaded " << backend << " " << precision << " kernels\n";
		}
}
} // namespace

int main(int argc, char** argv)
try
{
	run(parse(argc,argv));
	return 0;
}
catch (const std::exception& e)
{
	std::cerr << "tds_bake: " << e.what() << '\n';
	return 1;
}
