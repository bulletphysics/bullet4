// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// mmp_ppo_platform.h: the few operating-system calls of mmp_ppo, for Linux and Windows: loading a library at run time (NCCL,
// optional, for several GPUs), finding the user's folder and creating the GEMM tuning cache's folder in it.
#pragma once
#include <cctype>
#include <cstdlib>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#else
#include <dlfcn.h>
#include <sys/stat.h>
#endif

namespace mmp_platform {

inline const char* default_nccl() {
#ifdef _WIN32
  return "nccl.dll";
#else
  return "libnccl.so.2";
#endif
}

inline void* open_library(const char* path) {
#ifdef _WIN32
  return static_cast<void*>(LoadLibraryA(path));
#else
  return dlopen(path, RTLD_NOW | RTLD_GLOBAL);
#endif
}

inline void* library_symbol(void* lib, const char* name) {
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}

inline std::string library_error() {
#ifdef _WIN32
  return "Windows error " + std::to_string(static_cast<unsigned long>(GetLastError()));
#else
  const char* e = dlerror();
  return e ? e : "unknown error";
#endif
}

// $HOME; on Windows %LOCALAPPDATA% or %USERPROFILE% when HOME is not set
inline std::string home_dir() {
  const char* h = std::getenv("HOME");
#ifdef _WIN32
  if (!h || !*h) h = std::getenv("LOCALAPPDATA");
  if (!h || !*h) h = std::getenv("USERPROFILE");
#endif
  return h && *h ? std::string(h) : std::string(".");
}

inline void make_dir(const std::string& dir) {  // with its parents; existing folders are fine
  for (size_t i = 1; i <= dir.size(); ++i) {
    if (i < dir.size() && dir[i] != '/' && dir[i] != '\\') continue;
    const std::string part = dir.substr(0, i);
#ifdef _WIN32
    if (part.size() == 2 && part[1] == ':') continue;  // (a drive)
    _mkdir(part.c_str());
#else
    ::mkdir(part.c_str(), 0755);
#endif
  }
}

// the tuning cache's folder: $MMP_PPO_CACHE, else <home>/.cache/mmp_ppo (created)
inline std::string cache_dir() {
  if (const char* root = std::getenv("MMP_PPO_CACHE")) {
    make_dir(root);
    return root;
  }
  const std::string dir = home_dir() + "/.cache/mmp_ppo";
  make_dir(dir);
  return dir;
}

}  // namespace mmp_platform
