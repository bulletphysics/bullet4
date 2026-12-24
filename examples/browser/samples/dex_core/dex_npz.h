// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Minimal self-contained reader for ZIP_STORED .npz policy archives and fmb_geometry.bin
// shared by Bullet 4's static NVIDIA Dex CPU and CUDA evaluators.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace dex_io {

struct NpyArray {
  std::string descr;
  std::vector<long long> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;

  long long numel() const {
    if (shape.empty()) return 1;
    long long n = 1;
    for (long long d : shape) n *= d;
    return n;
  }
  const float* f32() const { return reinterpret_cast<const float*>(data); }
  const double* f64() const { return reinterpret_cast<const double*>(data); }
  const uint16_t* u16() const { return reinterpret_cast<const uint16_t*>(data); }
  const int64_t* i64() const { return reinterpret_cast<const int64_t*>(data); }
};

inline uint16_t rdU16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t rdU32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint64_t rdU64(const uint8_t* p) { return uint64_t(rdU32(p)) | (uint64_t(rdU32(p + 4)) << 32); }

inline bool parseNpy(const uint8_t* buf, size_t len, NpyArray& out) {
  if (len < 10 || buf[0] != 0x93 || std::memcmp(buf + 1, "NUMPY", 5) != 0) return false;
  const uint8_t major = buf[6];
  size_t hdrLen = 0, pos = 0;
  if (major == 1) {
    hdrLen = rdU16(buf + 8);
    pos = 10;
  } else if (major == 2 || major == 3) {
    if (len < 12) return false;
    hdrLen = rdU32(buf + 8);
    pos = 12;
  } else {
    return false;
  }
  if (pos + hdrLen > len) return false;
  std::string hdr(reinterpret_cast<const char*>(buf + pos), hdrLen);

  auto dpos = hdr.find("'descr'");
  if (dpos != std::string::npos) {
    auto q1 = hdr.find('\'', dpos + 7);
    auto q2 = (q1 != std::string::npos) ? hdr.find('\'', q1 + 1) : std::string::npos;
    if (q1 != std::string::npos && q2 != std::string::npos) out.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
  }
  out.shape.clear();
  auto spos = hdr.find("'shape'");
  if (spos != std::string::npos) {
    auto lp = hdr.find('(', spos);
    auto rp = (lp != std::string::npos) ? hdr.find(')', lp) : std::string::npos;
    if (lp != std::string::npos && rp != std::string::npos) {
      std::string tup = hdr.substr(lp + 1, rp - lp - 1);
      const char* p = tup.c_str();
      while (*p) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\t')) ++p;
        if (!*p) break;
        char* endp = nullptr;
        long long v = std::strtoll(p, &endp, 10);
        if (endp == p) break;
        out.shape.push_back(v);
        p = endp;
      }
    }
  }
  out.data = buf + pos + hdrLen;
  out.nbytes = len - (pos + hdrLen);
  return true;
}

struct NpzArchive {
  std::vector<uint8_t> raw;
  std::map<std::string, NpyArray> entries;

  bool load(const std::string& path) {
    entries.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 22) return false;
    raw.resize(size_t(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

    size_t eocd = std::string::npos;
    const size_t minSearch = (raw.size() > 65557) ? (raw.size() - 65557) : 0;
    for (size_t i = raw.size() - 22;; --i) {
      if (rdU32(raw.data() + i) == 0x06054b50u) {
        eocd = i;
        break;
      }
      if (i == minSearch) break;
    }
    if (eocd == std::string::npos) return false;

    uint64_t cdEntries = rdU16(raw.data() + eocd + 10);
    uint64_t cdOffset = rdU32(raw.data() + eocd + 16);
    if (cdOffset == 0xFFFFFFFFu || cdEntries == 0xFFFFu) {
      if (eocd >= 20 && rdU32(raw.data() + eocd - 20) == 0x07064b50u) {
        uint64_t z64Off = rdU64(raw.data() + eocd - 12);
        if (z64Off + 56 <= raw.size() && rdU32(raw.data() + z64Off) == 0x06064b50u) {
          cdEntries = rdU64(raw.data() + z64Off + 32);
          cdOffset = rdU64(raw.data() + z64Off + 48);
        }
      }
    }

    size_t off = size_t(cdOffset);
    for (uint64_t e = 0; e < cdEntries && off + 46 <= raw.size(); ++e) {
      if (rdU32(raw.data() + off) != 0x02014b50u) break;
      const uint16_t method = rdU16(raw.data() + off + 10);
      uint64_t compSize = rdU32(raw.data() + off + 20);
      uint64_t uncompSize = rdU32(raw.data() + off + 24);
      const uint16_t nameLen = rdU16(raw.data() + off + 28);
      const uint16_t extraLen = rdU16(raw.data() + off + 30);
      const uint16_t commLen = rdU16(raw.data() + off + 32);
      uint64_t localOff = rdU32(raw.data() + off + 42);
      if (off + 46 + nameLen + extraLen + commLen > raw.size()) break;

      std::string name(reinterpret_cast<const char*>(raw.data() + off + 46), nameLen);
      if (compSize == 0xFFFFFFFFu || uncompSize == 0xFFFFFFFFu || localOff == 0xFFFFFFFFu) {
        size_t ex = off + 46 + nameLen;
        const size_t exEnd = ex + extraLen;
        while (ex + 4 <= exEnd) {
          const uint16_t hid = rdU16(raw.data() + ex);
          const uint16_t hsz = rdU16(raw.data() + ex + 2);
          ex += 4;
          if (hid == 0x0001u && ex + hsz <= exEnd) {
            size_t p = ex;
            if (uncompSize == 0xFFFFFFFFu && p + 8 <= ex + hsz) { uncompSize = rdU64(raw.data() + p); p += 8; }
            if (compSize == 0xFFFFFFFFu && p + 8 <= ex + hsz) { compSize = rdU64(raw.data() + p); p += 8; }
            if (localOff == 0xFFFFFFFFu && p + 8 <= ex + hsz) { localOff = rdU64(raw.data() + p); p += 8; }
            break;
          }
          ex += hsz;
        }
      }
      off += 46 + nameLen + extraLen + commLen;

      if (method != 0) continue;
      if (localOff + 30 > raw.size() || rdU32(raw.data() + localOff) != 0x04034b50u) continue;
      const uint16_t lNameLen = rdU16(raw.data() + localOff + 26);
      const uint16_t lExtraLen = rdU16(raw.data() + localOff + 28);
      const size_t dataOff = size_t(localOff) + 30 + lNameLen + lExtraLen;
      if (dataOff + uncompSize > raw.size()) continue;

      if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") name.resize(name.size() - 4);
      NpyArray arr;
      if (parseNpy(raw.data() + dataOff, size_t(uncompSize), arr)) entries[name] = std::move(arr);
    }
    return !entries.empty();
  }

  const NpyArray* get(const std::string& key) const {
    auto it = entries.find(key);
    return (it == entries.end()) ? nullptr : &it->second;
  }
};

inline bool loadFmbGeometryBin(const std::string& path, std::vector<float>& tri, std::vector<int32_t>& offset,
                               std::vector<float>& models) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  int32_t hdr[5] = {};
  f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!f || hdr[0] != 0x464D4247 || hdr[2] <= 0 || hdr[3] <= 0 || hdr[4] <= 0) return false;
  tri.resize(size_t(hdr[2]));
  offset.resize(size_t(hdr[3]));
  models.resize(size_t(hdr[4]));
  f.read(reinterpret_cast<char*>(tri.data()), std::streamsize(tri.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(offset.data()), std::streamsize(offset.size() * sizeof(int32_t)));
  f.read(reinterpret_cast<char*>(models.data()), std::streamsize(models.size() * sizeof(float)));
  return bool(f);
}

inline float bf16ToF32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32ToBf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  return uint16_t((u + 0x7fffu + lsb) >> 16);
}

// Extract Mode 0 Guarded LSTM actor weights (supports both compact dex_rand_policy.npz and full last.npz).
struct DexRandPolicyData {
  // BF16 weights in original row-major (in, out) layout
  std::vector<uint16_t> lstmW;  // (1360, 4096)
  std::vector<uint16_t> w0;     // (1024, 512)
  std::vector<uint16_t> w1;     // (512, 512)
  std::vector<uint16_t> w2;     // (512, 64)
  // FP32 biases & LayerNorm
  std::vector<float> lstmB;  // (10240,) = [b_ih(4096), b_hh(4096), ln_gain(1024), ln_bias(1024)]
  std::vector<float> b0;     // (512,)
  std::vector<float> b1;     // (512,)
  std::vector<float> b2;     // (64,)
  // Actor observation normalizer [mean(332), std(332)]
  std::vector<float> mean;
  std::vector<float> stdv;
  float adr0 = 50.0f;
  float adr1 = 0.0f;
  float armPace = 0.8f;

  bool load(const NpzArchive& z) {
    const NpyArray* zActor = z.get("actor");
    if (!zActor || zActor->numel() < 2 * 332) return false;
    mean.assign(zActor->f32(), zActor->f32() + 332);
    stdv.assign(zActor->f32() + 332, zActor->f32() + 2 * 332);
    if (const NpyArray* zAdr = z.get("adr"); zAdr && zAdr->numel() >= 2) {
      adr0 = zAdr->f32()[0];
      adr1 = zAdr->f32()[1];
    }
    if (const NpyArray* zPace = z.get("arm_pace"); zPace && zPace->numel() >= 1) {
      armPace = (zPace->descr.find("f8") != std::string::npos) ? float(zPace->f64()[0]) : zPace->f32()[0];
    }

    // Compact actor-only dex_rand_policy.npz format
    if (const NpyArray* zwL = z.get("lstm_w_bf16")) {
      const NpyArray* zbL = z.get("lstm_b");
      const NpyArray* zw0 = z.get("w0_bf16");
      const NpyArray* zb0 = z.get("b0");
      const NpyArray* zw1 = z.get("w1_bf16");
      const NpyArray* zb1 = z.get("b1");
      const NpyArray* zw2 = z.get("w2_bf16");
      const NpyArray* zb2 = z.get("b2");
      if (!zbL || !zw0 || !zb0 || !zw1 || !zb1 || !zw2 || !zb2) return false;
      if (zwL->numel() != 1360 * 4096 || zbL->numel() != 10240 || zw0->numel() != 1024 * 512 ||
          zb0->numel() != 512 || zw1->numel() != 512 * 512 || zb1->numel() != 512 || zw2->numel() != 512 * 64 ||
          zb2->numel() != 64)
        return false;
      lstmW.assign(zwL->u16(), zwL->u16() + zwL->numel());
      lstmB.assign(zbL->f32(), zbL->f32() + zbL->numel());
      w0.assign(zw0->u16(), zw0->u16() + zw0->numel());
      b0.assign(zb0->f32(), zb0->f32() + zb0->numel());
      w1.assign(zw1->u16(), zw1->u16() + zw1->numel());
      b1.assign(zb1->f32(), zb1->f32() + zb1->numel());
      w2.assign(zw2->u16(), zw2->u16() + zw2->numel());
      b2.assign(zb2->f32(), zb2->f32() + zb2->numel());
      return true;
    }

    // Legacy full training checkpoint last.npz format (params[31829056])
    const NpyArray* zP = z.get("params");
    if (!zP || zP->numel() < 6401088) return false;
    const float* p = zP->f32();
    auto cvt = [](const float* src, size_t n, std::vector<uint16_t>& dst) {
      dst.resize(n);
      for (size_t i = 0; i < n; ++i) dst[i] = f32ToBf16(src[i]);
    };
    cvt(p + 0, 1024 * 512, w0);
    b0.assign(p + 524288, p + 524288 + 512);
    cvt(p + 524800, 512 * 512, w1);
    b1.assign(p + 786944, p + 786944 + 512);
    cvt(p + 787456, 512 * 64, w2);
    b2.assign(p + 820224, p + 820224 + 64);
    cvt(p + 820288, 1360 * 4096, lstmW);
    lstmB.assign(p + 6390848, p + 6390848 + 10240);
    return true;
  }
};

// Extract Mode 1 Upright Assisted MLP actor weights (supports both dex_upright_policy.npz and policy_010000.npz).
struct DexUprightPolicyData {
  std::vector<float> w[4];  // (168,512), (512,256), (256,128), (128,64)
  std::vector<float> b[4];  // 512, 256, 128, 64
  std::vector<float> mean;  // 168
  std::vector<float> stdv;  // 168

  bool load(const NpzArchive& z) {
    const NpyArray* zActor = z.get("actor");
    if (!zActor || zActor->numel() < 2 * 168) return false;
    mean.assign(zActor->f32(), zActor->f32() + 168);
    stdv.assign(zActor->f32() + 168, zActor->f32() + 2 * 168);

    static const int kIn[4] = {168, 512, 256, 128};
    static const int kOut[4] = {512, 256, 128, 64};

    // Compact actor-only dex_upright_policy.npz format
    if (z.get("w0") && z.get("b0")) {
      for (int l = 0; l < 4; ++l) {
        const NpyArray* zw = z.get("w" + std::to_string(l));
        const NpyArray* zb = z.get("b" + std::to_string(l));
        if (!zw || !zb || zw->numel() != kIn[l] * kOut[l] || zb->numel() != kOut[l]) return false;
        w[l].assign(zw->f32(), zw->f32() + zw->numel());
        b[l].assign(zb->f32(), zb->f32() + zb->numel());
      }
      return true;
    }

    // Legacy full training checkpoint policy_010000.npz format (params[817664])
    const NpyArray* zP = z.get("params");
    if (!zP || zP->numel() < 259008) return false;
    const float* p = zP->f32();
    size_t off = 0;
    auto padded = [](size_t n) { return (n + 63u) / 64u * 64u; };
    for (int l = 0; l < 4; ++l) {
      const size_t nw = size_t(kIn[l]) * size_t(kOut[l]);
      const size_t nb = size_t(kOut[l]);
      w[l].assign(p + off, p + off + nw);
      off += padded(nw);
      b[l].assign(p + off, p + off + nb);
      off += padded(nb);
    }
    return true;
  }
};

}  // namespace dex_io
