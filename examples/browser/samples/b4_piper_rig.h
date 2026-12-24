// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// b4_piper_rig.h: Reusable AgileX Piper 6-DOF robot arm + parallel-jaw gripper rig
// (exact URDF kinematics, COM frames, principal inertias, convex hulls, compound fingers,
// detail/grid .npz material-atlas loader, table wood loader, and JawMirror motor helper).
#pragma once

#include "b4_sample_common.h"
#include "../b4_asset_cache.h"

#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"
#include "bullet4/rigidbody/gpu_joint_solver_cuda.h"
#include "stb_image/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace b4
{
namespace piper
{
constexpr float kTableTop = 0.625f;
constexpr float kPickX = 0.25f;
constexpr float kJawOpen = 0.025f;
constexpr float kMirrorForce = 20.0f;
constexpr float kBaseLimitDeg = 150.0f;
constexpr float kRadToDeg = 57.29577951308232f;
constexpr float kDegToRad = 0.017453292519943295f;
constexpr int kNumLinks = 9;
constexpr int kNumJoints = 8;

constexpr float kQPick[6] = {3.9497875e-06f, 1.6644995f, -0.74594651f, 1.0851411e-05f, 0.73944701f, -1.091644e-05f};
constexpr float kQHover[6] = {2.6412322e-06f, 1.4843999f, -0.95437308f, 8.093164e-06f, 1.1279732f, -7.6753806e-06f};

struct LinkSpec
{
	const char* name;
	float mass;
	float pos[3];
	float orn[4];
	float inertia[3];
	float color[3];
	float friction;
};

static const LinkSpec kLinks[kNumLinks] = {
	{"base_link", 0.0f, {-0.35473641f, 2.5682913e-05f, 0.66645152f},
	 {0.47397725f, 0.52507402f, -0.52202545f, 0.47658397f}, {0.00087939381f, 0.0026911718f, 0.0028261244f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link1", 0.71f, {-0.3498785f, 0.00010463248f, 0.74361403f},
	 {-0.50444552f, 0.47220513f, 0.52920181f, -0.49244541f}, {0.00040455083f, 0.00043988695f, 0.00048926223f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link2", 1.17f, {-0.35108287f, 0.0014219458f, 0.94696346f},
	 {0.73319243f, -0.025794574f, 0.67906898f, 0.0250763f}, {0.0011196611f, 0.067745022f, 0.067903227f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link3", 0.50f, {-0.20621032f, -0.00045839377f, 0.99361759f},
	 {0.96010788f, 0.0037988979f, -0.27929607f, 0.013120106f}, {0.00024468527f, 0.013803205f, 0.013822679f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link4", 0.38f, {-0.10435986f, 0.00087577379f, 0.94731644f},
	 {-0.21891855f, 0.69404956f, -0.68329152f, -0.059013374f}, {0.00015286287f, 0.00018505155f, 0.00019158558f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link5", 0.383f, {-0.099870714f, -0.0037207063f, 0.88845132f},
	 {0.70711091f, -0.001155303f, 0.70709137f, -0.0038225641f}, {0.00018502781f, 0.0016432819f, 0.0016616903f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link6", 0.457f, {-0.099817656f, 7.9408995e-05f, 0.82247932f},
	 {0.00051361881f, 0.71188441f, -0.00060274331f, 0.70229621f}, {0.00039538771f, 0.00072307808f, 0.00093804889f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 0.6f},
	{"link7", 0.025f, {-0.10065123f, -0.034722407f, 0.76749311f},
	 {0.42062338f, -0.47557002f, 0.51580197f, 0.5752021f}, {5.0885984e-06f, 7.3678257e-05f, 7.7453145e-05f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 1.8f},
	{"link8", 0.025f, {-0.099349023f, 0.034722412f, 0.76749311f},
	 {0.47556848f, 0.42062513f, 0.57520021f, -0.51580408f}, {5.0885984e-06f, 7.3678257e-05f, 7.7453145e-05f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 1.8f},
};

struct JointSpec
{
	int a, b;
	bool revolute;
	float pa[3], pb[3], axA[3], axB[3];
};

static const JointSpec kJoints[kNumJoints] = {
	{0, 1, true, {-0.081625193f, -0.0031491183f, -5.9148394e-06f}, {-0.00019679568f, 0.0043728732f, 0.00031893963f},
	 {-0.99534009f, -0.096424085f, -0.00071430832f}, {-0.068836469f, 0.99660738f, 0.045114074f}},
	{1, 2, true, {-0.00019679568f, 0.0043728732f, 0.00031893963f}, {-0.19829244f, 0.00099444601f, 0.016394325f},
	 {-0.9976093f, -0.069043113f, 0.0029554879f}, {-0.0037710047f, -0.99741195f, -0.071799635f}},
	{2, 3, true, {0.086631866f, 0.00047466928f, 0.008650283f}, {-0.130403f, -0.0014544097f, 0.036570533f},
	 {-0.0037710047f, -0.99741195f, -0.071799635f}, {-2.8581377e-05f, -0.99962688f, -0.027314654f}},
	{3, 4, true, {0.11573682f, -2.2800351e-05f, -0.016079234f}, {-0.004639857f, 0.0003605017f, 0.001951323f},
	 {0.99240172f, 0.0033361119f, -0.12299472f}, {-0.97393742f, 0.047905353f, 0.22170021f}},
	{4, 5, true, {-0.004639857f, 0.0003605017f, 0.001951323f}, {0.056621087f, -0.0041192008f, -2.7806044e-05f},
	 {-0.22323946f, -0.029631605f, -0.97431315f}, {-0.0070359856f, -0.9999681f, 0.0037798193f}},
	{5, 6, true, {-0.034376664f, -0.0034792502f, -0.00011475674f}, {-0.031615292f, -8.4020489e-05f, -0.0006109568f},
	 {-0.99997522f, 0.0070397633f, 1.4356132e-05f}, {0.99990806f, 0.00013674204f, 0.013559341f}},
	{6, 7, false, {0.10417222f, -6.545092e-05f, 0.0012304017f}, {-0.046369504f, 0.00079209181f, -0.01908257f},
	 {0.00011166138f, -0.99999875f, 0.0015795424f}, {0.f, 0.f, 0.f}},
	{6, 8, false, {0.10417222f, -6.545092e-05f, 0.0012304017f}, {-0.046369504f, 0.00079209181f, -0.01908257f},
	 {0.0001189075f, -0.99999873f, 0.0015869878f}, {0.f, 0.f, 0.f}},
};

struct FingerBoxSpec
{
	float pos[3], orn[4], half[3];
};
static const FingerBoxSpec kFingerBoxes[2] = {
	{{-0.035964947f, 0.00049015616f, -0.015001634f},
	 {-0.028446992f, -0.10930237f, 0.70415515f, 0.70100591f},
	 {0.012f, 0.011f, 0.002f}},
	{{-0.0011099317f, -0.00090205194f, 0.0020112918f},
	 {-0.028446992f, -0.10930237f, 0.70415515f, 0.70100591f},
	 {0.014f, 0.0265f, 0.006f}},
};

static const float kHull0[24 * 3] = {
	-0.048267462f, 0.036242085f, -0.00077696318f, -0.048267799f, 0.036230745f, 0.0012230047f,
	-0.047285677f, 0.025914295f, 0.025314342f, -0.04488678f, 0.0010723595f, 0.036014469f,
	-0.044874662f, 0.0014804825f, -0.035963739f, -0.047277208f, 0.026199488f, -0.024983406f,
	-0.038200209f, -0.054198906f, -0.00028806077f, -0.031358617f, -0.053425407f, -0.01956741f,
	-0.038446924f, -0.054105399f, -0.00028757212f, -0.031362568f, -0.053643857f, 0.01900286f,
	0.045132031f, -0.040876578f, -0.040199135f, 0.04214601f, -0.04116585f, -0.040201278f,
	0.045601537f, -0.046278448f, 0.034771521f, 0.036922302f, 0.043272379f, 0.040277901f,
	0.045118562f, -0.041330178f, 0.039799576f, 0.036452796f, 0.048674249f, -0.034692755f,
	0.036594605f, 0.047236679f, -0.038236475f, 0.045459728f, -0.044840875f, 0.03831524f,
	0.042473708f, -0.045130147f, 0.038313097f, 0.045472703f, -0.044403882f, -0.03875459f,
	0.042486683f, -0.044693154f, -0.038756733f, 0.036581629f, 0.046799686f, 0.038833356f,
	0.046062778f, -0.045335673f, -0.035224182f, 0.036998679f, 0.048224802f, -0.034695212f};
static const float kHull1[23 * 3] = {
	-0.00081052511f, -0.028334547f, 0.034769598f, -0.0016734728f, -0.034312188f, -0.033990323f,
	0.0029573404f, -0.02832878f, -0.037189768f, -0.00056959749f, -0.031822672f, 0.034611699f,
	-0.00091259109f, -0.038870437f, 0.0013680018f, -0.034178195f, -0.031539284f, -0.022929632f,
	0.03795816f, -0.026536291f, -0.023381986f, -0.034153095f, -0.033497177f, 0.020360145f,
	0.038225846f, -0.028513005f, 0.020693694f, 0.034426839f, 0.036319262f, -0.0008830016f,
	0.036602471f, 0.0036705943f, -0.029111202f, 0.038992939f, -0.028844818f, 0.018111136f,
	0.03612964f, 0.0058053834f, 0.030192012f, 0.034563847f, 0.02805403f, 0.021413083f,
	0.033893482f, 0.036783203f, -0.00090004695f, 0.034546478f, 0.026420549f, -0.02250358f,
	-0.03432954f, -0.033932683f, 0.018628572f, -0.037035068f, 0.0056487749f, 0.029982323f,
	-0.036860343f, 0.003467312f, -0.029528452f, -0.038307508f, 0.024839962f, -0.01877489f,
	-0.038732489f, 0.031757106f, -0.0006843774f, -0.038062124f, 0.023027933f, 0.021628753f,
	-0.039690667f, -0.015898701f, -0.016223428f};
static const float kHull2[26 * 3] = {
	-0.19909719f, 0.051161795f, -0.0049773252f, 0.087527274f, 0.046986896f, -0.027356547f,
	0.10728333f, 0.045463005f, -0.011541768f, 0.11721981f, 0.044662949f, 0.009246201f,
	0.10804491f, 0.042117345f, 0.034894814f, 0.1182877f, 0.042592463f, 0.013829076f,
	0.108223f, 0.041105121f, 0.035019248f, -0.22200568f, 0.041990919f, 0.040058106f,
	-0.19930832f, 0.041118316f, 0.050987872f, -0.19926343f, 0.042917488f, 0.050115536f,
	-0.22179856f, 0.043000093f, 0.039955815f, -0.22912506f, 0.044743282f, 0.016124926f,
	-0.22045842f, 0.046020795f, -0.0020769564f, 0.087263944f, -0.049721078f, 0.030425511f,
	0.031224446f, -0.0088214816f, -0.055228052f, 0.10713434f, -0.040300531f, -0.017918697f,
	0.10771683f, -0.044657492f, 0.028648246f, 0.11769592f, -0.043182802f, 0.007638324f,
	0.11031501f, -0.041567795f, -0.014409058f, 0.087246361f, -0.040789633f, -0.033315411f,
	-0.22988024f, -0.041402126f, 0.015084635f, -0.22097457f, -0.03974248f, -0.0084382459f,
	-0.22888805f, -0.043129824f, 0.014909619f, -0.22078649f, -0.040754042f, -0.0083235244f,
	-0.21847242f, -0.044047689f, 0.037308967f, -0.19962235f, -0.044639925f, 0.044546038f};
static const float kHull3[22 * 3] = {
	-0.12894285f, -0.038509392f, 0.06553359f, -0.15023211f, -0.038305259f, 0.058085266f,
	-0.16031296f, -0.037753832f, 0.037915385f, -0.15348691f, -0.037166821f, 0.016425571f,
	-0.16006472f, -0.038039167f, 0.036642062f, -0.10835795f, -0.041988852f, 0.028102097f,
	-0.1493888f, 0.03541705f, 0.01434214f, -0.15023056f, 0.034167671f, 0.060066199f,
	-0.12894125f, 0.033963542f, 0.067514368f, -0.13002683f, 0.034476138f, 0.067061422f,
	-0.15990054f, 0.03527308f, 0.037927204f, -0.10940538f, 0.039514121f, 0.0016498573f,
	0.041524074f, -0.0053312078f, -0.041393562f, 0.081684213f, -0.019250956f, 0.0094512505f,
	0.082525097f, -0.0017246548f, 0.016710905f, 0.081410794f, 0.02017219f, 0.0083132607f,
	0.079268609f, 0.02821736f, -0.0087532921f, 0.076558505f, 0.020683432f, -0.030824293f,
	0.075518818f, -0.00098646697f, -0.039800286f, 0.076855132f, -0.022086047f, -0.02958971f,
	0.07642005f, -0.01869632f, -0.033008394f, 0.079660558f, -0.028296067f, -0.0071219734f};
static const float kHull4[26 * 3] = {
	0.036650797f, 0.0013849873f, 0.02164204f, 0.035765584f, 0.01802872f, 0.01415686f,
	0.032682987f, 0.026640363f, -0.0012459227f, 0.034259393f, -0.019467395f, 0.015642328f,
	0.036827689f, 0.0061604602f, 0.020485122f, 0.030641424f, -0.028809682f, 0.00086503225f,
	0.022366335f, -0.034010951f, -0.0073002768f, -0.0038356075f, -0.029698284f, -0.027687017f,
	-0.0045945832f, 0.028845136f, -0.029223951f, -0.029971352f, 0.019616481f, -0.023636068f,
	-0.030218776f, -0.020167816f, -0.022369429f, 0.024027991f, 0.011910051f, -0.035347254f,
	0.022906663f, -0.01700448f, -0.034035824f, 0.024368719f, 0.011648154f, -0.035232966f,
	0.023881925f, 0.012804439f, -0.035172497f, -0.038309084f, -0.0013362194f, -0.021234853f,
	-0.028503394f, -0.021647485f, -0.023000194f, -0.038223271f, 0.00098749648f, -0.02146148f,
	-0.026413316f, 0.022398718f, -0.024818653f, -0.0057006524f, 0.02885634f, 0.02484846f,
	-0.02164538f, 0.01842574f, 0.028819079f, -0.0045703988f, -0.026938193f, 0.026286346f,
	-0.026754091f, -0.0044140533f, 0.030684251f, -0.020612307f, -0.017357765f, 0.029670644f,
	-0.027292899f, 0.00040466292f, 0.030661157f, -0.0015239156f, 0.029466385f, 0.023872896f};
static const float kHull5[25 * 3] = {
	0.079792312f, 0.020134712f, -0.00012042659f, 0.034549521f, -0.021168045f, -0.022749331f,
	0.033234868f, -0.024040438f, 0.0201921f, 0.03455364f, -0.020986501f, 0.022830688f,
	0.033592728f, -0.023632227f, -0.020646914f, 0.073707893f, 0.026637719f, -0.016436728f,
	0.073740429f, 0.026425054f, -0.016468794f, 0.055765868f, 0.024675849f, 0.029844448f,
	0.056821615f, 0.025392843f, 0.029514353f, 0.080315447f, 0.026444276f, 0.00085571121f,
	0.073741767f, 0.026548457f, 0.016180419f, 0.080194734f, 0.026773471f, 0.00085447192f,
	0.073709228f, 0.026760873f, 0.016146749f, 0.040650635f, 0.028439987f, 0.007713059f,
	0.056819186f, 0.025168685f, -0.029792225f, 0.055763882f, 0.024436565f, -0.030116911f,
	0.025921316f, -0.032403691f, 8.0357091e-05f, -0.03324333f, 0.015423539f, 0.021296325f,
	-0.033519809f, -0.023785546f, -0.020030411f, -0.033389596f, -0.0053784352f, 0.028410581f,
	-0.033576591f, -0.031891511f, -0.0023361275f, -0.033245083f, 0.015261815f, -0.021491693f,
	-0.033520651f, -0.02398651f, 0.019771377f, -0.033391925f, -0.0055933427f, -0.028448487f,
	-0.033176163f, 0.025013138f, -0.00013423759f};
static const float kHull6[25 * 3] = {
	-0.035852807f, 0.0013603182f, 0.016862446f, -0.031339708f, -0.020268336f, -0.020729789f,
	-0.031619787f, -0.028577299f, 7.9049726e-06f, -0.031897104f, -0.019375682f, 0.020365278f,
	-0.03200066f, -0.0019391485f, 0.02782599f, -0.031228989f, 0.00044492424f, -0.029103428f,
	-0.031355673f, 0.020833122f, -0.019966983f, -0.031641906f, 0.028366661f, 0.0010647338f,
	-0.031911783f, 0.018415798f, 0.021066654f, 0.031215317f, 0.072419267f, -0.0031736431f,
	0.03123204f, -0.072580547f, -0.0029446023f, 0.013294184f, -0.0001260609f, -0.030504724f,
	0.030748564f, 0.072438634f, 0.0091211426f, 0.013011015f, -0.072592043f, -0.0088922067f,
	0.031515979f, -0.071590309f, -0.0091428919f, 0.020346993f, 0.0019802328f, -0.02989926f,
	0.030758493f, -0.072426422f, 0.0098499253f, 0.031021045f, -0.072090948f, -0.0095148733f,
	0.0130227f, -0.07209341f, -0.0097589415f, 0.030736879f, 0.07194f, 0.0099878774f,
	0.0307418f, 0.072305454f, 0.0096213077f, 0.013001087f, 0.072273013f, -0.0096209894f,
	0.031004437f, 0.071908865f, -0.0097423346f, 0.017838361f, -0.005481965f, 0.040071919f,
	0.018345096f, -0.0054826856f, 0.039578748f};

struct HullRef { const float* pts; int count; };
static const HullRef kHulls[7] = {{kHull0, 24}, {kHull1, 23}, {kHull2, 26}, {kHull3, 22},
								  {kHull4, 26}, {kHull5, 25}, {kHull6, 25}};

inline bool fileExists(const std::string& p) { std::ifstream f(p, std::ios::binary); return f.good(); }

inline bool loadNpzMesh(const std::string& path, std::vector<float>& outV9, std::vector<int>& outIdx)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) return false;
	const std::streamsize sz = f.tellg();
	if (sz < 30 || sz > 32 * 1024 * 1024) return false;
	f.seekg(0);
	std::vector<uint8_t> buf(static_cast<size_t>(sz));
	if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
	auto u16 = [&](size_t o) { return uint16_t(buf[o] | (uint16_t(buf[o + 1]) << 8)); };
	auto u32 = [&](size_t o) {
		return uint32_t(buf[o]) | (uint32_t(buf[o + 1]) << 8) | (uint32_t(buf[o + 2]) << 16) | (uint32_t(buf[o + 3]) << 24);
	};
	size_t eocd = buf.size();
	const size_t minOff = (buf.size() > 65560) ? (buf.size() - 65560) : 0;
	for (size_t i = buf.size() - 22; i >= minOff; --i)
	{
		if (u32(i) == 0x06054b50u) { eocd = i; break; }
		if (i == 0) break;
	}
	if (eocd == buf.size()) return false;
	const uint16_t numEntries = u16(eocd + 10);
	uint32_t cdOff = u32(eocd + 16);
	bool gotV = false, gotI = false;
	for (uint16_t e = 0; e < numEntries && cdOff + 46 <= buf.size(); ++e)
	{
		if (u32(cdOff) != 0x02014b50u) break;
		const uint16_t method = u16(cdOff + 10);
		const uint32_t compSize = u32(cdOff + 20), uncompSize = u32(cdOff + 24);
		const uint16_t nameLen = u16(cdOff + 28), extraLen = u16(cdOff + 30), cmtLen = u16(cdOff + 32);
		const uint32_t localOff = u32(cdOff + 42);
		const std::string name(reinterpret_cast<const char*>(buf.data() + cdOff + 46), nameLen);
		cdOff += 46u + nameLen + extraLen + cmtLen;
		if (name != "vertices.npy" && name != "indices.npy") continue;
		if (localOff + 30 > buf.size() || u32(localOff) != 0x04034b50u) return false;
		const size_t dataOff = size_t(localOff) + 30u + u16(localOff + 26) + u16(localOff + 28);
		if (dataOff + compSize > buf.size()) return false;
		std::vector<uint8_t> raw;
		if (method == 0)
			raw.assign(buf.begin() + std::ptrdiff_t(dataOff), buf.begin() + std::ptrdiff_t(dataOff + uncompSize));
		else if (method == 8)
		{
			int outLen = 0;
			char* dec = stbi_zlib_decode_noheader_malloc(reinterpret_cast<const char*>(buf.data() + dataOff), int(compSize), &outLen);
			if (!dec || outLen <= 16) { if (dec) std::free(dec); return false; }
			raw.assign(reinterpret_cast<const uint8_t*>(dec), reinterpret_cast<const uint8_t*>(dec) + outLen);
			std::free(dec);
		}
		else return false;
		if (raw.size() < 16 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0) return false;
		const size_t payloadOff = (raw[6] == 1)
			? (10u + size_t(raw[8] | (uint16_t(raw[9]) << 8)))
			: (12u + size_t(uint32_t(raw[8]) | (uint32_t(raw[9]) << 8) | (uint32_t(raw[10]) << 16) | (uint32_t(raw[11]) << 24)));
		if (payloadOff >= raw.size()) return false;
		const size_t nbytes = raw.size() - payloadOff;
		if (name == "vertices.npy")
		{
			outV9.resize(nbytes / sizeof(float));
			std::memcpy(outV9.data(), raw.data() + payloadOff, nbytes);
			gotV = true;
		}
		else
		{
			outIdx.resize(nbytes / sizeof(int32_t));
			std::memcpy(outIdx.data(), raw.data() + payloadOff, nbytes);
			gotI = true;
		}
	}
	return gotV && gotI;
}

inline int registerPngTex(ExampleScene& scene, const std::string& path, bool flipY = true)
{
	if (path.empty()) return -1;
	int w = 0, h = 0, comp = 0;
	stbi_set_flip_vertically_on_load(0);
	unsigned char* px = stbi_load(path.c_str(), &w, &h, &comp, 3);
	if (!px) return -1;
	const int tex = scene.registerTexture(px, w, h, flipY);
	stbi_image_free(px);
	return tex;
}

// Reusable single-arm AgileX Piper robot + wooden table built into any Z-up Bullet 4 world
struct PiperArmRig
{
	int links[kNumLinks] = {};
	int linkInst[kNumLinks] = {};
	int hinges[6] = {};
	int sliders[2] = {};
	int floorBody = -1;
	bool loadedDetailMeshes = false;

	static bool hasLocalDetailAssets(const std::string& assetsDir, const std::string& dataDir = "")
	{
		const char* home = std::getenv("HOME");
		const char* xdg = std::getenv("XDG_CACHE_HOME");
		const std::string homeStr = home ? std::string(home) : std::string();
		const std::string cacheBase = (xdg && xdg[0]) ? std::string(xdg) : (homeStr + "/.cache");
		const std::string b4Cache = AssetFetcher::cacheRoot(assetsDir);

		std::vector<std::string> pDirs = {b4Cache + "/piper"};
		if (!assetsDir.empty()) pDirs.push_back(assetsDir + "/piper");
		if (!dataDir.empty())
		{
			pDirs.push_back(dataDir + "/assets/piper");
			pDirs.push_back(dataDir + "/../../final/metamorphysics_web/docs/data/piper");
			pDirs.push_back(dataDir + "/../../metamorphysics_web/docs/data/piper");
		}
		pDirs.push_back("../metamorphysics/examples/python/assets/piper");
		if (!homeStr.empty()) pDirs.push_back(homeStr + "/dev/metamorphysics/examples/python/assets/piper");

		bool haveRobot = false;
		for (const std::string& d : pDirs)
		{
			if (!fileExists(d + "/materials_detail.png")) continue;
			bool allLinks = true;
			for (int i = 0; i < kNumLinks; ++i)
			{
				if (!fileExists(d + "/" + std::string(kLinks[i].name) + "_detail.npz"))
				{
					allLinks = false;
					break;
				}
			}
			if (allLinks)
			{
				haveRobot = true;
				break;
			}
		}
		if (!haveRobot) return false;

		std::vector<std::string> tDirs = {b4Cache + "/piper/table"};
		if (!assetsDir.empty()) tDirs.push_back(assetsDir + "/piper/table");
		if (!dataDir.empty())
		{
			tDirs.push_back(dataDir + "/assets/piper/table");
			tDirs.push_back(dataDir + "/../../final/metamorphysics_web/docs/data/piper/table");
			tDirs.push_back(dataDir + "/../../metamorphysics_web/docs/data/piper/table");
		}
		if (!homeStr.empty())
		{
			tDirs.push_back(cacheBase + "/metamorphysics/piper_pick_v1/table");
			tDirs.push_back(homeStr + "/dev/metamorphysics/examples/python/assets/piper/pick/table");
		}
		for (const std::string& d : tDirs)
			if (fileExists(d + "/table.png")) return true;
		return false;
	}

	void build(b4_GpuRigidBodyPipelineCUDA* pipeline, b4_GpuNarrowPhaseCUDA* np, ExampleScene& scene,
			   const std::string& assetsDir, bool offline, bool useDvi = false, float floorHalf = 1.5f,
			   const std::string& dataDir = "")
	{
		const char* home = std::getenv("HOME");
		const char* xdg = std::getenv("XDG_CACHE_HOME");
		const std::string homeStr = home ? std::string(home) : std::string();
		const std::string cacheBase = (xdg && xdg[0]) ? std::string(xdg) : (homeStr + "/.cache");
		const std::string b4Cache = AssetFetcher::cacheRoot(assetsDir);

		std::string piperDir, tableDir;
		if (!offline)
		{
			std::vector<std::string> pDirs = {b4Cache + "/piper"};
			if (!assetsDir.empty()) pDirs.push_back(assetsDir + "/piper");
			if (!dataDir.empty())
			{
				pDirs.push_back(dataDir + "/assets/piper");
				pDirs.push_back(dataDir + "/../../final/metamorphysics_web/docs/data/piper");
				pDirs.push_back(dataDir + "/../../metamorphysics_web/docs/data/piper");
			}
			pDirs.push_back("../metamorphysics/examples/python/assets/piper");
			if (!homeStr.empty()) pDirs.push_back(homeStr + "/dev/metamorphysics/examples/python/assets/piper");
			for (const std::string& d : pDirs)
				if (fileExists(d + "/materials_detail.png") && fileExists(d + "/base_link_detail.npz")) { piperDir = d; break; }

			std::vector<std::string> tDirs = {b4Cache + "/piper/table"};
			if (!assetsDir.empty()) tDirs.push_back(assetsDir + "/piper/table");
			if (!dataDir.empty())
			{
				tDirs.push_back(dataDir + "/assets/piper/table");
				tDirs.push_back(dataDir + "/../../final/metamorphysics_web/docs/data/piper/table");
				tDirs.push_back(dataDir + "/../../metamorphysics_web/docs/data/piper/table");
			}
			if (!homeStr.empty())
			{
				tDirs.push_back(cacheBase + "/metamorphysics/piper_pick_v1/table");
				tDirs.push_back(homeStr + "/dev/metamorphysics/examples/python/assets/piper/pick/table");
			}
			for (const std::string& d : tDirs)
				if (fileExists(d + "/table.png")) { tableDir = d; break; }
		}

		const int robotTex = (!piperDir.empty()) ? registerPngTex(scene, piperDir + "/materials_detail.png", true) : -1;
		const int tableTex = (!tableDir.empty()) ? registerPngTex(scene, tableDir + "/table.png", true) : -1;
		loadedDetailMeshes = (robotTex >= 0);

		auto makeBox = [&](float hx, float hy, float hz) {
			const float v[8 * 4] = {-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
									-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0};
			const float sc[4] = {1, 1, 1, 1};
			return np->registerConvexHullShape(v, 4 * sizeof(float), 8, sc);
		};
		auto addBody = [&](float mass, Vec3 pos, Quat orn, int col, int vis, Vec3 color, Vec3 scale, float fric,
						   unsigned int group, unsigned int mask, const float* diagI, int* outInst = nullptr) {
			const float p[4] = {pos.x, pos.y, pos.z, 0.f};
			const float q[4] = {orn.x, orn.y, orn.z, orn.w};
			const int b = pipeline->registerPhysicsInstance(mass, p, q, col, 0, false);
			np->getInternalData()->m_bodyBufferCPU->at(b).m_frictionCoeff = fric;
			np->getInternalData()->m_bodyBufferCPU->at(b).m_restituitionCoeff = 0.f;
			if (mass > 0.f && diagI)
			{
				const float I9[9] = {diagI[0], 0, 0, 0, diagI[1], 0, 0, 0, diagI[2]};
				pipeline->setBodyMassProperties(b, mass, I9, nullptr);
			}
			pipeline->setBodyCollisionFilter(b, group, mask);
			const int inst = scene.addInstance(vis, pos, orn, color, scale);
			scene.bindBodyInstance(b, inst);
			if (outInst) *outInst = inst;
			return b;
		};

		// Floor + wooden table
		const int floorCol = makeBox(floorHalf, floorHalf, 0.025f);
		const int floorVis = scene.registerBox(floorHalf, floorHalf, 0.025f);
		floorBody = addBody(0.f, Vec3(0.f, 0.f, -0.025f), Quat(), floorCol, floorVis, Vec3(0.22f, 0.26f, 0.30f),
							Vec3(1.f, 1.f, 1.f), 0.9f, 1u, 0xFFFFFFFFu, nullptr);

		const int tableVis = (tableTex >= 0) ? scene.registerTexturedBox(0.5f, 0.5f, 0.5f, tableTex, 1.f)
											 : scene.registerBox(0.5f, 0.5f, 0.5f);
		const Vec3 tableTint = (tableTex >= 0) ? Vec3(1.f, 1.f, 1.f) : Vec3(0.72f, 0.58f, 0.42f);
		addBody(0.f, Vec3(0.f, 0.f, 0.6f), Quat(), makeBox(0.75f, 0.5f, 0.025f), tableVis, tableTint,
				Vec3(1.5f, 1.0f, 0.05f), 0.9f, 1u, 0xFFFFFFFFu, nullptr);
		const int legCol = makeBox(0.05f, 0.05f, 0.29f);
		for (float lx : {-0.65f, 0.65f})
			for (float ly : {-0.4f, 0.4f})
				addBody(0.f, Vec3(lx, ly, 0.29f), Quat(), legCol, tableVis, tableTint, Vec3(0.1f, 0.1f, 0.58f),
						0.8f, 1u, 0xFFFFFFFFu, nullptr);

		// Finger compound collision shape
		b4_AlignedObjectArray<b4_GpuChildShape> fch;
		for (int c = 0; c < 2; ++c)
		{
			b4_GpuChildShape ch{};
			ch.m_shapeIndex = makeBox(kFingerBoxes[c].half[0], kFingerBoxes[c].half[1], kFingerBoxes[c].half[2]);
			ch.m_childPosition = b4_MakeFloat4(kFingerBoxes[c].pos[0], kFingerBoxes[c].pos[1], kFingerBoxes[c].pos[2], 0.f);
			ch.m_childOrientation = b4_Quat(kFingerBoxes[c].orn[0], kFingerBoxes[c].orn[1], kFingerBoxes[c].orn[2], kFingerBoxes[c].orn[3]);
			fch.push_back(ch);
		}
		const int fingerCol = np->registerCompoundShape(&fch);

		for (int i = 0; i < kNumLinks; ++i)
		{
			int col = fingerCol;
			if (i < 7)
			{
				std::vector<float> pts4(static_cast<size_t>(kHulls[i].count) * 4u, 0.f);
				for (int k = 0; k < kHulls[i].count; ++k)
				{
					pts4[size_t(k) * 4 + 0] = kHulls[i].pts[k * 3 + 0];
					pts4[size_t(k) * 4 + 1] = kHulls[i].pts[k * 3 + 1];
					pts4[size_t(k) * 4 + 2] = kHulls[i].pts[k * 3 + 2];
				}
				const float sc[4] = {1, 1, 1, 1};
				col = np->registerConvexHullShape(pts4.data(), 4 * sizeof(float), kHulls[i].count, sc);
			}
			int vis = -1;
			if (robotTex >= 0)
			{
				std::vector<float> v9;
				std::vector<int> idx;
				if (loadNpzMesh(piperDir + "/" + std::string(kLinks[i].name) + "_detail.npz", v9, idx))
					vis = scene.registerTexturedMesh(v9.data(), int(v9.size() / 9), idx.data(), int(idx.size()), robotTex, true);
			}
			if (vis < 0)
			{
				if (i < 7)
				{
					float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
					for (int k = 0; k < kHulls[i].count; ++k)
						for (int a = 0; a < 3; ++a)
						{
							mn[a] = std::min(mn[a], kHulls[i].pts[k * 3 + a]);
							mx[a] = std::max(mx[a], kHulls[i].pts[k * 3 + a]);
						}
					vis = scene.registerBox(std::max(0.005f, 0.5f * (mx[0] - mn[0])),
											std::max(0.005f, 0.5f * (mx[1] - mn[1])),
											std::max(0.005f, 0.5f * (mx[2] - mn[2])));
				}
				else
				{
					vis = scene.registerBox(0.014f, 0.0265f, 0.008f);
				}
			}
			const auto& lk = kLinks[i];
			const Vec3 color = (robotTex >= 0) ? Vec3(1.f, 1.f, 1.f) : Vec3(lk.color[0], lk.color[1], lk.color[2]);
			links[i] = addBody(lk.mass, Vec3(lk.pos[0], lk.pos[1], lk.pos[2]),
							   Quat(lk.orn[0], lk.orn[1], lk.orn[2], lk.orn[3]), col, vis, color, Vec3(1.f, 1.f, 1.f),
							   lk.friction, 2u, 0x7FFFFFFFu & ~2u, lk.inertia, &linkInst[i]);
		}

		const int js = useDvi ? B4_JOINT_SOLVER_DVI : B4_JOINT_SOLVER_PGS;
		for (int j = 0; j < kNumJoints; ++j)
		{
			const auto& sp = kJoints[j];
			int uid = sp.revolute
				? pipeline->createHingeConstraint(links[sp.a], links[sp.b], sp.pa, sp.pb, sp.axA, sp.axB, 1e30f)
				: pipeline->createSliderConstraint(links[sp.a], links[sp.b], sp.pa, sp.pb, sp.axA, 1e30f);
			pipeline->setJointSolver(uid, js, 10);
			if (sp.revolute) hinges[j] = uid;
			else sliders[j - 6] = uid;
		}
	}

	void drive(b4_GpuRigidBodyPipelineCUDA* pipeline, b4_GpuNarrowPhaseCUDA* np, cudaStream_t stream,
			   float downFrac, float yawDeg, float openingFrac, float gripForce, bool mirrorJaws = true) const
	{
		float qTgt[6], vZero[6] = {};
		for (int j = 0; j < 6; ++j) qTgt[j] = (kQPick[j] - kQHover[j]) * downFrac;
		qTgt[0] += yawDeg * kDegToRad;
		pipeline->setHingeMotors(6, hinges, qTgt, vZero, 0.3f, 35.f, true);

		const float open = kJawOpen * openingFrac;
		float t7 = open, t8 = -open, v0 = 0.f;
		if (mirrorJaws)
		{
			cudaStreamSynchronize(stream);
			np->readbackAllBodiesToCpu();
			const b4_RigidBodyData* bodies = np->getBodiesCpu();
			const auto& j7 = kJoints[6];
			const auto& bA = bodies[links[6]];
			const auto& bB = bodies[links[7]];
			const Quat qA(bA.m_quat.x, bA.m_quat.y, bA.m_quat.z, bA.m_quat.w);
			const Quat qB(bB.m_quat.x, bB.m_quat.y, bB.m_quat.z, bB.m_quat.w);
			const Vec3 pA = quatRotate(qA, Vec3(j7.pa[0], j7.pa[1], j7.pa[2]));
			const Vec3 pB = quatRotate(qB, Vec3(j7.pb[0], j7.pb[1], j7.pb[2]));
			const Vec3 d(bB.m_pos.x + pB.x - bA.m_pos.x - pA.x,
						 bB.m_pos.y + pB.y - bA.m_pos.y - pA.y,
						 bB.m_pos.z + pB.z - bA.m_pos.z - pA.z);
			const Vec3 axW = quatRotate(qA, Vec3(j7.axA[0], j7.axA[1], j7.axA[2]));
			const float len = std::max(1e-8f, std::sqrt(axW.x * axW.x + axW.y * axW.y + axW.z * axW.z));
			t8 = -(d.x * axW.x + d.y * axW.y + d.z * axW.z) / len;
		}
		pipeline->setSliderMotors(1, &sliders[0], &t7, &v0, 0.1f, gripForce, true);
		pipeline->setSliderMotors(1, &sliders[1], &t8, &v0, mirrorJaws ? 0.3f : 0.1f,
								  mirrorJaws ? std::max(kMirrorForce, 5.f * gripForce) : gripForce, true);
	}
};

}  // namespace piper
}  // namespace b4
