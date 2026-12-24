// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Bullet 4 Example Browser: Piper ImGui (faithful C++ port of piper_imgui.py).
//
// AgileX Piper 6-DOF robot arm + parallel-jaw gripper picking a 2 cm textured cube,
// driven by a live editable Dear ImGui state machine:
//   - Exact URDF link COM frames, principal diagonal inertias, convex hulls, compound
//     finger pads, 6 revolute hinges + 2 prismatic slider jaws (PGS or PGS+DVI routing).
//   - JawMirror coupling (joint8 mirrors measured joint7 rail position) or Independent Jaws.
//   - Loads detail/grid material-atlas .npz meshes + table wood texture when present, with
//     clean built-in hull/box fallback when assets are absent or --offline.
//   - Full interactive ImGui state machine (Manual buttons, editable step Sequence table,
//     cube XYZ/RPY & actual-vs-target joint table, log grip-force slider) + right-drag pick.
#include "b4_sample_common.h"
#include "b4_download_ui.h"

#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"
#include "bullet4/rigidbody/gpu_joint_solver_cuda.h"
#include "imgui.h"
#include "stb_image/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace b4
{
namespace
{
constexpr float kTableTop = 0.625f;
constexpr float kCubeSide = 0.02f;
constexpr float kCubeMass = 0.005f;
constexpr float kPickX = 0.25f;
constexpr float kJawOpen = 0.025f;
constexpr float kMirrorForce = 20.0f;
constexpr float kBaseLimitDeg = 150.0f;
constexpr float kSimDt = 1.0f / 240.0f;
constexpr float kRadToDeg = 57.29577951308232f;
constexpr float kDegToRad = 0.017453292519943295f;

constexpr float kPiperQPick[6] = {3.9497875e-06f, 1.6644995f, -0.74594651f, 1.0851411e-05f, 0.73944701f, -1.091644e-05f};
constexpr float kPiperQHover[6] = {2.6412322e-06f, 1.4843999f, -0.95437308f, 8.093164e-06f, 1.1279732f, -7.6753806e-06f};

constexpr int kNumLinks = 9;
constexpr int kNumJoints = 8;

struct PiperLinkSpec
{
	const char* name;
	float mass;
	float pos[3];
	float orn[4];
	float inertia[3];
	float color[3];
	float friction;
};

static const PiperLinkSpec kLinks[kNumLinks] = {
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
	 {0.79215686f, 0.81960784f, 0.93333333f}, 1.5f},
	{"link8", 0.025f, {-0.099349023f, 0.034722412f, 0.76749311f},
	 {0.47556848f, 0.42062513f, 0.57520021f, -0.51580408f}, {5.0885984e-06f, 7.3678257e-05f, 7.7453145e-05f},
	 {0.79215686f, 0.81960784f, 0.93333333f}, 1.5f},
};

struct PiperJointSpec
{
	int a;
	int b;
	bool revolute;
	float pa[3];
	float pb[3];
	float axA[3];
	float axB[3];
};

static const PiperJointSpec kJoints[kNumJoints] = {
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
	float pos[3];
	float orn[4];
	float half[3];
};

static const FingerBoxSpec kFingerBoxes[2] = {
	{{-0.035964947f, 0.00049015616f, -0.015001634f},
	 {-0.028446992f, -0.10930237f, 0.70415515f, 0.70100591f},
	 {0.012f, 0.011f, 0.002f}},
	{{-0.0011099317f, -0.00090205194f, 0.0020112918f},
	 {-0.028446992f, -0.10930237f, 0.70415515f, 0.70100591f},
	 {0.014f, 0.0265f, 0.006f}},
};

// Exact support-point convex hulls (in link COM frame) for base_link and link1..link6.
static const float kHullBaseLink[24 * 3] = {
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
static const float kHullLink1[23 * 3] = {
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
static const float kHullLink2[26 * 3] = {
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
static const float kHullLink3[22 * 3] = {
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
static const float kHullLink4[26 * 3] = {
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
static const float kHullLink5[25 * 3] = {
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
static const float kHullLink6[25 * 3] = {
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

struct HullRef
{
	const float* pts;
	int count;
};
static const HullRef kLinkHulls[7] = {
	{kHullBaseLink, 24}, {kHullLink1, 23}, {kHullLink2, 26}, {kHullLink3, 22},
	{kHullLink4, 26},    {kHullLink5, 25}, {kHullLink6, 25},
};

// ---------------- Minimal math & file utilities ----------------

inline float smoothstep01(float u)
{
	u = std::clamp(u, 0.f, 1.f);
	return u * u * (3.f - 2.f * u);
}

inline Quat quatConj(Quat q) { return Quat(-q.x, -q.y, -q.z, q.w); }

inline Vec3 quatToRotvec(Quat q)
{
	const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	if (n < 1e-8f) return Vec3(0.f, 0.f, 0.f);
	float x = q.x / n, y = q.y / n, z = q.z / n, w = q.w / n;
	if (w < 0.f)
	{
		x = -x;
		y = -y;
		z = -z;
		w = -w;
	}
	const float s = std::sqrt(x * x + y * y + z * z);
	if (s < 1e-7f) return Vec3(2.f * x, 2.f * y, 2.f * z);
	const float ang = 2.f * std::atan2(s, w) / s;
	return Vec3(x * ang, y * ang, z * ang);
}

inline Vec3 quatToEulerXyzDeg(Quat q)
{
	// Extrinsic XYZ (same as scipy/metamorphysics Rotation.as_euler('xyz', degrees=True))
	const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
	const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
	const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
	const float r00 = 1.f - 2.f * (yy + zz);
	const float r10 = 2.f * (xy + wz);
	const float r20 = 2.f * (xz - wy);
	const float r21 = 2.f * (yz + wx);
	const float r22 = 1.f - 2.f * (xx + yy);
	const float pitch = std::asin(std::clamp(-r20, -1.f, 1.f));
	const float roll = std::atan2(r21, r22);
	const float yaw = std::atan2(r10, r00);
	return Vec3(roll * kRadToDeg, pitch * kRadToDeg, yaw * kRadToDeg);
}

inline bool fileExists(const std::string& p)
{
	std::ifstream f(p, std::ios::binary);
	return f.good();
}

inline std::string findFirstExisting(const std::vector<std::string>& candidates)
{
	for (const auto& c : candidates)
		if (!c.empty() && fileExists(c)) return c;
	return {};
}

// Lightweight .npz reader (ZIP STORED / DEFLATE via stb_image + NumPy .npy v1/v2 parser)
inline bool loadNpzMesh(const std::string& path, std::vector<float>& outVerts9, std::vector<int>& outIndices)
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
		return uint32_t(buf[o]) | (uint32_t(buf[o + 1]) << 8) | (uint32_t(buf[o + 2]) << 16) |
			   (uint32_t(buf[o + 3]) << 24);
	};

	// Locate End of Central Directory (0x06054b50) to read reliable sizes even with data descriptors.
	size_t eocd = buf.size();
	const size_t minOff = (buf.size() > 65560) ? (buf.size() - 65560) : 0;
	for (size_t i = buf.size() - 22; i >= minOff; --i)
	{
		if (u32(i) == 0x06054b50u)
		{
			eocd = i;
			break;
		}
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
		const uint32_t compSize = u32(cdOff + 20);
		const uint32_t uncompSize = u32(cdOff + 24);
		const uint16_t nameLen = u16(cdOff + 28);
		const uint16_t extraLen = u16(cdOff + 30);
		const uint16_t cmtLen = u16(cdOff + 32);
		const uint32_t localOff = u32(cdOff + 42);
		const std::string name(reinterpret_cast<const char*>(buf.data() + cdOff + 46), nameLen);
		cdOff += 46u + nameLen + extraLen + cmtLen;

		if (name != "vertices.npy" && name != "indices.npy") continue;
		if (localOff + 30 > buf.size() || u32(localOff) != 0x04034b50u) return false;
		const uint16_t lName = u16(localOff + 26);
		const uint16_t lExtra = u16(localOff + 28);
		const size_t dataOff = size_t(localOff) + 30u + lName + lExtra;
		if (dataOff + compSize > buf.size()) return false;

		std::vector<uint8_t> raw;
		if (method == 0)
		{
			raw.assign(buf.begin() + std::ptrdiff_t(dataOff), buf.begin() + std::ptrdiff_t(dataOff + uncompSize));
		}
		else if (method == 8)
		{
			int outLen = 0;
			char* dec = stbi_zlib_decode_noheader_malloc(reinterpret_cast<const char*>(buf.data() + dataOff),
														 int(compSize), &outLen);
			if (!dec || outLen <= 16)
			{
				if (dec) std::free(dec);
				return false;
			}
			raw.assign(reinterpret_cast<const uint8_t*>(dec), reinterpret_cast<const uint8_t*>(dec) + outLen);
			std::free(dec);
		}
		else
		{
			return false;
		}
		if (raw.size() < 16 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0) return false;
		const uint8_t major = raw[6];
		size_t hdrLen = 0, payloadOff = 0;
		if (major == 1)
		{
			hdrLen = uint16_t(raw[8] | (uint16_t(raw[9]) << 8));
			payloadOff = 10 + hdrLen;
		}
		else
		{
			hdrLen = uint32_t(raw[8]) | (uint32_t(raw[9]) << 8) | (uint32_t(raw[10]) << 16) |
					 (uint32_t(raw[11]) << 24);
			payloadOff = 12 + hdrLen;
		}
		if (payloadOff >= raw.size()) return false;
		const size_t nbytes = raw.size() - payloadOff;
		if (name == "vertices.npy")
		{
			if (nbytes % (9 * sizeof(float)) != 0) return false;
			outVerts9.resize(nbytes / sizeof(float));
			std::memcpy(outVerts9.data(), raw.data() + payloadOff, nbytes);
			gotV = true;
		}
		else
		{
			if (nbytes % sizeof(int32_t) != 0) return false;
			outIndices.resize(nbytes / sizeof(int32_t));
			std::memcpy(outIndices.data(), raw.data() + payloadOff, nbytes);
			gotI = true;
		}
	}
	return gotV && gotI;
}

inline int registerPngTexture(ExampleScene& scene, const std::string& path, bool flipY = true)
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

// Exact cube_image() from piper_imgui.py: 128x128 orange (#e39c29) & navy (#293c62) 4x4 checkerboard, 3px white border.
inline int registerPiperCubeTexture(ExampleScene& scene)
{
	constexpr int kW = 128;
	std::vector<unsigned char> rgb(static_cast<size_t>(kW) * kW * 3u);
	for (int y = 0; y < kW; ++y)
	{
		for (int x = 0; x < kW; ++x)
		{
			const bool border = (x < 3 || x >= kW - 3 || y < 3 || y >= kW - 3);
			const bool navy = (((x / 32) + (y / 32)) % 2) != 0;
			const size_t idx = (size_t(y) * kW + size_t(x)) * 3u;
			if (border)
			{
				rgb[idx + 0] = 255;
				rgb[idx + 1] = 255;
				rgb[idx + 2] = 255;
			}
			else if (navy)
			{
				rgb[idx + 0] = 0x29;
				rgb[idx + 1] = 0x3c;
				rgb[idx + 2] = 0x62;
			}
			else
			{
				rgb[idx + 0] = 0xe3;
				rgb[idx + 1] = 0x9c;
				rgb[idx + 2] = 0x29;
			}
		}
	}
	return scene.registerTexture(rgb.data(), kW, kW, true);
}

// Simple Wavefront OBJ loader (matching piper_pick_assets.py::load_obj_render_mesh for table.obj)
inline bool loadObjRenderMesh(const std::string& path, std::vector<float>& outV9, std::vector<int>& outIdx)
{
	std::ifstream f(path);
	if (!f) return false;
	std::vector<std::array<float, 3>> pos, nrm;
	std::vector<std::array<float, 2>> uv;
	std::unordered_map<std::string, int> cache;
	std::string line;
	while (std::getline(f, line))
	{
		std::istringstream ss(line);
		std::string head;
		if (!(ss >> head)) continue;
		if (head == "v")
		{
			float x = 0, y = 0, z = 0;
			ss >> x >> y >> z;
			pos.push_back({x, y, z});
		}
		else if (head == "vn")
		{
			float x = 0, y = 0, z = 1;
			ss >> x >> y >> z;
			nrm.push_back({x, y, z});
		}
		else if (head == "vt")
		{
			float u = 0, v = 0;
			ss >> u >> v;
			uv.push_back({u, v});
		}
		else if (head == "f")
		{
			std::vector<int> poly;
			std::string tok;
			while (ss >> tok)
			{
				auto it = cache.find(tok);
				if (it != cache.end())
				{
					poly.push_back(it->second);
					continue;
				}
				int vi = 0, ti = -1, ni = -1;
				size_t s1 = tok.find('/');
				if (s1 == std::string::npos)
				{
					vi = std::atoi(tok.c_str()) - 1;
				}
				else
				{
					vi = std::atoi(tok.substr(0, s1).c_str()) - 1;
					size_t s2 = tok.find('/', s1 + 1);
					if (s2 == std::string::npos)
					{
						if (s1 + 1 < tok.size()) ti = std::atoi(tok.substr(s1 + 1).c_str()) - 1;
					}
					else
					{
						if (s2 > s1 + 1) ti = std::atoi(tok.substr(s1 + 1, s2 - s1 - 1).c_str()) - 1;
						if (s2 + 1 < tok.size()) ni = std::atoi(tok.substr(s2 + 1).c_str()) - 1;
					}
				}
				const auto p = (vi >= 0 && vi < int(pos.size())) ? pos[size_t(vi)] : std::array<float, 3>{0, 0, 0};
				const auto n = (ni >= 0 && ni < int(nrm.size())) ? nrm[size_t(ni)] : std::array<float, 3>{0, 0, 1};
				const auto t = (ti >= 0 && ti < int(uv.size())) ? uv[size_t(ti)] : std::array<float, 2>{0, 0};
				const int idx = int(outV9.size() / 9);
				outV9.insert(outV9.end(), {p[0], p[1], p[2], 1.f, n[0], n[1], n[2], t[0], t[1]});
				cache[tok] = idx;
				poly.push_back(idx);
			}
			for (size_t k = 1; k + 1 < poly.size(); ++k)
			{
				outIdx.push_back(poly[0]);
				outIdx.push_back(poly[k]);
				outIdx.push_back(poly[k + 1]);
			}
		}
	}
	return !outV9.empty() && !outIdx.empty();
}

// Fallback visual box sized to a link's convex hull AABB if .npz visual assets are unavailable.
inline int registerHullFallbackShape(ExampleScene& scene, const float* pts, int count)
{
	float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
	for (int i = 0; i < count; ++i)
	{
		for (int a = 0; a < 3; ++a)
		{
			mn[a] = std::min(mn[a], pts[i * 3 + a]);
			mx[a] = std::max(mx[a], pts[i * 3 + a]);
		}
	}
	return scene.registerBox(std::max(0.005f, 0.5f * (mx[0] - mn[0])), std::max(0.005f, 0.5f * (mx[1] - mn[1])),
							 std::max(0.005f, 0.5f * (mx[2] - mn[2])));
}

// ---------------- State Machine (100% faithful to piper_imgui.py) ----------------

enum class PiperAction : int
{
	GoDown = 0,
	GoUp = 1,
	CloseGripper = 2,
	OpenGripper = 3,
	RotateBase = 4,
	Wait = 5
};

static const char* kActionNames[6] = {"Go down", "Go up", "Close gripper", "Open gripper", "Rotate base", "Wait"};

struct PiperStep
{
	PiperAction action = PiperAction::Wait;
	float seconds = 1.0f;
	float degrees = 0.0f;
};

struct PiperStateMachine
{
	std::vector<PiperStep> steps;
	bool loop = true;
	float down = 0.0f;
	float opening = 1.0f;
	float yaw = 0.0f;

	bool hasProgram = false;
	bool runningSequence = false;
	PiperStep manualStep{};
	int index = 0;
	float elapsed = 0.0f;
	float origin = 0.0f;
	bool paused = false;

	static std::vector<PiperStep> defaultSequence()
	{
		return {
			{PiperAction::Wait, 0.5f, 0.f},          {PiperAction::GoDown, 3.0f, 0.f},
			{PiperAction::CloseGripper, 1.0f, 0.f},  {PiperAction::Wait, 0.15f, 0.f},
			{PiperAction::GoUp, 3.0f, 0.f},          {PiperAction::RotateBase, 6.0f, 60.f},
			{PiperAction::RotateBase, 6.0f, 0.f},    {PiperAction::GoDown, 3.0f, 0.f},
			{PiperAction::OpenGripper, 1.0f, 0.f},   {PiperAction::GoUp, 3.0f, 0.f},
		};
	}

	const PiperStep* current() const
	{
		if (!hasProgram) return nullptr;
		if (!runningSequence) return &manualStep;
		return (index >= 0 && index < int(steps.size())) ? &steps[size_t(index)] : nullptr;
	}

	float progress() const
	{
		const PiperStep* s = current();
		if (!s || s->seconds <= 0.f) return 1.f;
		return std::min(1.f, elapsed / s->seconds);
	}

	float stateVar(PiperAction a) const
	{
		switch (a)
		{
			case PiperAction::GoDown:
			case PiperAction::GoUp:
				return down;
			case PiperAction::CloseGripper:
			case PiperAction::OpenGripper:
				return opening;
			case PiperAction::RotateBase:
				return yaw;
			default:
				return 0.f;
		}
	}

	void applyStepValue(const PiperStep& s, float u)
	{
		const float e = smoothstep01(u);
		switch (s.action)
		{
			case PiperAction::GoDown:
				down = origin + (1.f - origin) * e;
				break;
			case PiperAction::GoUp:
				down = origin + (0.f - origin) * e;
				break;
			case PiperAction::CloseGripper:
				opening = origin + (0.f - origin) * e;
				break;
			case PiperAction::OpenGripper:
				opening = origin + (1.f - origin) * e;
				break;
			case PiperAction::RotateBase:
				yaw = origin + (s.degrees - origin) * e;
				break;
			case PiperAction::Wait:
				break;
		}
	}

	void begin(int idx, float startElapsed = 0.f)
	{
		index = idx;
		elapsed = startElapsed;
		const PiperStep* s = current();
		origin = s ? stateVar(s->action) : 0.f;
	}

	void start(int idx = 0)
	{
		if (idx < 0 || idx >= int(steps.size()))
		{
			stop();
			return;
		}
		hasProgram = true;
		runningSequence = true;
		paused = false;
		begin(idx, 0.f);
	}

	void runManual(const PiperStep& s)
	{
		manualStep = s;
		hasProgram = true;
		runningSequence = false;
		paused = false;
		begin(0, 0.f);
	}

	void stop()
	{
		hasProgram = false;
		runningSequence = false;
	}

	void restartCurrent()
	{
		if (runningSequence) start(std::clamp(index, 0, std::max(0, int(steps.size()) - 1)));
	}

	float totalDuration() const
	{
		float sum = 0.f;
		for (const auto& s : steps) sum += s.seconds;
		return sum;
	}

	void advance(float dt)
	{
		if (!hasProgram || paused) return;
		elapsed += dt;
		const int maxHops = runningSequence ? (int(steps.size()) + 1) : 2;
		for (int hop = 0; hop < maxHops; ++hop)
		{
			const PiperStep* s = current();
			if (!s)
			{
				stop();
				return;
			}
			applyStepValue(*s, progress());
			if (elapsed < s->seconds) return;
			const float carry = elapsed - s->seconds;
			if (runningSequence && index + 1 < int(steps.size()))
			{
				begin(index + 1, carry);
			}
			else if (runningSequence && loop && totalDuration() > 0.f)
			{
				begin(0, carry);
			}
			else
			{
				stop();
				return;
			}
		}
	}

	void computeTargetJoints(float qOut[6]) const
	{
		for (int i = 0; i < 6; ++i) qOut[i] = kPiperQHover[i] + (kPiperQPick[i] - kPiperQHover[i]) * down;
		qOut[0] += yaw * kDegToRad;
	}
};

// ---------------- PiperImGuiSample ----------------

class PiperImGuiSample : public RigidBodySample
{
public:
	void defineParams(ParamList& p) override
	{
		p.addCombo("Grid", {"1x1 (1 arm)", "2x2 (4 arms)", "4x4 (16 arms)"}, 0, true,
				   "Number of parallel Piper pick-and-place setups");
		p.addCombo("Joint Solver", {"PGS", "PGS + DVI", "Mixed (PGS / PGS+DVI)"}, 0, true,
				   "Joint routing solver per setup");
		p.addBool("Close-Up Camera", true, true, "Frame a central arm up close on multi-arm grids");
		p.addBool("Independent Jaws", false, true, "Off = JawMirror coupling (joint8 mirrors joint7)");
		p.addBool("Auto-Start", true, true, "Run the pick-and-place sequence immediately on setup");
	}

	void setup(ExampleContext& ctx) override
	{
		int gridChoice = std::clamp(ctx.params->getInt("Grid", 0), 0, 2);
		if (ctx.offline) gridChoice = 0;
		const int dims[3] = {1, 2, 4};
		m_dimX = dims[gridChoice];
		m_dimY = dims[gridChoice];
		const int nSetups = m_dimX * m_dimY;
		m_solverChoice = std::clamp(ctx.params->getInt("Joint Solver", 0), 0, 2);
		m_independentJaws = ctx.params->getBool("Independent Jaws", false);
		const bool closeup = (nSetups == 1) || ctx.params->getBool("Close-Up Camera", true);
		const bool autoStart = ctx.params->getBool("Auto-Start", true);

		m_setups.clear();
		m_staticBodies.clear();
		m_allHinges.clear();
		m_jaw7Sliders.clear();
		m_jaw8Sliders.clear();
		m_hingeTargets.clear();
		m_hingeVels.clear();
		m_jaw7Targets.clear();
		m_jaw8Targets.clear();
		m_jawVels.clear();
		m_pickUid = -1;
		m_pickBody = -1;
		m_simTime = 0.f;
		m_accumDt = 0.f;
		m_frameCount = 0;

		// Preserve user-edited sequence across restarts if already populated, else initialize default.
		if (m_machine.steps.empty()) m_machine.steps = PiperStateMachine::defaultSequence();
		m_machine.down = 0.f;
		m_machine.opening = 1.f;
		m_machine.yaw = 0.f;
		m_machine.loop = true;
		m_machine.start(0);
		m_machine.paused = !autoStart && !ctx.offline;
		m_waitingForAssets = false;
		m_pendingReq.clear();

		// Locate Piper visual assets (detail or grid .npz + material atlas + table texture/obj) BEFORE building world
		const char* home = std::getenv("HOME");
		const char* xdg = std::getenv("XDG_CACHE_HOME");
		const std::string homeStr = home ? std::string(home) : std::string();
		const std::string cacheBase = (xdg && xdg[0]) ? std::string(xdg) : (homeStr + "/.cache");
		const std::string b4Cache = AssetFetcher::cacheRoot(ctx.assetsDir);
		std::vector<std::string> piperAssetDirs = {
			b4Cache + "/piper",
		};
		if (!ctx.assetsDir.empty()) piperAssetDirs.push_back(ctx.assetsDir + "/piper");
		if (!ctx.dataDir.empty())
		{
			piperAssetDirs.push_back(ctx.dataDir + "/assets/piper");
			piperAssetDirs.push_back(ctx.dataDir + "/../../final/metamorphysics_web/docs/data/piper");
			piperAssetDirs.push_back(ctx.dataDir + "/../../metamorphysics_web/docs/data/piper");
		}
		piperAssetDirs.push_back("../metamorphysics/examples/python/assets/piper");
		if (!homeStr.empty()) piperAssetDirs.push_back(homeStr + "/dev/metamorphysics/examples/python/assets/piper");

		std::vector<std::string> tableAssetDirs = {
			b4Cache + "/piper/table",
		};
		if (!ctx.assetsDir.empty()) tableAssetDirs.push_back(ctx.assetsDir + "/piper/table");
		if (!ctx.dataDir.empty())
		{
			tableAssetDirs.push_back(ctx.dataDir + "/assets/piper/table");
			tableAssetDirs.push_back(ctx.dataDir + "/../../final/metamorphysics_web/docs/data/piper/table");
			tableAssetDirs.push_back(ctx.dataDir + "/../../metamorphysics_web/docs/data/piper/table");
		}
		if (!homeStr.empty())
		{
			tableAssetDirs.push_back(cacheBase + "/metamorphysics/piper_pick_v1/table");
			tableAssetDirs.push_back(homeStr + "/dev/metamorphysics/examples/python/assets/piper/pick/table");
		}
		const std::string quality = (nSetups >= 16) ? "grid" : "detail";
		std::string piperDir;
		if (!ctx.offline)
		{
			for (const auto& d : piperAssetDirs)
			{
				if (!fileExists(d + "/materials_" + quality + ".png")) continue;
				bool allLinks = true;
				for (int i = 0; i < kNumLinks; ++i)
				{
					if (!fileExists(d + "/" + std::string(kLinks[i].name) + "_" + quality + ".npz"))
					{
						allLinks = false;
						break;
					}
				}
				if (allLinks)
				{
					piperDir = d;
					break;
				}
			}
		}
		std::string tableDir;
		if (!ctx.offline)
		{
			for (const auto& d : tableAssetDirs)
			{
				if (fileExists(d + "/table.png") && fileExists(d + "/table.obj"))
				{
					tableDir = d;
					break;
				}
			}
		}
		if ((piperDir.empty() || tableDir.empty()) && !ctx.offline)
		{
			destroyWorld();
			m_waitingForAssets = true;
			m_pendingReq = {
				"piper/materials_" + quality + ".png",
				"piper/table/table.obj",
				"piper/table/table.png",
			};
			for (int i = 0; i < kNumLinks; ++i)
				m_pendingReq.push_back("piper/" + std::string(kLinks[i].name) + "_" + quality + ".npz");
			ctx.scene->setBackgroundColor(0.08f, 0.09f, 0.11f);
			ctx.bodyCount = 0;
			m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
			ctx.statusText = "AgileX Piper: downloading meshes (~4 MB)...";
			return;
		}

		// Create Bullet 4 world sized for 16 * nSetups + 1 bodies.
		destroyWorld();
		m_upAxis = 2;
		const int maxBodies = 16 * nSetups + 16;
		b4_Config cfg;
		cfg.m_maxConvexBodies = maxBodies;
		cfg.m_maxConvexShapes = 64;
		cfg.m_maxBroadphasePairs = std::max(8192, maxBodies * 128);
		cfg.m_maxContactCapacity = std::max(1 << 16, nSetups * 4096);
		cfg.m_maxCompoundChildShapes = 64;
		cfg.m_compoundPairCapacity = std::max(4096, nSetups * 512);
		cfg.m_maxConvexVertices = 8192;
		cfg.m_maxConvexIndices = 32768;
		cfg.m_maxConvexUniqueEdges = 8192;

		cudaStreamCreate(&m_stream);
		m_bp = createBroadphase(ctx.solver->broadphase, m_stream);
		m_np = new b4_GpuNarrowPhaseCUDA(cfg, m_stream);
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_np, m_bp, cfg, m_stream);
		m_pipeline->setCenterOfMassOffsets(false);
		m_pipeline->setInertiaModel(B4_INERTIA_EXACT);
		m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		auto pow2Grid = [](int d) {
			int g = 2;
			while (g < 64 && g < 2 * d) g <<= 1;
			return g;
		};
		m_pipeline->setSolverGridDimensions(pow2Grid(m_dimX), pow2Grid(m_dimY), 2);
		m_pipeline->setBodyRegistrationMargin(0.01f);
		m_pipeline->setBatchCellSize(1.0f);
		const float grav[3] = {0.f, 0.f, -ctx.solver->gravity};
		m_pipeline->setGravity(grav);

		// Exact PGS & DVI settings from piper_imgui.py + demo_scale.py (push_pass_friction=True!)
		auto o = m_pipeline->getPgsContactSolver()->getOptions();
		o.substeps = 4;
		o.pushIterations = 1;
		o.relaxIterations = 1;
		o.linearSlop = 0.0002f;
		o.contactSpeed = 1.0f;
		o.contactHertz = 120.0f;
		o.contactDampingRatio = 3.0f;
		o.warmStartTolerance = 0.002f;
		o.jointHertz = 240.0f;
		o.pushPassFriction = true;
		o.nesterov = false;
		m_pipeline->getPgsContactSolver()->setOptions(o);
		m_pipeline->setJointCouplingIterations(4);
		if (auto* dvi = m_pipeline->getDviSolver())
		{
			auto& ds = dvi->settings();
			ds.iterations = 24;
			ds.couplingIterations = 8;
			ds.alpha = 0.001f;
			ds.regularization = 1e-8f;
			ds.singlePrecision = false;
		}
#ifndef B4_CPU
		m_pipeline->setUseStepGraph(true);
#endif
		m_hasAppliedSolver = true;
		m_appliedSolver = *ctx.solver;

		// Register visual textures & shapes
		const int robotTex = (!piperDir.empty())
								 ? registerPngTexture(*ctx.scene, piperDir + "/materials_" + quality + ".png", true)
								 : -1;
		const int tableTex = (!tableDir.empty()) ? registerPngTexture(*ctx.scene, tableDir + "/table.png", true) : -1;
		const int cubeTex = registerPiperCubeTexture(*ctx.scene);
		m_loadedDetailAssets = (robotTex >= 0);

		int tableVis = -1;
		if (tableTex >= 0)
		{
			std::vector<float> tv;
			std::vector<int> ti;
			if (loadObjRenderMesh(tableDir + "/table.obj", tv, ti))
				tableVis = ctx.scene->registerTexturedMesh(tv.data(), int(tv.size() / 9), ti.data(), int(ti.size()),
														   tableTex, false);
			else
				tableVis = ctx.scene->registerTexturedBox(0.5f, 0.5f, 0.5f, tableTex, 1.f);
		}
		else
		{
			tableVis = ctx.scene->registerBox(0.5f, 0.5f, 0.5f);
		}
		const int cubeVis = (cubeTex >= 0) ? ctx.scene->registerTexturedBox(0.5f * kCubeSide, 0.5f * kCubeSide,
																			0.5f * kCubeSide, cubeTex, 1.f)
										   : ctx.scene->registerBox(0.5f * kCubeSide, 0.5f * kCubeSide, 0.5f * kCubeSide);

		// Register collision shapes & per-link visual shapes
		auto makeBoxCol = [&](float hx, float hy, float hz) {
			const float v[8 * 4] = {-hx, -hy, -hz, 0, hx, -hy, -hz, 0, -hx, hy, -hz, 0, hx, hy, -hz, 0,
									-hx, -hy,  hz, 0, hx, -hy,  hz, 0, -hx, hy,  hz, 0, hx, hy,  hz, 0};
			const float sc[4] = {1, 1, 1, 1};
			return m_np->registerConvexHullShape(v, 4 * sizeof(float), 8, sc);
		};
		const float maxAbsX = 0.5f * float(m_dimX - 1) * 1.9f;
		const float maxAbsY = 0.5f * float(m_dimY - 1) * 1.5f;
		const float floorHx = maxAbsX + 0.95f;
		const float floorHy = maxAbsY + 0.75f;
		const float floorHz = 0.025f;
		const int floorCol = makeBoxCol(floorHx, floorHy, floorHz);
		const int floorVis = ctx.scene->registerBox(floorHx, floorHy, floorHz);
		const int tableTopCol = makeBoxCol(0.75f, 0.5f, 0.025f);
		const int tableLegCol = makeBoxCol(0.05f, 0.05f, 0.29f);
		const int cubeCol = makeBoxCol(0.5f * kCubeSide, 0.5f * kCubeSide, 0.5f * kCubeSide);

		// Link collision shapes (convex hulls for base_link..link6, 2-box compounds for link7/link8)
		int linkCol[kNumLinks];
		int linkVis[kNumLinks];
		const int fb0 = makeBoxCol(kFingerBoxes[0].half[0], kFingerBoxes[0].half[1], kFingerBoxes[0].half[2]);
		const int fb1 = makeBoxCol(kFingerBoxes[1].half[0], kFingerBoxes[1].half[1], kFingerBoxes[1].half[2]);
		b4_AlignedObjectArray<b4_GpuChildShape> fingerChildren;
		for (int c = 0; c < 2; ++c)
		{
			b4_GpuChildShape ch{};
			ch.m_shapeIndex = (c == 0) ? fb0 : fb1;
			ch.m_childPosition = b4_MakeFloat4(kFingerBoxes[c].pos[0], kFingerBoxes[c].pos[1], kFingerBoxes[c].pos[2], 0.f);
			ch.m_childOrientation =
				b4_Quat(kFingerBoxes[c].orn[0], kFingerBoxes[c].orn[1], kFingerBoxes[c].orn[2], kFingerBoxes[c].orn[3]);
			fingerChildren.push_back(ch);
		}
		const int fingerCol = m_np->registerCompoundShape(&fingerChildren);

		for (int i = 0; i < kNumLinks; ++i)
		{
			if (i < 7)
			{
				std::vector<float> pts4(static_cast<size_t>(kLinkHulls[i].count) * 4u, 0.f);
				for (int k = 0; k < kLinkHulls[i].count; ++k)
				{
					pts4[size_t(k) * 4 + 0] = kLinkHulls[i].pts[k * 3 + 0];
					pts4[size_t(k) * 4 + 1] = kLinkHulls[i].pts[k * 3 + 1];
					pts4[size_t(k) * 4 + 2] = kLinkHulls[i].pts[k * 3 + 2];
				}
				const float sc[4] = {1, 1, 1, 1};
				linkCol[i] = m_np->registerConvexHullShape(pts4.data(), 4 * sizeof(float), kLinkHulls[i].count, sc);
			}
			else
			{
				linkCol[i] = fingerCol;
			}

			linkVis[i] = -1;
			if (robotTex >= 0)
			{
				std::vector<float> v9;
				std::vector<int> idx;
				if (loadNpzMesh(piperDir + "/" + std::string(kLinks[i].name) + "_" + quality + ".npz", v9, idx))
				{
					linkVis[i] = ctx.scene->registerTexturedMesh(v9.data(), int(v9.size() / 9), idx.data(),
																 int(idx.size()), robotTex, true);
				}
			}
			if (linkVis[i] < 0)
			{
				linkVis[i] = (i < 7) ? registerHullFallbackShape(*ctx.scene, kLinkHulls[i].pts, kLinkHulls[i].count)
									 : ctx.scene->registerBox(0.014f, 0.0265f, 0.008f);
			}
		}

		// Precompute initial relative orientations (for exact joint_state angle readout)
		for (int j = 0; j < kNumJoints; ++j)
		{
			const Quat qa(kLinks[kJoints[j].a].orn[0], kLinks[kJoints[j].a].orn[1], kLinks[kJoints[j].a].orn[2],
						  kLinks[kJoints[j].a].orn[3]);
			const Quat qb(kLinks[kJoints[j].b].orn[0], kLinks[kJoints[j].b].orn[1], kLinks[kJoints[j].b].orn[2],
						  kLinks[kJoints[j].b].orn[3]);
			m_buildRelOrn[j] = quatMul(quatConj(qa), qb);
		}

		ctx.scene->reserveInstances(maxBodies + 32);

		auto addSceneBody = [&](float mass, Vec3 pos, Quat orn, int colSh, int visSh, Vec3 color, Vec3 scale,
								float friction, unsigned int group, unsigned int mask,
								const float* diagInertia = nullptr) -> int {
			const float p[4] = {pos.x, pos.y, pos.z, 0.f};
			const float q[4] = {orn.x, orn.y, orn.z, orn.w};
			const int b = m_pipeline->registerPhysicsInstance(mass, p, q, colSh, 0, false);
			auto& bd = m_np->getInternalData()->m_bodyBufferCPU->at(b);
			bd.m_frictionCoeff = friction;
			bd.m_restituitionCoeff = 0.0f;
			if (mass > 0.f && diagInertia)
			{
				const float I9[9] = {diagInertia[0], 0, 0, 0, diagInertia[1], 0, 0, 0, diagInertia[2]};
				m_pipeline->setBodyMassProperties(b, mass, I9, nullptr);
			}
			m_pipeline->setBodyCollisionFilter(b, group, mask);
			if (mass == 0.f) m_staticBodies.push_back(b);
			const int inst = ctx.scene->addInstance(visSh, pos, orn, color, scale);
			ctx.scene->bindBodyInstance(b, inst);
			m_visuals.push_back(BodyVisual{b, inst, 0.05f, mass > 0.f});
			return b;
		};

		// Shared floor (body 0)
		m_groundBody = addSceneBody(0.f, Vec3(0.f, 0.f, -floorHz), Quat(), floorCol, floorVis, Vec3(0.22f, 0.26f, 0.30f),
									Vec3(1.f, 1.f, 1.f), 0.8f, 1u, 0x7fffffffu);

		// Populate dim_x x dim_y setups
		const Vec3 tableTint = (tableTex >= 0) ? Vec3(1.f, 1.f, 1.f) : Vec3(0.72f, 0.58f, 0.42f);
		for (int y = 0; y < m_dimY; ++y)
		{
			for (int x = 0; x < m_dimX; ++x)
			{
				const float ox = (float(x) - 0.5f * float(m_dimX - 1)) * 1.9f;
				const float oy = (float(y) - 0.5f * float(m_dimY - 1)) * 1.5f;
				const int cellIdx = y * m_dimX + x;
				const bool useDvi = (m_solverChoice == 1) || (m_solverChoice == 2 && (cellIdx % 2 == 1));

				// Table top + 4 legs
				addSceneBody(0.f, Vec3(ox, oy, 0.6f), Quat(), tableTopCol, tableVis, tableTint,
							 Vec3(1.5f, 1.0f, 0.05f), 0.8f, 1u, 0x7fffffffu);
				for (float lx : {-0.65f, 0.65f})
				{
					for (float ly : {-0.4f, 0.4f})
					{
						addSceneBody(0.f, Vec3(ox + lx, oy + ly, 0.29f), Quat(), tableLegCol, tableVis, tableTint,
									 Vec3(0.1f, 0.1f, 0.58f), 0.8f, 1u, 0x7fffffffu);
					}
				}

				Setup s{};
				s.x = x;
				s.y = y;
				s.useDvi = useDvi;
				for (int i = 0; i < kNumLinks; ++i)
				{
					const auto& lk = kLinks[i];
					const Vec3 col =
						(robotTex >= 0) ? Vec3(1.f, 1.f, 1.f) : Vec3(lk.color[0], lk.color[1], lk.color[2]);
					s.links[i] = addSceneBody(lk.mass, Vec3(ox + lk.pos[0], oy + lk.pos[1], lk.pos[2]),
											  Quat(lk.orn[0], lk.orn[1], lk.orn[2], lk.orn[3]), linkCol[i], linkVis[i],
											  col, Vec3(1.f, 1.f, 1.f), lk.friction, 2u, 0x7fffffffu & ~2u, lk.inertia);
				}

				const int jointSolver = useDvi ? B4_JOINT_SOLVER_DVI : B4_JOINT_SOLVER_PGS;
				for (int j = 0; j < kNumJoints; ++j)
				{
					const auto& js = kJoints[j];
					const int a = s.links[js.a];
					const int b = s.links[js.b];
					int uid = -1;
					if (js.revolute)
					{
						uid = m_pipeline->createHingeConstraint(a, b, js.pa, js.pb, js.axA, js.axB, 1e30f);
						s.hinges[j] = uid;
						m_allHinges.push_back(uid);
					}
					else
					{
						uid = m_pipeline->createSliderConstraint(a, b, js.pa, js.pb, js.axA, 1e30f);
						if (j == 6)
						{
							s.sliders[0] = uid;
							m_jaw7Sliders.push_back(uid);
						}
						else
						{
							s.sliders[1] = uid;
							m_jaw8Sliders.push_back(uid);
						}
					}
					m_pipeline->setJointSolver(uid, jointSolver, 10);
				}

				// 2 cm cube on tabletop
				s.cube = addSceneBody(kCubeMass, Vec3(ox - 0.35f + kPickX, oy, kTableTop + 0.0101f), Quat(), cubeCol,
									  cubeVis, Vec3(1.f, 1.f, 1.f), Vec3(1.f, 1.f, 1.f), 1.2f, 1u, 0x7fffffffu);
				m_setups.push_back(s);
			}
		}

		// Initialize motors and finalize Bullet 4 world
		m_hingeTargets.assign(m_allHinges.size(), 0.f);
		m_hingeVels.assign(m_allHinges.size(), 0.f);
		m_jaw7Targets.assign(m_jaw7Sliders.size(), kJawOpen);
		m_jaw8Targets.assign(m_jaw8Sliders.size(), -kJawOpen);
		m_jawVels.assign(m_jaw7Sliders.size(), 0.f);

		m_pipeline->setHingeMotors(int(m_allHinges.size()), m_allHinges.data(), m_hingeTargets.data(),
								   m_hingeVels.data(), 0.3f, 35.f, true);
		applyJawMotors(m_jaw7Targets, m_jaw8Targets);
		uploadWorld(*ctx.scene);

		// Initial readout
		updateReadout();

		// Camera framing matching piper_imgui.py Viewer
		ctx.scene->setBackgroundColor(0.16f, 0.19f, 0.23f);
		const float focusX = closeup ? (float(m_dimX / 2) - 0.5f * float(m_dimX - 1)) * 1.9f : 0.f;
		const float focusY = closeup ? (float(m_dimY / 2) - 0.5f * float(m_dimY - 1)) * 1.5f : 0.f;
		const float dist = closeup ? 0.52f : 1.5f * float(std::max(m_dimX, m_dimY));
		ctx.scene->setCamera(Vec3(focusX - (closeup ? 0.20f : 0.f), focusY, 0.85f), dist, 45.f,
							 closeup ? -20.f : -25.f, 2, 0.01f, 80.f);
		ctx.scene->setShadowMapWorldSize(closeup ? 3.5f : std::max(4.f, 2.2f * float(std::max(m_dimX, m_dimY))));
		ctx.bodyCount = int(m_visuals.size());
	}

	void step(ExampleContext& ctx, float dt) override
	{
		if (m_waitingForAssets)
		{
			if (m_assetFetcher.state() == AssetFetcher::State::Ready)
			{
				ctx.requestRestart = true;
				return;
			}
			ctx.statusText = m_assetFetcher.statusMessage();
			return;
		}
		if (!m_pipeline) return;
		++m_frameCount;

		if (!m_physicsPaused)
		{
			int subFrames = 4;  // 4 x (1/240s) = 1/60s real-time
			if (!ctx.offline)
			{
				m_accumDt += std::min(dt, 0.05f);
				subFrames = 0;
				while (m_accumDt >= kSimDt && subFrames < 8)
				{
					m_accumDt -= kSimDt;
					++subFrames;
				}
			}
			for (int k = 0; k < subFrames; ++k)
			{
				applyControl();
				m_pipeline->stepSimulation(kSimDt);
				m_simTime += kSimDt;
				m_machine.advance(kSimDt);
			}
		}

		syncScene(ctx);
		if (m_pickUid >= 0 && m_pickBody >= 0 && ctx.solver->showDebugLines)
		{
			const Vec3 worldAnchor = currentPickAnchor();
			ctx.scene->drawLine(worldAnchor, m_pickTarget, Vec3(0.2f, 0.95f, 0.45f), 3.f);
		}
		if ((m_frameCount % 6 == 1) || ctx.offline) updateReadout();

		const PiperStep* cur = m_machine.current();
		const float cmUp = std::max(0.f, 100.f * (m_cubePos.z - kTableTop - 0.5f * kCubeSide));
		char buf[192];
		std::snprintf(buf, sizeof(buf), "Piper %dx%d | %s | cube %.1f cm up | t=%.2fs", m_dimX, m_dimY,
					  cur ? kActionNames[int(cur->action)] : "idle", cmUp, m_simTime);
		ctx.statusText = buf;
	}

	void drawOverlay(ExampleContext& ctx) override
	{
		if (!m_waitingForAssets) return;
		drawAssetDownloadCard(ctx, m_assetFetcher, "AgileX Piper ImGui",
							  "AgileX Piper 6-DOF robot arm & wooden table textured meshes (~4 MB)", [&]() {
								  if (!m_pendingReq.empty())
									  m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir,
																   false);
							  });
	}

	void drawGui(ExampleContext& ctx) override
	{
		if (m_waitingForAssets)
		{
			drawAssetDownloadSidebar(ctx, m_assetFetcher, [&]() {
				if (!m_pendingReq.empty())
					m_assetFetcher.startDownload(m_pendingReq, false, ctx.dataDir, ctx.assetsDir, false);
			});
			return;
		}
		auto& m = m_machine;
		ImGui::Spacing();
		ImGui::Separator();
		ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "Piper State Machine");

		// --- Status ---
		const PiperStep* cur = m.current();
		if (cur)
		{
			ImGui::Text("t = %6.2f s   %s, step %d%s", m_simTime, m.runningSequence ? "sequence" : "manual",
						m.index + 1, m.paused ? " (paused)" : "");
			char ov[96];
			if (cur->action == PiperAction::RotateBase)
				std::snprintf(ov, sizeof(ov), "Rotate base %+.0f deg  %.2f / %.2f s", cur->degrees, m.elapsed,
							  cur->seconds);
			else
				std::snprintf(ov, sizeof(ov), "%s  %.2f / %.2f s", kActionNames[int(cur->action)], m.elapsed,
							  cur->seconds);
			ImGui::ProgressBar(m.progress(), ImVec2(-1.f, 0.f), ov);
		}
		else
		{
			ImGui::Text("t = %6.2f s   idle", m_simTime);
			ImGui::ProgressBar(0.f, ImVec2(-1.f, 0.f), "idle - holding last pose");
		}

		// Cube pose & joint actual-vs-target readout
		const float cmUp = std::max(0.f, 100.f * (m_cubePos.z - kTableTop - 0.5f * kCubeSide));
		ImGui::Text("cube x%+.3f y%+.3f z%+.3f (%.1f cm up)", m_cubePos.x, m_cubePos.y, m_cubePos.z, cmUp);
		ImGui::Text("rpy  %+.1f  %+.1f  %+.1f deg", m_cubeRpy.x, m_cubeRpy.y, m_cubeRpy.z);

		float targetJ[8];
		m.computeTargetJoints(targetJ);
		targetJ[6] = kJawOpen * m.opening;
		targetJ[7] = -kJawOpen * m.opening;
		const ImGuiTableFlags jFlags =
			ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame;
		if (ImGui::BeginTable("piper_joints", 9, jFlags))
		{
			ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 38.f);
			static const char* kHdr[8] = {"j1", "j2", "j3", "j4", "j5", "j6", "w7", "w8"};
			for (const char* h : kHdr) ImGui::TableSetupColumn(h);
			ImGui::TableHeadersRow();
			const char* rowLabels[2] = {"act", "tgt"};
			const float* rowVals[2] = {m_jointActual, targetJ};
			for (int r = 0; r < 2; ++r)
			{
				ImGui::TableNextRow();
				ImGui::TableNextColumn();
				ImGui::TextDisabled("%s", rowLabels[r]);
				for (int k = 0; k < 8; ++k)
				{
					ImGui::TableNextColumn();
					if (k < 6)
						ImGui::Text("%+.0f", rowVals[r][k] * kRadToDeg);
					else
						ImGui::Text("%+.1f", 1000.f * rowVals[r][k]);
				}
			}
			ImGui::EndTable();
		}
		ImGui::TextDisabled("arm: deg | jaws: mm | down %.0f%% open %.0f%% yaw %+.0f", 100.f * m.down,
							100.f * m.opening, m.yaw);
		ImGui::Checkbox("Pause physics##piper", &m_physicsPaused);

		// --- Manual controls ---
		ImGui::Separator();
		ImGui::TextDisabled("Manual");
		const float halfW = 0.48f * ImGui::GetContentRegionAvail().x;
		if (ImGui::Button("Go down", ImVec2(halfW, 0)))
			m.runManual(PiperStep{PiperAction::GoDown, m_manualSeconds, 0.f});
		ImGui::SameLine();
		if (ImGui::Button("Go up", ImVec2(halfW, 0))) m.runManual(PiperStep{PiperAction::GoUp, m_manualSeconds, 0.f});
		if (ImGui::Button("Open gripper", ImVec2(halfW, 0)))
			m.runManual(PiperStep{PiperAction::OpenGripper, m_manualSeconds, 0.f});
		ImGui::SameLine();
		if (ImGui::Button("Close gripper", ImVec2(halfW, 0)))
			m.runManual(PiperStep{PiperAction::CloseGripper, m_manualSeconds, 0.f});
		if (ImGui::Button("Rotate base", ImVec2(halfW, 0)))
			m.runManual(PiperStep{PiperAction::RotateBase, m_manualSeconds, m_manualYaw});
		ImGui::SameLine();
		ImGui::SetNextItemWidth(halfW);
		ImGui::SliderFloat("##piper_yaw", &m_manualYaw, -kBaseLimitDeg, kBaseLimitDeg, "%.0f deg");
		if (ImGui::Button("Stop", ImVec2(halfW, 0))) m.stop();
		ImGui::SameLine();
		ImGui::SetNextItemWidth(halfW);
		ImGui::DragFloat("##piper_mt", &m_manualSeconds, 0.02f, 0.f, 20.f, "time %.2f s");

		ImGui::SetNextItemWidth(-1.f);
		if (ImGui::SliderFloat("##piper_grip", &m_gripForce, 0.1f, 20.f, "Grip force: %.1f N",
							   ImGuiSliderFlags_Logarithmic))
		{
			applyJawMotors(m_jaw7Targets, m_jaw8Targets);
		}
		if (ImGui::IsItemHovered()) ImGui::SetTooltip("Squeeze of the closing jaws; the cube weighs 0.05 N");

		// --- Sequence table ---
		ImGui::Separator();
		ImGui::TextDisabled("Sequence (total %.2f s)", m.totalDuration());
		if (m.runningSequence)
		{
			if (ImGui::Button(m.paused ? "Resume" : "Pause", ImVec2(64.f, 0))) m.paused = !m.paused;
		}
		else if (ImGui::Button("Run", ImVec2(64.f, 0)))
		{
			m.start(0);
		}
		ImGui::SameLine();
		if (ImGui::Button("Restart##seq")) m.start(0);
		ImGui::SameLine();
		ImGui::Checkbox("Loop##seq", &m.loop);

		int swapIdx = -1;
		int delIdx = -1;
		bool edited = false;
		const ImGuiTableFlags sFlags =
			ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit;
		if (ImGui::BeginTable("piper_seq", 5, sFlags))
		{
			ImGui::TableSetupColumn("#");
			ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthStretch);
			ImGui::TableSetupColumn("Sec");
			ImGui::TableSetupColumn("Deg");
			ImGui::TableSetupColumn("");
			for (int i = 0; i < int(m.steps.size()); ++i)
			{
				auto& st = m.steps[size_t(i)];
				ImGui::PushID(i);
				ImGui::TableNextRow();
				const bool isCur = m.runningSequence && i == m.index;
				if (isCur) ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, IM_COL32(51, 115, 217, 150));

				ImGui::TableNextColumn();
				char idxLabel[16];
				std::snprintf(idxLabel, sizeof(idxLabel), "%2d", i + 1);
				if (ImGui::Selectable(idxLabel, isCur)) m.start(i);
				if (ImGui::IsItemHovered()) ImGui::SetTooltip("Jump sequence to step %d", i + 1);

				ImGui::TableNextColumn();
				ImGui::SetNextItemWidth(-1.f);
				int act = int(st.action);
				if (ImGui::Combo("##act", &act, kActionNames, 6))
				{
					st.action = static_cast<PiperAction>(act);
					edited = true;
				}

				ImGui::TableNextColumn();
				ImGui::SetNextItemWidth(46.f);
				if (ImGui::DragFloat("##sec", &st.seconds, 0.05f, 0.f, 60.f, "%.1fs"))
					st.seconds = std::max(0.f, st.seconds);

				ImGui::TableNextColumn();
				if (st.action == PiperAction::RotateBase)
				{
					ImGui::SetNextItemWidth(42.f);
					if (ImGui::DragFloat("##deg", &st.degrees, 1.f, -kBaseLimitDeg, kBaseLimitDeg, "%.0f"))
						st.degrees = std::clamp(st.degrees, -kBaseLimitDeg, kBaseLimitDeg);
				}

				ImGui::TableNextColumn();
				if (ImGui::ArrowButton("##up", ImGuiDir_Up) && i > 0) swapIdx = i - 1;
				ImGui::SameLine();
				if (ImGui::ArrowButton("##dn", ImGuiDir_Down) && i + 1 < int(m.steps.size())) swapIdx = i;
				ImGui::SameLine();
				if (ImGui::SmallButton("x")) delIdx = i;
				ImGui::PopID();
			}
			ImGui::EndTable();
		}
		if (swapIdx >= 0 && swapIdx + 1 < int(m.steps.size()))
		{
			std::swap(m.steps[size_t(swapIdx)], m.steps[size_t(swapIdx + 1)]);
			edited = true;
		}
		if (delIdx >= 0 && delIdx < int(m.steps.size()))
		{
			m.steps.erase(m.steps.begin() + delIdx);
			edited = true;
		}
		if (edited) m.restartCurrent();

		if (ImGui::Button("Add step")) m.steps.push_back(PiperStep{PiperAction::Wait, 1.0f, 0.f});
		ImGui::SameLine();
		if (ImGui::Button("Default pick & place"))
		{
			m.steps = PiperStateMachine::defaultSequence();
			m.restartCurrent();
		}
		if (!m_loadedDetailAssets) ImGui::TextDisabled("(Fallback hull meshes; detail .npz not found)");
	}

	void teardown(ExampleContext& ctx) override
	{
		m_assetFetcher.cancel();
		RigidBodySample::teardown(ctx);
	}

	bool onPick(ExampleContext&, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		if (!m_pipeline) return false;
		const float rayLen = 20.f;
		// 1. Bullet 4 GPU/CPU raycast
		b4_AlignedObjectArray<b4_RayInfo> rays;
		b4_RayInfo r{};
		r.m_from = b4_MakeVector3(ro.x, ro.y, ro.z);
		r.m_to = b4_MakeVector3(ro.x + rd.x * rayLen, ro.y + rd.y * rayLen, ro.z + rd.z * rayLen);
		rays.push_back(r);
		b4_AlignedObjectArray<b4_RayHit> hits;
		b4_RayHit h{};
		h.m_hitFraction = 1.f;
		h.m_hitBody = -1;
		h.m_hitResult1 = -1;
		h.m_hitResult2 = m_groundBody;
		hits.push_back(h);
		m_pipeline->castRays(rays, hits);

		int bestBody = -1;
		float bestFrac = 1.f;
		if (hits[0].m_hitBody >= 0 && hits[0].m_hitFraction < 1.f)
		{
			bestBody = hits[0].m_hitBody;
			bestFrac = hits[0].m_hitFraction;
		}

		// 2. Exact OBB test on finger pads (link7 / link8), matching piper_imgui.py::ray_fingers
		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
		const Vec3 dVec(rd.x * rayLen, rd.y * rayLen, rd.z * rayLen);
		for (const auto& s : m_setups)
		{
			for (int idx : {7, 8})
			{
				const int b = s.links[idx];
				const auto& bd = bodies[b];
				const Vec3 bp(bd.m_pos.x, bd.m_pos.y, bd.m_pos.z);
				const Quat bq(bd.m_quat.x, bd.m_quat.y, bd.m_quat.z, bd.m_quat.w);
				for (int f = 0; f < 2; ++f)
				{
					const auto& fb = kFingerBoxes[f];
					const Vec3 c = vecAdd(bp, quatRotate(bq, Vec3(fb.pos[0], fb.pos[1], fb.pos[2])));
					const Quat q = quatMul(bq, Quat(fb.orn[0], fb.orn[1], fb.orn[2], fb.orn[3]));
					const Quat qInv = quatConj(q);
					const Vec3 lo = quatRotate(qInv, Vec3(ro.x - c.x, ro.y - c.y, ro.z - c.z));
					const Vec3 ld = quatRotate(qInv, dVec);
					float tNear = -1e30f, tFar = 1e30f;
					bool ok = true;
					const float loA[3] = {lo.x, lo.y, lo.z};
					const float ldA[3] = {ld.x, ld.y, ld.z};
					for (int ax = 0; ax < 3; ++ax)
					{
						if (std::fabs(ldA[ax]) < 1e-8f)
						{
							if (std::fabs(loA[ax]) > fb.half[ax])
							{
								ok = false;
								break;
							}
						}
						else
						{
							float t1 = (-fb.half[ax] - loA[ax]) / ldA[ax];
							float t2 = (fb.half[ax] - loA[ax]) / ldA[ax];
							if (t1 > t2) std::swap(t1, t2);
							tNear = std::max(tNear, t1);
							tFar = std::min(tFar, t2);
						}
					}
					if (ok && tNear <= tFar && tFar >= 0.f && tNear <= 1.f)
					{
						const float frac = std::max(0.f, tNear);
						if (frac < bestFrac)
						{
							bestFrac = frac;
							bestBody = b;
						}
					}
				}
			}
		}

		if (bestBody < 0 || std::find(m_staticBodies.begin(), m_staticBodies.end(), bestBody) != m_staticBodies.end())
			return false;

		const float dist = std::max(0.1f, bestFrac * rayLen);
		const Vec3 hitPt(ro.x + rd.x * dist, ro.y + rd.y * dist, ro.z + rd.z * dist);
		const auto& bd = bodies[bestBody];
		const Quat bq(bd.m_quat.x, bd.m_quat.y, bd.m_quat.z, bd.m_quat.w);
		m_pickLocal = quatRotate(quatConj(bq), Vec3(hitPt.x - bd.m_pos.x, hitPt.y - bd.m_pos.y, hitPt.z - bd.m_pos.z));
		const float pivA[3] = {m_pickLocal.x, m_pickLocal.y, m_pickLocal.z};
		const float pivB[3] = {hitPt.x, hitPt.y, hitPt.z + 0.025f};  // floor body sits at z = -0.025
		m_pickUid = m_pipeline->createPoint2PointConstraint(bestBody, m_groundBody, pivA, pivB, 1e30f);
		m_pipeline->setPointJointSpring(m_pickUid, 120.f, 6.f);
		m_pickBody = bestBody;
		m_pickTarget = hitPt;
		hitDist = dist;
		return true;
	}

	void onDrag(ExampleContext&, Vec3 ro, Vec3 rd, float hitDist) override
	{
		if (!m_pipeline || m_pickUid < 0) return;
		m_pickTarget = Vec3(ro.x + rd.x * hitDist, ro.y + rd.y * hitDist, ro.z + rd.z * hitDist);
		const float pivB[3] = {m_pickTarget.x, m_pickTarget.y, m_pickTarget.z + 0.025f};
		m_pipeline->setConstraintPivotB(m_pickUid, pivB);
	}

	void onRelease(ExampleContext&) override
	{
		if (m_pipeline && m_pickUid >= 0) m_pipeline->removeConstraintByUid(m_pickUid);
		m_pickUid = -1;
		m_pickBody = -1;
	}

	const char* helpText() const override
	{
		return "piper_imgui.py: AgileX Piper 6-DOF arm + parallel-jaw gripper grasping a 2 cm cube via a live "
			   "ImGui state machine. Right-drag the cube or any robot link!";
	}

private:
	struct Setup
	{
		int x = 0, y = 0;
		bool useDvi = false;
		int links[kNumLinks] = {};
		int hinges[6] = {};
		int sliders[2] = {};
		int cube = -1;
	};

	static Vec3 vecAdd(Vec3 a, Vec3 b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
	static Vec3 vecSub(Vec3 a, Vec3 b) { return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
	static float vecDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

	void applyJawMotors(const std::vector<float>& t7, const std::vector<float>& t8)
	{
		if (!m_pipeline || m_jaw7Sliders.empty()) return;
		const int n = int(m_jaw7Sliders.size());
		const bool mirror = !m_independentJaws;
		m_pipeline->setSliderMotors(n, m_jaw7Sliders.data(), t7.data(), m_jawVels.data(), 0.1f, m_gripForce, true);
		m_pipeline->setSliderMotors(n, m_jaw8Sliders.data(), t8.data(), m_jawVels.data(), mirror ? 0.3f : 0.1f,
									mirror ? std::max(kMirrorForce, 5.f * m_gripForce) : m_gripForce, true);
	}

	void applyControl()
	{
		float qTarget[6];
		m_machine.computeTargetJoints(qTarget);
		const int n = int(m_setups.size());
		for (int s = 0; s < n; ++s)
		{
			for (int j = 0; j < 6; ++j) m_hingeTargets[size_t(s) * 6 + size_t(j)] = qTarget[j] - kPiperQHover[j];
		}
		m_pipeline->setHingeMotors(int(m_allHinges.size()), m_allHinges.data(), m_hingeTargets.data(),
								   m_hingeVels.data(), 0.3f, 35.f, true);

		const float opening = kJawOpen * m_machine.opening;
		std::fill(m_jaw7Targets.begin(), m_jaw7Targets.end(), opening);
		if (m_independentJaws)
		{
			std::fill(m_jaw8Targets.begin(), m_jaw8Targets.end(), -opening);
		}
		else
		{
			// Exact JawMirror coupling: joint8 mirrors joint7's measured rail displacement.
			cudaStreamSynchronize(m_stream);
			m_np->readbackAllBodiesToCpu();
			const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
			const auto& j7 = kJoints[6];
			const Vec3 pa(j7.pa[0], j7.pa[1], j7.pa[2]);
			const Vec3 pb(j7.pb[0], j7.pb[1], j7.pb[2]);
			const Vec3 ax(j7.axA[0], j7.axA[1], j7.axA[2]);
			for (int s = 0; s < n; ++s)
			{
				const auto& bA = bodies[m_setups[size_t(s)].links[6]];
				const auto& bB = bodies[m_setups[size_t(s)].links[7]];
				const Quat qA(bA.m_quat.x, bA.m_quat.y, bA.m_quat.z, bA.m_quat.w);
				const Quat qB(bB.m_quat.x, bB.m_quat.y, bB.m_quat.z, bB.m_quat.w);
				const Vec3 pA = vecAdd(Vec3(bA.m_pos.x, bA.m_pos.y, bA.m_pos.z), quatRotate(qA, pa));
				const Vec3 pB = vecAdd(Vec3(bB.m_pos.x, bB.m_pos.y, bB.m_pos.z), quatRotate(qB, pb));
				const Vec3 axW = quatRotate(qA, ax);
				const float invLen = 1.f / std::max(1e-8f, std::sqrt(vecDot(axW, axW)));
				const float pos7 = vecDot(vecSub(pB, pA), axW) * invLen;
				m_jaw8Targets[size_t(s)] = -pos7;
			}
		}
		applyJawMotors(m_jaw7Targets, m_jaw8Targets);
	}

	Vec3 currentPickAnchor()
	{
		if (!m_pipeline || m_pickBody < 0) return m_pickTarget;
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
		const auto& bd = bodies[m_pickBody];
		const Quat bq(bd.m_quat.x, bd.m_quat.y, bd.m_quat.z, bd.m_quat.w);
		return vecAdd(Vec3(bd.m_pos.x, bd.m_pos.y, bd.m_pos.z), quatRotate(bq, m_pickLocal));
	}

	void updateReadout()
	{
		if (!m_pipeline || m_setups.empty()) return;
		cudaStreamSynchronize(m_stream);
		m_np->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_np->getBodiesCpu();
		const auto& s0 = m_setups[0];
		const auto& cb = bodies[s0.cube];
		m_cubePos = Vec3(cb.m_pos.x, cb.m_pos.y, cb.m_pos.z);
		m_cubeRpy = quatToEulerXyzDeg(Quat(cb.m_quat.x, cb.m_quat.y, cb.m_quat.z, cb.m_quat.w));
		for (int j = 0; j < kNumJoints; ++j)
		{
			const auto& js = kJoints[j];
			const auto& bA = bodies[s0.links[js.a]];
			const auto& bB = bodies[s0.links[js.b]];
			const Quat qA(bA.m_quat.x, bA.m_quat.y, bA.m_quat.z, bA.m_quat.w);
			const Quat qB(bB.m_quat.x, bB.m_quat.y, bB.m_quat.z, bB.m_quat.w);
			if (js.revolute)
			{
				const Quat rel = quatMul(quatMul(quatConj(qA), qB), quatConj(m_buildRelOrn[j]));
				const Vec3 rv = quatToRotvec(rel);
				m_jointActual[j] = kPiperQHover[j] + vecDot(rv, Vec3(js.axA[0], js.axA[1], js.axA[2]));
			}
			else
			{
				const Vec3 pA = vecAdd(Vec3(bA.m_pos.x, bA.m_pos.y, bA.m_pos.z),
									   quatRotate(qA, Vec3(js.pa[0], js.pa[1], js.pa[2])));
				const Vec3 pB = vecAdd(Vec3(bB.m_pos.x, bB.m_pos.y, bB.m_pos.z),
									   quatRotate(qB, Vec3(js.pb[0], js.pb[1], js.pb[2])));
				const Vec3 axW = quatRotate(qA, Vec3(js.axA[0], js.axA[1], js.axA[2]));
				m_jointActual[j] = vecDot(vecSub(pB, pA), axW);
			}
		}
	}

	int m_dimX = 1, m_dimY = 1;
	int m_solverChoice = 0;
	bool m_independentJaws = false;
	bool m_loadedDetailAssets = false;
	bool m_waitingForAssets = false;
	bool m_physicsPaused = false;
	std::vector<std::string> m_pendingReq;
	AssetFetcher m_assetFetcher;

	float m_simTime = 0.f;
	float m_accumDt = 0.f;
	int m_frameCount = 0;
	float m_gripForce = 2.0f;
	float m_manualSeconds = 1.5f;
	float m_manualYaw = 60.0f;

	PiperStateMachine m_machine;
	std::vector<Setup> m_setups;
	std::vector<int> m_staticBodies;
	std::vector<int> m_allHinges;
	std::vector<int> m_jaw7Sliders;
	std::vector<int> m_jaw8Sliders;
	std::vector<float> m_hingeTargets, m_hingeVels;
	std::vector<float> m_jaw7Targets, m_jaw8Targets, m_jawVels;
	Quat m_buildRelOrn[kNumJoints];

	Vec3 m_cubePos{};
	Vec3 m_cubeRpy{};
	float m_jointActual[kNumJoints] = {};

	int m_pickUid = -1;
	int m_pickBody = -1;
	Vec3 m_pickLocal{};
	Vec3 m_pickTarget{};
};

}  // namespace

void registerPiperImGuiSample()
{
	ExampleRegistry::global().add(
		"Robotics", "Piper ImGui",
		"AgileX Piper 6-DOF arm & parallel-jaw gripper picking a 2 cm cube via a live editable ImGui state machine",
		[]() -> std::unique_ptr<Example> { return std::make_unique<PiperImGuiSample>(); });
}

}  // namespace b4
