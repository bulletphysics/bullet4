// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Extensible Bullet 4 Example Browser public API (C++17, zero Python, native + WebAssembly).
// External projects (e.g. Metamorphysics in C++ or Python via b4_browser_pybind.h) can subclass
// b4::Example or register examples into b4::ExampleRegistry / b4::ExampleBrowser.
#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct TinyOpenGL3App;

namespace b4
{
// Portable special key codes (matching TinyOpenGL3App's TINY_KEY_* enum so Native & Web hosts share one code space).
constexpr int kKeyLeft = 143;
constexpr int kKeyRight = 144;
constexpr int kKeyUp = 145;
constexpr int kKeyDown = 146;
constexpr int kKeyShift = 154;

struct Vec3
{
	float x = 0.f, y = 0.f, z = 0.f;
	Vec3() = default;
	Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
};

struct Quat
{
	float x = 0.f, y = 0.f, z = 0.f, w = 1.f;
	Quat() = default;
	Quat(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
};

enum class MaterialType : int
{
	Lambertian = 0,
	Metal = 1,
	Dielectric = 2,
	Emissive = 3
};

// Declarative per-example parameter list: automatically rendered in Dear ImGui
// and directly usable from Python without requiring Python ImGui bindings.
struct Param
{
	enum class Type
	{
		Float,
		Int,
		Bool,
		Combo,
		Button,
		Separator
	};
	Type type = Type::Float;
	std::string name;
	std::string tooltip;
	float floatVal = 0.f, floatMin = 0.f, floatMax = 1.f;
	int intVal = 0, intMin = 0, intMax = 10;
	bool boolVal = false;
	std::vector<std::string> items;
	bool triggersRestart = false;  // changing this parameter resets/rebuilds the example
	bool clicked = false;          // true for one frame when Button is pressed
	bool changed = false;          // true on the frame the value changed
};

class ParamList
{
public:
	void clear() { m_params.clear(); }

	int addFloat(const std::string& name, float def, float lo, float hi, bool restart = false,
				 const std::string& tip = "")
	{
		Param p;
		p.type = Param::Type::Float;
		p.name = name;
		p.tooltip = tip;
		p.floatVal = def;
		p.floatMin = lo;
		p.floatMax = hi;
		p.triggersRestart = restart;
		m_params.push_back(std::move(p));
		return int(m_params.size()) - 1;
	}

	int addInt(const std::string& name, int def, int lo, int hi, bool restart = true, const std::string& tip = "")
	{
		Param p;
		p.type = Param::Type::Int;
		p.name = name;
		p.tooltip = tip;
		p.intVal = def;
		p.intMin = lo;
		p.intMax = hi;
		p.triggersRestart = restart;
		m_params.push_back(std::move(p));
		return int(m_params.size()) - 1;
	}

	int addBool(const std::string& name, bool def, bool restart = false, const std::string& tip = "")
	{
		Param p;
		p.type = Param::Type::Bool;
		p.name = name;
		p.tooltip = tip;
		p.boolVal = def;
		p.triggersRestart = restart;
		m_params.push_back(std::move(p));
		return int(m_params.size()) - 1;
	}

	int addCombo(const std::string& name, const std::vector<std::string>& items, int def = 0, bool restart = true,
				 const std::string& tip = "")
	{
		Param p;
		p.type = Param::Type::Combo;
		p.name = name;
		p.tooltip = tip;
		p.items = items;
		p.intVal = def;
		p.intMin = 0;
		p.intMax = std::max(0, int(items.size()) - 1);
		p.triggersRestart = restart;
		m_params.push_back(std::move(p));
		return int(m_params.size()) - 1;
	}

	int addButton(const std::string& name, const std::string& tip = "")
	{
		Param p;
		p.type = Param::Type::Button;
		p.name = name;
		p.tooltip = tip;
		m_params.push_back(std::move(p));
		return int(m_params.size()) - 1;
	}

	void addSeparator()
	{
		Param p;
		p.type = Param::Type::Separator;
		m_params.push_back(std::move(p));
	}

	Param* find(const std::string& name)
	{
		for (auto& p : m_params)
			if (p.name == name) return &p;
		return nullptr;
	}
	const Param* find(const std::string& name) const
	{
		for (const auto& p : m_params)
			if (p.name == name) return &p;
		return nullptr;
	}

	float getFloat(const std::string& name, float fallback = 0.f) const
	{
		const Param* p = find(name);
		return p ? p->floatVal : fallback;
	}
	int getInt(const std::string& name, int fallback = 0) const
	{
		const Param* p = find(name);
		return p ? p->intVal : fallback;
	}
	bool getBool(const std::string& name, bool fallback = false) const
	{
		const Param* p = find(name);
		return p ? p->boolVal : fallback;
	}
	bool consumeButton(const std::string& name)
	{
		Param* p = find(name);
		if (p && p->clicked)
		{
			p->clicked = false;
			return true;
		}
		return false;
	}
	bool consumeChanged(const std::string& name)
	{
		Param* p = find(name);
		if (p && p->changed)
		{
			p->changed = false;
			return true;
		}
		return false;
	}
	void setFloat(const std::string& name, float v)
	{
		if (Param* p = find(name)) p->floatVal = v;
	}
	void setInt(const std::string& name, int v)
	{
		if (Param* p = find(name)) p->intVal = v;
	}
	void setBool(const std::string& name, bool v)
	{
		if (Param* p = find(name)) p->boolVal = v;
	}

	std::vector<Param>& items() { return m_params; }
	const std::vector<Param>& items() const { return m_params; }

private:
	std::vector<Param> m_params;
};

// Shared physics & solver settings visible in the Browser's Inspector.
struct SolverSettings
{
	int substeps = 4;
	int pushIterations = 1;
	int relaxIterations = 1;
#ifdef B4_CPU
	int broadphase = 2;  // 0 = SAP, 1 = LBVH, 2 = DBVH (CPU default)
#else
	int broadphase = 1;  // 0 = SAP, 1 = LBVH (CUDA default)
#endif
	bool nesterov = false;
	float gravity = 9.81f;
	float timeScale = 1.0f;
	bool showGrid = false;
	bool showDebugLines = true;
};

// Backend-agnostic 3D scene & camera interface (implemented on Native OpenGL3+PathTracer and WebGL2).
class ExampleScene
{
public:
	virtual ~ExampleScene() = default;

	virtual void clear() = 0;
	virtual int registerBox(float hx, float hy, float hz) = 0;
	virtual int registerSphere(float radius, int lod = 2) = 0;
	virtual int registerCapsule(float radius, float halfHeight, int upAxis = 1) = 0;
	virtual int registerCylinder(float radius, float halfHeight, int upAxis = 1) = 0;
	// 9 floats per vertex: x, y, z, w, nx, ny, nz, u, v
	virtual int registerMesh(const float* verts9, int numVerts, const int* indices, int numIndices) = 0;
	// Update vertex buffer of an existing dynamic mesh in place (same vertex count, 9 floats/vert).
	virtual void updateMesh(int /*shapeId*/, const float* /*verts9*/) {}
	virtual int registerTexture(const unsigned char* /*rgb*/, int /*width*/, int /*height*/, bool /*flipY*/ = true)
	{
		return -1;
	}
	virtual int registerTexturedBox(float hx, float hy, float hz, int /*textureIndex*/, float /*textureScaling*/ = 1.f)
	{
		return registerBox(hx, hy, hz);
	}
	virtual int registerTexturedMesh(const float* verts9, int numVerts, const int* indices, int numIndices,
									 int /*textureIndex*/, bool /*doubleSided*/ = false)
	{
		return registerMesh(verts9, numVerts, indices, numIndices);
	}
	// Cached procedural Microduck light-blue marble floor texture (#ADC7EF / #DEF6FF, 8x8 checks per tile).
	virtual int registerMarbleTexture(int /*size*/ = 512) { return -1; }
	// Glossy clearcoat for polished surfaces (e.g. Microduck marble floor in Path Tracer & WebGL2).
	virtual void setShapeCoat(int /*shapeId*/, float /*reflectance*/, float /*fuzz*/, float /*grazing*/ = 1.f) {}
	// Convenience: registers a tiled, glossy marble floor box centered at y=-thickness (Y-up) or z=-thickness (Z-up).
	virtual int addMarbleFloor(float halfExtent = 40.f, float tilePeriod = 4.f, float thickness = 1.f,
							   int upAxis = 1)
	{
		const int tex = registerMarbleTexture(512);
		const float scale = (tilePeriod > 1e-4f) ? (2.f * halfExtent / tilePeriod) : 1.f;
		const int shape = (upAxis == 2)
							  ? registerTexturedBox(halfExtent, halfExtent, thickness, tex, scale)
							  : registerTexturedBox(halfExtent, thickness, halfExtent, tex, scale);
		setShapeMaterial(shape, MaterialType::Lambertian, 0.08f);
		setShapeCoat(shape, 0.22f, 0.015f, 0.65f);
		const Vec3 pos = (upAxis == 2) ? Vec3(0.f, 0.f, -thickness) : Vec3(0.f, -thickness, 0.f);
		return addInstance(shape, pos, Quat(), Vec3(0.76f, 0.80f, 0.86f));
	}
	virtual void setShapeMaterial(int shapeId, MaterialType material, float param = 0.f) = 0;

	virtual int addInstance(int shapeId, Vec3 pos, Quat quat, Vec3 color, Vec3 scale = Vec3(1.f, 1.f, 1.f),
							float opacity = 1.f) = 0;
	// Instances grow as needed. Reserving room for many at once, also while running, only saves the steps in between.
	virtual int instanceCount() const { return 0; }
	virtual int instanceCapacity() const { return 0; }  // 0: no fixed buffer (WebAssembly)
	virtual bool reserveInstances(int /*count*/) { return true; }
	virtual void setTransform(int instanceId, Vec3 pos, Quat quat) = 0;
	virtual void setColor(int instanceId, Vec3 color, float opacity = 1.f) = 0;
	virtual void commitTransforms() = 0;

	// CUDA-GL zero-copy transform sync (no-op returning false on CPU / WebAssembly).
	virtual void bindBodyInstance(int /*bodyIndex*/, int /*instanceId*/) {}
	virtual bool syncBodiesFromGpu(const void* /*bodiesGpu*/, int /*numBodies*/, void* /*cudaStream*/ = nullptr)
	{
		return false;
	}
	virtual bool writeInstanceVboFromGpu(
		const std::function<bool(uint64_t posPtr, uint64_t ornPtr, int totalInstances)>& /*writer*/,
		void* /*cudaStream*/ = nullptr)
	{
		return false;
	}
	virtual int getInternalInstanceSlot(int /*instanceId*/) const { return -1; }
	virtual bool hasCudaGlInterop() const { return false; }

	virtual void drawLine(Vec3 a, Vec3 b, Vec3 color, float width = 2.f) = 0;
	// Persistent screen-space projected stick-figure overlay (drawn over 3D scene behind ImGui panels,
	// matching MimicKit side_by_side white reference sticks with a soft dark edge).
	virtual void clearOverlaySticks() {}
	virtual void addOverlayStick(Vec3 /*a*/, Vec3 /*b*/, Vec3 /*color*/ = Vec3(1.f, 1.f, 1.f), float /*width*/ = 3.2f,
								 float /*outlineWidth*/ = 6.8f, float /*outlineAlpha*/ = 0.36f) {}

	virtual void setCamera(Vec3 target, float distance, float yawDeg, float pitchDeg, int upAxis = 1,
						   float nearPlane = 0.01f, float farPlane = 500.f) = 0;
	virtual void setCameraFov(float /*fovDeg*/) {}
	virtual void setCameraTarget(Vec3 target) = 0;
	virtual void shiftCameraTarget(Vec3 delta) = 0;
	virtual void orbitCameraYaw(float /*deltaDeg*/) {}
	// The example's own camera (column-major, as OpenGL's), until clear(): set it every frame. It may bank, which the
	// orbit camera cannot.
	virtual void setCameraMatrices(const float /*view*/[16], const float /*projection*/[16]) {}
	virtual void setBackgroundColor(float r, float g, float b) = 0;
	virtual void setLightPosition(Vec3 pos) = 0;
	virtual void setShadowMapWorldSize(float worldSize) = 0;

	// Native OpenGL3 app handle (nullptr on WebAssembly).
	virtual TinyOpenGL3App* nativeApp() { return nullptr; }
};

struct ExampleContext
{
	ExampleScene* scene = nullptr;
	ParamList* params = nullptr;
	SolverSettings* solver = nullptr;
	std::string dataDir;
	std::string assetsDir;
	bool offline = false;
	std::string statusText;
	double simTime = 0.0;
	int stepCount = 0;
	int bodyCount = 0;
	int contactCount = 0;
	float lastStepMs = 0.f;
	bool requestRestart = false;
	bool captureWasd = false;
	bool defaultFlyCamera = true;
	bool preferPathTracer = false;
	bool fullView = false;              // set in setup(): a game that wants the window; the side panels start closed
	bool pathTracing = false;           // which renderer draws the next picture
	float frameSeconds = 1.f / 60.f;    // since the last step() by the clock (at most 0.1; 1/60 without a window or with --steps)
	int windowWidth = 0, windowHeight = 0;
	float viewX = 0.f, viewY = 0.f, viewWidth = 0.f, viewHeight = 0.f;  // what the menu bar and the panels leave of it
	std::function<bool(int)> keyDownFn;
	std::function<void(bool)> setVsyncFn;
	std::function<bool()> getVsyncFn;

	bool isKeyDown(int key) const { return keyDownFn ? keyDownFn(key) : false; }
	void setVsync(bool enabled) const
	{
		if (setVsyncFn) setVsyncFn(enabled);
	}
	bool vsync() const { return getVsyncFn ? getVsyncFn() : false; }
};

// Base class for all Bullet 4 and Metamorphysics (C++ or Python) examples.
class Example
{
public:
	virtual ~Example() = default;

	// Called once when the example is selected (before setup). Declare UI params here.
	virtual void defineParams(ParamList& /*params*/) {}
	// Build physics world and register scene shapes/instances. Called on select and on restart.
	virtual void setup(ExampleContext& ctx) = 0;
	// Advance simulation by dt seconds and sync transforms to ctx.scene.
	virtual void step(ExampleContext& ctx, float dt) = 0;
	// Clean up before switching away or restarting.
	virtual void teardown(ExampleContext& /*ctx*/) {}
	// Optional custom Dear ImGui widgets rendered below declarative params.
	virtual void drawGui(ExampleContext& /*ctx*/) {}

	// Optional mouse picking (right-drag) and keyboard callbacks.
	virtual bool onPick(ExampleContext& /*ctx*/, Vec3 /*rayOrigin*/, Vec3 /*rayDir*/, float& /*hitDist*/)
	{
		return false;
	}
	virtual void onDrag(ExampleContext& /*ctx*/, Vec3 /*rayOrigin*/, Vec3 /*rayDir*/, float /*hitDist*/) {}
	virtual void onRelease(ExampleContext& /*ctx*/) {}
	virtual void onKey(ExampleContext& /*ctx*/, int /*key*/, bool /*down*/) {}
	// For games: a key before the browser's own shortcuts, true if the browser shall not see it; the mouse where no panel
	// is (state: 1 pressed, 0 moved, -1 released), true if the camera shall not get it; Dear ImGui drawing over the scene.
	virtual bool onKeyFirst(ExampleContext& /*ctx*/, int /*key*/, bool /*down*/) { return false; }
	virtual bool onMouse(ExampleContext& /*ctx*/, float /*x*/, float /*y*/, int /*button*/, int /*state*/) { return false; }
	virtual void drawOverlay(ExampleContext& /*ctx*/) {}
	virtual const char* helpText() const { return ""; }
};

class ExampleBrowser;

// Lightweight plugin interface for optional physics backends, custom render tools, or scene inspectors.
class BrowserPlugin
{
public:
	virtual ~BrowserPlugin() = default;
	virtual const char* name() const = 0;
	virtual const char* description() const { return ""; }
	virtual bool enabled() const { return m_enabled; }
	virtual void setEnabled(bool e) { m_enabled = e; }

	virtual void onRegister(ExampleBrowser& /*browser*/) {}
	virtual void onAfterStep(ExampleContext& /*ctx*/, float /*dt*/) {}
	virtual void drawInspector(ExampleContext& /*ctx*/) {}
	virtual const char* statusText() const { return ""; }

protected:
	bool m_enabled = true;
};

using ExampleFactory = std::function<std::unique_ptr<Example>()>;

struct ExampleEntry
{
	std::string category;
	std::string name;
	std::string description;
	ExampleFactory factory;
};

class ExampleRegistry
{
public:
	static ExampleRegistry& global()
	{
		static ExampleRegistry inst;
		return inst;
	}

	int add(const std::string& category, const std::string& name, const std::string& description,
			ExampleFactory factory)
	{
		m_entries.push_back(ExampleEntry{category, name, description, std::move(factory)});
		return int(m_entries.size()) - 1;
	}

	const std::vector<ExampleEntry>& entries() const { return m_entries; }
	void clear() { m_entries.clear(); }

private:
	std::vector<ExampleEntry> m_entries;
};

struct ExampleRegistrar
{
	ExampleRegistrar(const char* category, const char* name, const char* desc, ExampleFactory factory)
	{
		ExampleRegistry::global().add(category, name, desc, std::move(factory));
	}
};

#define B4_CONCAT_IMPL(a, b) a##b
#define B4_CONCAT(a, b) B4_CONCAT_IMPL(a, b)
#define B4_REGISTER_EXAMPLE(Category, Name, Description, ClassName)                                           \
	static ::b4::ExampleRegistrar B4_CONCAT(b4_reg_example_, __LINE__)(                                       \
		Category, Name, Description, []() -> std::unique_ptr<::b4::Example> { return std::make_unique<ClassName>(); })

}  // namespace b4
