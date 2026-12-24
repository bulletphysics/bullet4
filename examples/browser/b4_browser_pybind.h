// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional header-only pybind11 bridge for Metamorphysics (zero Python dependency in bullet4 itself).
// Include this in a pybind11 module and call b4::bindExampleBrowser(m) to let Python code:
//   1. Subclass Example (define_params / setup / step / on_pick / on_drag / on_release / on_key)
//   2. Add Python examples directly alongside Bullet 4's C++ examples in the Dear ImGui browser
//   3. Drive the browser with browser.run(...) or polling: browser.init(...) / browser.tick()
#pragma once

#include "b4_browser.h"

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace b4
{
void registerBuiltinExamples();

namespace py = pybind11;

// Wraps any Python example object (duck-typed: define_params, setup, step, teardown, on_pick/drag/release, on_key, help_text).
class PyExampleHolder final : public Example
{
public:
	explicit PyExampleHolder(py::object obj) : m_obj(std::move(obj)) {}
	~PyExampleHolder() override
	{
		py::gil_scoped_acquire gil;
		m_obj = py::none();
	}
	void defineParams(ParamList& p) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "define_params")) m_obj.attr("define_params")(&p);
	}
	void setup(ExampleContext& ctx) override
	{
		py::gil_scoped_acquire gil;
		m_obj.attr("setup")(&ctx);
	}
	void step(ExampleContext& ctx, float dt) override
	{
		py::gil_scoped_acquire gil;
		m_obj.attr("step")(&ctx, dt);
	}
	void teardown(ExampleContext& ctx) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "teardown")) m_obj.attr("teardown")(&ctx);
	}
	bool onPick(ExampleContext& ctx, Vec3 ro, Vec3 rd, float& hitDist) override
	{
		py::gil_scoped_acquire gil;
		if (!py::hasattr(m_obj, "on_pick")) return false;
		py::object res = m_obj.attr("on_pick")(&ctx, ro, rd);
		if (res.is_none()) return false;
		hitDist = res.cast<float>();
		return hitDist > 0.f;
	}
	void onDrag(ExampleContext& ctx, Vec3 ro, Vec3 rd, float hitDist) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "on_drag")) m_obj.attr("on_drag")(&ctx, ro, rd, hitDist);
	}
	void onRelease(ExampleContext& ctx) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "on_release")) m_obj.attr("on_release")(&ctx);
	}
	void onKey(ExampleContext& ctx, int key, bool down) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "on_key")) m_obj.attr("on_key")(&ctx, key, down);
	}
	const char* helpText() const override
	{
		py::gil_scoped_acquire gil;
		if (!py::hasattr(m_obj, "help_text")) return "";
		m_help = m_obj.attr("help_text")().cast<std::string>();
		return m_help.c_str();
	}

private:
	py::object m_obj;
	mutable std::string m_help;
};

// Wraps any Python plugin object (duck-typed: name, description, on_register(browser), on_after_step(ctx, dt), status_text).
class PyPluginHolder final : public BrowserPlugin
{
public:
	explicit PyPluginHolder(py::object obj) : m_obj(std::move(obj))
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "name"))
		{
			py::object a = m_obj.attr("name");
			m_name = PyCallable_Check(a.ptr()) ? a().cast<std::string>() : a.cast<std::string>();
		}
		else
			m_name = "Python Plugin";
		if (py::hasattr(m_obj, "description"))
		{
			py::object a = m_obj.attr("description");
			m_desc = PyCallable_Check(a.ptr()) ? a().cast<std::string>() : a.cast<std::string>();
		}
	}
	~PyPluginHolder() override
	{
		py::gil_scoped_acquire gil;
		m_obj = py::none();
	}
	const char* name() const override { return m_name.c_str(); }
	const char* description() const override { return m_desc.c_str(); }
	void onRegister(ExampleBrowser& browser) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "on_register")) m_obj.attr("on_register")(&browser);
	}
	void onAfterStep(ExampleContext& ctx, float dt) override
	{
		py::gil_scoped_acquire gil;
		if (py::hasattr(m_obj, "on_after_step")) m_obj.attr("on_after_step")(&ctx, dt);
	}
	const char* statusText() const override
	{
		py::gil_scoped_acquire gil;
		if (!py::hasattr(m_obj, "status_text")) return "";
		py::object a = m_obj.attr("status_text");
		m_status = PyCallable_Check(a.ptr()) ? a().cast<std::string>() : a.cast<std::string>();
		return m_status.c_str();
	}

private:
	py::object m_obj;
	std::string m_name;
	std::string m_desc;
	mutable std::string m_status;
};

inline void bindExampleBrowser(py::module_& m)
{
#ifdef B4_CPU
	m.attr("CPU_BACKEND") = true;
#else
	m.attr("CPU_BACKEND") = false;
#endif
	py::class_<Vec3>(m, "Vec3")
		.def(py::init<float, float, float>(), py::arg("x") = 0.f, py::arg("y") = 0.f, py::arg("z") = 0.f)
		.def_readwrite("x", &Vec3::x)
		.def_readwrite("y", &Vec3::y)
		.def_readwrite("z", &Vec3::z);

	py::class_<Quat>(m, "Quat")
		.def(py::init<float, float, float, float>(), py::arg("x") = 0.f, py::arg("y") = 0.f, py::arg("z") = 0.f,
			 py::arg("w") = 1.f)
		.def_readwrite("x", &Quat::x)
		.def_readwrite("y", &Quat::y)
		.def_readwrite("z", &Quat::z)
		.def_readwrite("w", &Quat::w);

	py::enum_<MaterialType>(m, "MaterialType")
		.value("LAMBERTIAN", MaterialType::Lambertian)
		.value("METAL", MaterialType::Metal)
		.value("DIELECTRIC", MaterialType::Dielectric)
		.value("EMISSIVE", MaterialType::Emissive);

	py::class_<ParamList>(m, "ParamList")
		.def("add_float", &ParamList::addFloat, py::arg("name"), py::arg("default"), py::arg("min"), py::arg("max"),
			 py::arg("restart") = false, py::arg("tooltip") = "")
		.def("add_int", &ParamList::addInt, py::arg("name"), py::arg("default"), py::arg("min"), py::arg("max"),
			 py::arg("restart") = true, py::arg("tooltip") = "")
		.def("add_bool", &ParamList::addBool, py::arg("name"), py::arg("default"), py::arg("restart") = false,
			 py::arg("tooltip") = "")
		.def("add_combo", &ParamList::addCombo, py::arg("name"), py::arg("items"), py::arg("default") = 0,
			 py::arg("restart") = true, py::arg("tooltip") = "")
		.def("add_button", &ParamList::addButton, py::arg("name"), py::arg("tooltip") = "")
		.def("add_separator", &ParamList::addSeparator)
		.def("get_float", &ParamList::getFloat, py::arg("name"), py::arg("fallback") = 0.f)
		.def("get_int", &ParamList::getInt, py::arg("name"), py::arg("fallback") = 0)
		.def("get_bool", &ParamList::getBool, py::arg("name"), py::arg("fallback") = false)
		.def("set_float", &ParamList::setFloat)
		.def("set_int", &ParamList::setInt)
		.def("set_bool", &ParamList::setBool)
		.def("consume_button", &ParamList::consumeButton)
		.def("consume_changed", &ParamList::consumeChanged);

	py::class_<SolverSettings>(m, "SolverSettings")
		.def_readwrite("substeps", &SolverSettings::substeps)
		.def_readwrite("push_iterations", &SolverSettings::pushIterations)
		.def_readwrite("relax_iterations", &SolverSettings::relaxIterations)
		.def_readwrite("broadphase", &SolverSettings::broadphase)
		.def_readwrite("nesterov", &SolverSettings::nesterov)
		.def_readwrite("gravity", &SolverSettings::gravity)
		.def_readwrite("time_scale", &SolverSettings::timeScale)
		.def_readwrite("show_grid", &SolverSettings::showGrid)
		.def_readwrite("show_debug_lines", &SolverSettings::showDebugLines);

	py::class_<ExampleScene>(m, "ExampleScene")
		.def("clear", &ExampleScene::clear)
		.def("register_box", &ExampleScene::registerBox)
		.def("register_sphere", &ExampleScene::registerSphere, py::arg("radius"), py::arg("lod") = 2)
		.def("register_capsule", &ExampleScene::registerCapsule, py::arg("radius"), py::arg("half_height"),
			 py::arg("up_axis") = 1)
		.def("register_cylinder", &ExampleScene::registerCylinder, py::arg("radius"), py::arg("half_height"),
			 py::arg("up_axis") = 1)
		.def("register_marble_texture", &ExampleScene::registerMarbleTexture, py::arg("size") = 512)
		.def("add_marble_floor", &ExampleScene::addMarbleFloor, py::arg("half_extent") = 40.f,
			 py::arg("tile_period") = 4.f, py::arg("thickness") = 1.f, py::arg("up_axis") = 1)
		.def("set_shape_material", &ExampleScene::setShapeMaterial, py::arg("shape_id"), py::arg("material"),
			 py::arg("param") = 0.f)
		.def("set_shape_coat", &ExampleScene::setShapeCoat, py::arg("shape_id"), py::arg("reflectance"),
			 py::arg("fuzz") = 0.01f, py::arg("grazing") = 1.f)
		.def("add_instance", &ExampleScene::addInstance, py::arg("shape_id"), py::arg("pos"), py::arg("quat"),
			 py::arg("color"), py::arg("scale") = Vec3(1.f, 1.f, 1.f), py::arg("opacity") = 1.f)
		.def_property_readonly("instance_count", &ExampleScene::instanceCount)
		.def_property_readonly("instance_capacity", &ExampleScene::instanceCapacity)
		.def("reserve_instances", &ExampleScene::reserveInstances, py::arg("count"))
		.def("set_transform", &ExampleScene::setTransform)
		.def("set_color", &ExampleScene::setColor, py::arg("instance_id"), py::arg("color"), py::arg("opacity") = 1.f)
		.def("commit_transforms", &ExampleScene::commitTransforms)
		.def("draw_line", &ExampleScene::drawLine, py::arg("a"), py::arg("b"), py::arg("color"),
			 py::arg("width") = 2.f)
		.def("clear_overlay_sticks", &ExampleScene::clearOverlaySticks)
		.def("add_overlay_stick", &ExampleScene::addOverlayStick, py::arg("a"), py::arg("b"),
			 py::arg("color") = Vec3(1.f, 1.f, 1.f), py::arg("width") = 3.2f, py::arg("outline_width") = 6.8f,
			 py::arg("outline_alpha") = 0.36f)
		.def("set_camera", &ExampleScene::setCamera, py::arg("target"), py::arg("distance"), py::arg("yaw_deg"),
			 py::arg("pitch_deg"), py::arg("up_axis") = 1, py::arg("near_plane") = 0.01f, py::arg("far_plane") = 500.f)
		.def("set_camera_fov", &ExampleScene::setCameraFov, py::arg("fov_deg"))
		.def("set_camera_target", &ExampleScene::setCameraTarget, py::arg("target"))
		.def("shift_camera_target", &ExampleScene::shiftCameraTarget, py::arg("delta"))
		.def("set_background_color", &ExampleScene::setBackgroundColor)
		.def("set_light_position", &ExampleScene::setLightPosition)
		.def("set_shadow_map_world_size", &ExampleScene::setShadowMapWorldSize);

	py::class_<ExampleContext>(m, "ExampleContext")
		.def_property_readonly("scene", [](ExampleContext& c) -> ExampleScene& { return *c.scene; },
							   py::return_value_policy::reference)
		.def_property_readonly("params", [](ExampleContext& c) -> ParamList& { return *c.params; },
							   py::return_value_policy::reference)
		.def_property_readonly("solver", [](ExampleContext& c) -> SolverSettings& { return *c.solver; },
							   py::return_value_policy::reference)
		.def_readwrite("status_text", &ExampleContext::statusText)
		.def_readonly("sim_time", &ExampleContext::simTime)
		.def_readonly("step_count", &ExampleContext::stepCount)
		.def_readwrite("body_count", &ExampleContext::bodyCount)
		.def_readwrite("contact_count", &ExampleContext::contactCount)
		.def_readwrite("request_restart", &ExampleContext::requestRestart)
		.def_readwrite("capture_wasd", &ExampleContext::captureWasd)
		.def_readwrite("default_fly_camera", &ExampleContext::defaultFlyCamera)
		.def_readwrite("prefer_path_tracer", &ExampleContext::preferPathTracer)
		.def("is_key_down", &ExampleContext::isKeyDown)
		.def("set_vsync", &ExampleContext::setVsync, py::arg("enabled"))
		.def("vsync", &ExampleContext::vsync);

	py::class_<BrowserOptions>(m, "BrowserOptions")
		.def(py::init<>())
		.def_readwrite("title", &BrowserOptions::title)
		.def_readwrite("width", &BrowserOptions::width)
		.def_readwrite("height", &BrowserOptions::height)
		.def_readwrite("start_sample", &BrowserOptions::startSample)
		.def_readwrite("b4_file", &BrowserOptions::b4File)
		.def_readwrite("data_dir", &BrowserOptions::dataDir)
		.def_readwrite("path_tracer", &BrowserOptions::pathTracer)
		.def_readwrite("auto_path_tracer", &BrowserOptions::autoPathTracer)
		.def_readwrite("min_path_tracer_fps", &BrowserOptions::minPathTracerFps)
		.def_readwrite("path_tracer_probe_seconds", &BrowserOptions::pathTracerProbeSeconds)
		.def_readwrite("trace_scale", &BrowserOptions::traceScale)
		.def_readwrite("auto_scale", &BrowserOptions::autoScale)
		.def_readwrite("target_fps", &BrowserOptions::targetFps)
		.def_readwrite("min_trace_scale", &BrowserOptions::minTraceScale)
		.def_readwrite("font_scale", &BrowserOptions::fontScale)
		.def_readwrite("theme", &BrowserOptions::theme)
		.def_readwrite("vsync", &BrowserOptions::vsync)
		.def_readwrite("max_instances", &BrowserOptions::maxInstances)
		.def_readwrite("show_ui", &BrowserOptions::showUI)
		.def_readwrite("headless", &BrowserOptions::headless)
		.def_readwrite("steps", &BrowserOptions::steps)
		.def_readwrite("broadphase", &BrowserOptions::broadphase)
		.def_readwrite("screenshot", &BrowserOptions::screenshot);

	py::class_<ExampleBrowser>(m, "ExampleBrowser")
		.def(py::init<>())
		.def("add_builtin_examples", [](ExampleBrowser& b) {
			registerBuiltinExamples();
			b.addBuiltinExamples();
		})
		.def(
			"add_example",
			[](ExampleBrowser& b, const std::string& category, const std::string& name, const std::string& desc,
			   py::function factory) {
				return b.addExample(category, name, desc, [factory]() -> std::unique_ptr<Example> {
					py::gil_scoped_acquire gil;
					return std::make_unique<PyExampleHolder>(factory());
				});
			},
			py::arg("category"), py::arg("name"), py::arg("description"), py::arg("factory"))
		.def(
			"add_plugin",
			[](ExampleBrowser& b, py::object plugin) { b.addPlugin(std::make_unique<PyPluginHolder>(std::move(plugin))); },
			py::arg("plugin"))
		.def("open_b4_file", &ExampleBrowser::openB4File, py::arg("path"))
		.def("open_file", &ExampleBrowser::openFile, py::arg("path"))
		.def("save_file", &ExampleBrowser::saveFile, py::arg("path"), py::arg("format") = "b4_snapshot")
		.def(
			"set_file_open_handler",
			[](ExampleBrowser& b, py::function fn) {
				b.setFileOpenHandler([fn](const std::string& path) -> std::string {
					py::gil_scoped_acquire gil;
					py::object res = fn(path);
					return res.is_none() ? std::string() : res.cast<std::string>();
				});
			},
			py::arg("handler"))
		.def(
			"set_file_save_handler",
			[](ExampleBrowser& b, py::function fn) {
				b.setFileSaveHandler([fn](const std::string& path, const std::string& fmt) -> std::string {
					py::gil_scoped_acquire gil;
					py::object res = fn(path, fmt);
					return res.is_none() ? std::string() : res.cast<std::string>();
				});
			},
			py::arg("handler"))
		.def("init", &ExampleBrowser::init, py::arg("options") = BrowserOptions{})
		.def("tick", &ExampleBrowser::tick)
		.def("should_close", &ExampleBrowser::shouldClose)
		.def("shutdown", &ExampleBrowser::shutdown)
		.def("run", &ExampleBrowser::run, py::arg("options") = BrowserOptions{})
		.def("select_example", &ExampleBrowser::selectExample)
		.def("select_example_by_name", &ExampleBrowser::selectExampleByName)
		.def("next_example", &ExampleBrowser::nextExample)
		.def("prev_example", &ExampleBrowser::prevExample)
		.def("restart_example", &ExampleBrowser::restartExample);
}

}  // namespace b4
