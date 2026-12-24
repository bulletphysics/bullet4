// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offscreen test of the actual TinyOpenGL3App callbacks at 1280 x 800.
#include "G1Viewer.h"

int main()
try
{
	g1::Options o;
	o.worlds = 1;
	g1::Model model;
	g1::World w(o,model,0);
	g1::Visualizer viz(o.width,o.height,"G1 input test",true,2,demo::eglDevice(),128,8*1024*1024);
	auto& app = viz.m_opengl_app;
	g1::Graphics graphics(viz,w);
	g1::Mouse mouse(app);
	app.m_renderer->update_camera(2);
	auto button = app.m_window->get_mouse_button_callback();
	auto move = app.m_window->get_mouse_move_callback();
	if (!button || !move) throw std::runtime_error("missing mouse callbacks");
	const float yaw = mouse.camera.get_camera_yaw();
	for (int f = 0; f < 10; ++f) w.step(f);

	// Grab the torso, even if the cursor has moved before the next frame.
	button(2,1,622,355);
	move(622,290);
	mouse.update(w);
	if (mouse.robot!=0 || mouse.link<0) throw std::runtime_error("missed the robot");
	for (int f = 10; f < 30; ++f) w.step(f);
	if (w.read(g1::Art::ROBOT_Q)[2]<.9f) throw std::runtime_error("drag did not lift the robot");
	button(2,0,622,290);
	mouse.update(w);
	if (mouse.robot>=0) throw std::runtime_error("robot still held after release");

	// Grab a box in the middle of the stack and pull it sideways.
	button(2,1,662,433);
	move(770,433);
	mouse.update(w);
	if (mouse.constraint<0) throw std::runtime_error("missed the tower");
	for (int f = 30; f < 50; ++f) w.step(f);
	w.narrow.readbackAllBodiesToCpu();
	bool moved = false;
	for (auto& prop : w.props)
		if (prop.level>=0 && (w.narrow.getBodiesCpu()[prop.id].m_pos-prop.start).length()>.2f)
			moved = true;
	if (!moved) throw std::runtime_error("drag did not move the box");
	button(2,0,770,433);
	mouse.update(w);
	if (mouse.constraint>=0 || mouse.camera.get_camera_yaw()!=yaw)
		throw std::runtime_error("right-drag changed the camera or did not release");
	button(0,1,622,355);
	move(640,350);
	button(0,0,640,350);
	mouse.update(w);
	if (mouse.camera.get_camera_yaw()==yaw || mouse.grabbing())
		throw std::runtime_error("left-drag did not move the camera independently");
	return 0;
}
catch (const std::exception& e)
{
	std::fprintf(stderr,"%s\n",e.what());
	return 1;
}
