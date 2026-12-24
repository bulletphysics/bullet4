// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exercise TinyOpenGL3App's installed mouse callbacks without desktop input.
#include "GearViewer.h"

int main()
try
{
	gears::Options options;
	gears::Layout layout(options);
	gears::Geometry shape;
	gears::Board board(options,layout,shape,0);
	demo::Viewer app("Gear input test",options,64);
	gears::Instances instances(app,board);
	gears::Picker picker(app);
	app.m_renderer->update_camera(1);

	auto button = app.m_window->get_mouse_button_callback();
	auto move = app.m_window->get_mouse_move_callback();
	if (!button || !move) throw std::runtime_error("missing mouse callbacks");
	auto& camera = picker.camera;
	float yaw = camera.get_camera_yaw(), pitch = camera.get_camera_pitch();

	// The first move already left the face when the next frame starts.
	// The left release can also arrive late. Neither should change the pick.
	button(0,1,325,390);
	button(2,1,325,390);
	move(720,100);
	picker.update(board);
	if (picker.drag.index != 0) throw std::runtime_error("missed the gear under the right press");
	button(0,0,720,100);
	move(245,310);
	picker.update(board);
	for (int i = 0; i < 320; ++i)
	{
		picker.drag.advance(board);
		board.step();
	}
	auto bodies = board.readback() + layout.body(0);
	if (bodies[0].m_quat.z < .3f || bodies[1].m_quat.z > -.2f)
		throw std::runtime_error("drag failed to turn meshed gears");
	if (camera.get_camera_yaw() != yaw || camera.get_camera_pitch() != pitch)
		throw std::runtime_error("right-drag orbited the camera");

	// Release and re-grab a different gear in the same event batch.
	button(2,0,245,310);
	button(2,1,1030,580);
	picker.update(board);
	if (picker.drag.index != 5) throw std::runtime_error("previous grab survived a new press");
	button(2,0,1030,580);
	picker.update(board);
	if (picker.drag.uid >= 0) throw std::runtime_error("release left the constraint active");

	button(0,1,325,390);
	move(345,400);
	button(0,0,345,400);
	picker.update(board);
	if (camera.get_camera_yaw() == yaw || picker.drag.uid >= 0)
		throw std::runtime_error("left-drag did not orbit independently");
	return 0;
}
catch (const std::exception& e)
{
	std::fprintf(stderr,"%s\n",e.what());
	return 1;
}
