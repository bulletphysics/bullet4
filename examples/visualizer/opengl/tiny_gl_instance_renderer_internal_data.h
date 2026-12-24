// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef GL_INSTANCE_RENDERER_INTERNAL_DATA_H
#define GL_INSTANCE_RENDERER_INTERNAL_DATA_H

#include <vector>
#include "tiny_opengl_include.h"

struct GLInstanceRendererInternalData {
  std::vector<GLfloat> m_instance_positions_ptr;
  std::vector<GLfloat> m_instance_quaternion_ptr;
  std::vector<GLfloat> m_instance_colors_ptr;
  std::vector<GLfloat> m_instance_scale_ptr;

  int m_vboSize{0};
  GLuint m_vbo{0};
  int m_vboVersion{0};  // changes when reserve_instances() replaces m_vbo: register it with CUDA again
  int m_totalNumInstances;
  int m_maxNumObjectCapacity;
  int m_maxShapeCapacityInBytes;
};

#endif  // GL_INSTANCE_RENDERER_INTERNAL_DATA_H
