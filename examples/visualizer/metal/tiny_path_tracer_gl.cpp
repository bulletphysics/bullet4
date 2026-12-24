// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Interactive OpenGL <-> Metal adapter for TinyPathTracer on macOS.
// Included by ../opengl/tiny_path_tracer_gl.cpp when compiling on __APPLE__.
#include "../opengl/tiny_gl_instancing_renderer.h"
#include "../opengl/tiny_opengl_include.h"
#include "tiny_path_tracer_interop.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>
#include <OpenGL/CGLCurrent.h>
#include <OpenGL/CGLIOSurface.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

GLuint compile_shader(GLenum type, const char* source) {
  GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[2048] = {0};
    glGetShaderInfoLog(shader, sizeof(log) - 1, nullptr, log);
    glDeleteShader(shader);
    throw std::runtime_error(std::string("OpenGL shader: ") + log);
  }
  return shader;
}

const char* kVertexShader = R"(#version 330 core
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
)";

const char* kFragmentShader = R"(#version 330 core
in vec2 uv;
uniform sampler2D u_color;
uniform sampler2D u_depth;
out vec4 frag_color;
void main() {
  frag_color = texture(u_color, uv);
  if (frag_color.a < 0.5) discard;
  gl_FragDepth = texture(u_depth, uv).r;
}
)";

const char* kRectFragmentShader = R"(#version 330 core
in vec2 uv;
uniform sampler2DRect u_color;
uniform sampler2DRect u_depth;
uniform vec2 u_size;
out vec4 frag_color;
void main() {
  vec2 p = uv * u_size;
  frag_color = texture(u_color, p).bgra;
  if (frag_color.a < 0.5) discard;
  gl_FragDepth = texture(u_depth, p).r;
}
)";

IOSurfaceRef create_iosurface(int width, int height, uint32_t pixel_format) {
  const int bpp = 4;
  const int bpr = ((width * bpp) + 63) & ~63;
  const int alloc_size = bpr * height;
  const void* keys[6] = {kIOSurfaceWidth,          kIOSurfaceHeight,     kIOSurfaceBytesPerElement,
                         kIOSurfaceBytesPerRow,    kIOSurfaceAllocSize,  kIOSurfacePixelFormat};
  CFNumberRef vals[6];
  const void* val_ptrs[6];
  int n_keys = 5;
  vals[0] = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &width);
  vals[1] = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &height);
  vals[2] = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &bpp);
  vals[3] = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &bpr);
  vals[4] = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &alloc_size);
  if (pixel_format != 0) {
    vals[5] = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixel_format);
    n_keys = 6;
  }
  for (int i = 0; i < n_keys; ++i) val_ptrs[i] = vals[i];
  CFDictionaryRef props = CFDictionaryCreate(
      kCFAllocatorDefault, keys, val_ptrs, n_keys,
      &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
  for (int i = 0; i < n_keys; ++i) CFRelease(vals[i]);
  IOSurfaceRef surf = IOSurfaceCreate(props);
  CFRelease(props);
  return surf;
}

struct TinyGLMetalPathTracerInterop final : TinyPathTracerInterop {
  GLuint tex[2]{0, 0};
  GLuint rect_tex[2][2]{{0, 0}, {0, 0}};
  IOSurfaceRef color_surf[2]{nullptr, nullptr};
  IOSurfaceRef depth_surf[2]{nullptr, nullptr};
  bool use_iosurface{false};
  int surf_idx{0};
  GLuint program{0}, rect_program{0}, vao{0};
  GLint loc_rect_size{-1};
  int present_w{0}, present_h{0};

  ~TinyGLMetalPathTracerInterop() override { release_gl(); }

  void release_surfaces() {
    for (int b = 0; b < 2; ++b) {
      if (rect_tex[b][0]) glDeleteTextures(2, rect_tex[b]);
      rect_tex[b][0] = rect_tex[b][1] = 0;
      if (color_surf[b]) CFRelease(color_surf[b]);
      if (depth_surf[b]) CFRelease(depth_surf[b]);
      color_surf[b] = depth_surf[b] = nullptr;
    }
    use_iosurface = false;
  }

  void release_gl() {
    release_surfaces();
    if (tex[0]) glDeleteTextures(2, tex);
    if (program) glDeleteProgram(program);
    if (rect_program) glDeleteProgram(rect_program);
    if (vao) glDeleteVertexArrays(1, &vao);
    tex[0] = tex[1] = program = rect_program = vao = 0;
    loc_rect_size = -1;
    present_w = present_h = 0;
  }

  void read_indices(unsigned buffer, std::vector<int>& indices) override {
    GLint previous = 0;
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
    glBindBuffer(GL_COPY_READ_BUFFER, buffer);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, GLsizeiptr(indices.size()) * 4, indices.data());
    glBindBuffer(GL_COPY_READ_BUFFER, GLuint(previous));
  }

  void texture_size(unsigned texture, int& width, int& height) override {
    width = height = 0;
    if (!glIsTexture(texture)) return;
    GLint previous = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous);
    glBindTexture(GL_TEXTURE_2D, texture);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &height);
    glBindTexture(GL_TEXTURE_2D, GLuint(previous));
  }

  void copy_textures(const TinyPathTracerScene& sc, const std::vector<PtTexture>& tex_table,
                     const std::vector<size_t>& read, void* destination_cpu) override {
    if (read.empty() || !destination_cpu) return;
    GLint previous_texture = 0, previous_pack_buffer = 0, previous_pack_alignment = 4;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous_texture);
    glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &previous_pack_buffer);
    glGetIntegerv(GL_PACK_ALIGNMENT, &previous_pack_alignment);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    unsigned char* dst = static_cast<unsigned char*>(destination_cpu);
    for (size_t i : read) {
      const PtTexture& t = tex_table[i];
      glBindTexture(GL_TEXTURE_2D, sc.textures[i].texture_id);
      glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst + size_t(t.offset) * 4);
    }
    glBindBuffer(GL_PIXEL_PACK_BUFFER, GLuint(previous_pack_buffer));
    glPixelStorei(GL_PACK_ALIGNMENT, previous_pack_alignment);
    glBindTexture(GL_TEXTURE_2D, GLuint(previous_texture));
  }

  void read_vbo_range(unsigned buffer, size_t offset, size_t bytes, void* destination_cpu) override {
    if (bytes == 0 || !destination_cpu) return;
    GLint previous = 0;
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
    glBindBuffer(GL_COPY_READ_BUFFER, buffer);
    glGetBufferSubData(GL_COPY_READ_BUFFER, GLintptr(offset), GLsizeiptr(bytes), destination_cpu);
    glBindBuffer(GL_COPY_READ_BUFFER, GLuint(previous));
  }

  void ensure_present(int width, int height) {
    if (!program) {
      GLuint vs = compile_shader(GL_VERTEX_SHADER, kVertexShader);
      GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kFragmentShader);
      program = glCreateProgram();
      glAttachShader(program, vs);
      glAttachShader(program, fs);
      glLinkProgram(program);
      glDeleteShader(vs);
      glDeleteShader(fs);
      GLint ok = 0;
      glGetProgramiv(program, GL_LINK_STATUS, &ok);
      if (!ok) throw std::runtime_error("OpenGL: the path tracer's program does not link");
      GLint previous = 0;
      glGetIntegerv(GL_CURRENT_PROGRAM, &previous);
      glUseProgram(program);
      glUniform1i(glGetUniformLocation(program, "u_color"), 0);
      glUniform1i(glGetUniformLocation(program, "u_depth"), 1);
      glUseProgram(GLuint(previous));
      glGenVertexArrays(1, &vao);
    }
    if (!rect_program) {
      GLuint vs = compile_shader(GL_VERTEX_SHADER, kVertexShader);
      GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kRectFragmentShader);
      rect_program = glCreateProgram();
      glAttachShader(rect_program, vs);
      glAttachShader(rect_program, fs);
      glLinkProgram(rect_program);
      glDeleteShader(vs);
      glDeleteShader(fs);
      GLint ok = 0;
      glGetProgramiv(rect_program, GL_LINK_STATUS, &ok);
      if (ok) {
        GLint previous = 0;
        glGetIntegerv(GL_CURRENT_PROGRAM, &previous);
        glUseProgram(rect_program);
        glUniform1i(glGetUniformLocation(rect_program, "u_color"), 0);
        glUniform1i(glGetUniformLocation(rect_program, "u_depth"), 1);
        loc_rect_size = glGetUniformLocation(rect_program, "u_size");
        glUseProgram(GLuint(previous));
      } else {
        glDeleteProgram(rect_program);
        rect_program = 0;
      }
    }
    if (width == present_w && height == present_h) return;

    release_surfaces();
    if (tex[0]) {
      glDeleteTextures(2, tex);
      tex[0] = tex[1] = 0;
    }

    // Try double-buffered zero-copy IOSurface sharing between Metal and OpenGL.
    static const bool disable_iosurface = [] {
      const char* v = std::getenv("B4_METAL_NO_IOSURFACE");
      return v && std::atoi(v) != 0;
    }();
    CGLContextObj cgl = CGLGetCurrentContext();
    if (!disable_iosurface && rect_program && cgl) {
      GLint prev_rect = 0;
      glGetIntegerv(GL_TEXTURE_BINDING_RECTANGLE, &prev_rect);
      while (glGetError() != GL_NO_ERROR) {}
      bool ok = true;
      for (int b = 0; b < 2 && ok; ++b) {
        color_surf[b] = create_iosurface(width, height, 'BGRA');
        depth_surf[b] = create_iosurface(width, height, 0);
        if (!color_surf[b] || !depth_surf[b]) {
          ok = false;
          break;
        }
        glGenTextures(2, rect_tex[b]);
        glBindTexture(GL_TEXTURE_RECTANGLE, rect_tex[b][0]);
        CGLError ce0 = CGLTexImageIOSurface2D(cgl, GL_TEXTURE_RECTANGLE, GL_RGBA, width, height, GL_BGRA,
                                              GL_UNSIGNED_INT_8_8_8_8_REV, color_surf[b], 0);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glBindTexture(GL_TEXTURE_RECTANGLE, rect_tex[b][1]);
        CGLError ce1 = CGLTexImageIOSurface2D(cgl, GL_TEXTURE_RECTANGLE, GL_R32F, width, height, GL_RED, GL_FLOAT,
                                              depth_surf[b], 0);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_RECTANGLE, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        if (ce0 != kCGLNoError || ce1 != kCGLNoError || glGetError() != GL_NO_ERROR) ok = false;
      }
      glBindTexture(GL_TEXTURE_RECTANGLE, GLuint(prev_rect));
      if (ok) {
        use_iosurface = true;
        present_w = width;
        present_h = height;
        return;
      }
      release_surfaces();
    }

    // Fallback: standard GL_TEXTURE_2D uploaded with glTexSubImage2D.
    GLint previous_texture = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous_texture);
    glGenTextures(2, tex);
    for (int k = 0; k < 2; ++k) {
      glBindTexture(GL_TEXTURE_2D, tex[k]);
      if (k == 0) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
      } else {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, width, height, 0, GL_RED, GL_FLOAT, nullptr);
      }
      const GLint filter = k == 0 ? GL_LINEAR : GL_NEAREST;
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glBindTexture(GL_TEXTURE_2D, GLuint(previous_texture));
    present_w = width;
    present_h = height;
  }

  void present(int out_w, int out_h, const Composite& composite) override {
    ensure_present(out_w, out_h);
    const int b = surf_idx;
    surf_idx = 1 - surf_idx;
    bool used_io = false;
    const unsigned* rgba_cpu = nullptr;
    const float* depth_cpu = nullptr;
    composite(use_iosurface ? color_surf[b] : nullptr, use_iosurface ? depth_surf[b] : nullptr, used_io, rgba_cpu,
              depth_cpu);
    if (!used_io && (!rgba_cpu || !depth_cpu)) return;

    GLint prev_program = 0, prev_vao = 0, prev_active = 0, prev_tex0 = 0, prev_tex1 = 0, prev_unpack = 0;
    GLint prev_rect0 = 0, prev_rect1 = 0;
    GLint prev_depth_func = 0, prev_unpack_alignment = 4;
    GLboolean prev_depth_mask = GL_TRUE;
    glGetIntegerv(GL_CURRENT_PROGRAM, &prev_program);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prev_vao);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prev_active);
    glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &prev_unpack);
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prev_unpack_alignment);
    glGetIntegerv(GL_DEPTH_FUNC, &prev_depth_func);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &prev_depth_mask);
    const GLboolean depth_test = glIsEnabled(GL_DEPTH_TEST);
    const GLboolean blend = glIsEnabled(GL_BLEND);
    const GLboolean cull = glIsEnabled(GL_CULL_FACE);

    if (used_io) {
      glActiveTexture(GL_TEXTURE1);
      glGetIntegerv(GL_TEXTURE_BINDING_RECTANGLE, &prev_rect1);
      glBindTexture(GL_TEXTURE_RECTANGLE, rect_tex[b][1]);
      glActiveTexture(GL_TEXTURE0);
      glGetIntegerv(GL_TEXTURE_BINDING_RECTANGLE, &prev_rect0);
      glBindTexture(GL_TEXTURE_RECTANGLE, rect_tex[b][0]);
      glUseProgram(rect_program);
      if (loc_rect_size >= 0) glUniform2f(loc_rect_size, float(out_w), float(out_h));
    } else {
      if (!tex[0]) {
        // Metal declined IOSurface on the fly; create fallback 2D textures now.
        release_surfaces();
        present_w = present_h = 0;
        ensure_present(out_w, out_h);
      }
      glActiveTexture(GL_TEXTURE1);
      glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev_tex1);
      glActiveTexture(GL_TEXTURE0);
      glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev_tex0);
      glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, tex[0]);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, out_w, out_h, GL_RGBA, GL_UNSIGNED_BYTE, rgba_cpu);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, tex[1]);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, out_w, out_h, GL_RED, GL_FLOAT, depth_cpu);
      glUseProgram(program);
    }

    glBindVertexArray(vao);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindVertexArray(GLuint(prev_vao));
    glUseProgram(GLuint(prev_program));
    if (used_io) {
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_RECTANGLE, GLuint(prev_rect1));
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_RECTANGLE, GLuint(prev_rect0));
    } else {
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, GLuint(prev_tex1));
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, GLuint(prev_tex0));
    }
    glActiveTexture(GLenum(prev_active));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, GLuint(prev_unpack));
    glPixelStorei(GL_UNPACK_ALIGNMENT, prev_unpack_alignment);
    glDepthFunc(GLenum(prev_depth_func));
    glDepthMask(prev_depth_mask);
    if (!depth_test) glDisable(GL_DEPTH_TEST);
    if (blend) glEnable(GL_BLEND);
    if (cull) glEnable(GL_CULL_FACE);
  }

  void read_pixels(std::vector<unsigned char>& /*bottom_up*/) override {}
};

}  // namespace

bool TinyPathTracer::render(TinyGLInstancingRenderer& renderer) {
  return render_tiled(renderer, {});
}

bool TinyPathTracer::render_tiled(TinyGLInstancingRenderer& renderer, const std::vector<TinyViewportTile>& tiles) {
  if (!interop_) interop_.reset(new TinyGLMetalPathTracerInterop);
  TinyPathTracerScene scene;
  renderer.get_path_tracer_scene(scene);
  GLint viewport[4];
  glGetIntegerv(GL_VIEWPORT, viewport);
  int pt_vp[4] = {viewport[0], viewport[1], viewport[2], viewport[3]};
  if (tiles.empty()) {
    // On macOS Retina displays (2x DPR = 4x pixels), cap path tracer output to logical screen
    // resolution by default; OpenGL bilinearly presents to full Retina while ImGui stays 2x crisp.
    // Set B4_METAL_PT_RETINA=1 to render at full native Retina pixel resolution.
    static const bool full_retina = [] {
      const char* v = std::getenv("B4_METAL_PT_RETINA");
      return v && std::atoi(v) != 0;
    }();
    const int sw = renderer.get_screen_width();
    const int sh = renderer.get_screen_height();
    if (!full_retina && sw > 0 && sh > 0 && (viewport[2] > sw || viewport[3] > sh)) {
      pt_vp[2] = sw;
      pt_vp[3] = sh;
    }
  }
  if (render_frame(scene, pt_vp, &tiles)) return true;
  fprintf(stderr, "TinyPathTracer: %s\nTinyPathTracer: rasterizing instead.\n", last_error().c_str());
  return false;
}
