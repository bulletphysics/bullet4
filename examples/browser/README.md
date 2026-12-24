# Bullet 4 Example Browser

Use the Dear ImGui browser as a desktop application, a WebAssembly and WebGL 2
page, or a library embedded in a C++ or Python program. Desktop builds support
CUDA or multithreaded CPU physics and OpenGL or TinyPathTracer rendering.
The [deformable samples](../README.md#deformable-demos) include cloth, full
FEM and reduced modal models.

Start with the [quickstart](../../docs/bullet4quickstart.md) and [29-sample catalog](../README.md#example-browser-samples).
Run the commands from the Bullet 4 root. For pretrained Wuji and Dex playback,
see the [optional CUDA libraries and assets](../cpp_rl/README.md).

## Native Build & Run

```bash
# CUDA
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target bullet4_example_browser -j
./build-cuda/examples/browser/bullet4_example_browser
./build-cuda/examples/browser/bullet4_example_browser --sample "NIST Nut & Bolt" --viewer pathtracer

# CPU-only (no CUDA toolkit required)
cmake -S . -B build-cpu -DB4_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target bullet4_example_browser -j
./build-cpu/examples/browser/bullet4_example_browser
```

Native builds with GCC or Clang start with [Microduck Downhill Ski](samples/microduck_ski/README.md), the game of
[metamorphysics.ai](https://metamorphysics.ai) with its shared top 10. Use `--sample NAME` to start with another sample,
or File > Examples.

## Webpage Build (WebAssembly / Emscripten)

```bash
source /path/to/emsdk/emsdk_env.sh
emcmake cmake -S . -B build-wasm -DCMAKE_BUILD_TYPE=Release
cmake --build build-wasm --target bullet4_example_browser -j
python3 -m http.server 8090 --bind 127.0.0.1 --directory build-wasm/examples/browser
# Open http://127.0.0.1:8090/bullet4_example_browser.html
```

## Embed the browser in C++

Link `b4_example_browser`, subclass `b4::Example` and register your sample.
For the built-ins, also link `b4_builtin_samples` and follow the registration
order in [main.cpp](main.cpp).

```cpp
#include "b4_browser.h"

struct MyRobotExample : b4::Example {
  void defineParams(b4::ParamList& p) override {
    p.addFloat("Gain", 1.0f, 0.1f, 5.0f);
    p.addButton("Push");
  }
  void setup(b4::ExampleContext& ctx) override { /* build world & ctx.scene->addInstance(...) */ }
  void step(b4::ExampleContext& ctx, float dt) override { /* step & ctx.scene->setTransform(...) */ }
};

int main() {
  b4::ExampleBrowser browser;
  browser.addExample("Metamorphysics", "My Robot", "Custom C++ demo",
                     [] { return std::make_unique<MyRobotExample>(); });
  return browser.run();
}
```

## Number of instances

Instances (64 bytes each) have no fixed limit: the buffers start with room for `BrowserOptions::maxInstances` (`--max-instances N`, Python `max_instances`; 131,072 by default) and grow when a scene needs more. `scene->reserveInstances(n)` (Python `scene.reserve_instances(n)`) or *Renderer & View > Max Instances* makes room while running.

## Renderer, controls and frame rate

- Physics samples start in OpenGL 3 rasterization with **VSync** (`V`), **2.0× UI scale** (`+`/`-`/`0`), and an eye-centered **Fly camera** (`WASD`/`QE` + left-drag; right-drag picks/pulls bodies). Selecting any scene under **Path Tracer** automatically enables `TinyPathTracer` and restores OpenGL 3 when switching back to physics demos unless manually overridden (`P`).
- With `--viewer auto` (`BrowserOptions::autoPathTracer`), a benchmark of a second or two runs when a demo starts. It keeps the path
  tracer if that reaches `minPathTracerFps` (40), else the faster of path tracer and OpenGL. Once you choose a renderer yourself
  (`P` key), the browser keeps your choice and stops benchmarking.
- **Auto upscale** (`BrowserOptions::autoScale = true`) is enabled by default: the path tracer lowers the traced resolution and upscales over time to track `BrowserOptions::targetFps` (`--target-fps F`, Python `target_fps`; 60 by default), down to `minTraceScale` (`min_trace_scale`, 0.33).
- Press `T` to toggle automatic resolution on and off, or pass `--scale S` to lock a fixed trace resolution.

## Use the browser from Python

Metamorphysics builds `b4_browser` with `MMP_BUILD_BROWSER=ON`. See the [Python viewer walkthrough](https://github.com/bulletphysics/metamorphysics/blob/main/docs/quickstart.md#9-visualizer-and-path-tracer). Python examples declare UI sliders/buttons via `ParamList` (rendered automatically in Dear ImGui) and can run via `browser.run(opts)` or polling (`browser.init(opts)` / `while browser.tick(): ...`).
