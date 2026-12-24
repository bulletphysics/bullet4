# Train and run policies in C++ and CUDA

Ask a coding agent to try a complete training run before you add a robot model.

> Read the [Bullet 4 Quickstart Guide](../../docs/bullet4quickstart.md) and this page. Build
> `train_cartpole_bullet4` from the Bullet 4 root. Use 1,024 environments, TF32 and
> 160 iterations. Record the GPU, best mean episode length, exit code and elapsed
> training time. Point out where the policy produces actions, where physics advances
> and where the optimizer runs.

These CUDA executables run independently of Python and PyTorch. The optional robot
exporters use Python once to prepare task-specific data and kernels. For training or
inference on **CPU**, see [native PPO](../../extras/mmp_ppo/README.md). For the Python
interface see the [Metamorphysics Quickstart Guide](https://github.com/bulletphysics/metamorphysics/blob/main/docs/quickstart.md).

## Balance a pole

Use a C++17 compiler, CMake 3.24+, the CUDA toolkit and a compatible NVIDIA GPU.
Run the commands from the **Bullet 4 root**. The root build also configures the
[Example Browser](../browser/README.md). Choose the standalone build below to work
without viewer dependencies.

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DB4_CPU=OFF
cmake --build build-cuda --target train_cartpole_bullet4 -j
./build-cuda/examples/cpp_rl/train_cartpole_bullet4 160 0 1024
```

[CartPole](train_cartpole_bullet4.cu) connects Bullet 4 articulated dynamics to
`mmp_ppo`. One CUDA graph contains rollout, reward, reset and policy update.
The arguments are iterations, BF16 switch and environment count. A pole can stay
up for at most 500 steps. The executable succeeds when the best mean reaches
250 steps. For inference with a **separate pretrained policy**, run

```bash
cmake --build build-cuda --target bullet4_example_browser -j
./build-cuda/examples/browser/bullet4_example_browser --sample CartPole --offline --headless --steps 15
```

Omit `--headless --steps 15` to watch and choose **Train Policy** in the window.
The browser doesn't automatically import the command-line trainer's weights.

### Standalone build

This layout puts the binaries directly under `build-cpp-rl`. Use it for the examples below.

```bash
cmake -S examples/cpp_rl -B build-cpp-rl -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp-rl --target train_cartpole_bullet4 -j
./build-cpp-rl/train_cartpole_bullet4 160 0 1024
```

The switch `0` selects TF32. For `1`, use a BF16-capable GPU and configure
with `-DMMP_PPO_CUTLASS=/absolute/path/to/cutlass` pointing to a CUTLASS 4.x
checkout. Add that option to the first configure command or reconfigure before
building. Specify `-DCMAKE_CUDA_ARCHITECTURES=...` when compiling for a different GPU.

## Export a robot once

Choose the task you have data for. Each exporter needs its corresponding **external**
project, assets, build tools and Python environment. These commands assume sibling
checkouts. Run each from the Bullet 4 root after activating the appropriate project
environment. Treat the output as a build input. Regenerate it when changing the
model, kernels, target GPU or layout.

### MicroDuck locomotion

[Export MicroDuck](export_microduck_cpp.py) from the environment containing
`mjlab_microduck`. Include `--curriculum` for moving supports and cooperative Newton.

```bash
../microduck_rl/.venv/bin/python examples/cpp_rl/export_microduck_cpp.py \
  --out build-cpp-rl/microduck_bundle --curriculum
cmake -S examples/cpp_rl -B build-cpp-rl -DCMAKE_BUILD_TYPE=Release \
  -DMICRODUCK_BUNDLE_DIR="$PWD/build-cpp-rl/microduck_bundle"
cmake --build build-cpp-rl --target train_microduck_cpp -j
./build-cpp-rl/train_microduck_cpp 200 4096 1 0
./build-cpp-rl/train_microduck_cpp 60 4096 1 2
```

The [trainer](train_microduck_cpp.cu) takes iterations, environments, BF16 and
physics stage. Try sphere contacts (0), convex hulls (1) or cooperative primal
Newton (2). These are two fresh training runs. To compare physics, keep the
iteration count fixed and inspect the reported `physics_stage`.

### Wuji Hand 2 reorientation

The [Wuji exporter](export_wuji_cpp.py) uses the hand project's model, contact
kernels and baked dynamics. Keep the exported bundle available at runtime.

```bash
python examples/cpp_rl/export_wuji_cpp.py --wuji-dir ../Wuji-Hand2-Metamorphysics \
  --out build-cpp-rl/wuji_bundle --num-envs 8192 --substeps 2 --points 4
cmake -S examples/cpp_rl -B build-cpp-rl -DCMAKE_BUILD_TYPE=Release \
  -DWUJI_BUNDLE_DIR="$PWD/build-cpp-rl/wuji_bundle"
cmake --build build-cpp-rl --target train_wuji_cpp wuji_eval -j
./build-cpp-rl/train_wuji_cpp build-cpp-rl/wuji_bundle 120 8192 1
```

The [trainer](train_wuji_cpp.cu) takes bundle path, iterations, environments and
BF16. The [evaluator](wuji_eval.cu) reads the pretrained actor and observation
normalizer from the Wuji data files shipped with Metamorphysics.

### NVIDIA Dex peg insertion

The [Dex exporter](export_dex_cpp.py) prepares two policies for a Rizon 4s arm
with a Sharpa Wave hand. The randomized task uses a recurrent policy and BF16.
The assisted upright task uses a feed-forward policy. This target runs **inference**.
Use the Dex project's environment with its FMB assets and trained checkpoints.

```bash
python examples/cpp_rl/export_dex_cpp.py --dex-dir ../MMP_Dex --out build-cpp-rl/dex_bundle
cmake -S examples/cpp_rl -B build-cpp-rl -DCMAKE_BUILD_TYPE=Release \
  -DDEX_BUNDLE_DIR="$PWD/build-cpp-rl/dex_bundle"
cmake --build build-cpp-rl --target dex_eval -j
```

Keep `libdex_lstm_ppo.so` next to [the evaluator](dex_eval.cu).
If you relocate the bundle, put `dex_bundle/` alongside the libraries.
The external `MMP_Dex` tree supplies `renders/visuals.npz` and the policy files
`runs/peg-dat/adapt-guard/C/last.npz` and `runs/full_peg/rank0/policy_010000.npz`.

## Watch a robot policy

Use the root build's native CUDA browser. The following Linux examples select
the standalone evaluator libraries explicitly. Run just the pair for your task.

```bash
cmake --build build-cuda --target bullet4_example_browser -j
B4_WUJI_LIB="$PWD/build-cpp-rl/libwuji_eval.so" B4_WUJI_DATA_DIR="$PWD/../metamorphysics/docs/wuji" \
  ./build-cuda/examples/browser/bullet4_example_browser --sample "Wuji Hand 2"
B4_DEX_LIB="$PWD/build-cpp-rl/libdex_eval.so" MMP_DEX_ROOT="$PWD/../MMP_Dex" \
  ./build-cuda/examples/browser/bullet4_example_browser --sample "NVIDIA Dex"
```

You can also pass the same `*_BUNDLE_DIR` options to the root configure command.
Build the corresponding targets **explicitly** with `cmake --build build-cuda --target ...`.
The root build places them under `build-cuda/examples/cpp_rl/` and the browser
knows their configured locations. If a target is missing, check that the exported
header exists and rerun CMake. Check the browser's backend label.
Headless mode enables offline behavior in the native browser. CPU, offline and
missing-data sessions can display a fallback robot scene without evaluating
the Wuji or Dex policy. Use a rendering context for native robot playback.

See the [Rosetta Stone recipes](https://github.com/bulletphysics/metamorphysics/blob/main/recipes/README.md)
for transfer checks and [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337) for the experiments.
