# Native PPO training and inference

Bullet 4 builds `mmp_ppo` by default. Its [public header](include/mmp_ppo.h) defines the C API and the
`mmp::Ppo` C++ wrapper. The [CPU implementation](src/mmp_ppo_cpu.cpp) runs on host arrays and is also used
for WebAssembly. The [CUDA implementation](src/MMP_PPO.cu) runs on device arrays and a caller-provided stream.
Both can train and evaluate policies without a Python runtime.

## Try it

From the **Bullet 4 root**, build the [tracking test](../../test/ppo/test_ppo.cpp) for either backend.
It trains a small policy and checks that the mean return improves. The test needs no viewer or training data.

```bash
cmake -S . -B build-cpu -DB4_CPU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target test_ppo -j
ctest --test-dir build-cpu -R ppo_convergence --output-on-failure

cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target test_ppo -j
ctest --test-dir build-cuda -R ppo_convergence --output-on-failure
```

For policy playback, build `bullet4_example_browser` and run the [CartPole sample](../../examples/browser/samples/b4_sample_cartpole.cpp).
The first command below builds the viewer, the second runs inference headlessly, and the last opens the training UI.

```bash
cmake --build build-cpu --target bullet4_example_browser -j
./build-cpu/examples/browser/bullet4_example_browser --sample CartPole --offline --headless --steps 15
./build-cpu/examples/browser/bullet4_example_browser --sample CartPole
```

Use `build-cuda` in the same commands for CUDA. Choose **Train Policy** in the UI for a fresh run.

## Embed the learner

Link the `mmp_ppo` target and include `mmp_ppo.h`. Add `Bullet4` to the link libraries if your task uses
its physics. The learner can also build on its own with `cmake -S extras/mmp_ppo -B build-ppo -DB4_CPU=ON`
followed by `cmake --build build-ppo`. The default library is static. Set `-DMMP_PPO_SHARED=ON` for a shared library.

1. Start with `mmp_ppo_config_default()`. Set the environment count, rollout length, observation and action
   dimensions, network sizes and PPO settings. Use `mmp_ppo_buffer_dims` for the **padded** observation and action
   row strides. Keep the observations, rewards, done flags, timeout flags and actions alive for the learner's lifetime.
2. Construct `mmp::Ppo` and initialize or restore the parameters. The tracking test shows the layout, initialization
   and buffer types. Pass `nullptr` as the stream on CPU and a CUDA stream on GPU.
3. For training, call `begin_iter(stream)`. At each rollout step call `act(t, stream)`, advance the environment
   using the actions, write the next observations, rewards and flags, then call `process(t, stream)`.
   Finish with `returns(stream)` and `update(stream)`. Keep host reads outside CUDA graph capture.
4. For inference, restore the trained weights and any observation normalizer with the same network dimensions,
   activation and preprocessing. Call `set_mode(true, false)` to use the action means and freeze normalization.
   Fill the observation buffer and reuse slot zero for each forward pass. Consume the action buffer on the same
   stream or wait for it before reading it elsewhere.

```cpp
// ppo is an initialized mmp::Ppo with trained parameters and bound buffers.
ppo.set_mode(true, false);
ppo.act(0, stream);
```

The C equivalents are `mmp_ppo_set_mode(handle, 1, 0)` and `mmp_ppo_act(handle, 0, stream)`.
Use `mmp_ppo_get_params` / `mmp_ppo_set_params` and `mmp_ppo_get_norm` / `mmp_ppo_set_norm` for a policy handoff.
Save optimizer state too when continuing training. The [Wuji evaluator](../../examples/cpp_rl/wuji_eval.cu)
shows CUDA inference with a restored normalizer.

## CUDA options

- Set `MMP_PPO_CUTLASS` to a CUTLASS 4.x checkout to enable fused epilogues and BF16 training.
  The standard CUDA path uses cuBLAS and cuBLASLt. Multi-GPU training uses NCCL.
- `-DMMP_PPO_BUILD_RELU=ON` adds the ReLU variant. The default hidden activation is ELU.
  `-DMMP_PPO_BUILD_SIMBA=ON` adds the CUDA SimBa variant.
- The adversarial motion prior (AMP) discriminator requires the CUDA ReLU library, CUTLASS, BF16 and one GPU.
  Call `mmp_ppo_set_amp` before training. The header describes the transition and demonstration buffers.
  See the [MimicKit recipes](https://github.com/bulletphysics/metamorphysics/blob/main/recipes/README.md).

For Python, checkpoint conversion and ONNX export, see the
[Metamorphysics PPO wrapper](https://github.com/bulletphysics/metamorphysics/blob/main/mmp_ppo/README.md).
