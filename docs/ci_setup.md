# Bullet 4 — GitHub Actions CI Guide

Bullet 4 ships with a GitHub Actions workflow at [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) for `bulletphysics/bullet4` and contributor forks.

---

## 1. What `.github/workflows/ci.yml` Checks

1. **`lint` job (`ubuntu-latest`):**
   - Runs `python3 src/lint_core.py` across all files in `src/bullet4/`.
   - Fails immediately on any smart pointer (`unique_ptr`, `shared_ptr`, `weak_ptr`, `<memory>`), RTTI (`dynamic_cast`, `typeid`, `<typeinfo>`), forbidden STL header (`<vector>`, `<map>`, `<unordered_map>`, `<unordered_set>`, `<set>`, `<list>`, `<deque>`, `<string>`, `<stdexcept>`, `<functional>`, `<array>`, `<tuple>`), or C++ exception keyword (`throw`, `try`, `catch`).

2. **`cpu-determinism` matrix (5 platforms/compilers):**
   - `linux-gcc-avx2` (`ubuntu-latest`, GCC + AVX2)
   - `linux-clang-avx2` (`ubuntu-latest`, Clang + AVX2)
   - `linux-gcc-scalar` (`ubuntu-latest`, GCC, `-DB4_CPU_DISABLE_SIMD=ON`)
   - `macos-arm64` (`macos-14`, Apple Clang + ARM64 NEON)
   - `windows-msvc` (`windows-latest`, MSVC)
   - Builds `Bullet4` with `-DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON` (and default `-fno-rtti -fno-exceptions` / `/GR- /EHs-c-`), runs `ctest`, and asserts that **all 5 targets produce bit-for-bit identical 64-bit FNV-1a hashes**:
     - `det_math   : 0x2ff3a66b47b19952`
     - `box_stack  : 0x4bcf59f27680291f`
     - `convex_hull: 0x79a00c2cbe560522`
     - `joint_chain: 0x3f8a5536695e18e9`

---

## 2. Repository Settings & Branch Protection

### Actions Permissions
1. Open **Settings → Actions → General**:
   - Under **Actions permissions**, allow `actions/checkout@v4` (or all actions).
   - Under **Fork pull request workflows**, select **Require approval for first-time contributors**.

### Branch Ruleset on `main`
1. Open **Settings → Rules → Rulesets → New ruleset → New branch ruleset** targeting **Default branch (`main`)**.
2. Enable:
   - **Restrict deletions** & **Block force pushes**
   - **Require a pull request before merging**
   - **Require status checks to pass**:
     - `lint`
     - `cpu-determinism (linux-gcc-avx2)`
     - `cpu-determinism (linux-clang-avx2)`
     - `cpu-determinism (linux-gcc-scalar)`
     - `cpu-determinism (macos-arm64)`
     - `cpu-determinism (windows-msvc)`

### Inspecting Runs from the CLI
```bash
gh run list --repo bulletphysics/bullet4 --limit 5
gh run watch --repo bulletphysics/bullet4
gh run view <run-id> --log-failed --repo bulletphysics/bullet4
```

---

## 3. Optional CUDA CI Patterns

Standard GitHub-hosted runners do not include NVIDIA GPUs. Two complementary options:

### Layer 1 — CUDA Compile-Only Check (`ubuntu-latest`)
Installs the CUDA toolkit (no GPU required) and compiles all `.cu` kernels with `nvcc`:

```yaml
  cuda-compile:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: Jimver/cuda-toolkit@v0.2.21
        with:
          cuda: '12.6.0'
          sub-packages: '["cuda-nvcc", "cuda-cudart-dev", "cuda-cccl"]'
      - name: Configure & Build CUDA (compile-only)
        run: |
          cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
            -DB4_CPU=OFF -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
          cmake --build build-cuda --parallel
```

### Layer 2 — Real GPU Test Execution (Self-Hosted or Cloud GPU Runner)
- **Never** run untrusted public fork PRs automatically on a self-hosted GPU machine.
- Restrict self-hosted GPU runs to `push` on `main`, tagged releases, or manual `workflow_dispatch`:
  ```yaml
  cuda-gpu-tests:
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: [self-hosted, linux, x64, gpu]
    steps:
      - uses: actions/checkout@v4
      - run: |
          cmake -S . -B build-cuda -G Ninja -DB4_CPU=OFF
          cmake --build build-cuda -j
          CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-cuda --output-on-failure
          CUDA_VISIBLE_DEVICES=0 ./build-cuda/examples/headless_boxes 2 2 2 20
  ```

---

## 4. Updating Determinism Hashes Intentionally

If you intentionally change solver math or contact physics:
1. Run `test_determinism` locally across at least two compilers (e.g., GCC AVX2 + Clang Scalar) and confirm **all** local configs agree on the new hashes.
2. Update the 4 expected hex hashes in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and in this guide in the same PR, noting the reason in the commit message.
3. Let CI confirm that Linux, macOS ARM64, and Windows MSVC all match the new hashes bit-for-bit.
