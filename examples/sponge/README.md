# Deform a sponge on CUDA

How much detail does a grasp need? Run the same compressed foam through two
full finite element models and a reduced model, then check the contact task.
The [native client](sponge_check.cpp) times material updates. The
[interactive task](../browser/samples/b4_sample_sponge_rub.cpp) and
[Metamorphysics example](https://github.com/bulletphysics/metamorphysics/tree/main/examples/python/sponge)
put the material in contact with a gripper and bar.

## Compare three materials

From the Bullet 4 root with CUDA, CMake 3.24+ and a C++17 compiler, build
the library and check. Export the fixed mesh and modes once using a sibling
Metamorphysics checkout and its installed Python environment.

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target sponge_check -j
PYTHONPATH="../metamorphysics/examples/python" python - <<'PY'
from pathlib import Path
from sponge.foam import mesh, pack_model
Path("build-cuda/sponge.bin").write_bytes(pack_model(*mesh()))
PY
./build-cuda/examples/sponge/sponge_check build-cuda/sponge.bin 128
```

The executable runs without Python. The second argument selects 1 to 4,096
copies. With a compatible NeDO weights file as the third argument it can
also exercise the learned optimizer paths. For a material-only CMake build use
`cmake -S examples/sponge -B build-sponge` followed by
`cmake --build build-sponge --target sponge_check`.

| Method | What it computes |
|---|---|
| Neo-Hookean | Nonlinear tetrahedral stresses over 105 nodes and 288 elements |
| Corotational | Deformation in a rotating local frame for each tetrahedron |
| Reduced | Motion in a moving rigid frame plus 24 elastic modes with diagonal springs |

The full models share [stress functions](../../src/bullet4/deformable/kernels/deformable_material.h)
with the [general FEM solver](../../src/bullet4/deformable/README.md).
This sample uses its own fixed-size optimizer. See [Sponge.cu](Sponge.cu)
for the integration details and [Sponge.h](Sponge.h) for the packed arrays.

## Why reduced deformation is useful for RL

A small modal basis makes repeated rollouts cheaper. In a local RTX 5090
run with 128 copies, reset plus one material step took approximately 36 µs
per batch for the reduced model, 343 µs for Neo-Hookean and 404 µs for
corotational FEM. These are illustrative material timings on a shared GPU.
They exclude collision detection, contact solving, rendering and learning.
Use the executable on your own hardware to measure the cost.

For a transfer check, run these commands from the **Metamorphysics** root.

```bash
python examples/python/sponge_rub.py --pickup --fem reduced --check
python examples/python/sponge_rub.py --pickup --fem neohookean --check
python examples/python/sponge_rub.py --pickup --fem corotated --check
```

Compare the carry offset, stripe coverage and minimum sampled volume ratio.
A mode basis can miss a local pinch. Measure success on held-out grasps with
the full model before adopting reduced dynamics for training.

To compare the elastic forces against a single-precision static Bullet 3
build, configure with both `-DSPONGE_BULLET_SOURCE=/path/to/bullet3` and
`-DSPONGE_BULLET_BUILD=/path/to/its/build`, rebuild `sponge_check` and
repeat the native check. See [reference.cpp](reference.cpp).
