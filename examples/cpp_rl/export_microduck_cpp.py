# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-time offline exporter: writes MicroDuck's generated CUDA headers & baked kernels
so `train_microduck_cpp.cu` can compile and train 100% in pure C++/CUDA (zero Python, zero PyTorch).

Usage (from the microduck_rl environment):
  ../microduck_rl/.venv/bin/python \
      examples/cpp_rl/export_microduck_cpp.py --out build-cpp-rl/microduck_bundle --curriculum
"""
import argparse
import json
import shutil
from pathlib import Path

from mjlab_microduck.fast.config import METRICS, OA, OC, REWARDS, constants, header, stages
from mjlab_microduck.fast.model import Duck
from mjlab_microduck.fast.physics import newton_source
from mjlab_microduck.layout import N_JOINTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output bundle directory")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--curriculum", action="store_true", help="Include 3-stage hull + Primal Newton curriculum")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    duck = Duck()
    baked = duck.bake(args.iterations, device=0, fast_math=True, moving_support=args.curriculum)
    bake_dir = Path(baked.directory)
    kjson = json.loads((bake_dir / "kernels.json").read_text())

    model_hdr = header(constants(duck, baked, velocity_tau=0.0, moving_support=args.curriculum))
    if args.curriculum:
        model_hdr = "#define DUCK_CURRICULUM 1\n" + model_hdr
        import mjlab_microduck.fast as fast_pkg
        newton_hdr = newton_source(duck) + (Path(fast_pkg.__file__).parent / "newton.cuh").read_text()
    else:
        newton_hdr = ""

    (out / "model.cuh").write_text(model_hdr)
    (out / "coop_generated.cuh").write_text(newton_hdr)
    shutil.copy2(bake_dir / "kernels_cuda.cu", out / "kernels_cuda.cu")

    import mjlab_microduck.fast as fast_pkg
    shutil.copy2(Path(fast_pkg.__file__).parent / "task.cu", out / "task.cu")

    fn_map = {fn["name"]: fn for fn in kjson["functions"]}
    dims = {}
    for fn in kjson["functions"]:
        for arr in fn["inputs"] + fn["outputs"]:
            dims[arr["name"]] = arr["dim"]

    # Collect every unique curriculum stage breakpoint from mjlab cfg.
    breaks = {0}
    for term_cfg in duck.cfg.curriculum.values():
        for k, v in term_cfg.params.items():
            if k.endswith("_stages"):
                for entry in v:
                    breaks.add(int(entry["step"]))
    stage_steps = sorted(breaks)
    stage_rows = [stages(duck.cfg, s) for s in stage_steps]
    n_stage_floats = len(stage_rows[0])

    lines = [
        "#pragma once",
        f"#define DUCK_CURRICULUM {1 if args.curriculum else 0}",
        f"#define DUCK_CONTACT_SEGS {fn_map['contact']['segments']}",
        f"#define DUCK_INTEGRATE_SEGS {fn_map['integrate']['segments']}",
        f"constexpr int kDuckOA = {OA};",
        f"constexpr int kDuckOC = {OC};",
        f"constexpr int kDuckActDim = {N_JOINTS};",
        f"constexpr int kDuckDecimation = {duck.decimation};",
        f"constexpr int kDuckCurriculum = {1 if args.curriculum else 0};",
        f"constexpr int kDuckStateDim = {dims['state']};",
        f"constexpr int kDuckControlDim = {dims['control']};",
        f"constexpr int kDuckParamsDim = {dims['params']};",
        f"constexpr int kDuckVelocityDim = {dims['velocity']};",
        f"constexpr int kDuckMlcpDim = {dims['mlcp']};",
        f"constexpr int kDuckJacobianDim = {dims['jacobian']};",
        f"constexpr int kDuckFactorDim = {dims['factor']};",
        f"constexpr int kDuckDistDim = {dims['contact_distance']};",
        f"constexpr int kDuckLambdaDim = {dims['lambda']};",
        f"constexpr int kDuckContactSegs = {fn_map['contact']['segments']};",
        f"constexpr int kDuckContactScratch = {fn_map['contact']['scratch_dim']};",
        f"constexpr int kDuckIntegrateSegs = {fn_map['integrate']['segments']};",
        f"constexpr int kDuckIntegrateScratch = {fn_map['integrate']['scratch_dim']};",
        f"constexpr int kDuckNumLogs = {len(REWARDS) + len(METRICS)};",
        f"constexpr int kDuckStageFloats = {n_stage_floats};",
        f"constexpr int kDuckNumStages = {len(stage_steps)};",
        f"static const int kDuckStageSteps[{len(stage_steps)}] = {{"
        + ", ".join(str(s) for s in stage_steps) + "};",
        f"static const float kDuckStageWeights[{len(stage_steps)}][{n_stage_floats}] = {{",
    ]
    for row in stage_rows:
        lines.append("  {" + ", ".join(f"{float(x)!r}f" for x in row) + "},")
    lines.append("};")
    (out / "microduck_bundle.h").write_text("\n".join(lines) + "\n")
    print(f"Exported pure C++/CUDA MicroDuck bundle to {out} (curriculum={args.curriculum}, params_dim={dims['params']})")


if __name__ == "__main__":
    main()
