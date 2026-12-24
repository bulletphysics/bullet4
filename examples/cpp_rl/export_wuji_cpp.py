# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-time offline exporter: writes Wuji Hand 2's binary Model/Hull/Params structs and baked
CUDA kernels so `train_wuji_cpp.cu` compiles and trains 100% in pure C++/CUDA (zero Python, zero PyTorch).

Usage:
  python examples/cpp_rl/export_wuji_cpp.py --wuji-dir ../Wuji-Hand2-Metamorphysics \
      --out build-cpp-rl/wuji_bundle --num-envs 8192 --substeps 2 --points 4
"""
import argparse
import ctypes
import json
import shutil
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wuji-dir", default=Path(__file__).resolve().parents[3] / "Wuji-Hand2-Metamorphysics")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--points", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    wuji_dir = Path(args.wuji_dir).resolve()
    sys.path.insert(0, str(wuji_dir))
    import hand_env  # noqa: E402
    import hand_model as HM  # noqa: E402
    import hand_tds  # noqa: E402

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    baked = hand_tds.bake(args.substeps, args.points)
    lay = hand_tds.layout(baked)
    bake_dir = Path(baked.directory)
    kjson = json.loads((bake_dir / "kernels.json").read_text())

    class _PhysShim:
        substeps = args.substeps
        layout = lay

    model_c, hulls_c = hand_env.make_model(_PhysShim(), args.num_envs, args.seed)
    defaults = hand_env.param_defaults()
    params_c = (ctypes.c_float * len(defaults))(*defaults.values())

    (out / "wuji_model.bin").write_bytes(bytes(model_c))
    (out / "wuji_hulls.bin").write_bytes(bytes(hulls_c))
    (out / "wuji_params.bin").write_bytes(bytes(params_c))

    shutil.copy2(bake_dir / "kernels_cuda.cu", out / "kernels_cuda.cu")
    shutil.copy2(wuji_dir / "hand_task.cu", out / "hand_task.cu")

    kf_dir = wuji_dir / "kf" / "k_collide" / "candidates" / "98075b8c"
    kf_out = out / "kf_collide"
    use_kf = (kf_dir / "launch_hand.cu").is_file()
    if use_kf:
        kf_out.mkdir(exist_ok=True)
        for p in kf_dir.iterdir():
            if p.is_file() and (p.suffix in (".cu", ".cuh") or p.name == "nvcc_flags.txt"):
                shutil.copy2(p, kf_out / p.name)

    fn_map = {fn["name"]: fn for fn in kjson["functions"]}
    dims = {}
    for fn in kjson["functions"]:
        for arr in fn["inputs"] + fn["outputs"]:
            dims[arr["name"]] = arr["dim"]

    prep_segs = fn_map["prepare"]["segments"]
    step_segs = fn_map["step"]["segments"]
    hdr = "\n".join([
        "#pragma once",
        f"#define WUJI_PREPARE_SEGS {prep_segs}",
        f"#define WUJI_STEP_SEGS {step_segs}",
        f"#define WUJI_USE_KF_COLLIDE {1 if use_kf else 0}",
        f"constexpr int kWujiOA = {hand_env.OA};",
        f"constexpr int kWujiOC = {hand_env.OC};",
        f"constexpr int kWujiActDim = {hand_env.NJ};",
        f"constexpr int kWujiDecimation = {HM.DECIMATION};",
        f"constexpr int kWujiSubsteps = {args.substeps};",
        f"constexpr int kWujiSlotPoints = {args.points};",
        f"constexpr int kWujiStateDim = {dims['state']};",
        f"constexpr int kWujiControlDim = {dims['control']};",
        f"constexpr int kWujiContactsDim = {dims['contacts']};",
        f"constexpr int kWujiParamsDim = {dims['params']};",
        f"constexpr int kWujiRowsDim = {dims['rows']};",
        f"constexpr int kWujiImpulsesDim = {dims['impulses']};",
        f"constexpr int kWujiPrepareSegs = {prep_segs};",
        f"constexpr int kWujiPrepareScratch = {fn_map['prepare']['scratch_dim']};",
        f"constexpr int kWujiStepSegs = {step_segs};",
        f"constexpr int kWujiStepScratch = {fn_map['step']['scratch_dim']};",
        f"constexpr int kWujiModelBytes = {ctypes.sizeof(model_c)};",
        f"constexpr int kWujiHullsBytes = {ctypes.sizeof(hulls_c)};",
        f"constexpr int kWujiNumTaskParams = {len(defaults)};",
        f"constexpr int kWujiLogWidth = {hand_env.L_N};",
        f"constexpr int kWujiIStatsWidth = {hand_env.ISN};",
        f"constexpr int kWujiUseKfCollide = {1 if use_kf else 0};",
    ]) + "\n"
    (out / "wuji_bundle.h").write_text(hdr)
    print(f"Exported pure C++/CUDA Wuji Hand 2 bundle to {out} "
          f"(N={args.num_envs}, substeps={args.substeps}, points={args.points}, "
          f"prepare_segs={prep_segs}, step_segs={step_segs}, kf_collide={use_kf})")


if __name__ == "__main__":
    main()
