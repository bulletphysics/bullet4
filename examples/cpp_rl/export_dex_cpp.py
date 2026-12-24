# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-time offline exporter for pure C++/CUDA NVIDIA Dex (Rizon 4s + Sharpa Wave).

Exports both policy modes from MMP_Dex (without modifying MMP_Dex):
  - randomized: unassisted full-DR guarded C+ recurrent LSTM (`runs/peg-dat/adapt-guard/C/last.npz`)
  - upright:    assisted upright-only feed-forward MLP (`runs/full_peg/rank0/policy_010000.npz`)

Writes into `--out` (e.g. `build-cpp-rl/dex_bundle/`):
  - `dex_bundle.h`           : exact layout dims, defaults, metric indices, link names, cubin counts
  - `fmb_geometry.bin`       : uncompressed FMB peg93/board571 triangles + SDF grid model table
  - `common/*.cuh`           : task headers copied from MMP_Dex
  - `rand/constants.cuh`, `rand/task_rand.cu`
  - `upright/constants.cuh`, `upright/task_upright.cu`
  - `dex_lstm_ppo.cu`, `MMP_PPO_cutlass.cuh`
  - `cubins_rand/part_*.cubin`, `cubins_upright/part_*.cubin`

Usage:
  python3 examples/cpp_rl/export_dex_cpp.py \
      --dex-dir ../MMP_Dex --out build-cpp-rl/dex_bundle
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


def _copy_cubins(baked_dir: Path, dst_dir: Path) -> tuple[list[str], dict]:
    kjson = json.loads((baked_dir / "kernels.json").read_text())
    cuda_root = baked_dir / "cuda"
    if not cuda_root.is_dir():
        raise FileNotFoundError(f"Missing baked CUDA dir: {cuda_root}")
    # Pick the newest/matching sm_* / float_fast_math directory containing done.json
    chosen = None
    for sm_dir in sorted(cuda_root.glob("sm_*")):
        cand = sm_dir / "float_fast_math"
        if (cand / "done.json").is_file():
            chosen = cand
            break
    if chosen is None:
        raise FileNotFoundError(f"No compiled cubins (done.json) found under {cuda_root}")
    done = json.loads((chosen / "done.json").read_text())
    images = list(done["images"])
    dst_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        shutil.copy2(chosen / img, dst_dir / img)
    shutil.copy2(baked_dir / "kernels.json", dst_dir / "kernels.json")
    return images, kjson


def _fn_info(kjson: dict) -> dict:
    out = {}
    for fn in kjson["functions"]:
        out[fn["name"]] = fn
    dims = {}
    for fn in kjson["functions"]:
        for arr in fn["inputs"] + fn["outputs"]:
            dims[arr["name"]] = arr["dim"]
    return {"fn": out, "dims": dims}


def _emit_task_wrapper(task_src: str, ns_name: str, task_sym: str, grid_sym: str) -> str:
    # Wrap all task.cu + included headers in a dedicated namespace so rand and upright
    # translation units can link cleanly into a single libdex_eval.so without collisions.
    body = task_src.replace('extern "C" int task(', f'extern "C" int {task_sym}(')
    return (
        "#include <cuda_runtime.h>\n"
        f"#define build_grid {grid_sym}\n"
        f"namespace {ns_name} {{\n"
        + body
        + f"\n}}  // namespace {ns_name}\n"
        "#undef build_grid\n"
    )


def _fmt_float_array(vals) -> str:
    return ", ".join(f"{float(x):.9e}f" for x in vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dex-dir", default=Path(__file__).resolve().parents[3] / "MMP_Dex")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dex_root = Path(args.dex_dir).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import metamorphysics as mmp

    sys.modules["tds_bake"] = mmp.tds_bake
    sys.path.insert(0, str(dex_root))

    import adept_assets
    import adept_native
    import assets
    import lstm_patch
    import model
    import physics_dr

    # 1. Copy common headers from MMP_Dex (strip #include <cuda_runtime.h> in geometry.cuh
    #    because our task wrappers include <cuda_runtime.h> before opening their namespace).
    common_dir = out / "common"
    common_dir.mkdir(exist_ok=True)
    for name in (
        "geometry.cuh",
        "insertion.cuh",
        "adept.cuh",
        "adept_observe.cuh",
        "finger_contact.cuh",
        "robot_contact.cuh",
        "cplus.cuh",
        "peg_dat.cuh",
        "peg_pads.cuh",
    ):
        txt = (dex_root / name).read_text()
        if name == "geometry.cuh":
            txt = txt.replace("#include <cuda_runtime.h>\n", "")
        (common_dir / name).write_text(txt)

    task_src = (dex_root / "task.cu").read_text()

    # 2. Export FMB geometry binary (tri, offset, models)
    tri, offset, models_arr, _names = assets.fmb_data()
    tri = np.ascontiguousarray(tri, dtype=np.float32)
    offset = np.ascontiguousarray(offset, dtype=np.int32)
    models_arr = np.ascontiguousarray(models_arr, dtype=np.float32)
    with (out / "fmb_geometry.bin").open("wb") as f:
        f.write(struct.pack("<5i", 0x464D4247, int(tri.shape[0]), int(tri.size), int(offset.size), int(models_arr.size)))
        f.write(tri.tobytes())
        f.write(offset.tobytes())
        f.write(models_arr.tobytes())

    # 3. Export RANDOMIZED (guarded C+ recurrent LSTM) mode matching last.npz
    ckpt_rand = dex_root / "runs" / "peg-dat" / "adapt-guard" / "C" / "last.npz"
    with np.load(ckpt_rand, allow_pickle=False) as z:
        stage = str(z["stage"])
        full_dr = bool(z["full_dr"])
        fine_contact = bool(z["fine_contact"])
        robot_contact = bool(z.get("robot_contact", False))
        contact_revision = int(z.get("contact_revision", 0)) or 6
        cplus = bool(z.get("cplus", False))
        peg_contact = str(z.get("peg_contact", "legacy"))
        arm_pace = float(z.get("arm_pace", 1.0))

    baked_rand = model.bake(insertion=True, pads=fine_contact, robot_contact=robot_contact)
    if full_dr:
        baked_rand = physics_dr.extend(baked_rand, finger_forces=fine_contact and not robot_contact)
    batch_rand = baked_rand.batch(16)
    home_rand = batch_rand.links()[0].copy()
    robot_links = list(baked_rand.body("robot").links)
    del batch_rand

    hdr_rand = assets.constants(baked_rand, home_rand, True, pads=fine_contact, robot_contact=robot_contact)
    if robot_contact:
        hdr_rand += "\n#define ROBOT_CONTACT 1\n"
        if contact_revision == 7:
            hdr_rand += "\n#define FIRM_CONTACT 1\n"
        if contact_revision >= 6:
            hdr_rand += "\n#define KNUCKLE_CONTACT 1\n"
    if full_dr:
        hdr_rand += "\n#define FULL_DR 1\n"
    if cplus:
        hdr_rand += "\n#define CPLUS 1\n"
        if peg_contact != "legacy":
            hdr_rand += "\n#define PEG_SPECULATIVE 1\n"
        if peg_contact in ("split", "guarded", "truncate"):
            hdr_rand += "#define GRIP_SPLIT 1\n"
        if peg_contact in ("dat", "split", "guarded", "truncate"):
            hdr_rand += assets.peg_dat_constants(baked_rand, peg_contact in ("guarded", "truncate"))
        if peg_contact == "truncate":
            hdr_rand += "#define HAND_DAT 1\n"
        if stage == "C":
            with np.load(dex_root / "fmb" / "cplus_paths.npz") as plan:
                refs = plan["paths"]
                assert refs.shape[1] == 115 and str(plan["urdf_pin"]) == model.ROBOT_PIN
            hdr_rand += f"\n#define HOVER_COUNT {len(refs)}\n__constant__ float hover_refs[]={{"
            hdr_rand += ",".join("%.9ef" % x for x in refs.ravel()) + "};\n"
    hdr_rand += "\n#define PEG_TASK 1\n"
    hdr_rand += "\n#define ADEPT 1\n#define OBS_STRIDE 756\n"
    hdr_rand += adept_assets.constants(tri, offset)
    if fine_contact:
        hdr_rand += "\n#define PEG_FINE_CONTACT 1\n"

    rand_dir = out / "rand"
    rand_dir.mkdir(exist_ok=True)
    (rand_dir / "constants.cuh").write_text(hdr_rand)
    (rand_dir / "task_rand.cu").write_text(
        _emit_task_wrapper(task_src, "dex_rand_ns", "dex_rand_task", "dex_rand_build_grid")
    )
    rand_cubins, rand_kjson = _copy_cubins(Path(baked_rand.directory), out / "cubins_rand")
    rand_info = _fn_info(rand_kjson)

    # 4. Export UPRIGHT (assisted feed-forward MLP) mode matching policy_010000.npz
    baked_up = model.bake(insertion=True, pads=False, robot_contact=False)
    batch_up = baked_up.batch(16)
    home_up = batch_up.links()[0].copy()
    del batch_up

    hdr_up = assets.constants(baked_up, home_up, True, pads=False, robot_contact=False)
    hdr_up += "\n#define FINE_ALIGNMENT 1\n#define RELEASE 1\n"

    up_dir = out / "upright"
    up_dir.mkdir(exist_ok=True)
    (up_dir / "constants.cuh").write_text(hdr_up)
    (up_dir / "task_upright.cu").write_text(
        _emit_task_wrapper(task_src, "dex_upright_ns", "dex_upright_task", "dex_upright_build_grid")
    )
    up_cubins, up_kjson = _copy_cubins(Path(baked_up.directory), out / "cubins_upright")
    up_info = _fn_info(up_kjson)

    # 5. Export patched LSTM PPO source (adept_native.specialize + lstm_patch.patch)
    base_ppo = model.WUJI / "mmp_ppo"
    lstm_src = lstm_patch.patch(adept_native.specialize((base_ppo / "MMP_PPO.cu").read_text()))
    (out / "dex_lstm_ppo.cu").write_text(lstm_src)
    shutil.copy2(base_ppo / "MMP_PPO_cutlass.cuh", out / "MMP_PPO_cutlass.cuh")

    # 6. Write dex_bundle.h with exact metadata for dex_eval.cu
    r_dims = rand_info["dims"]
    r_fn = rand_info["fn"]
    u_dims = up_info["dims"]
    u_fn = up_info["fn"]

    link_names_cpp = ", ".join(json.dumps(n) for n in robot_links)
    rand_cubins_cpp = ", ".join(json.dumps(c) for c in rand_cubins)
    up_cubins_cpp = ", ".join(json.dumps(c) for c in up_cubins)

    hdr = f"""#pragma once
// Auto-generated by export_dex_cpp.py — exact layouts & constants for NVIDIA Dex pure C++/CUDA eval.

constexpr int kDexNumRobotLinks = {len(robot_links)};
constexpr int kDexNumLinksTotal = {len(robot_links) + 1};  // 52 robot links + peg93 (index 52)
constexpr const char* kDexRobotLinkNames[kDexNumRobotLinks] = {{{link_names_cpp}}};

// Default bundle directories (baked at export time; can be overridden via dex_root)
constexpr const char* kDexDefaultRoot = {json.dumps(str(dex_root))};
constexpr const char* kDexBundleDir = {json.dumps(str(out))};

// Randomized 3D-pose guarded C+ LSTM mode
constexpr int kDexRandStateDim = {r_dims["state"]};
constexpr int kDexRandControlDim = {r_dims["control"]};
constexpr int kDexRandContactsDim = {r_dims["contacts"]};
constexpr int kDexRandImpulsesDim = {r_dims["impulses"]};
constexpr int kDexRandParamsDim = {r_dims["params"]};
constexpr int kDexRandRowsDim = {r_dims["rows"]};
constexpr int kDexRandLinksDim = {r_dims["links"]};
constexpr int kDexRandPosesDim = {r_dims["poses"]};
constexpr int kDexRandPrepSegs = {r_fn["prepare"]["segments"]};
constexpr int kDexRandPrepScratch = {r_fn["prepare"]["scratch_dim"]};
constexpr int kDexRandStepSegs = {r_fn["step"]["segments"]};
constexpr int kDexRandStepScratch = {r_fn["step"]["scratch_dim"]};
constexpr int kDexRandStepIters = {r_fn["step"]["default_iterations"]};
constexpr int kDexRandObsStride = 756;
constexpr int kDexRandOa = 332;
constexpr int kDexRandOc = 423;
constexpr int kDexRandExtraDim = 291;
constexpr int kDexRandLogsDim = 39;
constexpr int kDexRandAdrDim = 8;
constexpr int kDexRandGridRes = 80;
constexpr int kDexRandLimit = 1080;
constexpr float kDexRandArmPace = {arm_pace:.9e}f;
constexpr int kDexRandNumCubins = {len(rand_cubins)};
constexpr const char* kDexRandCubins[kDexRandNumCubins] = {{{rand_cubins_cpp}}};

// Upright assisted feed-forward MLP mode
constexpr int kDexUpStateDim = {u_dims["state"]};
constexpr int kDexUpControlDim = {u_dims["control"]};
constexpr int kDexUpContactsDim = {u_dims["contacts"]};
constexpr int kDexUpImpulsesDim = {u_dims["impulses"]};
constexpr int kDexUpParamsDim = {u_dims["params"]};
constexpr int kDexUpRowsDim = {u_dims["rows"]};
constexpr int kDexUpLinksDim = {u_dims["links"]};
constexpr int kDexUpPosesDim = {u_dims["poses"]};
constexpr int kDexUpPrepSegs = {u_fn["prepare"]["segments"]};
constexpr int kDexUpPrepScratch = {u_fn["prepare"]["scratch_dim"]};
constexpr int kDexUpStepSegs = {u_fn["step"]["segments"]};
constexpr int kDexUpStepScratch = {u_fn["step"]["scratch_dim"]};
constexpr int kDexUpStepIters = {u_fn["step"]["default_iterations"]};
constexpr int kDexUpObsStride = 420;
constexpr int kDexUpOa = 168;
constexpr int kDexUpOc = 250;
constexpr int kDexUpExtraDim = 112;
constexpr int kDexUpLogsDim = 20;
constexpr int kDexUpAdrDim = 3;
constexpr int kDexUpGridRes = 40;
constexpr int kDexUpLimit = 600;
constexpr int kDexUpNumCubins = {len(up_cubins)};
constexpr const char* kDexUpCubins[kDexUpNumCubins] = {{{up_cubins_cpp}}};

// Default state / control / params from baked TDS models
static const float kDexRandDefaultState[kDexRandStateDim] = {{{_fmt_float_array(baked_rand.layout["default_state"])}}};
static const float kDexRandDefaultControl[kDexRandControlDim] = {{{_fmt_float_array(baked_rand.layout["default_control"])}}};
static const float kDexRandDefaultParams[kDexRandParamsDim] = {{{_fmt_float_array(baked_rand.layout["default_params"])}}};

static const float kDexUpDefaultState[kDexUpStateDim] = {{{_fmt_float_array(baked_up.layout["default_state"])}}};
static const float kDexUpDefaultControl[kDexUpControlDim] = {{{_fmt_float_array(baked_up.layout["default_control"])}}};
static const float kDexUpDefaultParams[kDexUpParamsDim] = {{{_fmt_float_array(baked_up.layout["default_params"])}}};
"""
    (out / "dex_bundle.h").write_text(hdr)

    print(
        f"Exported NVIDIA Dex pure C++/CUDA bundle to {out}:\n"
        f"  randomized: state={r_dims['state']} contacts={r_dims['contacts']} impulses={r_dims['impulses']} "
        f"params={r_dims['params']} rows={r_dims['rows']} cubins={len(rand_cubins)} peg_contact={peg_contact}\n"
        f"  upright:    state={u_dims['state']} contacts={u_dims['contacts']} impulses={u_dims['impulses']} "
        f"params={u_dims['params']} rows={u_dims['rows']} cubins={len(up_cubins)}"
    )


if __name__ == "__main__":
    main()
