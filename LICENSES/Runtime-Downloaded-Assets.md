# Optional Runtime-Downloaded Assets (Not Included in This Repository)

Certain interactive samples in the Bullet 4 Example Browser optionally download
external 3D models or texture packs at runtime into the user's local cache
(`~/.cache/bullet4_assets` or `~/.cache/tinyopengl3/casual-effects`). **None of
these files are redistributed in this repository.** Passing `--offline` (or
`--headless`) disables all network fetches.

## Microduck Downhill Ski Visual Meshes

- **Files fetched at runtime:** `models.json`, `models.bin`
- **Source:** Pollen Robotics Microduck visual meshes (`https://github.com/pollen-robotics/microduck_rl`), decimated and combined with skis and a Santa hat.
- **License:** **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** — attribution required, non-commercial use only.
- **Details:** See [`examples/browser/samples/microduck_ski/data/LICENSE-MODELS.md`](../examples/browser/samples/microduck_ski/data/LICENSE-MODELS.md).

## Wuji Hand 2, AgileX Piper, NVIDIA Dex, DeepMimic & Bullet 3 Deformable Packs

- **Files fetched at runtime from `metamorphysics/metamorphysics_web/docs/data/`:**
  - `wuji/`: `wuji_data.{json,bin}`, `assets/{meshes.json,meshes.bin,die_red.png,die_blue.png}`, `meshes/right/*.STL` — **MIT** (Copyright (c) 2025 Wuji Technology, `wuji-description`) and **Apache-2.0** (`wuji-isaaclab`).
  - `piper/`: `*_{detail,grid}.npz`, `materials_{detail,grid}.png`, `table/table.{obj,png}`, `meshes/*.stl` — **MIT** (Copyright (c) 2024 RosenYin) and **BSD-3-Clause** (Copyright (c) 2017 Erwin Coumans / Google Inc., wooden table).
  - `dex/`: `renders/visuals.npz` (Rizon 4s + Sharpa Wave + FMB peg93/board571 meshes), `fmb_geometry.bin` (peg93 convex hull & board571 SDF), and `dex_{rand,upright}_policy.npz` (pre-trained Guarded LSTM and Upright MLP RL actor policies) — **CC BY 4.0** (FMB benchmark geometry) / **Apache-2.0**.
  - `deepmimic/`: `assets/spinkick_tables.npz` and `assets/spinkick_policy.npz` — MimicKit spin-kick reference motion tables and trained `[1024, 512]` RL actor policy weights.
  - `bullet3_deformables/`: `banana.vtk` and `reduced_{torus,cube,beam}/` tetrahedral meshes & eigenmodes — **Zlib** (Bullet 3).

## CUDA Path Tracer Showcase Scenes

When selected in the Example Browser under **Path Tracer**, the following
non-procedural scenes download directly from their original upstream hosts into
`~/.cache/tinyopengl3/casual-effects`:

| Scene | Upstream Source | Copyright / Attribution | License |
|---|---|---|---|
| Cornell Box 2026 | `boksajak.github.io/files/cornell_box_2026` | Jakub Boksansky (Cornell University original) | CC0 1.0 |
| Holiday Still Life | `tiny-differentiable-simulator` (`holiday.gltf`) | Holiday still life; Stanford bunny from NVIDIA Warp | Apache-2.0 |
| Cornell Box (6 variants) | `casual-effects.com/g3d/data10` | (c) 2009 Morgan McGuire (Guedis Cardenas, Morgan McGuire, Michael Mara; Cornell University data) | CC BY 3.0 |
| Crytek Sponza | `casual-effects.com/g3d/data10` | (c) 2010 Frank Meinl, Crytek | CC BY 3.0 |
| Mori Knob | `casual-effects.com/g3d/data10` | (c) Yasutoshi Mori | CC BY 3.0 |
| Fireplace Room | `casual-effects.com/g3d/data10` | (c) Wig42 (blendswap.com) | CC BY 3.0 |
| Living Room | `casual-effects.com/g3d/data10` | (c) 2012 Jay-Artist (blendswap.com) | CC BY 3.0 |
| Amazon Lumberyard Bistro | `casual-effects.com/g3d/data10` | (c) 2017 Amazon Lumberyard | CC BY 4.0 |

The built-in procedural Path Tracer scenes (**Marble Atrium**, **Hotel Lobby**,
and **Chess Set** ported from NVIDIA Warp-OptiX under Apache-2.0) require no
downloads.
