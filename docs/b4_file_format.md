# Bullet 4 Native Binary Format (`.b4`) Specification

The **`.b4`** format is Bullet 4's native binary scene, graphics, and state-replay format (`src/bullet4_io/`). It is **aligned 1:1 with Newton Physics' `Model` / `State` / `Contacts` / `GeoType` / `JointType` vocabulary and Warp binary layouts**, while combining the **zero-parse speed and self-describing DNA introspection** of `.blend` and `.bullet` with **64-byte-aligned GPU SoA buffers**, **physics-free 3D playback** (Desktop OpenGL 3, CUDA Path Tracer, Online WebAssembly/WebGL 2), and direct export to **LeRobot v3.0 / Hugging Face Hub**.

---

## 1. Design Principles & Newton Physics Alignment

1. **Zero Physics-Engine Dependency (`bullet4_io`)**:
   - Reading, verifying, inspecting, converting, or visually replaying a `.b4` file requires **only** `bullet4_io` (header-only FlatBuffers v25.12.19) — **no Bullet 4 physics core, no CUDA, no OpenGL, no Newton, no MuJoCo**.
   - Bullet 4's core physics library (`src/bullet4/`) stays 100% zero-STL, zero-RTTI, and zero-exceptions; `src/bullet4_io/` lives in a clean sibling target.
2. **1:1 Newton Physics Vocabulary & Binary Compatibility**:
   - **`Transform`** (`p: Vec3`, `q: Quat` = 7 × `float32`) is **bit-for-bit identical** to Newton / Warp `wp.transform` (`state.body_q`).
   - **`SpatialVector`** (`v: Vec3`, `w: Vec3` = 6 × `float32`) is **bit-for-bit identical** to Newton / Warp `wp.spatial_vector` (`state.body_qd`).
   - Enums **`GeoType`** (`Plane`, `Hfield`, `Sphere`, `Capsule`, `Ellipsoid`, `Cylinder`, `Box`, `Mesh`, `ConvexMesh`, `Cone`, `SdfGrid`, `Compound`) and **`JointType`** (`Prismatic`, `Revolute`, `Ball`, `Fixed`, `Free`, `Distance`, `D6`) match `newton.GeoType` and `newton.JointType`.
   - Batched model & state arrays follow Newton's naming directly: `world_count`, `body_count`, `body_label`, `body_q`, `body_qd`, `body_mass`, `body_com`, `body_world`, `shape_index`, `shape_material_mu`, `shape_material_restitution`, `shape_color`, `shape_scale`, `joint_q`, `joint_qd`, `rigid_contact_point0`, `rigid_contact_normal`, `rigid_contact_depth`, `rigid_contact_shape0`, `rigid_contact_shape1`.
3. **Pure Standard FlatBuffers (`file_identifier "B4F0"`) + 64B Alignment**:
   - Every `.b4` file is a standard FlatBuffers binary (`"B4F0"` at bytes `4..7`).
   - Every bulk array uses `(force_align: 64)`. When `mmap()`'d, every array pointer is 64-byte aligned — ready for direct SIMD, `cudaMemcpyAsync`, `wp.copy`, or WebGPU `writeBuffer` with zero parsing.
4. **Self-Describing Embedded DNA (`.bfbs`)**:
   - Like `.blend` and `.bullet` SDNA, every `.b4` file embeds its compiled FlatBuffers binary reflection schema (`SceneFile.schema_bfbs`, ~11 KB).
   - Because bulk arrays are typed (`[Transform]`, `[SpatialVector]`, `[GpuRigidBodyData]`, `[Vec3]`, `[float]`), **no chunk is opaque**: an inspector decodes every table, enum, and struct field offset directly from the file's own `.bfbs` DNA without needing the original `.fbs` source.

---

## 2. On-Disk Layout

```text
Offset 0      [ FlatBuffers Root Offset (4B) + File Identifier "B4F0" (4B) ]
              [ SceneFile Root Table & Metadata Tables:
                  CameraPreset, SolverConfig, SkyConfig, Light[],
                  Texture[], Material[], GeoShape[], ModelData, StateFrame[],
                  Extension[], schema_bfbs (.bfbs DNA) ]
              [ 64-Byte-Aligned Typed SoA Payloads (force_align: 64):
                  - Texture pixels (RGB / RGBA / PNG)
                  - GeoShape vertices (Vec3[]), normals (Vec3[]), uvs (f32[]), indices (i32[]), sdf_values (f32[])
                  - ModelData SoA: body_q (Transform[]), body_qd (SpatialVector[]), body_mass, shape_index, ...
                  - Optional Bullet 4 CUDA fast-path GpuRigidBodyData[] (64B struct, tagged with gpu_layout_hash)
                  - StateFrame SoA: body_q, body_qd, joint_q, joint_qd, rigid_contact_*, obs_state, action ]
```

- **Endianness**: Little-endian (x86_64, ARM64, CUDA, WebAssembly).
- **Large (>2 GB) files**: Standard 32-bit FlatBuffers vectors support up to 2 GB per file; schemas can append `(vector64, force_align: 64)` or external URI references for multi-GB SDF volumes or long trajectories.

---

## 3. Versioning & Forward / Backward Compatibility

Schema source: [`src/bullet4_io/b4_scene.fbs`](../src/bullet4_io/b4_scene.fbs).

- **Backward Compatibility (New reader, Old `.b4`)**: Missing trailing table fields return their schema default in O(1) via FlatBuffers vtables (`null` for vectors/tables, explicit defaults for scalars).
- **Forward Compatibility (Old reader, New `.b4`)**: Unknown higher field IDs are skipped transparently by older readers.
- **Strict Schema Evolution Rules**:
  1. **Append-only table fields**: Never reorder, delete, or reuse field IDs; mark retired fields `(deprecated)`.
  2. **Fixed `struct`s only for eternal math or layout-hashed fast paths**:
     - `Vec3`, `Vec4`, `Quat`, `Transform`, `SpatialVector` are permanent mathematical layouts.
     - `GpuRigidBodyData` is guarded by `ModelData.gpu_layout_hash`:
       - **Fast path**: Matching hash → single zero-copy `cudaMemcpyAsync`.
       - **Safe fallback**: Mismatched hash (after an internal CUDA struct change) → automatically unpacks from canonical `body_q` / `body_qd` / `body_mass` SoA arrays (or field-maps via `.bfbs` DNA).
  3. **Engine Extensions (`Extension`)**: Engine-specific attributes (`ns: "newton.steel" | "mujoco" | "usd" | "lerobot"`, `schema_ver`, `json_meta`, `payload`) stay cleanly namespaced and preserved on round-trip.

---

## 4. Graphics, Materials & Rendering Schema

`.b4` encodes complete visual state for identical rendering across **Desktop OpenGL 3**, **CUDA / Metal Path Tracer**, and **Online WebAssembly / WebGL 2**:

| Table | Key Fields | Notes |
| --- | --- | --- |
| **`Texture`** | `name`, `width`, `height`, `channels`, `codec` (`RawRGB`, `RawRGBA`, `Png`, `MarbleProcedural`), `pixels` (`64B-aligned`), `flip_y` | `MarbleProcedural` invokes the bright Microduck light-blue marble generator (`#C4DAF8` / `#F2FBFF`, zero bytes on disk). |
| **`Material`** | `name`, `kind` (`Lambertian`, `Metal`, `Dielectric`, `Emissive`), `albedo`, `roughness`, `metallic`, `texture_index`, `texture_scale`, `clearcoat`, `clearcoat_roughness`, `opacity` | Drives PBR shading + clearcoat polish (`setShapeCoat`) across Path Tracer, OpenGL 3, and WebGL 2 (`b4_host_web.cpp`). |
| **`GeoShape`** | `label`, `geo_type` (`GeoType`), `material_index`, `double_sided`, `vertices`, `normals`, `uvs`, `indices`, `sdf_*` | Primitives, UV-mapped/double-sided meshes, convex meshes, and pre-baked 3D SDF grids. |
| **`Light`** | `name`, `kind` (`Directional`, `Point`, `Spot`), `position`, `direction`, `color`, `intensity`, `cast_shadows` | Studio sun/fill lighting and shadow map setup. |
| **`SkyConfig`** | `zenith`, `horizon`, `ground`, `background`, `exposure` | Sky gradient (Path Tracer) and studio sky blue clear color `(0.74, 0.83, 0.93)`. |
| **`CameraPreset`** | `name`, `target`, `distance`, `yaw_deg`, `pitch_deg`, `up_axis`, `near_plane`, `far_plane` | Default scene camera framing. |

---

## 5. Physics-Free Inspection & 3D Replay

### Zero-Physics CLI (`b4_inspect`)
```bash
# Summary + 64B alignment verification + textures, materials, GeoShapes, ModelData & StateFrames
./build-cuda/src/bullet4_io/b4_inspect scene.b4

# Dump embedded .bfbs DNA (every table/struct & field offset stored inside the file)
./build-cuda/src/bullet4_io/b4_inspect scene.b4 --dna --body 0 --frame 60
```

### Zero-Physics 3D Replay (Desktop & Online WASM)
`DumpPlayerExample` (`examples/browser/b4_dump_player.h`) memory-maps `.b4` with **zero physics engine**, uploads embedded textures/materials/meshes, and replays `StateFrame` trajectories (`body_q` + `rigid_contact_point0`/`rigid_contact_normal`) interactively:
```bash
./build-cuda/examples/browser/bullet4_example_browser --b4 episode_replay.b4
python3 examples/python/example_browser_demo.py --open episode_replay.b4
```

---

## 6. Interop: MuJoCo XML, URDF & LeRobot v3.0 / Hugging Face Hub

- **Import**: MuJoCo `.xml` (local or `github:owner/repo/branch/path.xml` with textures/materials/UVs), `.urdf`, and `.b4` directly via `File → Open / Import...` or `--open`.
- **Export**: `.b4` snapshot, `.b4` multi-frame `StateFrame` replay, MuJoCo `.xml`, `.urdf`, and **LeRobot Dataset v3.0** (`meta/info.json`, `meta/stats.json`, `meta/tasks.jsonl`, `data/chunk-000/`, plus **`sim/scene.b4`**) ready to upload via `push_lerobot_to_hub()` to Hugging Face Hub.

---

## 7. Regenerating Bindings

Pre-generated C++ (`b4_scene_generated.h`, `b4_scene_bfbs_generated.h`, `b4_scene.bfbs`) and Python bindings are checked in so building Bullet 4 never requires `flatc`:

```bash
flatc --cpp --scoped-enums --bfbs-gen-embed -o src/bullet4_io src/bullet4_io/b4_scene.fbs
flatc --binary --schema --bfbs-comments --bfbs-builtins -o src/bullet4_io src/bullet4_io/b4_scene.fbs
flatc --python -o ../metamorphysics/examples/python/b4_io/fb src/bullet4_io/b4_scene.fbs
```
