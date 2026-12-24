# Microduck downhill ski

The game of [metamorphysics.ai](https://metamorphysics.ai) as a sample of the Example Browser: the same simulation,
policy, hills, rules, meshes, camera, on-screen display, `"Whoops, Snow!"` soundtrack, and shared top 10. The browser's
OpenGL 3 rasterizer draws it, or its path tracer (P). Light and shadows are theirs, so the shading differs a little from
the web page's. No video export.

| Key | |
|---|---|
| Left / Right, A / D | carve |
| Down, S | brake |
| Space | hold, let go to jump |
| Up / Down, Q / E | flip and spin in the air |
| F | throw a snowball |
| Shift, B | boost, with a present |
| R, N, M, C, T | restart, another hill, one fall and you're out, camera, music on/off |
| Enter, I | your three letters |
| Esc | the demo; there: quit |
| Tab, P | the browser's panels, the path tracer |

## The shared top 10

A run that makes the table is sent with its keys, your three letters and a fingerprint of all its states. The server plays
it again and takes it only if every bit is the same. So **do not change** anything in `core/`, the policy or the rules:
`core/` is the web game's own source, which is the original CUDA code compiled as C++, with its own compiler options
(`../../CMakeLists.txt`). It runs on the CPU in CUDA builds too, because a GPU rounds differently in the last bits.

`microduck_ski_check` (CTest: `microduck_ski_replay`) plays known runs and compares.

- `--offline`, or "Shared Top 10" off: no shared table.
- `MICRODUCK_SKI_BOARD=http://localhost:8125/`: another table, for tests. Never test with the real one.
- `MICRODUCK_SKI_STORE=FILE`: this computer's own table, otherwise `~/.local/share/bullet4/microduck_ski_top10.json`.
- "Computer Plays": a pilot skis. Its runs are never sent to the shared table.

## Files

| | |
|---|---|
| `core/` | the simulation, unchanged from the web game |
| `ski_sim` | C++ interface to it, the rules, one run, the replay text, the pilot |
| `ski_scene` | everything you see on the hill, and the camera |
| `ski_page`, `ski_board`, `ski_sound`, `ski_game` | the display and tables, the shared table, `"Whoops, Snow!"` synth, the game itself |
| `data/` | the policy, the first table, the shared table's address |

## Licence of the meshes

The robot's meshes are from Pollen Robotics, **CC BY-NC-SA 4.0**: name them, no commercial use
([LICENSE-MODELS.md](data/LICENSE-MODELS.md)). They are not in this repository. The sample reads `models.json` and
`models.bin` from a `metamorphysics_web` folder next to this one, or downloads them once to `~/.cache/bullet4_assets`.
