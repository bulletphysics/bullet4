# The Microduck 3D model

The duck in `models.bin` (described by `models.json`: `duck` and `duck_shadow`) is made from the visual meshes of the Microduck robot
by **Pollen Robotics**: `src/mjlab_microduck/robot/microduck/assets/*.stl` in https://github.com/pollen-robotics/microduck_rl.

It is licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)**:
https://creativecommons.org/licenses/by-nc-sa/4.0/ (legal code: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode), as the
originals (see that repository's LICENSE-MODELS.md).

**Modified:** the meshes were decimated (edge collapse, then vertices of a 1.6 mm grid merged, 5 mm for the shadow), merged into one
mesh, their normals recomputed, converted to another file format; skis and a Santa hat were added.

Copyright Pollen Robotics.
