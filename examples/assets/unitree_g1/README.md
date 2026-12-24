# Unitree G1

`g1_29dof_with_hand_rev_1_0.urdf` is Unitree's G1 humanoid with 29 body joints and two Dex3 hands (Unitree
Robotics, BSD 3-Clause License, see LICENSE), as Newton's assets ship it (`newton.utils.download_asset("unitree_g1")`),
converted for Tiny Differentiable Simulator by its `data/unitree_g1/convert_g1_urdf.py` (branch `tiled`). It is
`robots.G1_URDF` of `robots.py` in Metamorphysics, found here by `robots.find_file`.

- The fixed joints are collapsed, as Newton's `example_robot_g1.py` does: their links' masses, inertias, visuals and
  collision shapes are merged into the parent link. 44 links and 43 hinges remain (29 body joints, 7 per hand).
- Collision shapes are boxes (the oriented bounding boxes of the original collision meshes, cylinders included) and
  spheres. The inertias are about the centre of mass, in the link frame.
- The visual meshes in `meshes/` are binary STL, decimated with Blender (the converter's `blender_decimate.py`) from
  629k triangles to 20k in all. They are only rendered, or used as convex hulls by links without collision shapes.
- The pelvis stands 0.793 m above the ground (`robots.g1`).
