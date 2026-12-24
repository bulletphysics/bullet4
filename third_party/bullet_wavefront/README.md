# Bullet Wavefront loader

This directory contains the geometry reader adapted from
[Bullet's Wavefront tiny_obj_loader](https://github.com/bulletphysics/bullet3/tree/9bfca83a8f730ddf2193cd58a78b44ea40cb12bf/examples/ThirdPartyLibs/Wavefront).
That commit was the last change to these files in the source checkout at
`467fadcfb6fad4b160d0c64a5fcfe9387a59c720`. The original copyright and
license notice is reproduced at the top of [LICENSE.txt](LICENSE.txt),
followed by the full BSD 2-Clause terms.

The Metamorphysics adaptation reads an input stream directly, validates
positions and face indices, and emits the original positions and a single
zero-based triangle index array. Triangles retain their winding. Larger
polygons use a fan from the first vertex, suitable for convex faces.
Negative indices count back from the vertices defined so far. Two-index
faces are treated as loose edges and emit no triangles. The reader
ignores group names, normals, UVs and materials and opens no other files.
In particular, UV seams never duplicate simulation nodes.

Both Python engines build this source independently of the optional TDS
viewer and its separate copy of tinyobjloader.
