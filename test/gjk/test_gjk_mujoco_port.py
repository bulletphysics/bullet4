# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo Warp's gjk against its CUDA C++ port (src/Metamorphysics/NarrowphaseCollision/gjk/MMP_GjkMujoco.h).

The scenarios come from the C++ test scaffold through libmmp_gjk_bridge.so (gjk_scenarios.h makeScenarios(1, 400,
1024)). The ORIGINAL mujoco_warp gjk (collision_gjk.py) runs in a Warp kernel on the GPU on exactly the same float
inputs, set up as MuJoCo Warp's collision driver sets up two mesh geoms (collision_convex.py eval_ccd_write_contact
and gjk_phase): geoms of type MESH holding the scenario's points (graphadr -1: the exhaustive support search),
geom_xmat = math.quat_to_mat(quaternion), the origin moved to geom1's position, x1_0 and x2_0 the means of the geoms'
points (as the port: MuJoCo passes the geom positions, its mesh frames being inside the hulls, and MMP's need not), the
model's default ccd_tolerance and ccd_iterations, is_discrete as gjk_phase computes it, cutoff FLOAT_MAX. The port
runs through the bridge (mmp_gjk_run, method 1) on the CPU and on the GPU.

Two comparisons:
    exact   the port on the CPU against the original compiled without floating-point contraction (Warp's module
            option fuse_fp=False): the same float operations in the same order, so everything must be bitwise equal:
            distance, witness points, status and iterations.
    noise   the port on the GPU (nvcc, which contracts a * b + c to fma) against the original as MuJoCo Warp compiles
            it (fuse_fp=True, also contracting, but not always the same products): float noise only. The distances
            must agree to 1e-5 m; where both are apart, so must the witness points (to 1e-5 m plus a few ulps of
            their coordinates) unless the closest points are not unique (both pairs then as far apart as the
            distance); an overlap may read as a separation only within float noise of touching (under 1e-4 m); and
            a cycle cut off by the iteration limit may read as converged when the distances agree.

gjk does not report its iterations, so they are counted without changing it, from its results after 0, 1, 2, ...
passes of its loop (gjk with gjk_iterations = k): the loop's own stopping tests replayed on them give the number of
support points it computed (a pass ended by the Frank-Wolfe test computes one but may change no result), and whether
it ran out of iterations (a 36th pass would still have run).

    python test_gjk_mujoco_port.py --bridge build/libmmp_gjk_bridge.so [--verbose]

Exits nonzero on any disagreement beyond those.
"""
import argparse
import ctypes
import sys

import mujoco
import warp as wp

from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_gjk import FLOAT_MAX
from mujoco_warp._src.collision_gjk import MINVAL
from mujoco_warp._src.collision_gjk import GJKResult
from mujoco_warp._src.collision_gjk import _discrete_geoms
from mujoco_warp._src.collision_gjk import gjk
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.types import GeomType

# MuJoCo's default model options (mjOption), which MuJoCo Warp's put_model copies into Model.opt.
DEFAULT_OPT = mujoco.MjModel.from_xml_string("<mujoco/>").opt
CCD_TOLERANCE = float(DEFAULT_OPT.ccd_tolerance)
CCD_ITERATIONS = int(DEFAULT_OPT.ccd_iterations)
REPLAYS = CCD_ITERATIONS + 2  # gjk_iterations 0 .. CCD_ITERATIONS + 1
MESH = int(GeomType.MESH)

# MMP_GjkCommon.h Status
SEPARATED, OVERLAP, MAX_ITERATIONS, NOT_IMPLEMENTED = 0, 1, 2, 3
STATUS_NAMES = {SEPARATED: "separated", OVERLAP: "overlap", MAX_ITERATIONS: "max_iterations", NOT_IMPLEMENTED: "n/a"}

DISTANCE_TOLERANCE = 1e-5  # m
POINT_TOLERANCE = 1e-5  # m, plus POINT_ULPS float ulps of the coordinates: the world points are moved back by geom1's
POINT_ULPS = 4  # position, up to 1 km away in the scenarios, where 1 ulp is 6e-5 m
TOUCHING = 1e-4  # m: an overlap may read as a separation below this (float32 cannot tell the two apart there)
FLOAT32_EPSILON = 2. ** -23


@wp.kernel(module="unique", enable_backward=False)
def to_vec3(points4: wp.array[wp.vec4], points3: wp.array[wp.vec3]):
    i = wp.tid()
    p = points4[i]
    points3[i] = wp.vec3(p[0], p[1], p[2])


@wp.func
def mesh_geom(points: wp.array[wp.vec3], vertadr: int, vertnum: int, pos: wp.vec3, quat: wp.quat) -> Geom:
    # a MESH geom as collision_core.py geom_collision_pair_from_types sets it up (and collision_gjk_test.py's
    # _geom_dist), with graphadr -1 so that support() searches all the vertices
    geom = Geom()
    geom.pos = pos
    geom.rot = quat_to_mat(quat)  # geom_xmat (smooth.py _geom_local_to_global)
    geom.margin = 0.0
    geom.vertadr = vertadr
    geom.vertnum = vertnum
    geom.vert = points
    geom.graphadr = -1
    geom.mesh_polyadr = -1
    geom.index = -1
    return geom


@wp.func
def center(geom: Geom) -> wp.vec3:
    # the mean of the geom's points, placed as the geom: the port's start points (MMP_GjkMujoco.h center)
    c = wp.vec3(0.0)
    for k in range(geom.vertnum):
        c = c + geom.vert[geom.vertadr + k]
    n = float(geom.vertnum)
    return geom.rot @ wp.vec3(c[0] / n, c[1] / n, c[2] / n) + geom.pos


def make_original_kernel(fuse_fp):
    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": fuse_fp},
               name=f"original_gjk_fuse_fp_{int(fuse_fp)}")
    def original_gjk(points: wp.array[wp.vec3], shapes: wp.array2d[int], poses: wp.array2d[float], tolerance: float,
                     cutoff: float, results: wp.array2d[GJKResult], origins: wp.array[wp.vec3]):
        i, gjk_iterations = wp.tid()
        # poses: position (3) and quaternion (x, y, z, w) of a, then of b; MuJoCo's quaternions are (w, x, y, z)
        pos1 = wp.vec3(poses[i, 0], poses[i, 1], poses[i, 2])
        quat1 = wp.quat(poses[i, 6], poses[i, 3], poses[i, 4], poses[i, 5])
        pos2 = wp.vec3(poses[i, 7], poses[i, 8], poses[i, 9])
        quat2 = wp.quat(poses[i, 13], poses[i, 10], poses[i, 11], poses[i, 12])
        geom1 = mesh_geom(points, shapes[i, 0], shapes[i, 1], pos1, quat1)
        geom2 = mesh_geom(points, shapes[i, 2], shapes[i, 3], pos2, quat2)

        # collision_convex.py eval_ccd_write_contact:
        # Shift origin to geom1 position for translation invariance with numerical precision.
        origin = geom1.pos
        geom1.pos = wp.vec3(0.0)
        geom2.pos = geom2.pos - origin

        # gjk_phase(tolerance, cutoff, gjk_iterations, geom1, geom2, MESH, MESH, geom1.pos, geom2.pos), its gjk call
        is_discrete = _discrete_geoms(MESH, MESH) and (geom1.margin == 0.0 and geom2.margin == 0.0)
        # (x1_0, x2_0: the geoms' centers, as the port: its frames need not lie inside the hulls)
        results[i, gjk_iterations] = gjk(tolerance, gjk_iterations, geom1, geom2, center(geom1), center(geom2), MESH,
                                         MESH, cutoff, is_discrete)
        origins[i] = origin

    return original_gjk


@wp.func
def same_float(a: float, b: float) -> bool:
    return a == b or (wp.isnan(a) and wp.isnan(b))


@wp.func
def same_vec3(a: wp.vec3, b: wp.vec3) -> bool:
    return same_float(a[0], b[0]) and same_float(a[1], b[1]) and same_float(a[2], b[2])


@wp.func
def same_result(a: GJKResult, b: GJKResult) -> bool:
    same = a.separated == b.separated and same_float(a.dist, b.dist) and a.dim == b.dim
    same = same and same_vec3(a.x1, b.x1) and same_vec3(a.x2, b.x2) and a.index1 == b.index1 and a.index2 == b.index2
    for r in range(4):
        same = same and same_vec3(a.simplex[r], b.simplex[r])
        same = same and same_vec3(a.simplex1[r], b.simplex1[r]) and same_vec3(a.simplex2[r], b.simplex2[r])
        same = same and a.simplex_index1[r] == b.simplex_index1[r] and a.simplex_index2[r] == b.simplex_index2[r]
    return same


SUMMARY = 12  # dist, x1 (3), x2 (3), separated, dim, iterations, exhausted, consistent


@wp.kernel(module="unique", enable_backward=False)
def summarize(results: wp.array2d[GJKResult], origins: wp.array[wp.vec3], ccd_iterations: int, min_norm: float,
              out: wp.array2d[float]):
    i = wp.tid()
    full = results[i, ccd_iterations]

    # gjk's loop replayed on its results after 0, 1, 2, ... passes: dist is xnorm (but for a tetrahedron, which ends
    # the loop), and a pass ended by the Frank-Wolfe test leaves x1, x2, dist and dim as they were
    iterations = int(0)
    xnorm = results[i, 0].dist
    xnorm_prev = float(0.0)
    for p in range(1, ccd_iterations + 2):
        if xnorm < min_norm or wp.abs(xnorm_prev - xnorm) < MINVAL:
            break
        iterations = p  # (the pass computes a support point)
        before = results[i, p - 1]
        after = results[i, p]
        if after.dim == before.dim and same_float(after.dist, before.dist) and same_vec3(after.x1, before.x1) \
                and same_vec3(after.x2, before.x2):
            break  # the Frank-Wolfe stop (or no progress, which the next pass's first test stops)
        if after.dim == 4 or after.dim == 0:
            break  # a tetrahedron holding the origin (or "SHOULD NOT OCCUR")
        xnorm_prev = xnorm
        xnorm = after.dist
    exhausted = iterations > ccd_iterations
    iterations = wp.min(iterations, ccd_iterations)
    # (and no pass after those changed anything)
    consistent = bool(True)
    for k in range(iterations, ccd_iterations):
        consistent = consistent and same_result(results[i, k], full)

    # the witness points moved back (eval_ccd_write_contact adds origin to the contact)
    x1 = full.x1 + origins[i]
    x2 = full.x2 + origins[i]
    out[i, 0] = full.dist
    out[i, 1] = x1[0]
    out[i, 2] = x1[1]
    out[i, 3] = x1[2]
    out[i, 4] = x2[0]
    out[i, 5] = x2[1]
    out[i, 6] = x2[2]
    out[i, 7] = wp.where(full.separated, 1.0, 0.0)
    out[i, 8] = float(full.dim)
    out[i, 9] = float(iterations)
    out[i, 10] = wp.where(exhausted, 1.0, 0.0)
    out[i, 11] = wp.where(consistent, 1.0, 0.0)


def rows(array, width):
    flat = array.flatten().list() if array.ndim > 1 else array.list()
    return [flat[i:i + width] for i in range(0, len(flat), width)]


def load_scenarios(bridge):
    bridge.mmp_gjk_scenarios.restype = ctypes.c_int
    bridge.mmp_gjk_scenarios.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_int)] + [ctypes.c_void_p] * 5
    num_points = ctypes.c_int(0)
    n = bridge.mmp_gjk_scenarios(1, 400, 1024, ctypes.byref(num_points), None, None, None, None, None)
    points = wp.zeros(num_points.value, dtype=wp.vec4, device="cpu")
    shapes = wp.zeros((n, 4), dtype=wp.int32, device="cpu")
    poses = wp.zeros((n, 14), dtype=wp.float32, device="cpu")
    reference = wp.zeros((n, 4), dtype=wp.float64, device="cpu")
    categories = ctypes.create_string_buffer(32 * n)
    bridge.mmp_gjk_scenarios(1, 400, 1024, ctypes.byref(num_points), points.ptr, shapes.ptr, poses.ptr, reference.ptr,
                             categories)
    names = [categories.raw[32 * i:32 * i + 32].split(b"\0")[0].decode() for i in range(n)]
    return n, points, shapes, poses, rows(reference, 4), names


def run_original(fuse_fp, n, points4, shapes, poses):
    """MuJoCo Warp's gjk on the GPU, as MMP_gjk::Result fields (dicts)."""
    device = wp.get_cuda_device()
    points4 = points4.to(device)
    points = wp.empty(points4.shape[0], dtype=wp.vec3, device=device)
    wp.launch(to_vec3, dim=points4.shape[0], inputs=[points4, points], device=device)
    results = wp.zeros((n, REPLAYS), dtype=GJKResult, device=device)
    origins = wp.zeros(n, dtype=wp.vec3, device=device)
    wp.launch(make_original_kernel(fuse_fp), dim=(n, REPLAYS),
              inputs=[points, shapes.to(device), poses.to(device), CCD_TOLERANCE, FLOAT_MAX], outputs=[results, origins],
              device=device)
    out = wp.zeros((n, SUMMARY), dtype=wp.float32, device=device)
    # (gjk's min_norm for discrete geoms)
    wp.launch(summarize, dim=n, inputs=[results, origins, CCD_ITERATIONS, MINVAL], outputs=[out], device=device)
    original = []
    for r in rows(out.to("cpu"), SUMMARY):
        separated, exhausted = r[7] != 0., r[10] != 0.
        # as the port maps gjk's result to MMP_gjk::Result (MMP_GjkMujoco.h distance)
        status = OVERLAP if not separated else (MAX_ITERATIONS if exhausted else SEPARATED)
        original.append({"distance": r[0] if separated else 0., "dist": r[0], "a": r[1:4], "b": r[4:7], "dim": int(r[8]),
                         "iterations": int(r[9]), "status": status, "consistent": r[11] != 0.})
    return original


def run_port(bridge, gpu, n, points, shapes, poses):
    bridge.mmp_gjk_run.restype = ctypes.c_int
    bridge.mmp_gjk_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
    out = wp.zeros(12 * n, dtype=wp.float32, device="cpu")
    bridge.mmp_gjk_run(1, 1 if gpu else 0, n, points.ptr, shapes.ptr, poses.ptr, out.ptr)
    return [{"distance": r[0], "a": r[1:4], "b": r[4:7], "normal": r[7:10], "iterations": int(r[10]),
             "status": int(r[11])} for r in rows(out, 12)]


def point_difference(p, q):
    return max(abs(x - y) for x, y in zip(p, q))


def point_tolerance(p):
    return POINT_TOLERANCE + POINT_ULPS * FLOAT32_EPSILON * max(abs(x) for x in p)


def separation(result):
    return sum((b - a) ** 2 for a, b in zip(result["a"], result["b"])) ** .5


def judge_exact(p, o):
    reasons = []
    if p["distance"] != o["distance"]:
        reasons.append(f"distance {abs(p['distance'] - o['distance']):.3g} m apart")
    if p["a"] != o["a"] or p["b"] != o["b"]:
        reasons.append("witness points {:.3g} m apart".format(max(point_difference(p["a"], o["a"]),
                                                                    point_difference(p["b"], o["b"]))))
    if p["status"] != o["status"]:
        reasons.append(f"status {STATUS_NAMES[p['status']]} vs {STATUS_NAMES[o['status']]}")
    if p["iterations"] != o["iterations"]:
        reasons.append(f"iterations {p['iterations']} vs {o['iterations']}")
    return reasons


def judge_noise(p, o):
    reasons = []
    apart = {SEPARATED, MAX_ITERATIONS}
    if p["status"] in apart and o["status"] in apart:
        if abs(p["distance"] - o["distance"]) > DISTANCE_TOLERANCE:
            reasons.append(f"distance {abs(p['distance'] - o['distance']):.3g} m apart")
        dp = max(point_difference(p["a"], o["a"]), point_difference(p["b"], o["b"]))
        if dp > max(point_tolerance(o["a"]), point_tolerance(o["b"])):
            # closest points that are not unique: each pair must still be as far apart as the distance
            for name, r in (("port", p), ("original", o)):
                if abs(separation(r) - r["distance"]) > DISTANCE_TOLERANCE + point_tolerance(r["a"]):
                    reasons.append(f"witness points {dp:.3g} m apart, the {name}'s not at its distance")
    elif p["status"] != o["status"]:
        # one says overlap: only within float noise of touching
        distance = max(p["distance"], o["dist"] if o["status"] == OVERLAP else o["distance"])
        if distance > TOUCHING:
            reasons.append(f"status {STATUS_NAMES[p['status']]} vs {STATUS_NAMES[o['status']]} {distance:.3g} m apart")
    return reasons


def compare(label, port, original, judge, names, reference, verbose):
    def describe(i):
        p, o, r = port[i], original[i], reference[i]
        return (f"#{i} {names[i]}: reference {r[0]:.9g}{' (overlap)' if r[1] else ''}; original "
                f"{STATUS_NAMES[o['status']]} dist {o['dist']:.9g} dim {o['dim']} iterations {o['iterations']}; port "
                f"{STATUS_NAMES[p['status']]} distance {p['distance']:.9g} iterations {p['iterations']}")

    print(label)
    worst = {}
    failures = []
    status_differ = iterations_differ = 0
    for i, (p, o) in enumerate(zip(port, original)):
        both_apart = p["status"] != OVERLAP and o["status"] != OVERLAP
        measures = {"distance": abs(p["distance"] - o["distance"]),
                    "witness points (both apart)" if both_apart else "witness points (overlap)":
                        max(point_difference(p["a"], o["a"]), point_difference(p["b"], o["b"]))}
        for key, value in measures.items():
            if value > worst.get(key, (-1., None))[0]:
                worst[key] = (value, i)
        status_differ += p["status"] != o["status"]
        iterations_differ += p["iterations"] != o["iterations"]
        reasons = ["not implemented"] if p["status"] == NOT_IMPLEMENTED else judge(p, o)
        if not o["consistent"]:
            reasons.append("the original's iteration count is inconsistent")
        if reasons:
            failures.append((i, ", ".join(reasons)))
    for key in ("distance", "witness points (both apart)", "witness points (overlap)"):
        if key in worst:
            value, i = worst[key]
            print(f"  max {key} difference {value:.3g} m" + (f"  ({describe(i)})" if value > 0. else ""))
    print(f"  status differs in {status_differ} of {len(port)}, iterations in {iterations_differ}")
    print(f"  disagreeing beyond {'none' if judge is judge_exact else 'float noise'}: {len(failures)}")
    for i, why in failures if verbose else failures[:10]:
        print(f"    {why}: {describe(i)}")
    if not verbose and len(failures) > 10:
        print(f"    ... ({len(failures) - 10} more: --verbose)")
    if verbose and judge is not judge_exact:
        for i, (p, o) in enumerate(zip(port, original)):
            if p["status"] != o["status"] or p["iterations"] != o["iterations"]:
                print(f"    (differs) {describe(i)}")
    return not failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bridge", required=True, help="path to libmmp_gjk_bridge.so")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    bridge = ctypes.CDLL(args.bridge)
    n, points, shapes, poses, reference, names = load_scenarios(bridge)
    print(f"{n} scenarios; MuJoCo Warp's gjk with ccd_tolerance {CCD_TOLERANCE:g}, ccd_iterations {CCD_ITERATIONS}, "
          f"cutoff {FLOAT_MAX:g}\n")

    ok = True
    for fuse_fp, gpu, judge in ((False, False, judge_exact), (True, True, judge_noise)):
        original = run_original(fuse_fp, n, points, shapes, poses)
        port = run_port(bridge, gpu, n, points, shapes, poses)
        statuses = [STATUS_NAMES[o["status"]] for o in original]
        label = (f"port on the {'GPU' if gpu else 'CPU'} vs the original on the GPU "
                 f"{'as MuJoCo Warp compiles it (fuse_fp=True)' if fuse_fp else 'without contraction (fuse_fp=False)'}"
                 f"\n  the original: " + ", ".join(f"{statuses.count(s)} {s}" for s in sorted(set(statuses)))
                 + f"; iterations mean {sum(o['iterations'] for o in original) / n:.2f}, "
                 f"max {max(o['iterations'] for o in original)}")
        ok &= compare(label, port, original, judge, names, reference, args.verbose)
        print()
    print("passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
