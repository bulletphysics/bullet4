# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the NIST board's nuts and bolts for the C++ nist_nutbolt example: run once (needs an assembly-nist checkout,
github.com/suniique/assembly-nist, with its mjfit thread pieces cached or mjfit installed).

    python export_nist_nutbolt.py [--assemblenist DIR] [--out DIR]

For each nut task (N4, N8, N12, N16) it writes <out>/<task>.txt: the thread's dimensions (assembly_policy.sim.threads),
the bolt's and the nut's poses on the board (the manifest's, in nist_board_dat.py's world frame) and mjfit's convex
pieces - the bolt's in its fixture frame, the nut's in its part frame, each piece's vertices placed (mjfit's piece
pose applied) - as nist_board_dat.py builds them (24 wedges a turn, 0.1 mm between facing flanks).

Format (text, one item a line; lengths in metres, quaternions x y z w):
    task N8
    thread P crest root head tip minor z0 z1 flat
    fixture px py pz qx qy qz qw          (the bolt's frame in the world)
    goal px py pz qx qy qz qw             (the nut's frame in the world when screwed down)
    bolt <pieces>                         then per piece: "piece <n>" and n lines "x y z"
    nut <pieces>                          the same
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENE_TO_WORLD = np.array([0.192, 0.192, -0.0116])     # nist_board_dat.py's: the board's centre at the origin
NUTS = {'N4': ('nut_m4', 'bolt_m4'), 'N8': ('nut_m8', 'bolt_m8'), 'N12': ('nut_m12', 'bolt_m12'),
        'N16': ('nut', 'bolt_m_16')}


def quat_matrix(q):
    """Rotation matrix of a w x y z quaternion."""
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def placed(pieces):
    return [np.asarray(v, float) @ quat_matrix(q).T + np.asarray(p, float) for v, p, q in pieces]


def find_assemblenist(path):
    for d in (path, os.environ.get('ASSEMBLENIST_DIR'), HERE.parents[2] / 'assembly-nist',
              HERE.parents[3] / 'assembly-nist', Path.home() / 'dev' / 'assembly-nist'):
        if d and (Path(d) / 'assembly_policy').is_dir():
            sys.path.insert(0, str(d))
            return Path(d)
    raise SystemExit('needs an assembly-nist checkout: --assemblenist DIR or $ASSEMBLENIST_DIR')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--assemblenist')
    parser.add_argument('--out', default=str(HERE / 'data'))
    args = parser.parse_args()
    root = find_assemblenist(args.assemblenist)
    import json
    from assembly_policy.sim.gpu import convex
    from assembly_policy.sim.threads import THREADS
    scene = json.loads((root / 'assets' / 'meshes' / 'manifest.json').read_text())['scene']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def pose(prim):
        e = scene[prim]
        w, x, y, z = e['quat_wxyz']
        return list(np.asarray(e['pos'], float) + SCENE_TO_WORLD) + [x, y, z, w]

    for task, (nut_prim, bolt_prim) in NUTS.items():
        nut, bolt = (placed(x) for x in convex.thread_pieces(task))
        lines = [f'task {task}', 'thread ' + ' '.join(f'{v:.9g}' for v in THREADS[task]),
                 'fixture ' + ' '.join(f'{v:.9g}' for v in pose(bolt_prim)),
                 'goal ' + ' '.join(f'{v:.9g}' for v in pose(nut_prim))]
        for name, pieces in (('bolt', bolt), ('nut', nut)):
            lines.append(f'{name} {len(pieces)}')
            for v in pieces:
                lines.append(f'piece {len(v)}')
                lines += [f'{x:.9g} {y:.9g} {z:.9g}' for x, y, z in v]
        (out / f'{task}.txt').write_text('\n'.join(lines) + '\n')
        n_nut, n_bolt = sum(len(v) for v in nut), sum(len(v) for v in bolt)
        print(f'{task}: bolt {len(bolt)} pieces ({n_bolt} vertices), nut {len(nut)} pieces ({n_nut} vertices) '
              f'-> {out / (task + ".txt")}')


if __name__ == '__main__':
    main()
