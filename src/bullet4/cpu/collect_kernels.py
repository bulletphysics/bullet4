# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs render_boxes.py's Box-Box scene on the CPU backend in several configurations, and the mouse picker's calls
(raycast, a point-to-point constraint dragged, released); writes the kernels that ran (cpu_kernel_profile) to
kernels_ran_on_cpu.txt beside this file, which kernel_table.py reads.

    PYTHONPATH=<build>:examples/Metamorphysics/python python src/Metamorphysics/cpu/collect_kernels.py

(the scenes run on the CPU engine: render_boxes.py --cpu, World(device="cpu"); <build> is a CUDA build, which has the
CPU engine beside it, or a CPU-only one)
"""
import json, os, subprocess, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kernels_ran_on_cpu.txt')
configs = [
    ['6', '6', '6', '--batching', 'parallel'],
    ['6', '6', '6', '--batching', 'serial'],
    ['6', '6', '6', '--batching', 'legacy'],
    ['6', '6', '6', '--broadphase', 'lbvh'],
    ['6', '6', '6', '--broadphase', 'sap'],
    ['6', '6', '6', '--pgs-classic'],
    ['6', '6', '6', '--no-determinism-sort'],
    ['40', '40', '40'],  # (the default scene: counts large enough for the radix sort's full path)
    ['40', '40', '40', '--batching', 'parallel', 'MMP_COLOUR_CONTACTS=0'],  # the solver by cells and batches, as on a GPU
    #   the GPU's narrowphase kernels for hull pairs and its solver kernels, which the CPU backend's own paths replace
    #   by default (MMP_SatClipHullContactsCUDA.h's hullHullContactsCpu, cpu/MMP_CpuContactSolver.h)
    ['6', '6', '6', 'MMP_CPU_HULL_KERNELS=1', 'MMP_CPU_SOLVER_KERNELS=1'],
    ['40', '40', '40', 'MMP_CPU_HULL_KERNELS=1', 'MMP_CPU_SOLVER_KERNELS=1'],
]
runner = r'''
import sys, json
sys.argv = ['render_boxes.py'] + %r + ['--headless', '--cpu']
import numpy as np, render_boxes as rb
args = rb.parse_args()
world, n = rb.build_world(args)
rb.mmp.profile_start()
for _ in range(8):
    world.step(1 / 60)
if %r:
    pos = np.asarray(world.get_positions()).reshape(-1, 3)
    top = int(np.argmax(pos[1:, 1])) + 1
    hit = world.raycast([float(v) for v in pos[top] + [0, 20, 0]], [float(v) for v in pos[top] - [0, 20, 0]])
    uid = world.create_point2point_constraint(hit['body'], 0, world.body_point_to_local(hit['body'], list(hit['point'])),
                                              world.body_point_to_local(0, list(hit['point'])))
    world.set_constraint_pivot_b(uid, world.body_point_to_local(0, [float(v) for v in np.asarray(hit['point']) + [0, 5, 0]]))
    for _ in range(8):
        world.step(1 / 60)
    world.remove_constraint(uid)
    world.step(1 / 60)
print(json.dumps([k['file'].split('src/Metamorphysics/')[-1].split('examples/Metamorphysics/python/')[-1] + '\t' + k['name'] for k in world.engine.cpu_kernel_profile()]))
'''
seen = {}
for i, cfg in enumerate(configs + [['6', '6', '6']]):
    picking = i == len(configs)
    env = dict(os.environ)
    for item in [c for c in cfg if '=' in c and not c.startswith('-')]:  # (NAME=value: the environment)
        env[item.split('=')[0]] = item.split('=', 1)[1]
    cfg = [c for c in cfg if not ('=' in c and not c.startswith('-'))]
    label = 'picking' if picking else (' '.join(cfg[3:]) or 'x'.join(cfg[:3]))
    changed = {k: v for k, v in env.items() if os.environ.get(k) != v}
    if changed:
        label = ' '.join(f'{k}={v}' for k, v in changed.items()) + (' ' + label if cfg[3:] else '')
    out = subprocess.run([sys.executable, '-c', runner % (cfg, picking)], capture_output=True, text=True, env=env)
    if out.returncode:
        print('FAILED', label, out.stderr[-2000:]); continue
    names = json.loads(out.stdout.strip().splitlines()[-1])
    for name in names:
        seen.setdefault(name, []).append(label)
    print(f'{label:24s} {len(names)} kernels')
with open(OUT, 'w') as f:
    f.write('# Kernels that ran on the CPU backend (collect_kernels.py): file, kernel as launched, and the configurations of render_boxes.py\'s scene they ran in.\n')
    for name in sorted(seen):
        f.write(name + '\t' + ', '.join(seen[name]) + '\n')
print(len(seen), 'distinct kernels ran on the CPU; wrote', OUT)
