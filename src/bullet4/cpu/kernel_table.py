# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writes KERNELS.md beside this file: every kernel of src/Metamorphysics and of the Python module, whether it runs on
CUDA, on the CPU backend or both, how the CPU backend runs it, and whether it has run there.

    python src/Metamorphysics/cpu/kernel_table.py

Reads kernels_ran_on_cpu.txt (collect_kernels.py, run with a CPU build on PYTHONPATH) and render_boxes_gpu_kernels.txt (the
kernels headless render_boxes.py launches on a GPU, from nsys).
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
SOURCES = [os.path.join(ROOT, 'src', 'Metamorphysics'), os.path.join(ROOT, 'examples', 'Metamorphysics', 'python')]

#	Files the CPU backend does not build, and why.
CUDA_ONLY_FILES = {
    'examples/Metamorphysics/python/MMP_NeuralClockCUDA.cu': 'tensor cores (WMMA, half/bfloat16/tf32)',
}
#	What the CPU backend runs instead of kernels that are not ours: host code in cpu/include.
CPU_ONLY = [
    ('cub::DeviceRadixSort::SortPairs / SortKeys', 'cpu/include/cub/mmp_cpu_cub.cuh',
     "a stable sort on the host, instead of CUB's onesweep radix sort kernels "
     '(DeviceRadixSortHistogramKernel, DeviceRadixSortExclusiveSumKernel, DeviceRadixSortOnesweepKernel)'),
    ('cub::DeviceScan::InclusiveSum / ExclusiveSum', 'cpu/include/cub/mmp_cpu_cub.cuh', "a prefix sum on the host, instead of CUB's scan kernels"),
    ('cub::BlockRadixSort', 'cpu/include/cub/mmp_cpu_cub.cuh', 'inside a kernel: the block\'s keys gathered, sorted by one thread, scattered back (between barriers)'),
    ('cub::BlockReduce', 'cpu/include/cub/mmp_cpu_cub.cuh', 'inside a kernel: the block\'s values summed by one thread (between barriers)'),
]

FEATURES = {
    'shared': r'__shared__|MMP_DYNAMIC_SHARED',
    'barrier': r'__syncthreads|GROUP_LDS_BARRIER|\bbarrier\s*\(|\.sync\(\)|cub::Block',
    'warp': r'__shfl|__ballot|__any_sync|__all_sync|__activemask|__syncwarp|__match_|cooperative_groups|tiled_partition',
    'atomic': r'\batomic[A-Z]\w*\s*\(|\batomic_\w+\s*\(|\batom_\w+\s*\(|MMP_AtomicInc|MMP_AtomicAdd|atomic_ref',
    'spin': r'atomic_ref',  # (waits for a flag another thread sets: see the notes)
    'wmma': r'wmma::',
}


def strip_comments(text):
    text = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), text, flags=re.S)
    return re.sub(r'//[^\n]*', '', text)


def match(text, i, open_, close):
    depth = 0
    while True:
        if text[i] == open_:
            depth += 1
        elif text[i] == close:
            depth -= 1
            if depth == 0:
                return i
        i += 1


def functions(text):
    """(kind, name, line, body) of every kernel and device function defined with a body."""
    for m in re.finditer(r'(__global__|__device__|MMP_CUDA_DEV|MMP_CUDA_HD)', text):
        i, name = m.end(), None
        while i < len(text):
            lb = re.compile(r'\s*__launch_bounds__\s*\(').match(text, i)
            if lb:
                i = match(text, lb.end() - 1, '(', ')') + 1
                continue
            if text[i] in '(;{=}':
                break
            ident = re.compile(r'[A-Za-z_]\w*').match(text, i)
            if ident:
                name, i = ident.group(0), ident.end()
            else:
                i += 1
        if i >= len(text) or text[i] != '(' or not name:
            continue
        j = match(text, i, '(', ')') + 1
        while j < len(text) and text[j] in ' \t\n\r':
            j += 1
        while text.startswith('const', j):
            j += 5
            while text[j] in ' \t\n\r':
                j += 1
        if j >= len(text) or text[j] != '{':
            continue
        end = match(text, j, '{', '}')
        yield ('kernel' if m.group(1) == '__global__' else 'helper'), name, text.count('\n', 0, m.start()) + 1, text[j:end + 1]


def inventory():
    files = []
    for base in SOURCES:
        for dp, dirs, fs in os.walk(base):
            rel = os.path.relpath(dp, ROOT)
            if rel.startswith('examples') and dp != base:
                continue  # (the module's own sources only, not the example scripts' folders)
            if '/build' in dp or os.path.abspath(dp).startswith(HERE):
                continue
            files += [os.path.join(dp, f) for f in fs if f.endswith(('.cu', '.cuh', '.h'))]
    kernels, helpers = [], {}
    for path in sorted(files):
        text = strip_comments(open(path, errors='replace').read())
        for kind, name, line, body in functions(text):
            feats = {k for k, rx in FEATURES.items() if re.search(rx, body)}
            if kind == 'kernel':
                kernels.append(dict(name=name, file=os.path.relpath(path, ROOT), line=line, own=feats, body=body))
            else:
                #	(a .cu's helpers are its own; a header's are anyone's)
                scope = '' if path.endswith(('.h', '.cuh')) else os.path.relpath(path, ROOT)
                h = helpers.setdefault((scope, name), dict(feats=set(), body=''))
                h['feats'] |= feats
                h['body'] += body

    def visible(scope, file):
        return scope == '' or scope == file
    changed = True
    while changed:  # helpers' features through the helpers they call
        changed = False
        for (scope, name), h in helpers.items():
            for (other_scope, other), o in helpers.items():
                if other != name and visible(other_scope, scope or other_scope) and not o['feats'] <= h['feats'] and \
                        re.search(r'\b%s\s*[<(]' % re.escape(other), h['body']):
                    h['feats'] |= o['feats']
                    changed = True
    for k in kernels:
        feats = set(k.pop('own'))
        for (scope, name), h in helpers.items():
            if h['feats'] and visible(scope, k['file']) and re.search(r'\b%s\s*[<(]' % re.escape(name), k['body']):
                feats |= h['feats']
        del k['body']
        k['features'] = feats
    return kernels


def launch_modes():
    """kernel name -> 'coop' / 'loop', from how the sources launch it (MMP_LAUNCH_COOP or MMP_LAUNCH)."""
    modes = {}
    for base in SOURCES:
        for dp, _, fs in os.walk(base):
            if '/build' in dp or os.path.abspath(dp).startswith(HERE):
                continue
            for f in fs:
                if not f.endswith(('.cu', '.cuh', '.cpp', '.h')):
                    continue
                path = os.path.join(dp, f)
                for m in re.finditer(r'MMP_LAUNCH(_COOP)?\(\(?([A-Za-z_]\w*)', open(path, errors='replace').read()):
                    key = (os.path.relpath(path, ROOT), m.group(2))
                    modes.setdefault(key, set()).add('coop' if m.group(1) else 'loop')
    return modes


def read_list(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        return []
    return [line.rstrip('\n').split('\t') for line in open(path) if line.strip() and not line.startswith('#')]


def base_name(spelling):
    return re.sub(r'<.*', '', spelling.strip('()')).split('::')[-1]


def ran_on_cpu():
    """(file, kernel name) -> configurations, from kernels_ran_on_cpu.txt; the launch's spelling matched to a kernel
    (a variable named for it: findCompoundPairsKernel -> findCompoundPairsKernelImpl)."""
    out = {}
    for row in read_list('kernels_ran_on_cpu.txt'):
        if len(row) < 3:
            continue
        out[(os.path.join('src', 'Metamorphysics', row[0]) if not row[0].startswith('MMP_') else
             os.path.join('examples', 'Metamorphysics', 'python', row[0]), base_name(row[1]))] = row[2]
    return out


def main():
    kernels = inventory()
    modes = launch_modes()
    ran = ran_on_cpu()
    gpu_rows = read_list('render_boxes_gpu_kernels.txt')
    on_gpu_path = {row[0] for row in gpu_rows}
    on_gpu_file = {row[0]: row[1] for row in gpu_rows if len(row) > 1}  # (for a name two files define)
    #	which kernel each launch that ran is: the one of its name (or the name less a suffix, for a variable named
    #	for the kernel - findCompoundPairsKernel); of a name two files define, the one in the launching file
    ran_by_kernel = {}
    for (f, name), c in ran.items():
        candidates = [k for k in kernels if k['name'] == name or k['name'] in (name + 'Impl', name + 'Kernel', name + 'KernelImpl')]
        if len(candidates) > 1:
            candidates = [k for k in candidates if k['file'] == f]
        for k in candidates:
            ran_by_kernel[(k['file'], k['line'])] = c
    rows, counts = [], {'both': 0, 'CUDA only': 0}
    ran_count = path_count = path_ran = 0
    for k in sorted(kernels, key=lambda k: (k['file'], k['line'])):
        cuda_only = CUDA_ONLY_FILES.get(k['file'])
        status = 'CUDA only' if cuda_only else 'both'
        counts[status] += 1
        coop = bool({'shared', 'barrier', 'warp'} & k['features'])
        mode = '-' if cuda_only else ('fibers (coop)' if coop else 'loop')
        configs = ran_by_kernel.get((k['file'], k['line']))
        notes = []
        if cuda_only:
            notes.append(cuda_only)
        if k['name'] == 'computePairsKernelLocalSharedMemoryImpl':
            notes.append('the CPU backend\'s SAP uses computePairsKernelOriginalImpl instead (no block barriers)')
        if 'spin' in k['features']:
            notes.append('spin-waits for a flag another thread sets: a block\'s threads take turns on the CPU, so this '
                         'can wait forever there')
        on_path = k['name'] in on_gpu_path and on_gpu_file.get(k['name'], os.path.basename(k['file'])) == os.path.basename(k['file'])
        path_count += on_path
        if configs:
            ran_count += 1
            path_ran += on_path
        uses = ', '.join(sorted(k['features'] - {'spin'})) or ''
        rows.append(f"| `{k['name']}` | {os.path.basename(k['file'])}:{k['line']} | {status} | {mode} | {uses} | "
                    f"{'yes' if on_path else ''} | {'yes' if configs else ''} | {'; '.join(notes)} |")
    library = sorted(n for n in on_gpu_path if not any(k['name'] == n for k in kernels))
    with open(os.path.join(HERE, 'KERNELS.md'), 'w') as f:
        f.write('# Metamorphysics kernels: CUDA, CPU or both\n\n')
        f.write('Generated by `python src/Metamorphysics/cpu/kernel_table.py`; do not edit by hand.\n\n')
        f.write(f"{len(kernels)} kernels. **{counts['both']} build and run on both CUDA and the CPU backend** from the same "
                f"source; {counts['CUDA only']} are CUDA only. On the CPU, {ran_count} of them have run "
                f"(collect_kernels.py: render_boxes.py's scene in several configurations, and the mouse picker), "
                f"including {path_ran} of the {path_count} kernels headless render_boxes.py launches on a GPU.\n\n")
        f.write('Columns: **CPU launch** - *loop*: a block\'s threads run one after another; *fibers (coop)*: the '
                'kernel waits for other threads of its block (barriers, shared memory, warp collectives), so they run '
                'as fibers that switch where CUDA synchronizes (see README.md). **Uses** - what decides that. '
                '**render_boxes GPU** - launched by headless render_boxes.py on a GPU (nsys). **Ran on CPU** - ran '
                'in kernels_ran_on_cpu.txt.\n\n')
        f.write('## CPU only\n\nHost code the CPU backend runs instead of kernels: CUB (a CUDA '
                'library, not our kernels), whose callers are unchanged.\n\n| What | CPU backend | What runs |\n|---|---|---|\n')
        for call, where, what in CPU_ONLY:
            f.write(f'| `{call}` | {where} | {what} |\n')
        if library:
            f.write('\nOf these, headless render_boxes.py runs CUB\'s ' + ', '.join(f'`{n}`' for n in library) +
                    ' on a GPU (the determinism sort).\n')
        f.write('\n## Every kernel\n\n| Kernel | File | Runs on | CPU launch | Uses | render_boxes GPU | Ran on CPU | Notes |\n'
                '|---|---|---|---|---|---|---|---|\n')
        f.write('\n'.join(rows) + '\n')
    print(f"{len(kernels)} kernels: {counts['both']} both, {counts['CUDA only']} CUDA only; {ran_count} ran on the CPU "
          f"({path_ran} of {path_count} on render_boxes' GPU path); wrote {os.path.join(HERE, 'KERNELS.md')}")


if __name__ == '__main__':
    main()
