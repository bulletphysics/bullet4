#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch the native TDS source pinned by this release. Does not install Python packages."""
import argparse
from pathlib import Path
import subprocess
import tempfile

URL = "https://github.com/bulletphysics/tiny-differentiable-simulator.git"
REVISION = "23963099a4cfab0a99e8d7121835d00d822e9b9c"


def revision(directory):
    root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=directory, text=True).strip()
    if Path(root).resolve() != directory.resolve():
        raise SystemExit(f"{directory} is not a Git checkout. Leaving it untouched.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def fetch(root, bake=False):
    target = root / "third_party" / "tiny-differentiable-simulator"
    if target.exists():
        found = revision(target)
        if found != REVISION:
            raise SystemExit(f"Found {found} at {target}, expected {REVISION}. Leaving it untouched.")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            checkout = Path(temp) / "tds"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            subprocess.run(["git", "remote", "add", "origin", URL], cwd=checkout, check=True)
            subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "origin", REVISION], cwd=checkout, check=True)
            subprocess.run(["git", "checkout", "-q", "--detach", REVISION], cwd=checkout, check=True)
            if revision(checkout) != REVISION:
                raise SystemExit("TDS checkout did not match the pinned revision.")
            checkout.rename(target)
    if bake:
        subprocess.run(["git", "submodule", "update", "--init", "--",
                        "third_party/CppAD", "third_party/CppADCodeGen"], cwd=target, check=True)
    print(f"TDS {REVISION} at {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bake", action="store_true", help="initialize pinned CppAD and CppADCodeGen too")
    args = parser.parse_args()
    try:
        here = Path(__file__).resolve().parent
        fetch(here.parents[2] if here.name == "cpp" else here, args.bake)
    except (subprocess.CalledProcessError, OSError) as exc:
        parser.error(f"Cannot prepare TDS ({exc}). Check Git, the target folder and network access.")
