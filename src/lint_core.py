#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CI lint check for Bullet 4 core engineering rules.

Enforces globally across 100% of src/bullet4/:
  - Zero smart pointers (unique_ptr, shared_ptr, weak_ptr, <memory>)
  - Zero RTTI (dynamic_cast, typeid, <typeinfo>)
  - Zero STL container / exception / functional headers
    (<vector>, <map>, <unordered_map>, <unordered_set>, <set>, <list>,
     <deque>, <string>, <stdexcept>, <functional>, <array>, <tuple>)
  - Zero C++ exceptions (throw, try, catch)
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "bullet4"

GLOBAL_FORBIDDEN = [
    (re.compile(r"\b(?:unique_ptr|shared_ptr|weak_ptr)\b"), "smart pointer"),
    (re.compile(r"#\s*include\s*<memory>"), "<memory> header"),
    (re.compile(r"\bdynamic_cast\b"), "RTTI dynamic_cast"),
    (re.compile(r"\btypeid\b"), "RTTI typeid"),
    (re.compile(r"#\s*include\s*<typeinfo>"), "<typeinfo> header"),
    (
        re.compile(
            r"#\s*include\s*<(?:vector|map|unordered_map|unordered_set|set|list|deque|string|stdexcept|functional|array|tuple)>"
        ),
        "forbidden STL header",
    ),
    (re.compile(r"\b(?:throw|try|catch)\b"), "C++ exception keyword"),
]


def iter_sources(path: pathlib.Path):
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.suffix in {".h", ".hpp", ".cuh", ".cpp", ".cu", ".c"} and p.is_file():
            yield p


def strip_comments(text: str) -> list[str]:
    """Strip /* ... */ and // ... comments while preserving line numbers."""

    def _keep_newlines(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    no_block = re.sub(r"/\*.*?\*/", _keep_newlines, text, flags=re.DOTALL)
    lines = []
    for line in no_block.splitlines():
        idx = line.find("//")
        lines.append(line[:idx] if idx >= 0 else line)
    return lines


def main() -> int:
    errors: list[str] = []
    checked = 0

    for f in iter_sources(SRC):
        checked += 1
        rel = f.relative_to(ROOT)
        raw_lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
        code_lines = strip_comments("\n".join(raw_lines))
        for lineno, (code, raw) in enumerate(zip(code_lines, raw_lines), 1):
            for pat, desc in GLOBAL_FORBIDDEN:
                if pat.search(code):
                    errors.append(f"{rel}:{lineno}: forbidden {desc}: {raw.strip()}")

    if errors:
        print("Bullet 4 core lint FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    print(
        f"Bullet 4 core lint PASSED ({checked} files: 0 smart pointers, 0 RTTI, 0 STL containers, 0 exceptions)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
