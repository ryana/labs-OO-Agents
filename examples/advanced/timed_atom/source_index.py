# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, on-demand source index for a long-lived coding session."""

import ast
import hashlib
from pathlib import Path


class SourceIndex:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = {}

    def _describe(self, path):
        stat = path.stat()
        if stat.st_size > 512_000 or not path.is_file() or path.is_symlink():
            return None
        key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        old = self.cache.get(path)
        if old and old[0] == key:
            return old
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()[:12]
        try:
            tree = ast.parse(data, filename=str(path))
            symbols = [
                f"{node.name}:{node.lineno}-{node.end_lineno}"
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            summary = " ".join(symbols)[:360]
        except (SyntaxError, ValueError, RecursionError):
            summary = "parse failed"
        return key, digest, summary

    def scan(self, folder=".", *, changes=False):
        """List local Python modules, optionally only edits since the last scan."""
        base = (self.root / folder).resolve()
        if not base.is_relative_to(self.root):
            raise ValueError("Choose a directory inside the workspace")
        lines = []
        paths = sorted(base.glob("*.py"))
        for path in paths[:48]:
            try:
                entry = self._describe(path)
            except OSError:
                continue
            if not entry:
                continue
            old = self.cache.get(path)
            self.cache[path] = entry
            if not changes or not old or entry[1] != old[1]:
                lines.append(f"{path.name} {entry[1]} {entry[2]}")
        if len(paths) > 48:
            lines.append("Index limited to first 48 modules")
        for path in list(self.cache):
            if path.parent == base and path not in paths:
                lines.append(f"{path.name} removed")
                del self.cache[path]
        return "\n".join(lines)

    def resume(self, tags, jobs):
        """Show a bounded workspace snapshot once per compacted history prefix."""
        if not tags or ".." not in tags[0] or tags[0] == getattr(self, "_prefix", None):
            return ""
        self._prefix = tags[0]
        lines = [f"History compacted through {tags[0]}."]
        recent = [j for j in jobs if j.status != "running"][-6:]
        if recent:
            names = ", ".join(f"{ascii(j.name)[:48]} {j.status}" for j in recent)
            lines.append("Recent jobs (inspect results with self.jobs.get): " + names)
        entries = []
        try:
            for i, path in enumerate(self.root.iterdir()):
                if i == 128 or len(entries) == 64:
                    break
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    stat = path.stat()
                except OSError:
                    continue
                entries.append((stat.st_mtime_ns, ascii(path.name)[:72], stat.st_size))
        except OSError:
            return "\n".join(lines)
        if entries:
            lines.append("Workspace files (newest sampled first, bytes, unverified):")
            lines.extend(f"{name} {size}" for _, name, size in sorted(entries, reverse=True)[:16])
        return "\n".join(lines)
