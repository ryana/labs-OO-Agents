# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Consecutive, successful read probes in a single delegated turn."""

import ast
import contextvars
import re
from dataclasses import dataclass


def _probe(node: ast.expr) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in {"stdout", "stderr", "content"}:
        return _probe(node.value)
    if isinstance(node, ast.Await):
        return _probe(node.value)
    if not isinstance(node, ast.Call) or node.keywords or not isinstance(node.func, ast.Attribute):
        return False
    receiver = node.func.value
    method = node.func.attr
    if method in {"strip", "splitlines"} and not node.args:
        return _probe(receiver)
    if method in {"read", "read_text", "read_bytes"} and not node.args:
        return (
            isinstance(receiver, ast.Call)
            and isinstance(receiver.func, ast.Name)
            and receiver.func.id in ({"open"} if method == "read" else {"Path"})
            and not receiver.keywords
            and len(receiver.args) == 1
            and isinstance(receiver.args[0], ast.Constant)
        )
    if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
        return False
    arg = node.args[0].value
    if not isinstance(arg, str):
        return False
    if method == "read" and ast.unparse(receiver) == "self.files":
        return True
    # One simple command only. Reject redirects, expansions, pipelines and waits.
    return (
        method == "run"
        and ast.unparse(receiver) in {"Shell()", "sh", "shell"}
        and re.fullmatch(r"(wc|tail|head|cat|ls|stat) [a-zA-Z0-9_./ +:-]+", arg) is not None
    )


def read_probe(code: str) -> bool:
    """Recognize a printed read, optionally using a temporary result variable."""
    try:
        body = ast.parse(code).body
        if len(body) not in (1, 2) or not isinstance(body[-1], ast.Expr):
            return False
        value = body[-1].value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "print"
        ):
            if len(value.args) != 1 or value.keywords:
                return False
            value = value.args[0]
        if len(body) == 1:
            return _probe(value)
        assign = body[0]
        if not isinstance(assign, ast.Assign) or len(assign.targets) != 1:
            return False
        target = assign.targets[0]
        if isinstance(value, ast.Attribute) and value.attr in {"stdout", "stderr", "content"}:
            value = value.value
        return (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Name)
            and value.id == target.id
            and _probe(assign.value)
        )
    except (SyntaxError, ValueError, RecursionError):
        return False


@dataclass
class ReadGuard:
    previous: tuple[str, str] | None = None
    count: int = 0

    def observe(self, code: str, outcome: str, failed: bool) -> int:
        if failed or not read_probe(code):
            self.reset()
            return 0
        key = (code, outcome)
        self.count = self.count + 1 if key == self.previous else 1
        self.previous = key
        return self.count

    def reset(self) -> None:
        self.previous = None
        self.count = 0


current_guard: contextvars.ContextVar[ReadGuard | None] = contextvars.ContextVar(
    "atom_read_guard", default=None
)
