# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independently inventory authored physics objects without running simulation."""

import asyncio
import collections
import hashlib
import json
import sys
from pathlib import Path


def inventory(stage):
    from pxr import UsdPhysics

    groups = collections.defaultdict(list)
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        body = UsdPhysics.RigidBodyAPI(prim)
        flags = {
            "type": prim.GetTypeName(),
            "enabled": body.GetRigidBodyEnabledAttr().Get(),
            "kinematic": body.GetKinematicEnabledAttr().Get(),
            "collision_on_body": prim.HasAPI(UsdPhysics.CollisionAPI),
            "locked_position": prim.GetAttribute("physxRigidBody:lockedPosAxis").Get() or 0,
            "locked_rotation": prim.GetAttribute("physxRigidBody:lockedRotAxis").Get() or 0,
        }
        groups[tuple(flags.items())].append(str(prim.GetPath())[:200])
    rows = []
    for key, names in sorted(groups.items(), key=lambda pair: -len(pair[1]))[:24]:
        rows.append(dict(key, count=len(names), examples=names[:3]))
    return {
        "rigid_bodies": sum(map(len, groups.values())),
        "group_count": len(groups),
        "groups": rows,
    }


def fingerprint(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(path):
    from pxr import Usd

    digest = fingerprint(path)
    result = inventory(Usd.Stage.Open(path))
    if fingerprint(path) != digest:
        raise ValueError("Root layer changed during audit. Rerun after save.")
    return dict(result, root_sha256=digest)


async def audit(path):
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        __file__,
        str(Path(path).absolute()),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        data, error = await asyncio.wait_for(proc.communicate(), 60)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise ValueError(error.decode(errors="replace")[-800:] or "USD audit failed")
    return json.loads(data)


if __name__ == "__main__":
    print(json.dumps(inspect(sys.argv[1])))
