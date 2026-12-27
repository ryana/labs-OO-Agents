# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run in the task Python interpreter with USD installed."""

from pathlib import Path
from tempfile import TemporaryDirectory

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from .scene_audit import inspect


def check():
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "example.usda")
        stage = Usd.Stage.CreateNew(path)
        for name in ("free", "unlisted"):
            prim = UsdGeom.Cube.Define(stage, "/" + name).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
        prim.CreateAttribute("physxRigidBody:lockedRotAxis", Sdf.ValueTypeNames.Int).Set(7)
        stage.GetRootLayer().Save()
        first = inspect(path)
        assert first["rigid_bodies"] == first["group_count"] == 2
        assert first["groups"][1]["examples"] == ["/unlisted"]
        stage.RemovePrim("/unlisted")
        stage.GetRootLayer().Save()
        second = inspect(path)
        assert second["rigid_bodies"] == 1
        assert first["root_sha256"] != second["root_sha256"]


if __name__ == "__main__":
    check()
