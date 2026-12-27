# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .gpu_probe import gpu_info


class GpuProbeTests(unittest.TestCase):
    def probe(self, body):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "nvidia-smi"
            executable.write_text("#!/bin/sh\n" + body)
            executable.chmod(0o700)
            with patch.dict(os.environ, PATH=tmp + ":" + os.environ["PATH"]):
                return gpu_info("name", timeout=0.2)

    def test_query(self):
        self.assertEqual(self.probe('echo "$@"'), "--query-gpu=name --format=csv")

    def test_partial_timeout(self):
        output = self.probe("echo partial; sleep 20")
        self.assertIn("timed out", output)
        self.assertIn("partial", output)

    def test_command_failure(self):
        self.assertIn("exit 3", self.probe("exit 3"))
        with self.assertRaises(ValueError):
            gpu_info(timeout=0)
