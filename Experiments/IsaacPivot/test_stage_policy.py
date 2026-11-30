"""Worksite binaries carry a stage signature even when network dimensions match."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from .policy import HEADER, WorksitePolicy, load_unity, save_unity


class StagePolicyTest(unittest.TestCase):
    def test_round_trip_and_wrong_stage(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.bin"
            for stage, count, signature in (("drive", 27, 0x33535740), ("pivot", 27, 0x33535741),
                                             ("move", 2, 0x33535742), ("scoop", 27, 0x33535743),
                                             ("dump", 27, 0x33535744)):
                with self.subTest(stage=stage):
                    policy = WorksitePolicy(stage)
                    with torch.no_grad():
                        policy.output.weight.normal_()
                    save_unity(path, policy, 513)
                    self.assertEqual(HEADER.unpack_from(path.read_bytes()), (signature, 158, 513, 0, 1, count))
                    other = WorksitePolicy(stage)
                    self.assertEqual(load_unity(path, other), 513)
                    for expected, actual in zip(policy.parameters(), other.parameters()):
                        self.assertTrue(torch.equal(expected, actual))
                    wrong = "pivot" if stage == "drive" else "drive"
                    with self.assertRaisesRegex(ValueError, f"Expected Worksite v3 {wrong}"):
                        load_unity(path, WorksitePolicy(wrong))

    def test_legacy_three_action_drive_error(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "legacy.bin"
            source.write_bytes(HEADER.pack(0x31535740, 158, 200, 52, 1, 3))
            with self.assertRaisesRegex(ValueError, "Legacy Worksite v1 drive"):
                load_unity(source, WorksitePolicy("drive"))
