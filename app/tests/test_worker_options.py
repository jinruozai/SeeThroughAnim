from __future__ import annotations

import unittest
from pathlib import Path

from app.server.worker import _build_inference_command


class WorkerOptionTests(unittest.TestCase):
    def test_part_salvage_is_enabled_by_default(self) -> None:
        command = _build_inference_command(Path("input.png"), Path("run"), {}, save_to_psd=True)

        self.assertIn("--part_salvage", command)
        self.assertNotIn("--no_part_salvage", command)

    def test_part_salvage_can_be_disabled_explicitly(self) -> None:
        for value in (False, "false"):
            with self.subTest(value=value):
                command = _build_inference_command(
                    Path("input.png"),
                    Path("run"),
                    {"part_salvage": value},
                    save_to_psd=False,
                )

                self.assertIn("--no_part_salvage", command)
                self.assertNotIn("--part_salvage", command)

    def test_legacy_experimental_false_does_not_disable_stable_salvage(self) -> None:
        command = _build_inference_command(
            Path("input.png"),
            Path("run"),
            {"experimental_part_salvage": False},
            save_to_psd=False,
        )

        self.assertIn("--part_salvage", command)
        self.assertNotIn("--no_part_salvage", command)

    def test_disable_part_salvage_escape_hatch(self) -> None:
        command = _build_inference_command(
            Path("input.png"),
            Path("run"),
            {"disable_part_salvage": True},
            save_to_psd=False,
        )

        self.assertIn("--no_part_salvage", command)
        self.assertNotIn("--part_salvage", command)


if __name__ == "__main__":
    unittest.main()
