from __future__ import annotations

import unittest

import numpy as np

from app.core.layer_order import resolve_layer_order


def _part(tag: str, depth_raw: int, depth_median: float) -> dict:
    image = np.zeros((10, 10, 4), dtype=np.uint8)
    image[..., 3] = 255
    return {
        "tag": tag,
        "img": image,
        "depth": np.full((10, 10), depth_raw, dtype=np.uint8),
        "depth_median": depth_median,
        "xyxy": [0, 0, 10, 10],
    }


class LayerOrderDepthScaleTests(unittest.TestCase):
    def test_uint8_depth_noise_does_not_override_baseline_order(self) -> None:
        parts = [
            _part("handwear-r", depth_raw=193, depth_median=193 / 255.0),
            _part("topwear", depth_raw=195, depth_median=187 / 255.0),
        ]

        ordered, report = resolve_layer_order(parts)

        self.assertEqual(["handwear-r", "topwear"], [part["tag"] for part in ordered])
        self.assertEqual([], [edge.source for edge in report.applied_edges])

    def test_uint8_depth_with_confident_gap_can_override_baseline_order(self) -> None:
        parts = [
            _part("sleeve", depth_raw=160, depth_median=193 / 255.0),
            _part("paper", depth_raw=195, depth_median=187 / 255.0),
        ]

        ordered, report = resolve_layer_order(parts)

        self.assertEqual(["paper", "sleeve"], [part["tag"] for part in ordered])
        self.assertEqual(["overlap_depth"], [edge.source for edge in report.applied_edges])
        self.assertAlmostEqual(35 / 255.0, report.applied_edges[0].evidence["delta"], places=6)

    def test_neck_stays_below_face_and_facial_details_despite_depth_cycle(self) -> None:
        parts = [
            _part("face", depth_raw=116, depth_median=116 / 255.0),
            _part("nose", depth_raw=162, depth_median=162 / 255.0),
            _part("mouth", depth_raw=160, depth_median=160 / 255.0),
            _part("neck", depth_raw=136, depth_median=136 / 255.0),
        ]

        ordered, report = resolve_layer_order(parts)
        tags = [part["tag"] for part in ordered]

        self.assertLess(tags.index("neck"), tags.index("face"))
        self.assertLess(tags.index("face"), tags.index("nose"))
        self.assertLess(tags.index("face"), tags.index("mouth"))
        self.assertIn(("neck", "face"), {(edge.below, edge.above) for edge in report.applied_edges})


if __name__ == "__main__":
    unittest.main()
