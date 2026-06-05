from __future__ import annotations

import unittest

import numpy as np

from app.core.part_salvage import salvage_missing_parts


def _empty_part(tag: str, size: int = 240) -> dict:
    return {
        "tag": tag,
        "img": np.zeros((size, size, 4), dtype=np.uint8),
        "depth": np.ones((size, size), dtype=np.uint8) * 255,
        "mask": np.zeros((size, size), dtype=bool),
        "xyxy": [0, 0, size, size],
        "depth_median": 1.0,
    }


def _legwear_with_feet() -> dict:
    part = _empty_part("legwear")
    image = part["img"]
    depth = part["depth"]
    image[10:214, 82:104, :3] = 190
    image[10:214, 136:158, :3] = 190
    image[10:214, 82:104, 3] = 255
    image[10:214, 136:158, 3] = 255
    image[202:232, 62:108, :3] = 80
    image[202:232, 132:178, :3] = 80
    image[202:232, 62:108, 3] = 255
    image[202:232, 132:178, 3] = 255
    depth[image[..., 3] > 24] = 120
    part["mask"] = image[..., 3] > 10
    part["depth_median"] = 120 / 255.0
    return part


def _legwear_with_asymmetric_feet() -> dict:
    part = _empty_part("legwear")
    image = part["img"]
    depth = part["depth"]
    image[10:214, 78:100, :3] = 190
    image[10:176, 138:160, :3] = 190
    image[10:214, 78:100, 3] = 255
    image[10:176, 138:160, 3] = 255
    image[202:232, 56:112, :3] = 80
    image[160:190, 132:182, :3] = 80
    image[202:232, 56:112, 3] = 255
    image[160:190, 132:182, 3] = 255
    depth[image[..., 3] > 24] = 120
    part["mask"] = image[..., 3] > 10
    part["depth_median"] = 120 / 255.0
    return part


def _legwear_with_partial_source_shoe() -> tuple[dict, np.ndarray]:
    part = _empty_part("legwear")
    image = part["img"]
    depth = part["depth"]
    source = np.zeros_like(image)
    image[10:206, 82:104, :3] = 190
    image[10:206, 82:104, 3] = 255
    image[190:216, 64:112, :3] = 80
    image[190:216, 64:112, 3] = 255
    source[:] = image
    source[206:236, 52:122, :3] = 70
    source[206:236, 52:122, 3] = 255
    depth[image[..., 3] > 24] = 120
    part["mask"] = image[..., 3] > 10
    part["depth_median"] = 120 / 255.0
    return part, source


def _bottomwear_near_footwear() -> dict:
    part = _empty_part("bottomwear")
    image = part["img"]
    depth = part["depth"]
    image[176:236, 0:56, :3] = 140
    image[176:236, 0:56, 3] = 255
    depth[image[..., 3] > 24] = 100
    part["mask"] = image[..., 3] > 10
    part["depth_median"] = 100 / 255.0
    return part


def _global_mask(part: dict, size: int = 240) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    x0, y0, x1, y1 = [int(v) for v in part["xyxy"]]
    mask[y0:y1, x0:x1] = part["img"][..., 3] > 24
    return mask


class PartSalvageTests(unittest.TestCase):
    def test_creates_missing_footwear_from_lower_legwear(self) -> None:
        tag2pinfo = {"footwear": _empty_part("footwear"), "legwear": _legwear_with_feet()}
        original_legwear_pixels = int(np.count_nonzero(tag2pinfo["legwear"]["img"][..., 3] > 24))

        output, reports = salvage_missing_parts(tag2pinfo, alpha_threshold=24)

        self.assertTrue(reports[0].created)
        self.assertGreater(np.count_nonzero(output["footwear"]["img"][..., 3] > 24), 900)
        self.assertLess(np.count_nonzero(output["legwear"]["img"][..., 3] > 24), original_legwear_pixels)

    def test_salvages_feet_at_different_heights(self) -> None:
        tag2pinfo = {"footwear": _empty_part("footwear"), "legwear": _legwear_with_asymmetric_feet()}

        output, reports = salvage_missing_parts(tag2pinfo, alpha_threshold=24)

        footwear_mask = _global_mask(output["footwear"])
        legwear_mask = output["legwear"]["img"][..., 3] > 24
        self.assertTrue(reports[0].created)
        self.assertGreater(np.count_nonzero(footwear_mask[202:232, 56:112]), 900)
        self.assertGreater(np.count_nonzero(footwear_mask[160:190, 132:182]), 600)
        self.assertGreater(np.count_nonzero(legwear_mask[10:120, 78:100]), 1500)

    def test_completes_visible_source_pixels_near_salvaged_footwear(self) -> None:
        legwear, source = _legwear_with_partial_source_shoe()
        tag2pinfo = {"footwear": _empty_part("footwear"), "legwear": legwear}

        output, reports = salvage_missing_parts(tag2pinfo, alpha_threshold=24, fullpage_rgba=source)

        footwear_mask = _global_mask(output["footwear"])
        self.assertTrue(reports[0].created)
        self.assertGreater(reports[0].source_pixels, 0)
        self.assertGreater(np.count_nonzero(footwear_mask[220:236, 52:122]), 500)

    def test_source_completion_does_not_absorb_blocked_bottomwear(self) -> None:
        legwear, source = _legwear_with_partial_source_shoe()
        bottomwear = _bottomwear_near_footwear()
        source[176:236, 0:56, :3] = 140
        source[176:236, 0:56, 3] = 255
        tag2pinfo = {"footwear": _empty_part("footwear"), "legwear": legwear, "bottomwear": bottomwear}

        output, reports = salvage_missing_parts(tag2pinfo, alpha_threshold=24, fullpage_rgba=source)

        footwear_mask = _global_mask(output["footwear"])
        self.assertTrue(reports[0].created)
        self.assertGreater(reports[0].source_pixels, 0)
        self.assertEqual(np.count_nonzero(footwear_mask[180:232, 0:48]), 0)

    def test_keeps_existing_footwear(self) -> None:
        footwear = _empty_part("footwear")
        footwear["img"][190:230, 20:70, 3] = 255
        tag2pinfo = {"footwear": footwear, "legwear": _legwear_with_feet()}

        output, reports = salvage_missing_parts(tag2pinfo, alpha_threshold=24)

        self.assertFalse(reports[0].created)
        self.assertIs(output["footwear"], footwear)


if __name__ == "__main__":
    unittest.main()
