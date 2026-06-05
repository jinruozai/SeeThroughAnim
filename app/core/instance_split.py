from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import cv2
import numpy as np


DEFAULT_LR_SPLIT_TAGS = (
    "handwear",
    "footwear",
    "legwear",
    "ears",
    "earwear",
    "eyewhite",
    "irides",
    "eyebrow",
    "eyelash",
    "eyewear",
)


@dataclass
class SplitComponent:
    label: int
    area: int
    bbox: tuple[int, int, int, int]
    center_x: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SplitLayerReport:
    tag: str
    split: bool
    reason: str
    output_tags: list[str]
    components: list[SplitComponent]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["components"] = [component.to_dict() for component in self.components]
        return data


def _component_candidates(
    mask: np.ndarray,
    *,
    min_area: int,
    min_area_ratio: float,
) -> list[SplitComponent]:
    labels_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    foreground_area = max(1, int(np.count_nonzero(mask)))
    area_floor = max(int(min_area), int(round(foreground_area * min_area_ratio)))

    components: list[SplitComponent] = []
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < area_floor:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        components.append(
            SplitComponent(
                label=int(label),
                area=area,
                bbox=(x, y, x + w, y + h),
                center_x=float(centroids[label][0]),
            )
        )
    components.sort(key=lambda component: component.center_x)
    return components


def _split_components_into_lr_groups(
    components: list[SplitComponent],
    *,
    layer_width: int,
) -> tuple[list[int], list[int], str] | None:
    if len(components) < 2:
        return None

    best_index = 0
    best_gap = -1.0
    for index in range(len(components) - 1):
        left = components[index]
        right = components[index + 1]
        gap = right.bbox[0] - left.bbox[2]
        center_gap = right.center_x - left.center_x
        score = max(float(gap), center_gap * 0.5)
        if score > best_gap:
            best_gap = score
            best_index = index

    min_gap = max(6.0, layer_width * 0.025)
    if best_gap < min_gap:
        return None

    left_group = [component.label for component in components[: best_index + 1]]
    right_group = [component.label for component in components[best_index + 1 :]]
    return left_group, right_group, f"largest horizontal gap {best_gap:.1f}"


def _box_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return int(x), int(y), int(x + w), int(y + h)


def _to_int_xyxy(value) -> list[int]:
    return [int(v) for v in value]


def _make_split_part(
    part_info: dict,
    tag: str,
    label_mask: np.ndarray,
    *,
    edge_dilate: int,
) -> dict | None:
    box = _box_from_mask(label_mask)
    if box is None:
        return None

    x0, y0, x1, y1 = box
    group_mask = label_mask[y0:y1, x0:x1].astype(np.uint8)
    if edge_dilate > 0:
        kernel = np.ones((3, 3), dtype=np.uint8)
        alpha_mask = cv2.dilate(group_mask, kernel, iterations=edge_dilate).astype(bool)
    else:
        alpha_mask = group_mask.astype(bool)

    image = part_info["img"][y0:y1, x0:x1].copy()
    depth = part_info["depth"][y0:y1, x0:x1].copy()
    image[..., 3] = np.where(alpha_mask, image[..., 3], 0).astype(np.uint8)
    depth = np.where(alpha_mask, depth, 1.0).astype(depth.dtype)

    original_xyxy = _to_int_xyxy(part_info["xyxy"])
    xyxy = [
        original_xyxy[0] + x0,
        original_xyxy[1] + y0,
        original_xyxy[0] + x1,
        original_xyxy[1] + y1,
    ]
    median_mask = group_mask.astype(bool)
    if np.any(median_mask):
        depth_median = float(np.median(depth[median_mask]))
    else:
        depth_median = float(part_info.get("depth_median", 1.0))

    metadata = {
        key: value
        for key, value in part_info.items()
        if key not in {"img", "depth", "mask", "tag", "xyxy", "depth_median", "part_id"}
    }
    metadata.update(
        {
            "img": image,
            "depth": depth,
            "mask": image[..., 3] > 10,
            "tag": tag,
            "xyxy": xyxy,
            "depth_median": depth_median,
        }
    )
    return metadata


def split_lr_instances_for_part(
    tag: str,
    part_info: dict,
    *,
    alpha_threshold: int = 24,
    min_area: int = 48,
    min_area_ratio: float = 0.035,
    edge_dilate: int = 1,
) -> tuple[dict[str, dict], SplitLayerReport]:
    image = part_info.get("img")
    depth = part_info.get("depth")
    if image is None or depth is None or image.ndim != 3 or image.shape[-1] < 4:
        return {tag: part_info}, SplitLayerReport(tag, False, "missing image/depth", [tag], [])

    mask = image[..., 3] > alpha_threshold
    if not np.any(mask):
        return {tag: part_info}, SplitLayerReport(tag, False, "empty alpha", [tag], [])

    components = _component_candidates(
        mask,
        min_area=min_area,
        min_area_ratio=min_area_ratio,
    )
    grouped = _split_components_into_lr_groups(components, layer_width=image.shape[1])
    if grouped is None:
        return {tag: part_info}, SplitLayerReport(
            tag,
            False,
            "no confident left/right component gap",
            [tag],
            components,
        )

    labels_count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    del labels_count
    screen_left_labels, screen_right_labels, reason = grouped
    screen_left_mask = np.isin(labels, screen_left_labels)
    screen_right_mask = np.isin(labels, screen_right_labels)

    left_area = int(np.count_nonzero(screen_left_mask))
    right_area = int(np.count_nonzero(screen_right_mask))
    total = max(1, left_area + right_area)
    if min(left_area, right_area) < max(min_area, int(total * 0.18)):
        return {tag: part_info}, SplitLayerReport(
            tag,
            False,
            "one side is too small",
            [tag],
            components,
        )

    # Image-left is the character's right side for front-facing characters.
    right_part = _make_split_part(part_info, f"{tag}-r", screen_left_mask, edge_dilate=edge_dilate)
    left_part = _make_split_part(part_info, f"{tag}-l", screen_right_mask, edge_dilate=edge_dilate)
    if right_part is None or left_part is None:
        return {tag: part_info}, SplitLayerReport(tag, False, "failed to crop split parts", [tag], components)

    output = {f"{tag}-r": right_part, f"{tag}-l": left_part}
    return output, SplitLayerReport(tag, True, reason, list(output.keys()), components)


def split_lr_instances(
    tag2pinfo: dict[str, dict],
    *,
    tags: Iterable[str] = DEFAULT_LR_SPLIT_TAGS,
    alpha_threshold: int = 24,
    min_area: int = 48,
    min_area_ratio: float = 0.035,
    edge_dilate: int = 1,
) -> tuple[dict[str, dict], list[SplitLayerReport]]:
    split_tags = set(tags)
    output: dict[str, dict] = {}
    reports: list[SplitLayerReport] = []

    for tag, part_info in tag2pinfo.items():
        if tag not in split_tags:
            output[tag] = part_info
            continue
        split_parts, report = split_lr_instances_for_part(
            tag,
            part_info,
            alpha_threshold=alpha_threshold,
            min_area=min_area,
            min_area_ratio=min_area_ratio,
            edge_dilate=edge_dilate,
        )
        output.update(split_parts)
        reports.append(report)

    return output, reports
