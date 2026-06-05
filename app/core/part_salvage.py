from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class PartSalvageReport:
    tag: str
    created: bool
    reason: str
    source_tag: str | None = None
    output_tags: list[str] | None = None
    pixels: int = 0
    bbox: list[int] | None = None
    cut_y: int | None = None
    alpha_area: int | None = None
    source_pixels: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _alpha_area(part_info: dict | None, alpha_threshold: int) -> int:
    if not part_info:
        return 0
    image = part_info.get("img")
    if image is None or image.ndim != 3 or image.shape[-1] < 4:
        return 0
    return int(np.count_nonzero(image[..., 3] > alpha_threshold))


def _box_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return int(x), int(y), int(x + w), int(y + h)


def _to_int_xyxy(value) -> list[int]:
    return [int(v) for v in value]


def _make_part_from_mask(source: dict, tag: str, mask: np.ndarray) -> dict | None:
    box = _box_from_mask(mask)
    if box is None:
        return None

    x0, y0, x1, y1 = box
    image = source["img"][y0:y1, x0:x1].copy()
    depth = source["depth"][y0:y1, x0:x1].copy()
    local_mask = mask[y0:y1, x0:x1]
    image[..., 3] = np.where(local_mask, image[..., 3], 0).astype(np.uint8)
    depth = np.where(local_mask, depth, 1.0).astype(depth.dtype)

    original_xyxy = _to_int_xyxy(source["xyxy"])
    depth_pixels = depth[local_mask]
    depth_median = float(np.median(depth_pixels)) if depth_pixels.size else float(source.get("depth_median", 1.0))

    metadata = {
        key: value
        for key, value in source.items()
        if key not in {"img", "depth", "mask", "tag", "xyxy", "depth_median", "part_id"}
    }
    metadata.update(
        {
            "img": image,
            "depth": depth,
            "mask": image[..., 3] > 10,
            "tag": tag,
            "xyxy": [
                original_xyxy[0] + x0,
                original_xyxy[1] + y0,
                original_xyxy[0] + x1,
                original_xyxy[1] + y1,
            ],
            "depth_median": depth_median,
            "salvaged_from": source.get("tag"),
        }
    )
    return metadata


def _remove_mask_from_part(part_info: dict, mask: np.ndarray) -> None:
    image = part_info["img"]
    depth = part_info["depth"]
    image[..., 3] = np.where(mask, 0, image[..., 3]).astype(np.uint8)
    depth[...] = np.where(mask, 1.0, depth).astype(depth.dtype)
    remaining = image[..., 3] > 10
    part_info["mask"] = remaining
    if np.any(remaining):
        part_info["depth_median"] = float(np.median(depth[remaining]))


def _alpha_mask_on_canvas(
    part_info: dict | None,
    frame_shape: tuple[int, int],
    alpha_threshold: int,
) -> np.ndarray:
    mask = np.zeros(frame_shape, dtype=bool)
    if not part_info:
        return mask
    image = part_info.get("img")
    if image is None or image.ndim != 3 or image.shape[-1] < 4:
        return mask
    alpha = image[..., 3] > alpha_threshold
    if alpha.shape == frame_shape:
        return alpha.copy()
    x0, y0, x1, y1 = _to_int_xyxy(part_info.get("xyxy", [0, 0, 0, 0]))
    h = max(0, min(frame_shape[0], y1) - max(0, y0))
    w = max(0, min(frame_shape[1], x1) - max(0, x0))
    if h <= 0 or w <= 0:
        return mask
    mask[max(0, y0) : max(0, y0) + h, max(0, x0) : max(0, x0) + w] = alpha[:h, :w]
    return mask


def _mask_on_canvas(mask: np.ndarray, part_info: dict, frame_shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == frame_shape:
        return mask.copy()
    canvas = np.zeros(frame_shape, dtype=bool)
    x0, y0, x1, y1 = _to_int_xyxy(part_info.get("xyxy", [0, 0, 0, 0]))
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    h = max(0, min(frame_shape[0], y1) - dst_y0)
    w = max(0, min(frame_shape[1], x1) - dst_x0)
    if h <= 0 or w <= 0:
        return canvas
    src_y0 = max(0, -y0)
    src_x0 = max(0, -x0)
    canvas[dst_y0 : dst_y0 + h, dst_x0 : dst_x0 + w] = mask[src_y0 : src_y0 + h, src_x0 : src_x0 + w]
    return canvas


def _mask_from_canvas(mask: np.ndarray, part_info: dict) -> np.ndarray:
    image = part_info.get("img")
    if image is None:
        return mask
    if image.shape[:2] == mask.shape:
        return mask.copy()
    x0, y0, x1, y1 = _to_int_xyxy(part_info.get("xyxy", [0, 0, 0, 0]))
    local = np.zeros(image.shape[:2], dtype=bool)
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    h = max(0, min(mask.shape[0], y1) - dst_y0)
    w = max(0, min(mask.shape[1], x1) - dst_x0)
    if h <= 0 or w <= 0:
        return local
    src_y0 = max(0, -y0)
    src_x0 = max(0, -x0)
    local[src_y0 : src_y0 + h, src_x0 : src_x0 + w] = mask[dst_y0 : dst_y0 + h, dst_x0 : dst_x0 + w]
    return local


def _source_part_on_canvas(
    source: dict,
    *,
    fullpage_rgba: np.ndarray | None,
    source_mask: np.ndarray,
    alpha_threshold: int,
) -> dict:
    if fullpage_rgba is None:
        return source
    image = source["img"]
    depth = source["depth"]
    frame_shape = fullpage_rgba.shape[:2]
    if source_mask.shape != frame_shape:
        return source

    enriched = dict(source)
    enriched_image = np.zeros(fullpage_rgba.shape, dtype=np.uint8)
    depth_fill = np.array(1.0, dtype=depth.dtype)
    enriched_depth = np.ones(frame_shape, dtype=depth.dtype) * depth_fill
    x0, y0, x1, y1 = _to_int_xyxy(source.get("xyxy", [0, 0, image.shape[1], image.shape[0]]))
    if image.shape[:2] == frame_shape:
        enriched_image = image.copy()
        enriched_depth = depth.copy()
    else:
        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        h = max(0, min(frame_shape[0], y1) - dst_y0)
        w = max(0, min(frame_shape[1], x1) - dst_x0)
        if h > 0 and w > 0:
            src_y0 = max(0, -y0)
            src_x0 = max(0, -x0)
            enriched_image[dst_y0 : dst_y0 + h, dst_x0 : dst_x0 + w] = image[
                src_y0 : src_y0 + h,
                src_x0 : src_x0 + w,
            ]
            enriched_depth[dst_y0 : dst_y0 + h, dst_x0 : dst_x0 + w] = depth[
                src_y0 : src_y0 + h,
                src_x0 : src_x0 + w,
            ]

    original_alpha = enriched_image[..., 3] > alpha_threshold
    depth_values = enriched_depth[original_alpha]
    fill_depth = float(np.median(depth_values)) if depth_values.size else float(source.get("depth_median", 1.0))
    enriched_image[source_mask] = fullpage_rgba[source_mask]
    enriched_depth[source_mask & ~original_alpha] = np.array(fill_depth, dtype=depth.dtype)
    enriched["img"] = enriched_image
    enriched["depth"] = enriched_depth
    enriched["mask"] = enriched_image[..., 3] > 10
    enriched["xyxy"] = [0, 0, int(frame_shape[1]), int(frame_shape[0])]
    return enriched


def _complete_from_visible_source(
    source: dict,
    tag2pinfo: dict[str, dict],
    candidate: np.ndarray,
    *,
    fullpage_rgba: np.ndarray | None,
    alpha_threshold: int,
    source_alpha_threshold: int = 8,
    max_final_area_ratio: float = 0.52,
) -> tuple[np.ndarray, np.ndarray, int]:
    if fullpage_rgba is None or fullpage_rgba.ndim != 3 or fullpage_rgba.shape[-1] < 4:
        return candidate, np.zeros_like(candidate), 0
    frame_shape = fullpage_rgba.shape[:2]
    candidate = _mask_on_canvas(candidate, source, frame_shape)
    if candidate.shape != frame_shape:
        return candidate, np.zeros_like(candidate), 0

    source_part_area = max(1, _alpha_area(source, alpha_threshold))
    candidate_pixels = max(1, int(np.count_nonzero(candidate)))
    max_final_pixels = max(int(source_part_area * max_final_area_ratio), int(candidate_pixels * 3.8))
    source_alpha = fullpage_rgba[..., 3] > source_alpha_threshold

    blocked = np.zeros(candidate.shape, dtype=bool)
    for tag, part_info in tag2pinfo.items():
        if tag in {"legwear", "footwear"}:
            continue
        blocked |= _alpha_mask_on_canvas(part_info, candidate.shape, alpha_threshold)
    blocked &= ~candidate

    expansion = np.zeros_like(candidate)
    replaced_candidate = np.zeros_like(candidate)
    labels_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8),
        connectivity=8,
    )
    for label in range(1, labels_count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < max(64, source_part_area // 100):
            continue

        pad_x = max(24, int(w * 0.65))
        pad_top = max(12, int(h * 0.35))
        pad_bottom = max(40, int(h * 1.35))
        rx0 = max(0, x - pad_x)
        ry0 = max(0, y - pad_top)
        rx1 = min(candidate.shape[1], x + w + pad_x)
        ry1 = min(candidate.shape[0], y + h + pad_bottom)

        local = np.zeros_like(candidate)
        local[ry0:ry1, rx0:rx1] = True
        source_local = source_alpha & local & ~blocked
        touch = cv2.dilate(
            component.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            iterations=1,
        ).astype(bool)
        source_labels_count, source_labels, source_stats, _source_centroids = cv2.connectedComponentsWithStats(
            source_local.astype(np.uint8),
            connectivity=8,
        )
        component_source = np.zeros_like(candidate)
        for source_label in range(1, source_labels_count):
            source_component = source_labels == source_label
            overlap_pixels = int(np.count_nonzero(source_component & component))
            if overlap_pixels <= 0 and not np.any(source_component & touch):
                continue
            source_area = int(source_stats[source_label, cv2.CC_STAT_AREA])
            source_w = int(source_stats[source_label, cv2.CC_STAT_WIDTH])
            source_h = int(source_stats[source_label, cv2.CC_STAT_HEIGHT])
            source_density = source_area / max(1, source_w * source_h)
            if source_density < 0.18:
                continue
            if source_area > max(int(area * 4.2), area + 6500):
                continue
            if source_h > max(int(h * 3.0), h + 120):
                continue
            if source_w > max(int(w * 2.6), w + 100):
                continue
            projected = candidate | expansion | source_component
            if int(np.count_nonzero(projected)) > max_final_pixels:
                continue
            component_source |= source_component

        if np.any(component_source):
            expansion |= component_source
            replaced_candidate |= component

    completed = (candidate & ~replaced_candidate) | expansion
    return completed, expansion, int(np.count_nonzero(expansion & ~candidate))


def _valid_terminal_components(
    mask: np.ndarray,
    *,
    width: int,
    height: int,
    min_pixels: int,
) -> np.ndarray:
    labels_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    candidate = np.zeros_like(mask)
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < max(64, min_pixels // 4):
            continue
        if h < 6:
            continue
        if w > width * 1.05:
            continue
        if h > height * 0.48:
            continue
        candidate |= labels == label
    return candidate


def _distal_extremity_mask(
    part_info: dict,
    *,
    alpha_threshold: int,
    min_pixels: int,
    max_area_ratio: float,
    min_area_ratio: float,
    root_ratio: float = 0.25,
) -> tuple[np.ndarray | None, int | None, str]:
    image = part_info.get("img")
    if image is None or image.ndim != 3 or image.shape[-1] < 4:
        return None, None, "missing source image"

    alpha_mask = image[..., 3] > alpha_threshold
    box = _box_from_mask(alpha_mask)
    if box is None:
        return None, None, "empty source alpha"

    x0, y0, x1, y1 = box
    width = x1 - x0
    height = y1 - y0
    if width < 8 or height < 32:
        return None, None, "source part is too small"

    source_area = max(1, int(np.count_nonzero(alpha_mask)))
    min_candidate_pixels = max(min_pixels, int(source_area * min_area_ratio))
    max_candidate_pixels = int(source_area * max_area_ratio)

    root_y = int(round(y0 + height * root_ratio))
    root_mask = alpha_mask.copy()
    root_mask[root_y:, :] = False
    if int(np.count_nonzero(root_mask)) < max(64, min_pixels // 4):
        root_y = int(round(y0 + height * 0.35))
        root_mask = alpha_mask.copy()
        root_mask[root_y:, :] = False

    distances = cv2.distanceTransform((~root_mask).astype(np.uint8), cv2.DIST_L2, 5)
    values = distances[alpha_mask]
    if values.size == 0 or float(values.max()) <= 0:
        return None, root_y, "source part has no distal structure"

    labels_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        alpha_mask.astype(np.uint8),
        connectivity=8,
    )
    best = np.zeros_like(alpha_mask)
    last_reason = "candidate is too small"
    for label in range(1, labels_count):
        component = labels == label
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area < max(64, min_pixels // 4):
            continue
        cx = int(stats[label, cv2.CC_STAT_LEFT])
        cy = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        if cw < 8 or ch < 32:
            continue

        component_root_y = int(round(cy + ch * root_ratio))
        component_root = component.copy()
        component_root[component_root_y:, :] = False
        if int(np.count_nonzero(component_root)) < max(64, min_pixels // 8):
            component_root_y = int(round(cy + ch * 0.35))
            component_root = component.copy()
            component_root[component_root_y:, :] = False

        component_distances = cv2.distanceTransform((~component_root).astype(np.uint8), cv2.DIST_L2, 5)
        component_values = component_distances[component]
        if component_values.size == 0 or float(component_values.max()) <= 0:
            continue

        component_best = np.zeros_like(alpha_mask)
        component_best_pixels = 0
        component_max_pixels = min(max_candidate_pixels, max(min_pixels, int(component_area * max(0.34, max_area_ratio))))
        for fraction in (0.18, 0.22, 0.26, 0.30):
            threshold = float(np.quantile(component_values, max(0.0, 1.0 - fraction)))
            tail_mask = component & (component_distances >= threshold)
            candidate = _valid_terminal_components(
                tail_mask,
                width=cw,
                height=ch,
                min_pixels=min_pixels,
            )
            pixels = int(np.count_nonzero(candidate))
            if pixels < max(64, min_pixels // 4, int(component_area * min_area_ratio)):
                continue
            if pixels > component_max_pixels:
                continue
            if pixels > component_best_pixels:
                component_best = candidate
                component_best_pixels = pixels

        best |= component_best

    best_pixels = int(np.count_nonzero(best))
    if best_pixels < min_candidate_pixels:
        return None, root_y, last_reason
    if best_pixels > max_candidate_pixels:
        return None, root_y, "candidate is too large"
    return best, root_y, "distal legwear extremities salvaged"


def _lower_extremity_mask(
    part_info: dict,
    *,
    alpha_threshold: int,
    cut_ratio: float,
    min_pixels: int,
    max_area_ratio: float,
    min_area_ratio: float,
) -> tuple[np.ndarray | None, int | None, str]:
    image = part_info.get("img")
    if image is None or image.ndim != 3 or image.shape[-1] < 4:
        return None, None, "missing source image"

    alpha_mask = image[..., 3] > alpha_threshold
    box = _box_from_mask(alpha_mask)
    if box is None:
        return None, None, "empty source alpha"

    x0, y0, x1, y1 = box
    width = x1 - x0
    height = y1 - y0
    if width < 8 or height < 32:
        return None, None, "source part is too small"

    source_area = max(1, int(np.count_nonzero(alpha_mask)))
    min_candidate_pixels = max(min_pixels, int(source_area * min_area_ratio))
    max_candidate_pixels = int(source_area * max_area_ratio)

    ratios = sorted({0.65, 0.70, 0.75, 0.80, float(cut_ratio)})
    last_cut_y: int | None = None
    last_reason = "candidate is too small"
    for ratio in ratios:
        cut_y = int(round(y0 + height * ratio))
        last_cut_y = cut_y
        lower_mask = alpha_mask.copy()
        lower_mask[:cut_y, :] = False

        candidate = _valid_terminal_components(
            lower_mask,
            width=width,
            height=height,
            min_pixels=min_pixels,
        )

        pixels = int(np.count_nonzero(candidate))
        if pixels < min_candidate_pixels:
            last_reason = "candidate is too small"
            continue
        if pixels > max_candidate_pixels:
            last_reason = "candidate is too large"
            continue

        return candidate, cut_y, "lower legwear extremities salvaged"

    return None, last_cut_y, last_reason


def salvage_missing_footwear(
    tag2pinfo: dict[str, dict],
    *,
    alpha_threshold: int = 24,
    min_pixels: int = 900,
    min_area_ratio: float = 0.04,
    max_area_ratio: float = 0.28,
    cut_ratio: float = 0.86,
    fullpage_rgba: np.ndarray | None = None,
) -> tuple[dict[str, dict], PartSalvageReport]:
    """Recover an empty footwear layer from the bottom of legwear.

    This is intentionally conservative: it only runs when footwear is empty and
    it reassigns existing generated pixels instead of inventing new content.
    """

    if _alpha_area(tag2pinfo.get("footwear"), alpha_threshold) >= min_pixels:
        return tag2pinfo, PartSalvageReport(
            "footwear",
            False,
            "footwear already has enough alpha",
            alpha_area=_alpha_area(tag2pinfo.get("footwear"), alpha_threshold),
        )

    legwear = tag2pinfo.get("legwear")
    if _alpha_area(legwear, alpha_threshold) < min_pixels:
        return tag2pinfo, PartSalvageReport("footwear", False, "legwear has no salvageable alpha")

    candidate, cut_y, reason = _distal_extremity_mask(
        legwear,
        alpha_threshold=alpha_threshold,
        min_pixels=min_pixels,
        max_area_ratio=max_area_ratio,
        min_area_ratio=min_area_ratio,
    )
    if candidate is None:
        candidate, cut_y, reason = _lower_extremity_mask(
            legwear,
            alpha_threshold=alpha_threshold,
            cut_ratio=cut_ratio,
            min_pixels=min_pixels,
            max_area_ratio=max_area_ratio,
            min_area_ratio=min_area_ratio,
        )
    if candidate is None:
        return tag2pinfo, PartSalvageReport("footwear", False, reason, source_tag="legwear", cut_y=cut_y)

    original_candidate = candidate
    source_mask = np.zeros_like(candidate)
    source_pixels = 0
    candidate, source_mask, source_pixels = _complete_from_visible_source(
        legwear,
        tag2pinfo,
        candidate,
        fullpage_rgba=fullpage_rgba,
        alpha_threshold=alpha_threshold,
    )
    footwear_source = _source_part_on_canvas(
        legwear,
        fullpage_rgba=fullpage_rgba,
        source_mask=source_mask,
        alpha_threshold=alpha_threshold,
    )

    footwear = _make_part_from_mask(footwear_source, "footwear", candidate)
    if footwear is None:
        return tag2pinfo, PartSalvageReport("footwear", False, "failed to create footwear", source_tag="legwear")

    removal_mask = _mask_from_canvas(candidate, legwear) if candidate.shape != original_candidate.shape else candidate
    _remove_mask_from_part(legwear, removal_mask)
    tag2pinfo = dict(tag2pinfo)
    tag2pinfo["legwear"] = legwear
    tag2pinfo["footwear"] = footwear

    box = _box_from_mask(candidate)
    return tag2pinfo, PartSalvageReport(
        "footwear",
        True,
        f"{reason} with visible source completion" if source_pixels else reason,
        source_tag="legwear",
        output_tags=["footwear"],
        pixels=int(np.count_nonzero(candidate)),
        bbox=list(box) if box is not None else None,
        cut_y=cut_y,
        source_pixels=source_pixels,
    )


def salvage_missing_parts(
    tag2pinfo: dict[str, dict],
    *,
    alpha_threshold: int = 24,
    fullpage_rgba: np.ndarray | None = None,
) -> tuple[dict[str, dict], list[PartSalvageReport]]:
    tag2pinfo, footwear_report = salvage_missing_footwear(
        tag2pinfo,
        alpha_threshold=alpha_threshold,
        fullpage_rgba=fullpage_rgba,
    )
    return tag2pinfo, [footwear_report]


def inspect_missing_parts(
    tag2pinfo: dict[str, dict],
    *,
    alpha_threshold: int = 24,
    min_pixels: int = 900,
) -> list[PartSalvageReport]:
    footwear_area = _alpha_area(tag2pinfo.get("footwear"), alpha_threshold)
    legwear_area = _alpha_area(tag2pinfo.get("legwear"), alpha_threshold)
    if footwear_area >= min_pixels:
        reason = "footwear already has enough alpha"
    elif legwear_area >= min_pixels:
        reason = "footwear is empty; lower-body pixels may be merged into legwear/bottomwear"
    else:
        reason = "footwear is empty and no legwear fallback is available"

    return [
        PartSalvageReport(
            "footwear",
            False,
            reason,
            source_tag="legwear" if legwear_area >= min_pixels else None,
            alpha_area=footwear_area,
        )
    ]
