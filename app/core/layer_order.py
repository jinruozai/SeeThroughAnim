from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import sqrt
from typing import Iterable

import numpy as np


@dataclass
class LayerOrderEdge:
    below: str
    above: str
    priority: int
    source: str
    reason: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LayerOrderReport:
    initial_order: list[str]
    final_order: list[str]
    applied_edges: list[LayerOrderEdge]
    dropped_edges: list[LayerOrderEdge]

    def to_dict(self) -> dict:
        return {
            "initial_order": self.initial_order,
            "final_order": self.final_order,
            "applied_edges": [edge.to_dict() for edge in self.applied_edges],
            "dropped_edges": [edge.to_dict() for edge in self.dropped_edges],
        }


def _tag(part: dict) -> str:
    return str(part.get("tag") or part.get("layer_name") or "")


def _tag_exists(tags: set[str], tag: str) -> bool:
    return tag in tags


def _semantic_suffixes(tags: Iterable[str]) -> list[str]:
    suffixes = {""}
    for tag in tags:
        for suffix in ("-r", "-l"):
            if tag.endswith(suffix):
                suffixes.add(suffix)
    return sorted(suffixes)


def _part_xyxy(part: dict) -> tuple[int, int, int, int] | None:
    xyxy = part.get("xyxy")
    if xyxy is None:
        image = part.get("img")
        if image is None:
            return None
        return 0, 0, int(image.shape[1]), int(image.shape[0])
    x0, y0, x1, y1 = [int(v) for v in xyxy]
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _overlap_slices(
    part_a: dict,
    part_b: dict,
) -> tuple[tuple[slice, slice], tuple[slice, slice], tuple[int, int, int, int]] | None:
    box_a = _part_xyxy(part_a)
    box_b = _part_xyxy(part_b)
    if box_a is None or box_b is None:
        return None

    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None

    slice_a = (slice(y0 - ay0, y1 - ay0), slice(x0 - ax0, x1 - ax0))
    slice_b = (slice(y0 - by0, y1 - by0), slice(x0 - bx0, x1 - bx0))
    return slice_a, slice_b, (x0, y0, x1, y1)


def _depth_scale(depth_a: np.ndarray, depth_b: np.ndarray) -> float:
    if np.issubdtype(depth_a.dtype, np.integer) or np.issubdtype(depth_b.dtype, np.integer):
        return 255.0

    max_depth = max(float(np.nanmax(depth_a)), float(np.nanmax(depth_b)))
    return 255.0 if max_depth > 1.5 else 1.0


class _EdgeBuilder:
    def __init__(self, tags: Iterable[str], original_index: dict[str, int]):
        self.tags = set(tags)
        self.original_index = original_index
        self.edges: dict[tuple[str, str], LayerOrderEdge] = {}
        self.dropped: list[LayerOrderEdge] = []

    def add(
        self,
        below: str,
        above: str,
        *,
        priority: int,
        source: str,
        reason: str,
        evidence: dict | None = None,
    ) -> None:
        if below == above or not _tag_exists(self.tags, below) or not _tag_exists(self.tags, above):
            return

        edge = LayerOrderEdge(
            below=below,
            above=above,
            priority=int(priority),
            source=source,
            reason=reason,
            evidence=evidence or {},
        )
        key = (below, above)
        reverse_key = (above, below)

        reverse = self.edges.get(reverse_key)
        if reverse is not None:
            if reverse.priority > edge.priority:
                self.dropped.append(edge)
                return
            if reverse.priority < edge.priority:
                self.dropped.append(reverse)
                self.edges.pop(reverse_key)
            else:
                # Equal confidence: prefer the current depth-sorted order.
                if self.original_index.get(below, 0) < self.original_index.get(above, 0):
                    self.dropped.append(reverse)
                    self.edges.pop(reverse_key)
                else:
                    self.dropped.append(edge)
                    return

        existing = self.edges.get(key)
        if existing is None or existing.priority < edge.priority:
            if existing is not None:
                self.dropped.append(existing)
            self.edges[key] = edge
        else:
            self.dropped.append(edge)


def _add_semantic_edges(builder: _EdgeBuilder) -> None:
    tags = builder.tags
    suffixes = _semantic_suffixes(tags)

    for suffix in suffixes:
        eyewhite = f"eyewhite{suffix}"
        irides = f"irides{suffix}"
        eyelash = f"eyelash{suffix}"
        eyebrow = f"eyebrow{suffix}"
        eyewear = f"eyewear{suffix}"

        for tag in (eyewhite, irides, eyelash, eyebrow, eyewear):
            builder.add(
                "face",
                tag,
                priority=100,
                source="semantic",
                reason="facial details should sit above face",
            )

        builder.add(eyewhite, irides, priority=110, source="semantic", reason="iris sits above eye white")
        builder.add(eyewhite, eyelash, priority=105, source="semantic", reason="eyelash sits above eye white")
        builder.add(irides, eyelash, priority=105, source="semantic", reason="eyelash sits above iris")
        builder.add(eyebrow, eyelash, priority=80, source="semantic", reason="keep eyelashes above eyebrow if they overlap")
        for tag in (eyewhite, irides, eyelash):
            builder.add(tag, eyewear, priority=100, source="semantic", reason="eyewear sits above eye details")

    for tag in ("nose", "mouth", "front hair"):
        builder.add("face", tag, priority=100, source="semantic", reason=f"{tag} should sit above face")

    for tag in ("face", "nose", "mouth"):
        builder.add("neck", tag, priority=120, source="semantic", reason=f"{tag} should sit above neck")

    for tag in ("face", "front hair", "headwear"):
        builder.add("back hair", tag, priority=85, source="semantic", reason=f"{tag} should sit above back hair")


def _local_overlap_depth_edge(
    part_a: dict,
    part_b: dict,
    *,
    alpha_threshold: int,
    min_pixels: int,
    depth_margin: float,
) -> tuple[str, str, dict] | None:
    overlap = _overlap_slices(part_a, part_b)
    if overlap is None:
        return None

    slice_a, slice_b, box = overlap
    image_a = part_a.get("img")
    image_b = part_b.get("img")
    depth_a = part_a.get("depth")
    depth_b = part_b.get("depth")
    if image_a is None or image_b is None or depth_a is None or depth_b is None:
        return None

    alpha_a = image_a[slice_a][..., 3]
    alpha_b = image_b[slice_b][..., 3]
    mask = (alpha_a > alpha_threshold) & (alpha_b > alpha_threshold)
    pixels = int(np.count_nonzero(mask))
    if pixels < min_pixels:
        return None

    scale = _depth_scale(depth_a, depth_b)
    da_raw = float(np.median(depth_a[slice_a][mask]))
    db_raw = float(np.median(depth_b[slice_b][mask]))
    da = da_raw / scale
    db = db_raw / scale
    delta = abs(da - db)
    if delta < depth_margin:
        return None

    tag_a = _tag(part_a)
    tag_b = _tag(part_b)
    if da < db:
        below, above = tag_b, tag_a
    else:
        below, above = tag_a, tag_b

    return below, above, {
        "pixels": pixels,
        "box": list(box),
        "depth_median": {tag_a: da, tag_b: db},
        "depth_median_raw": {tag_a: da_raw, tag_b: db_raw},
        "depth_scale": scale,
        "delta": delta,
    }


def _source_color_edge(
    part_a: dict,
    part_b: dict,
    fullpage_rgba: np.ndarray,
    *,
    alpha_threshold: int,
    source_alpha_threshold: int,
    min_pixels: int,
    min_diff_gap: float,
    ratio_threshold: float,
) -> tuple[str, str, dict] | None:
    overlap = _overlap_slices(part_a, part_b)
    if overlap is None:
        return None

    slice_a, slice_b, box = overlap
    x0, y0, x1, y1 = box
    image_a = part_a.get("img")
    image_b = part_b.get("img")
    if image_a is None or image_b is None:
        return None

    source = fullpage_rgba[y0:y1, x0:x1]
    alpha_a = image_a[slice_a][..., 3]
    alpha_b = image_b[slice_b][..., 3]
    source_alpha = source[..., 3]
    mask = (alpha_a > alpha_threshold) & (alpha_b > alpha_threshold) & (source_alpha > source_alpha_threshold)
    pixels = int(np.count_nonzero(mask))
    if pixels < min_pixels:
        return None

    rgb_source = source[..., :3].astype(np.float32)
    rgb_a = image_a[slice_a][..., :3].astype(np.float32)
    rgb_b = image_b[slice_b][..., :3].astype(np.float32)
    diff_a = float(np.mean(np.abs(rgb_a[mask] - rgb_source[mask])))
    diff_b = float(np.mean(np.abs(rgb_b[mask] - rgb_source[mask])))
    gap = abs(diff_a - diff_b)
    if gap < min_diff_gap:
        return None

    best = min(diff_a, diff_b)
    worst = max(diff_a, diff_b)
    if worst <= 1e-6 or best / worst > ratio_threshold:
        return None

    tag_a = _tag(part_a)
    tag_b = _tag(part_b)
    if diff_a < diff_b:
        below, above = tag_b, tag_a
    else:
        below, above = tag_a, tag_b

    return below, above, {
        "pixels": pixels,
        "box": list(box),
        "mean_abs_rgb_diff": {tag_a: diff_a, tag_b: diff_b},
        "gap": gap,
        "ratio": best / worst,
    }


def _add_evidence_edges(
    builder: _EdgeBuilder,
    parts: list[dict],
    fullpage_rgba: np.ndarray | None,
    *,
    alpha_threshold: int,
    min_overlap_pixels: int,
    depth_margin: float,
    use_source_color_evidence: bool,
) -> None:
    for i, part_a in enumerate(parts):
        for part_b in parts[i + 1 :]:
            depth_edge = _local_overlap_depth_edge(
                part_a,
                part_b,
                alpha_threshold=alpha_threshold,
                min_pixels=min_overlap_pixels,
                depth_margin=depth_margin,
            )
            if depth_edge is not None:
                below, above, evidence = depth_edge
                priority = min(75, 45 + int(evidence["delta"] * 300) + int(sqrt(evidence["pixels"]) / 18))
                builder.add(
                    below,
                    above,
                    priority=priority,
                    source="overlap_depth",
                    reason="local overlap depth has a confident front/back gap",
                    evidence=evidence,
                )

            if fullpage_rgba is None or not use_source_color_evidence:
                continue
            color_edge = _source_color_edge(
                part_a,
                part_b,
                fullpage_rgba,
                alpha_threshold=alpha_threshold,
                source_alpha_threshold=220,
                min_pixels=max(192, min_overlap_pixels * 2),
                min_diff_gap=22.0,
                ratio_threshold=0.72,
            )
            if color_edge is not None:
                below, above, evidence = color_edge
                priority = 68
                builder.add(
                    below,
                    above,
                    priority=priority,
                    source="source_color",
                    reason="one layer matches visible source colors much better in the overlap",
                    evidence=evidence,
                )


def _topological_order(
    tags: list[str],
    edges: list[LayerOrderEdge],
    original_index: dict[str, int],
) -> tuple[list[str], list[LayerOrderEdge], list[LayerOrderEdge]]:
    remaining_edges = list(edges)
    dropped: list[LayerOrderEdge] = []

    while True:
        outgoing: dict[str, list[str]] = {tag: [] for tag in tags}
        indegree: dict[str, int] = {tag: 0 for tag in tags}
        for edge in remaining_edges:
            outgoing.setdefault(edge.below, []).append(edge.above)
            indegree[edge.above] = indegree.get(edge.above, 0) + 1

        ready = sorted([tag for tag in tags if indegree.get(tag, 0) == 0], key=lambda tag: original_index[tag])
        ordered: list[str] = []
        while ready:
            tag = ready.pop(0)
            ordered.append(tag)
            for above in sorted(outgoing.get(tag, ()), key=lambda item: original_index[item]):
                indegree[above] -= 1
                if indegree[above] == 0:
                    ready.append(above)
                    ready.sort(key=lambda item: original_index[item])

        if len(ordered) == len(tags):
            return ordered, remaining_edges, dropped

        if not remaining_edges:
            return tags, remaining_edges, dropped

        lowest = min(
            range(len(remaining_edges)),
            key=lambda index: (remaining_edges[index].priority, -original_index[remaining_edges[index].below]),
        )
        dropped.append(remaining_edges.pop(lowest))


def resolve_layer_order(
    parts: list[dict],
    *,
    fullpage_rgba: np.ndarray | None = None,
    alpha_threshold: int = 32,
    min_overlap_pixels: int = 96,
    depth_margin: float = 0.035,
    use_source_color_evidence: bool = False,
) -> tuple[list[dict], LayerOrderReport]:
    """Return PSD parts ordered from bottom to top.

    The baseline remains global median depth. Conservative semantic and local
    overlap edges are then applied as constraints. Ambiguous or conflicting
    relations are dropped instead of forcing a risky reorder.
    """

    if len(parts) < 2:
        tags = [_tag(part) for part in parts]
        return parts, LayerOrderReport(tags, tags, [], [])

    depth_sorted = sorted(parts, key=lambda part: float(part.get("depth_median", 1.0)), reverse=True)
    tags = [_tag(part) for part in depth_sorted]
    original_index = {tag: index for index, tag in enumerate(tags)}
    by_tag = {tag: part for tag, part in zip(tags, depth_sorted)}

    builder = _EdgeBuilder(tags, original_index)
    _add_semantic_edges(builder)
    _add_evidence_edges(
        builder,
        depth_sorted,
        fullpage_rgba,
        alpha_threshold=alpha_threshold,
        min_overlap_pixels=min_overlap_pixels,
        depth_margin=depth_margin,
        use_source_color_evidence=use_source_color_evidence,
    )

    final_tags, applied_edges, topo_dropped = _topological_order(tags, list(builder.edges.values()), original_index)
    final_parts = [by_tag[tag] for tag in final_tags]
    report = LayerOrderReport(
        initial_order=tags,
        final_order=final_tags,
        applied_edges=applied_edges,
        dropped_edges=builder.dropped + topo_dropped,
    )
    return final_parts, report
