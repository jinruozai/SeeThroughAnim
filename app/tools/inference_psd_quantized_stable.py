from __future__ import annotations

import argparse
import importlib.util
import json
import os
import os.path as osp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_HOME = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = PROJECT_HOME / "upstream" / "see-through"
UPSTREAM_SCRIPT = UPSTREAM_DIR / "inference" / "scripts" / "inference_psd_quantized.py"

for path in (PROJECT_HOME, UPSTREAM_DIR / "common", UPSTREAM_DIR / "inference"):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

from app.core.head_crop import compute_stable_head_crop
from app.core.instance_split import DEFAULT_LR_SPLIT_TAGS, split_lr_instances
from app.core.layer_order import resolve_layer_order
from app.core.part_salvage import inspect_missing_parts, salvage_missing_parts

from utils.inference_utils import save_part
from utils.io_utils import load_parts, save_psd


def _load_upstream_quantized():
    spec = importlib.util.spec_from_file_location("upstream_inference_psd_quantized", UPSTREAM_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load upstream script: {UPSTREAM_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


upstream = _load_upstream_quantized()


def _save_head_crop_report(saved: str, report: dict) -> None:
    with open(osp.join(saved, "head_crop.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _part_metadata(part_info: dict) -> dict:
    return _jsonable(
        {
            key: value
            for key, value in part_info.items()
            if key not in {"img", "depth", "mask"}
        }
    )


def _write_json(path: str | Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(data), f, ensure_ascii=False, indent=2)


def assemble_psd_stable(
    saved: str,
    *,
    save_to_psd: bool,
    split_lr: bool,
    split_tags: list[str],
    split_alpha_threshold: int,
    enable_part_salvage: bool = True,
) -> dict:
    optimized_dir = osp.join(saved, "optimized")
    os.makedirs(optimized_dir, exist_ok=True)

    fullpage, _infos, part_dict_list = load_parts(saved, rotate=False)
    tag2pinfo = {part_info["tag"]: part_info for part_info in part_dict_list}

    if enable_part_salvage:
        tag2pinfo, salvage_reports = salvage_missing_parts(
            tag2pinfo,
            alpha_threshold=split_alpha_threshold,
            fullpage_rgba=fullpage,
        )
    else:
        salvage_reports = inspect_missing_parts(
            tag2pinfo,
            alpha_threshold=split_alpha_threshold,
        )

    split_reports = []
    if split_lr:
        tag2pinfo, split_reports = split_lr_instances(
            tag2pinfo,
            tags=split_tags,
            alpha_threshold=split_alpha_threshold,
        )

    for tag in ("nose", "mouth"):
        if tag in tag2pinfo:
            x1, y1, x2, y2 = [int(v) for v in tag2pinfo[tag]["xyxy"]]
            tag2pinfo[tag]["img"][..., :3] = fullpage[y1:y2, x1:x2, :3]

    psd_part_list = []
    for tag in list(tag2pinfo.keys()):
        part_info = save_part(
            tag,
            optimized_dir,
            tag2pinfo[tag],
            save_to_disk=not save_to_psd,
        )
        tag2pinfo[tag] = part_info
        if save_to_psd:
            psd_part_list.append(part_info)

    if "face" in tag2pinfo:
        face_depth = tag2pinfo["face"]["depth_median"]
        for tag in ("nose", "mouth", "eyes"):
            if tag in tag2pinfo and tag2pinfo[tag]["depth_median"] > face_depth:
                tag2pinfo[tag]["depth_median"] = face_depth - 0.001
        for tag in ("earr", "earl", "ears", "ears-r", "ears-l"):
            if tag in tag2pinfo:
                tag2pinfo[tag]["depth_median"] = face_depth + 0.001

    frame_size = fullpage.shape[:2]
    save_dir = osp.dirname(optimized_dir)
    psd_savep = osp.join(osp.dirname(save_dir), osp.basename(save_dir) + ".psd")
    layer_order_report = None
    if save_to_psd:
        psd_part_list, layer_order_report = resolve_layer_order(
            psd_part_list,
            fullpage_rgba=fullpage,
        )
        save_psd(psd_savep, psd_part_list, frame_size[0], frame_size[1])
        save_psd(
            osp.splitext(psd_savep)[0] + "_depth.psd",
            psd_part_list,
            frame_size[0],
            frame_size[1],
            mode="L",
            img_key="depth",
        )
        print(f"psd saved to {psd_savep}")

    metadata = {
        "parts": {tag: _part_metadata(part_info) for tag, part_info in tag2pinfo.items()},
        "frame_size": [int(frame_size[0]), int(frame_size[1])],
        "instance_split": {
            "enabled": bool(split_lr),
            "tags": split_tags,
            "alpha_threshold": int(split_alpha_threshold),
            "reports": [report.to_dict() for report in split_reports],
        },
        "part_salvage": {
            "enabled": bool(enable_part_salvage),
            "alpha_threshold": int(split_alpha_threshold),
            "reports": [report.to_dict() for report in salvage_reports],
        },
        "layer_order": layer_order_report.to_dict() if layer_order_report is not None else None,
    }
    if save_to_psd:
        _write_json(psd_savep + ".json", metadata)
    else:
        _write_json(osp.join(optimized_dir, "info.json"), metadata)
    _write_json(
        osp.join(saved, "instance_split.json"),
        {
            "enabled": bool(split_lr),
            "tags": split_tags,
            "alpha_threshold": int(split_alpha_threshold),
            "reports": [report.to_dict() for report in split_reports],
        },
    )
    if layer_order_report is not None:
        _write_json(osp.join(saved, "layer_order.json"), layer_order_report.to_dict())
    _write_json(
        osp.join(saved, "part_salvage.json"),
        {
            "enabled": bool(enable_part_salvage),
            "alpha_threshold": int(split_alpha_threshold),
            "reports": [report.to_dict() for report in salvage_reports],
        },
    )
    return metadata


def run_layerdiff_stable(
    pipeline,
    imgp: str,
    save_dir: str,
    seed: int,
    num_inference_steps: int,
    resolution: int,
    *,
    source_alpha_threshold: int,
) -> None:
    saved = osp.join(save_dir, osp.splitext(osp.basename(imgp))[0])
    os.makedirs(saved, exist_ok=True)
    input_img = np.array(Image.open(imgp).convert("RGBA"))
    fullpage, pad_size, pad_pos = upstream.center_square_pad_resize(
        input_img,
        resolution,
        return_pad_info=True,
    )
    scale = pad_size[0] / resolution
    Image.fromarray(fullpage).save(osp.join(saved, "src_img.png"))

    rng = upstream.torch.Generator(device=pipeline.unet.device).manual_seed(seed)

    body_tag_list = [
        "front hair",
        "back hair",
        "head",
        "neck",
        "neckwear",
        "topwear",
        "handwear",
        "bottomwear",
        "legwear",
        "footwear",
        "tail",
        "wings",
        "objects",
    ]
    pipeline_output = pipeline(
        strength=1.0,
        num_inference_steps=num_inference_steps,
        batch_size=1,
        generator=rng,
        guidance_scale=1.0,
        prompt=body_tag_list,
        negative_prompt="",
        fullpage=fullpage,
        group_index=0,
    )

    body_images = dict(zip(body_tag_list, pipeline_output.images))
    for tag, rst in body_images.items():
        Image.fromarray(rst).save(osp.join(saved, f"{tag}.png"))

    crop = compute_stable_head_crop(
        input_rgba=input_img,
        fullpage_rgba=fullpage,
        body_images=body_images,
        scale=scale,
        pad_pos=pad_pos,
        source_alpha_threshold=source_alpha_threshold,
    )
    x1, y1, x2, y2 = crop.source_box
    input_head = input_img[y1:y2, x1:x2]
    if input_head.size == 0:
        input_head = input_img
        x1, y1 = 0, 0

    hx1 = int(x1 / scale + pad_pos[0] / scale)
    hy1 = int(y1 / scale + pad_pos[1] / scale)
    ih, iw = input_head.shape[:2]
    input_head, head_pad_size, head_pad_pos = upstream.center_square_pad_resize(
        input_head,
        resolution,
        return_pad_info=True,
    )
    Image.fromarray(input_head).save(osp.join(saved, "src_head.png"))
    _save_head_crop_report(
        saved,
        {
            **crop.to_dict(),
            "input_size": [int(input_img.shape[1]), int(input_img.shape[0])],
            "resolution": int(resolution),
            "scale": float(scale),
            "pad_pos": [int(pad_pos[0]), int(pad_pos[1])],
            "head_input_size": [int(iw), int(ih)],
            "head_pad_size": [int(head_pad_size[0]), int(head_pad_size[1])],
            "head_pad_pos": [int(head_pad_pos[0]), int(head_pad_pos[1])],
        },
    )

    head_tag_list = [
        "headwear",
        "face",
        "irides",
        "eyebrow",
        "eyewhite",
        "eyelash",
        "eyewear",
        "ears",
        "earwear",
        "nose",
        "mouth",
    ]
    pipeline_output = pipeline(
        strength=1.0,
        num_inference_steps=num_inference_steps,
        batch_size=1,
        generator=rng,
        guidance_scale=1.0,
        prompt=head_tag_list,
        negative_prompt="",
        fullpage=input_head,
        group_index=1,
    )

    canvas = np.zeros((resolution, resolution, 4), dtype=np.uint8)
    py1, py2, px1, px2 = (
        np.array(
            [
                head_pad_pos[1],
                head_pad_pos[1] + ih,
                head_pad_pos[0],
                head_pad_pos[0] + iw,
            ]
        )
        / scale
    ).astype(np.int64)
    scale_size = (int(head_pad_size[0] / scale), int(head_pad_size[1] / scale))

    for rst, tag in zip(pipeline_output.images, head_tag_list):
        rst = upstream.smart_resize(rst, scale_size)[py1:py2, px1:px2]
        full = canvas.copy()
        full[hy1 : hy1 + rst.shape[0], hx1 : hx1 + rst.shape[1]] = rst
        Image.fromarray(full).save(osp.join(saved, f"{tag}.png"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local stable quantized inference: LayerDiff body+head -> Marigold depth -> PSD"
    )
    parser.add_argument("--srcp", type=str, default="assets/test_image.png", help="input image")
    parser.add_argument("--save_dir", type=str, default="workspace/layerdiff_output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=1280)
    parser.add_argument("--save_to_psd", action="store_true")
    parser.add_argument(
        "--tblr_split",
        action="store_true",
        help="try split parts (handwear, eyes, etc) into left-right components",
    )
    parser.add_argument("--quant_mode", type=str, default="nf4", choices=["nf4", "none"])
    parser.add_argument("--repo_id_layerdiff", type=str, default=None)
    parser.add_argument("--repo_id_depth", type=str, default=None)
    parser.add_argument("--cpu_offload", action="store_true", default=False)
    parser.add_argument("--no_cpu_offload", action="store_false", dest="cpu_offload")
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--resolution_depth", type=int, default=768)
    parser.add_argument("--group_offload", action="store_true", default=True)
    parser.add_argument("--no_group_offload", action="store_false", dest="group_offload")
    parser.add_argument("--head_crop_strategy", choices=["stable", "upstream"], default="stable")
    parser.add_argument("--head_crop_source_alpha_threshold", type=int, default=10)
    parser.add_argument("--instance_split_lr", action="store_true", default=True)
    parser.add_argument("--no_instance_split_lr", action="store_false", dest="instance_split_lr")
    parser.add_argument(
        "--instance_split_tags",
        default=",".join(DEFAULT_LR_SPLIT_TAGS),
        help="Comma-separated tags to split into -r/-l layers when two confident side groups are found.",
    )
    parser.add_argument("--instance_split_alpha_threshold", type=int, default=24)
    parser.add_argument(
        "--part_salvage",
        action="store_true",
        default=True,
        help="Reassign missing footwear from lower legwear when a conservative candidate is found. Enabled by default.",
    )
    parser.add_argument(
        "--no_part_salvage",
        action="store_false",
        dest="part_salvage",
        help="Disable conservative missing-footwear reassignment.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    repo_map = {
        "nf4": {
            "layerdiff": "24yearsold/seethroughv0.0.2_layerdiff3d_nf4",
            "depth": "24yearsold/seethroughv0.0.1_marigold_nf4",
        },
        "none": {
            "layerdiff": "layerdifforg/seethroughv0.0.2_layerdiff3d",
            "depth": "24yearsold/seethroughv0.0.1_marigold",
        },
    }
    defaults = repo_map[args.quant_mode]
    if args.repo_id_layerdiff is None:
        args.repo_id_layerdiff = defaults["layerdiff"]
    if args.repo_id_depth is None:
        args.repo_id_depth = defaults["depth"]

    srcp = args.srcp
    seed = args.seed
    resolution = args.resolution
    num_inference_steps = args.num_inference_steps
    save_dir = args.save_dir
    srcname = osp.basename(osp.splitext(srcp)[0])
    saved = osp.join(save_dir, srcname)

    print(
        "Local stable quantized inference: "
        f"quant_mode={args.quant_mode}, cpu_offload={args.cpu_offload}, "
        f"head_crop_strategy={args.head_crop_strategy}"
    )
    print(f"  Source image: {srcp}")
    print(f"  Save dir: {save_dir}")
    print(f"  Resolution: {resolution}, Steps: {num_inference_steps}, Seed: {seed}")

    upstream.torch.cuda.reset_peak_memory_stats()
    total_t0 = time.time()

    print("\nBuilding LayerDiff3D pipeline...")
    upstream.seed_everything(seed)
    pipeline = upstream.build_layerdiff_pipeline(args)

    print("Running LayerDiff3D (body + head)...")
    layerdiff_t0 = time.time()
    if args.head_crop_strategy == "upstream":
        upstream.run_layerdiff(pipeline, srcp, save_dir, seed, num_inference_steps, resolution)
    else:
        run_layerdiff_stable(
            pipeline,
            srcp,
            save_dir,
            seed,
            num_inference_steps,
            resolution,
            source_alpha_threshold=args.head_crop_source_alpha_threshold,
        )
    layerdiff_time = time.time() - layerdiff_t0
    print(f"  LayerDiff3D done in {layerdiff_time:.1f}s")

    del pipeline
    upstream.torch.cuda.empty_cache()

    print("\nBuilding Marigold depth pipeline...")
    marigold_pipe = upstream.build_marigold_pipeline(args)

    print("Running Marigold depth...")
    marigold_t0 = time.time()
    upstream.run_marigold(marigold_pipe, srcp, save_dir, seed, resolution_depth=args.resolution_depth)
    marigold_time = time.time() - marigold_t0
    print(f"  Marigold done in {marigold_time:.1f}s")

    del marigold_pipe
    upstream.torch.cuda.empty_cache()

    print("\nRunning PSD assembly...")
    psd_t0 = time.time()
    split_tags = [tag.strip() for tag in args.instance_split_tags.split(",") if tag.strip()]
    assemble_psd_stable(
        saved,
        save_to_psd=args.save_to_psd,
        split_lr=args.instance_split_lr or args.tblr_split,
        split_tags=split_tags,
        split_alpha_threshold=args.instance_split_alpha_threshold,
        enable_part_salvage=args.part_salvage,
    )
    psd_time = time.time() - psd_t0
    print(f"  PSD assembly done in {psd_time:.1f}s")

    total_time = time.time() - total_t0
    stats = {
        "quant_mode": args.quant_mode,
        "peak_vram_gb": upstream.torch.cuda.max_memory_allocated() / 1024**3,
        "layerdiff_time_s": layerdiff_time,
        "marigold_time_s": marigold_time,
        "psd_time_s": psd_time,
        "total_time_s": total_time,
        "head_crop_strategy": args.head_crop_strategy,
        "instance_split_lr": bool(args.instance_split_lr or args.tblr_split),
        "instance_split_tags": split_tags,
        "part_salvage": bool(args.part_salvage),
    }
    print(f"\n{'=' * 60}")
    print(json.dumps(stats, indent=2))
    print(f"{'=' * 60}")
    with open(osp.join(saved, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f'Stats saved to {osp.join(saved, "stats.json")}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
