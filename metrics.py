"""Score saved EG4D test renders; this is not the full paper benchmark."""

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def frame_names(directory):
    names = {path.name for path in directory.iterdir() if path.suffix.lower() == ".png"}
    if not names:
        raise ValueError(f"{directory}: no PNG frames")
    return names


def matched_frames(directory, expected_frames):
    renders = frame_names(directory / "renders")
    gt = frame_names(directory / "gt")
    if renders != gt:
        raise ValueError(
            f"{directory}: PNG filenames differ; missing from gt: {sorted(renders - gt)[:5]}; "
            f"missing from renders: {sorted(gt - renders)[:5]}"
        )
    names = [f"{i:05d}.png" for i in range(len(renders))]
    for name in names:
        if name not in renders:
            raise ValueError(f"{directory}: missing {name}; expected contiguous render.py numbering")
    if expected_frames is not None and len(names) != expected_frames:
        raise ValueError(f"{directory}: expected {expected_frames} frames, found {len(names)}")
    return names


def read_frame(path):
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"{path}: expected a single RGB PNG")
            return to_tensor(image).unsqueeze(0)
    except OSError as exc:
        raise ValueError(f"{path}: cannot decode frame: {exc}") from exc


def json_scores(scores):
    return {metric: "Infinity" if value == math.inf else value for metric, value in scores.items()}


@torch.inference_mode()
def evaluate(model_path, device, expected_frames):
    methods = {
        directory: matched_frames(directory, expected_frames)
        for directory in sorted((model_path / "test").glob("ours_*"))
    }
    if not methods:
        raise ValueError(f"{model_path / 'test'}: no ours_* render directories")

    import lpips
    from utils.image_utils import psnr
    from utils.loss_utils import lpips_loss, ssim

    criterion = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
    iterations = {}
    for directory, names in methods.items():
        per_frame = {}
        totals = dict.fromkeys(("psnr_db", "ssim", "lpips"), 0.0)
        for name in names:
            render = read_frame(directory / "renders" / name)
            gt = read_frame(directory / "gt" / name)
            if render.shape != gt.shape:
                raise ValueError(f"{directory}/{name}: render and gt sizes differ: {render.shape} vs {gt.shape}")
            render, gt = render.to(device), gt.to(device)
            scores = {
                "psnr_db": psnr(render, gt).item(),
                "ssim": ssim(render, gt).item(),
                "lpips": lpips_loss(render * 2 - 1, gt * 2 - 1, criterion).item(),
            }
            for metric, value in scores.items():
                if not math.isfinite(value) and not (metric == "psnr_db" and value == math.inf):
                    raise ValueError(f"{directory}/{name}: non-finite {metric}: {value}")
                totals[metric] += value
            per_frame[name] = json_scores(scores)
        iterations[directory.name] = {
            "num_frames": len(names),
            "mean": json_scores({metric: total / len(names) for metric, total in totals.items()}),
            "per_frame": per_frame,
        }
    return {
        "aggregation": "unweighted mean of per-frame scores, separately for each iteration",
        "psnr_ssim_input_range": [0, 1],
        "lpips": {"network": "alex", "version": "0.1", "input_range": [-1, 1]},
        "iterations": iterations,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Writes JSON to stdout. Infinite PSNR is encoded as the string "Infinity".',
    )
    parser.add_argument("--model_path", required=True, type=Path, help="directory containing test/ours_*")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default: CUDA if available, otherwise CPU")
    parser.add_argument(
        "--expected_frames", type=int, help="require this many frames per iteration to detect missing or stale tail frames"
    )
    args = parser.parse_args()
    if args.expected_frames is not None and args.expected_frames < 1:
        parser.error("--expected_frames must be positive")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu")
    try:
        with redirect_stdout(sys.stderr):
            results = evaluate(args.model_path, device, args.expected_frames)
        print(json.dumps(results, indent=2, allow_nan=False))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"metrics: {exc}\n")


if __name__ == "__main__":
    main()
