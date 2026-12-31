"""Score saved EG4D test renders; this is not the full paper benchmark."""

import argparse
import json
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def stat_stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def path_stamp(path):
    try:
        return stat_stamp(path.stat())
    except FileNotFoundError:
        if path.is_symlink():
            raise
        return None


def require_unchanged(path, before, after):
    if before != after:
        raise ValueError(f"{path}: render output changed during evaluation; wait for rendering to finish and retry")


def frame_names(directory, initial):
    initial[directory] = path_stamp(directory)
    names = set()
    for path in directory.iterdir():
        if path.suffix.lower() == ".png":
            initial[path] = path_stamp(path)
            names.add(path.name)
    if not names:
        raise ValueError(f"{directory}: no PNG frames")
    return names


def matched_frames(directory, expected_frames, initial):
    renders = frame_names(directory / "renders", initial)
    gt = frame_names(directory / "gt", initial)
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


def check_video_count(path, num_frames):
    from imageio_ffmpeg import count_frames_and_secs

    try:
        video_frames, _ = count_frames_and_secs(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{path}: cannot count video frames: {exc}") from exc
    if video_frames != num_frames:
        raise ValueError(f"{path}: video has {video_frames} frames, found {num_frames} matched PNG pairs")


def read_frame(path, stamp):
    try:
        with path.open("rb") as stream:
            require_unchanged(path, stamp, stat_stamp(os.fstat(stream.fileno())))
            with Image.open(stream) as image:
                if image.format != "PNG" or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"{path}: expected a single RGB PNG")
                frame = to_tensor(image).unsqueeze(0)
            require_unchanged(path, stamp, stat_stamp(os.fstat(stream.fileno())))
            return frame
    except OSError as exc:
        raise ValueError(f"{path}: cannot decode frame: {exc}") from exc


def json_scores(scores):
    return {metric: "Infinity" if value == math.inf else value for metric, value in scores.items()}


@torch.inference_mode()
def evaluate(model_path, device, expected_frames):
    test = model_path / "test"
    initial = {test: path_stamp(test)}
    methods = {}
    for directory in sorted(test.glob("ours_*")):
        initial[directory] = path_stamp(directory)
        video = directory / "video_rgb.mp4"
        initial[video] = path_stamp(video)
        methods[directory] = matched_frames(directory, expected_frames, initial)
    if not methods:
        raise ValueError(f"{test}: no ours_* render directories")

    count_sources = {}
    for directory, names in methods.items():
        video = directory / "video_rgb.mp4"
        sources = ["--expected_frames"] if expected_frames is not None else []
        if initial[video] is not None:
            check_video_count(video, len(names))
            sources.append(video.name)
        count_sources[directory] = sources

    import lpips
    from utils.image_utils import psnr
    from utils.loss_utils import lpips_loss, ssim

    criterion = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
    iterations = {}
    for directory, names in methods.items():
        per_frame = {}
        totals = dict.fromkeys(("psnr_db", "ssim", "lpips"), 0.0)
        for name in names:
            render_path, gt_path = directory / "renders" / name, directory / "gt" / name
            render = read_frame(render_path, initial[render_path])
            gt = read_frame(gt_path, initial[gt_path])
            if render.shape != gt.shape:
                raise ValueError(f"{directory}/{name}: render and gt sizes differ: {render.shape} vs {gt.shape}")
            render, gt = render.to(device), gt.to(device)
            # Copy all three scalars together instead of synchronizing CUDA three times per frame.
            values = torch.stack((
                psnr(render, gt).reshape(()),
                ssim(render, gt),
                lpips_loss(render * 2 - 1, gt * 2 - 1, criterion),
            ))
            scores = dict(zip(totals, values.tolist()))
            for metric, value in scores.items():
                if not math.isfinite(value) and not (metric == "psnr_db" and value == math.inf):
                    raise ValueError(f"{directory}/{name}: non-finite {metric}: {value}")
                totals[metric] += value
            per_frame[name] = json_scores(scores)
        iterations[directory.name] = {
            "num_frames": len(names),
            "frame_count_verified_by": count_sources[directory],
            "mean": json_scores({metric: total / len(names) for metric, total in totals.items()}),
            "per_frame": per_frame,
        }
    for path, stamp in initial.items():
        require_unchanged(path, stamp, path_stamp(path))
    return {
        "aggregation": "unweighted mean of per-frame scores, separately for each iteration",
        "psnr_ssim_input_range": [0, 1],
        "lpips": {"network": "alex", "version": "0.1", "input_range": [-1, 1]},
        "iterations": iterations,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            'Writes JSON to stdout. Infinite PSNR is encoded as the string "Infinity". '
            'Checks video_rgb.mp4 frame counts when present. Without a video or --expected_frames, '
            'missing or stale PNG tails shared by renders and gt cannot be detected.'
        ),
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
