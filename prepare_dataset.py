import argparse
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from math import cos, radians, sin
from pathlib import Path
from shlex import join
from tempfile import TemporaryDirectory

import cv2
import imageio
import numpy as np
from tqdm import tqdm


DEFAULT_GM_PATH = Path(__file__).resolve().parent / "submodules" / "generative-models"
SAMPLER_PATH = Path("scripts/sampling/simple_video_sample.py")
INTERP_RATIO = 4
SV3D_VIEWS = 21


def extract_video_keyframes(video_path: str, output_dir: str = None, frame_interval=1, save=True):
    if save:
        os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    frame_index = 0
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % frame_interval == 0 and not (frame == 0).all():
                frames.append(frame)
                if save:
                    frame_path = os.path.join(output_dir, f"{frame_index:06d}.jpg")
                    if not cv2.imwrite(frame_path, frame):
                        raise OSError(f"Cannot write keyframe: {frame_path}")
            frame_index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No usable (non-black) frames in video: {video_path}")
    return frames


def run_command(stage, command, *, cwd=None, env=None, stdout=None):
    if not isinstance(command, list) or not command:
        raise TypeError("Expected a non-empty argument list")
    try:
        return subprocess.run(command, shell=False, check=True, cwd=cwd, env=env, stdout=stdout, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"{stage}: {exc}") from exc


def require_empty_dir(path, hint):
    if path.is_dir() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}. {hint}")
    path.mkdir(parents=True, exist_ok=True)


def preview_frames(videos, repeat=5):
    # The two previews need only a few views per timestamp, not the full 4D grid.
    count = len(videos)
    rotating = [None] * (count * repeat)
    back = []
    for t, video in enumerate(videos):
        orbit = extract_video_keyframes(video, save=False)
        if len(orbit) != SV3D_VIEWS:
            raise ValueError(f"Orbit video {video} has {len(orbit)} usable frames; expected {SV3D_VIEWS}")
        for i in range(t, len(rotating), count):
            rotating[i] = orbit[i // 2 % SV3D_VIEWS]
        back.append(orbit[SV3D_VIEWS // 2])
    return {"4d.mp4": rotating, "back.mp4": back * repeat}


def write_previews(previews, output_dir, fps):
    with TemporaryDirectory(dir=output_dir, prefix=".preview-") as staging:
        for filename, frames in previews.items():
            encoded = Path(staging) / filename
            try:
                with imageio.get_writer(encoded, fps=fps) as writer:
                    for frame in frames:
                        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                # imageio's FFmpeg writer does not always raise when the encoder fails.
                cap = cv2.VideoCapture(str(encoded))
                try:
                    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) != len(frames):
                        raise OSError(f"Encoder did not produce a video with {len(frames)} frames")
                finally:
                    cap.release()
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                raise RuntimeError(f"Writing preview {output_dir / filename}: {exc}") from exc
        for filename in previews:
            (Path(staging) / filename).replace(output_dir / filename)


def orbit_videos(data_dir):
    return sorted(p for p in Path(data_dir).resolve().glob("*.mp4") if p.is_file() and p.stem.isdigit())


def process_videos(
    data_dir: str,
    raw_subdir="raw",
    interp=False,
    interp_subdir="interp",
    interp_ratio=INTERP_RATIO,
    rife_dir="rife-ncnn-vulkan",
    colmap=False,
    verbose=False,
):
    video_paths = orbit_videos(data_dir)
    ffmpeg = ["ffmpeg", "-nostdin", "-n", "-xerror"]
    if not verbose:
        ffmpeg += ["-hide_banner", "-loglevel", "error"]
    stdout = None if verbose else subprocess.DEVNULL
    for input_video in tqdm(video_paths, desc="Processing videos", dynamic_ncols=True, leave=True):
        frame_dir = input_video.with_suffix("")
        input_dir = frame_dir / raw_subdir
        interp_dir = frame_dir / interp_subdir
        colmap_dir = frame_dir / "colmap"
        hint = "Move the existing results aside, or use --skip_process_videos to reuse them."
        require_empty_dir(input_dir, hint)
        if interp:
            require_empty_dir(interp_dir, hint)
        if colmap:
            require_empty_dir(colmap_dir, "Move the existing COLMAP results aside first.")

        run_command(
            f"Extracting views from {input_video}",
            [*ffmpeg, "-i", str(input_video), "frame_%08d.png"],
            cwd=input_dir,
        )
        frame_count = sum(1 for path in input_dir.glob("frame_*.png") if path.is_file())
        if not frame_count:
            raise ValueError(f"No views extracted from {input_video} into {input_dir}")

        if interp:
            rate = run_command(
                f"Reading frame rate of {input_video}",
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=avg_frame_rate", "-of", "csv=p=0", str(input_video)],
                stdout=subprocess.PIPE,
            ).stdout.strip()
            try:
                fps = Fraction(rate)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"Invalid frame rate for {input_video}: {rate!r}") from exc
            if fps <= 0:
                raise ValueError(f"Invalid frame rate for {input_video}: {rate!r}")

            run_command(
                f"Interpolating views from {input_video}",
                [str(Path(rife_dir).resolve() / "rife-ncnn-vulkan"), "-i", str(input_dir),
                 "-o", str(interp_dir), "-m", "rife-v4.6", "-n", str(frame_count * interp_ratio)],
                stdout=stdout,
            )
            run_command(
                f"Encoding interpolated views in {interp_dir}",
                [*ffmpeg, "-framerate", str(fps * interp_ratio), "-i", "%08d.png",
                 "-c:a", "copy", "-crf", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p", "interp.mp4"],
                cwd=interp_dir,
            )

        if colmap:
            colmap_input_dir = interp_dir if interp else input_dir
            run_command(
                f"Running COLMAP for {input_video}",
                ["colmap", "automatic_reconstructor", "--image_path", str(colmap_input_dir),
                 "--workspace_path", str(colmap_dir), "--dense=0", "--single_camera=1"],
                stdout=stdout,
            )


def generate_transform_matrix(num_view=21, elevation_deg=10, r=4):
    theta = radians(elevation_deg)  # 转换为弧度

    output = []
    for i in range(0, num_view):
        # 方位角均分，计算每份的角度增量
        phi_increment = 360 / num_view
        phi_deg = i * phi_increment  # 第一个方位角
        phi = radians(phi_deg)  # 转换为弧度

        # 计算球面坐标系中的坐标
        x = r * cos(theta) * cos(phi)
        y = r * cos(theta) * sin(phi)
        z = r * sin(theta)

        # 相机位置向量
        camera_position = np.array([x, y, z])

        # 为了计算旋转矩阵，定义球心为原点
        origin = np.array([0, 0, 0])

        # 计算从相机位置指向原点的向量
        look_direction = origin - camera_position  # look-at
        look_direction = look_direction / np.linalg.norm(look_direction)  # 单位化
        z = -look_direction
        # 假设上方向为世界坐标系的Z轴
        up_direction = np.array([0, 0, 1])

        # 计算右向量
        right_direction = np.cross(up_direction, z)
        right_direction = right_direction / np.linalg.norm(right_direction)  # 单位化

        # 重新计算正确的上方向
        up_direction = np.cross(z, right_direction)  # z, x --> y

        # 构建旋转矩阵
        rotation_matrix = np.vstack([right_direction, up_direction, z]).T

        # 构建4x4变换矩阵
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = rotation_matrix
        transform_matrix[:3, 3] = camera_position

        output.append(transform_matrix.tolist())
    return output


def create_meta(
    frame_list,
    data_dir,
    image_subdir,
    elevation=0.0,
    organize_by_view=True,
    image_ext="png",
    view_subdir="views",
    restore_subdir="restore",
    expected_views=None,
    verify_images=False,
):
    frame_list = [Path(frame) for frame in frame_list]

    def view_names(frame_dir):
        return sorted(p.name for p in (frame_dir / image_subdir).glob(f"*.{image_ext}") if p.is_file())

    view_list = view_names(frame_list[0])
    if not view_list:
        raise ValueError(f"No .{image_ext} views found in {frame_list[0] / image_subdir}")
    if expected_views is not None:
        prefix = "frame_" if image_subdir == "raw" else ""
        first = 0 if not prefix and view_list[0] == f"00000000.{image_ext}" else 1
        expected = [f"{prefix}{i:08d}.{image_ext}" for i in range(first, first + expected_views)]
        if view_list != expected:
            raise ValueError(f"Expected {expected_views} consecutive views in {frame_list[0] / image_subdir}")
    for frame_dir in frame_list:
        if frame_dir != frame_list[0] and view_names(frame_dir) != view_list:
            raise ValueError(f"View filenames in {frame_dir / image_subdir} do not match "
                             f"{frame_list[0] / image_subdir}")
        if verify_images:
            for view in view_list:
                path = frame_dir / image_subdir / view
                if cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is None:
                    raise ValueError(f"Cannot read reused view: {path}")
    time_list = list(np.linspace(0, 1, len(frame_list)))

    # # Get transform_matrix from colmap-based nerfstudio transforms.json
    # # nerfstudio_json_path = os.path.join(frame_list[0], "transforms.json")
    # nerfstudio_json_path = os.path.join(args.output_dir, "transforms.json")
    # with open(nerfstudio_json_path, "r") as f:
    #     meta = json.load(f)
    # views = meta["frames"]
    # views.sort(key=lambda x: x["file_path"])
    # assert len(view_list) == len(views)
    transform_matrix_list = generate_transform_matrix(num_view=len(view_list), elevation_deg=elevation)

    test_views = (0,)
    data_train = []
    data_test = []
    for i_frame, frame in enumerate(frame_list):
        for i_view, view in enumerate(view_list):
            image_path = os.path.join(frame, image_subdir, view)
            if organize_by_view:
                frame_id = os.path.basename(frame)
                view_id = view.replace(f".{image_ext}", "").replace("frame_", "")
                image_path_new = os.path.join(data_dir, view_subdir, view_id, "images", f"{frame_id}.{image_ext}")
                soft_link(image_path, image_path_new, relpath=True)
                image_path = image_path_new
            restore_path = os.path.join(frame, restore_subdir, view)
            data_dict = {
                "file_path": os.path.splitext(os.path.relpath(image_path, data_dir))[0],
                "restore_path": (
                    os.path.splitext(os.path.relpath(restore_path, data_dir))[0]
                    if os.path.isfile(restore_path)
                    else None
                ),
                "time": time_list[i_frame],
                "time_index": i_frame,
                "view_index": i_view,
                "transform_matrix": transform_matrix_list[i_view],
            }
            if i_view in test_views:
                data_test.append(data_dict)
            else:
                data_train.append(data_dict)
    data_train.sort(key=lambda x: x["file_path"])
    data_test.sort(key=lambda x: x["file_path"])
    return data_train, data_test


def soft_link(src, dst, relpath=False):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if relpath:
        src = os.path.relpath(src, dst.parent)
    if dst.is_symlink():
        if os.readlink(dst) == str(src):
            return
        dst.unlink()
    elif dst.exists():
        raise FileExistsError(f"Refusing to replace a non-symlink: {dst}. Move it aside before retrying.")
    dst.symlink_to(src)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, default="data_train/tiger/tiger3/dynamic.mp4")
    parser.add_argument("--output_dir", type=str, default="data_train/tiger/tiger3_ref_s0.5")
    parser.add_argument("--gm_path", type=Path, default=DEFAULT_GM_PATH,
                        help="generative-models checkout (default: repository submodule)")
    parser.add_argument("--model", type=str, default="sv3d_p")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--elevation", type=float, default=0.0)
    parser.add_argument("--remove_bg", action="store_true", default=False)
    parser.add_argument("--ref", action="store_true", default=False)
    parser.add_argument("--ref_strength", type=float, default=0.5)
    parser.add_argument("--ref_ema", action="store_true", default=False)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--gpu", type=int, help="override CUDA_VISIBLE_DEVICES for SV3D")
    parser.add_argument("--skip_sv3d", action="store_true", default=False)
    parser.add_argument("--skip_process_videos", action="store_true", default=False)
    parser.add_argument("--interp", action="store_true", default=False)
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.skip_process_videos and not args.skip_sv3d:
        parser.error("--skip_process_videos requires --skip_sv3d to reuse the existing videos and views")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".preparing"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Another run may be using {output_dir}. Remove {lock} only if that run stopped.")
    try:
        prepare_dataset(args, output_dir)
    finally:
        lock.rmdir()


def prepare_dataset(args, output_dir):
    DATA_SUBDIR = "multiviews"
    RAW_SUBDIR = "raw"
    INTERP_SUBDIR = "interp"
    VIEW_SUBDIR = "views"
    RESTORE_SUBDIR = "restore/0.177"
    IMAGE_EXT = "png"
    data_dir = output_dir / DATA_SUBDIR
    dynamic_video = output_dir / "dynamic.mp4"
    sampling_info = data_dir / "sampling.json"

    ### Run SV3D for each frame
    if args.skip_sv3d:
        frame_list = orbit_videos(data_dir)
        if not frame_list:
            raise ValueError(f"--skip_sv3d found no numbered orbit videos in {data_dir}")
        if sampling_info.is_file():
            info = json.loads(sampling_info.read_text())
            if not isinstance(info, dict) or not isinstance(info.get("frame_count"), int) or "elevation" not in info:
                raise ValueError(f"Invalid sampling metadata: {sampling_info}")
            if args.elevation != info["elevation"]:
                raise ValueError(f"Existing orbits were sampled with --elevation {info['elevation']}")
            frame_count = info["frame_count"]
        elif dynamic_video.is_file():
            frame_count = len(extract_video_keyframes(dynamic_video, save=False))
        else:
            frame_count = len(frame_list)
        if len(frame_list) != frame_count or any(p.name != f"{i:06d}.mp4" for i, p in enumerate(frame_list)):
            raise ValueError(f"Expected {frame_count} consecutive orbit videos starting at 000000.mp4 in {data_dir}")
    else:
        video_path = Path(args.video_path).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        gm_path = args.gm_path.resolve()
        if not (gm_path / SAMPLER_PATH).is_file():
            raise FileNotFoundError(
                f"SV3D sampler not found: {gm_path / SAMPLER_PATH}. "
                "Initialize the submodule with git submodule update --init --recursive or set --gm_path."
            )
        require_empty_dir(data_dir, "Use a fresh --output_dir or --skip_sv3d to reuse existing videos.")
        frame_count = len(extract_video_keyframes(video_path, data_dir))
        if not dynamic_video.exists() or not video_path.samefile(dynamic_video):
            with TemporaryDirectory(dir=output_dir) as staging:
                copied = Path(staging) / dynamic_video.name
                shutil.copy2(video_path, copied)
                copied.replace(dynamic_video)
        sampling_info.write_text(json.dumps({"frame_count": frame_count, "elevation": args.elevation}))
        cmd = [sys.executable, str(SAMPLER_PATH),
               "--input_path", str(data_dir), "--output_folder", str(data_dir),
               "--version", args.model, "--decoding_t", "1", "--elevations_deg", str(args.elevation)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        if not args.remove_bg:
            cmd += ["--keep_bg"]
        if args.ref:
            cmd += ["--ref"]
        if args.ref_ema:
            cmd += ["--ref_ema"]
        cmd += ["--ref_strength", str(args.ref_strength)]
        env = None if args.gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)}
        print(join(cmd), flush=True)
        run_command(f"SV3D sampling in {gm_path}", cmd, cwd=gm_path, env=env)

        frame_list = [data_dir / f"{i:06d}.mp4" for i in range(frame_count)]
        actual = {path for path in data_dir.glob("*.mp4") if path.is_file()}
        if actual != set(frame_list):
            raise ValueError(
                f"SV3D did not produce the expected sequence of {frame_count} numbered orbit videos in "
                f"{data_dir} (found {len(actual)} MP4 files)"
            )

    previews = preview_frames(frame_list)
    validation_link = data_dir / "transforms_val.json"
    if validation_link.exists() and not validation_link.is_symlink():
        raise FileExistsError(f"Refusing to replace a non-symlink: {validation_link}. Move it aside before retrying.")

    ### Extract images from SV3D results (and optionally perform interpolation & COLMAP)
    if not args.skip_process_videos:
        process_videos(
            data_dir,
            raw_subdir=RAW_SUBDIR,
            interp=args.interp,
            interp_subdir=INTERP_SUBDIR,
            colmap=False,
            verbose=False,
        )

    ### Create D-NeRF like dataset structure
    data_train, data_test = create_meta(
        [path.with_suffix("") for path in frame_list],
        data_dir,
        image_subdir=INTERP_SUBDIR if args.interp else RAW_SUBDIR,
        elevation=args.elevation,
        organize_by_view=True,
        image_ext=IMAGE_EXT,
        view_subdir=VIEW_SUBDIR,
        restore_subdir=RESTORE_SUBDIR,
        expected_views=SV3D_VIEWS * (INTERP_RATIO if args.interp else 1),
        verify_images=args.skip_process_videos,
    )

    write_previews(previews, output_dir, args.fps)

    camera_angle_x = 0.6911112070083618
    with open(os.path.join(data_dir, "transforms_train.json"), "w") as f:
        json.dump({"camera_angle_x": camera_angle_x, "frames": data_train}, f, indent=4, ensure_ascii=False)
    with open(os.path.join(data_dir, "transforms_test.json"), "w") as f:
        json.dump({"camera_angle_x": camera_angle_x, "frames": data_test}, f, indent=4, ensure_ascii=False)
    soft_link("transforms_test.json", validation_link)

    print(f"Done: {data_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        sys.exit(f"prepare_dataset: {exc}")
