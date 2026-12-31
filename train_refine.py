#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import random
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from glob import glob
from pathlib import Path
from random import randint
from tempfile import TemporaryDirectory

import lpips
import numpy as np
import torch
from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import network_gui, render
from scene import GaussianModel, Scene
from scene.cameras import Camera
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, l1_loss_weighted, l2_loss_weighted, lpips_loss, ssim
from utils.scene_utils import render_training_image
from utils.timer import Timer

to8b = lambda x: (255 * np.clip(x.cpu().numpy(), 0, 1)).astype(np.uint8)

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def final_snapshot_path(scene: Scene, iteration: int):
    destination = Path(scene.model_path) / "point_cloud" / f"iteration_{iteration}"
    if os.path.lexists(destination):
        raise FileExistsError(f"Refusing to overwrite {destination}; use a fresh --model_path.")
    return destination


def save_final_gaussians(scene: Scene, iteration: int):
    destination = final_snapshot_path(scene, iteration)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".refine-", dir=destination.parent) as directory:
        staged = Path(directory) / "snapshot"
        staged.mkdir()
        scene.gaussians.save_ply(str(staged / "point_cloud.ply"))
        scene.gaussians.save_deformation(str(staged))
        if os.path.lexists(destination):
            raise FileExistsError(f"Refinement output appeared during save: {destination}")
        staged.rename(destination)


def scene_reconstruction(
    dataset: ModelParams,
    opt: OptimizationParams,
    hyper: ModelHiddenParams,
    pipe: PipelineParams,
    testing_iterations: "list[int]",
    saving_iterations: "list[int]",
    checkpoint_iterations: "list[int]",
    checkpoint: str,
    debug_from: int,
    gaussians: GaussianModel,
    scene: Scene,
    stage: str,
    tb_writer,
    train_iter: int,
    timer: Timer,
):
    first_iter = 0

    gaussians.training_setup(opt)
    if checkpoint:
        info = os.path.basename(checkpoint).replace(".pth", "").split("_")
        ckpt_stage, ckpt_iter = info[:2]
        if ckpt_stage == "best":
            ckpt_stage = "fine"
        assert ckpt_stage in ("coarse", "fine")
        if ckpt_stage == stage:
            print(f"Loading checkpoint: {checkpoint}")
            (model_params, first_iter) = torch.load(checkpoint)
            # assert first_iter == int(ckpt_iter)
            first_iter = int(ckpt_iter)
            if first_iter < 0:
                raise ValueError(f"Invalid checkpoint iteration: {first_iter}")
            gaussians.restore(model_params, opt)

    max_iter_refine = 15000
    offset_iter = 5000
    iter_range = range(first_iter, min(train_iter, first_iter + max_iter_refine))
    if stage == "fine":
        if not iter_range:
            raise ValueError(f"No refinement iterations: checkpoint at {first_iter}, target {train_iter}")
        final_snapshot_path(scene, iter_range.stop)

    gaussians._xyz.requires_grad = False
    # gaussians._features_dc.requires_grad = False
    # gaussians._features_rest.requires_grad = False
    gaussians._opacity.requires_grad = False
    gaussians._scaling.requires_grad = False
    gaussians._rotation.requires_grad = False
    if hyper.do:
        from scene.deformation import initialize_weights

        gaussians._deformation.deformation_net.opacity_deform.apply(initialize_weights)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    if opt.lambda_lpips != 0:
        lpips_model = lpips.LPIPS(net="alex", verbose=False).cuda()
    progress_bar = tqdm(iter_range, desc=f"Training-{stage}", dynamic_ncols=True)
    first_iter += 1
    video_cams = scene.getVideoCameras()

    with open(os.path.join(dataset.source_path, "prompt.txt"), "r") as f:
        text = f.read().strip()

    def get_camera_weight(camera_center, enable=True):
        if not enable:
            return 1.0
        camera_center_0 = torch.tensor([3.8222912231445623, -1.1790206976436188, 0.0]).to(camera_center)
        camera_distance = torch.norm(camera_center - camera_center_0) / 8  # nomralize
        return torch.sin(torch.pi * camera_distance).clamp(0, 1).item()

    for iteration in iter_range:
        gaussians.train()
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                (
                    custom_cam,
                    do_training,
                    pipe.convert_SHs_python,
                    pipe.compute_cov3D_python,
                    keep_alive,
                    scaling_modifer,
                    ts,
                ) = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer, stage="stage")[
                        "render"
                    ]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, min=0, max=1.0) * 255)
                        .byte()
                        .permute(1, 2, 0)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration + (offset_iter - first_iter), opt.stop_deform)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras()
            batch_size = 1
            viewpoint_stack_loader = DataLoader(
                viewpoint_stack, batch_size=batch_size, shuffle=True, num_workers=opt.num_workers, collate_fn=list
            )
            loader = iter(viewpoint_stack_loader)
        if opt.dataloader:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                print("reset dataloader")
                batch_size = 1
                loader = iter(viewpoint_stack_loader)
                viewpoint_cams = next(loader)
            idx = viewpoint_cams[0].uid
        else:
            idx = randint(0, len(viewpoint_stack) - 1)
            viewpoint_cams = [viewpoint_stack[idx]]
            assert viewpoint_cams[0].uid == idx
        viewpoint_cams: "list[Camera]"

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        for viewpoint_cam in viewpoint_cams:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, stage=stage)
            image, viewspace_point_tensor, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )
            images.append(image.unsqueeze(0))
            gt_image = viewpoint_cam.original_image.cuda()
            gt_images.append(gt_image.unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)

        H, W = viewpoint_cam.image_height, viewpoint_cam.image_width
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        image_tensor = torch.cat(images, 0)
        gt_image_tensor = torch.cat(gt_images, 0)

        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor)
        # Ll1 = l2_loss(image, gt_image)
        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        # norm

        loss = torch.zeros_like(Ll1)
        if stage == "fine" and hyper.time_smoothness_weight != 0:
            # tv_loss = 0
            tv_loss = gaussians.compute_regulation(
                hyper.time_smoothness_weight, hyper.plane_tv_weight, hyper.l1_time_planes
            )
            loss += tv_loss
        if opt.lambda_dssim != 0:
            ssim_loss = ssim(image_tensor, gt_image_tensor.to(image_tensor))
            loss += opt.lambda_dssim * (1.0 - ssim_loss)
        if opt.lambda_lpips != 0:
            lpipsloss = lpips_loss(image_tensor, gt_image_tensor.to(image_tensor), lpips_model)
            loss += opt.lambda_lpips * lpipsloss
        if opt.lambda_sds != 0:
            from guidance.sdxl_utils import get_sds_loss

            loss_sds = get_sds_loss(torch.clamp(image_tensor, 0.0, 1.0))
            loss += opt.lambda_sds * loss_sds
        if opt.lambda_diffusion != 0:
            from guidance.sdxl_utils import get_diffusion_loss

            # loss_diffusion = get_diffusion_loss(torch.clamp(image_tensor, 0.0, 1.0))
            camera_weight = get_camera_weight(viewpoint_cam.camera_center, enable=False)
            # if camera_weight < 0.7:
            #     continue
            loss_diffusion = camera_weight * get_diffusion_loss(
                torch.clamp(image_tensor, 0.0, 1.0),
                gt_image_tensor.to(image_tensor),
                text=text,
                strength_step=opt.refine_step,
                uid=viewpoint_cam.uid,
                view_index=getattr(viewpoint_cam, "view_index", None),
                refine_seed=None if opt.refine_seed == -1 else opt.refine_seed,
            )
            loss += opt.lambda_diffusion * loss_diffusion
        loss += Ll1 * 0

        if torch.isnan(loss):
            # breakpoint()
            raise RuntimeError("Loss is NaN")
        loss.backward()
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {"Loss": f"{ema_loss_for_log:.{7}f}", "psnr": f"{psnr_:.{2}f}", "point": f"{total_point}"}
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            training_report(
                tb_writer,
                iteration + 1 - first_iter,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                [pipe, background],
                stage,
            )
            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, stage)
            if dataset.render_process:
                if (
                    (iteration < 1000 and iteration % 10 == 1)
                    or (iteration < 3000 and iteration % 50 == 1)
                    or (iteration < 10000 and iteration % 100 == 1)
                    or (iteration < 60000 and iteration % 100 == 1)
                ):

                    render_training_image(
                        scene,
                        gaussians,
                        video_cams,
                        render,
                        pipe,
                        background,
                        stage,
                        iteration - 1,
                        timer.get_elapsed_time(),
                    )
                    # total_images.append(to8b(temp_image).transpose(1,2,0))
            timer.start()
            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                if stage == "coarse":
                    opacity_threshold = opt.opacity_threshold_coarse
                    densify_threshold = opt.densify_grad_threshold_coarse
                else:
                    opacity_threshold = opt.opacity_threshold_fine_init - iteration * (
                        opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after
                    ) / (opt.densify_until_iter)
                    densify_threshold = opt.densify_grad_threshold_fine_init - iteration * (
                        opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after
                    ) / (opt.densify_until_iter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                    gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)
                if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                    gaussians.prune(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)

                if iteration % opt.opacity_reset_interval == 0 or (
                    dataset.white_background and iteration == opt.densify_from_iter
                ):
                    print("reset opacity")
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + f"/{stage}_" + str(iteration) + ".pth")

    if stage == "fine":
        final_iteration = iter_range.stop
        print(f"\n[ITER {final_iteration}] Saving final refined Gaussians")
        with torch.no_grad():
            save_final_gaussians(scene, final_iteration)
        return final_iteration


def training(
    dataset,
    hyper,
    opt,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    expname,
):
    # first_iter = 0
    tb_writer = prepare_output_and_logger(expname)
    hyper.render_ref_time = -1
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    timer = Timer()
    scene = Scene(dataset, gaussians, load_coarse=None, load_iteration=args.load_iteration)
    timer.start()
    if checkpoint is None or os.path.basename(checkpoint).split("_")[0] == "coarse":
        scene_reconstruction(
            dataset,
            opt,
            hyper,
            pipe,
            testing_iterations,
            saving_iterations,
            checkpoint_iterations,
            checkpoint,
            debug_from,
            gaussians,
            scene,
            "coarse",
            tb_writer,
            opt.coarse_iterations,
            timer,
        )
    return scene_reconstruction(
        dataset,
        opt,
        hyper,
        pipe,
        testing_iterations,
        saving_iterations,
        checkpoint_iterations,
        checkpoint,
        debug_from,
        gaussians,
        scene,
        "fine",
        tb_writer,
        opt.iterations,
        timer,
    )


def prepare_output_and_logger(expname):
    if not args.model_path:
        # if os.getenv('OAR_JOB_ID'):
        #     unique_str=os.getenv('OAR_JOB_ID')
        # else:
        #     unique_str = str(uuid.uuid4())
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
    # Set up output folder
    print(f"Output folder: {args.model_path}")
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


@torch.no_grad()
def training_report(
    tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc, renderArgs, stage
):
    if tb_writer:
        tb_writer.add_scalar(f"{stage}/train_loss_patches/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar(f"{stage}/train_loss_patchestotal_loss", loss.item(), iteration)
        tb_writer.add_scalar(f"{stage}/iter_time", elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        scene.gaussians.eval()
        validation_configs = (
            {
                "name": "test",
                "cameras": [scene.getTestCameras()[idx % len(scene.getTestCameras())] for idx in range(10, 5000, 299)],
            },
            {
                "name": "train",
                "cameras": [
                    scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(10, 5000, 299)
                ],
            },
        )

        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, stage=stage, *renderArgs)["render"], 0.0, 1.0
                    )
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(
                            stage + "/" + config["name"] + "_view_{}/render".format(viewpoint.image_name),
                            image[None],
                            global_step=iteration,
                        )
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(
                                stage + "/" + config["name"] + "_view_{}/ground_truth".format(viewpoint.image_name),
                                gt_image[None],
                                global_step=iteration,
                            )
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config["name"], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(stage + "/" + config["name"] + "/loss_viewpoint - l1_loss", l1_test, iteration)
                    tb_writer.add_scalar(stage + "/" + config["name"] + "/loss_viewpoint - psnr", psnr_test, iteration)
                # if config["name"] == "test" and stage == "fine":
                #     scene.save_best(iteration, psnr_test.item())

        if tb_writer:
            tb_writer.add_histogram(f"{stage}/scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar(f"{stage}/total_points", scene.gaussians.get_xyz.shape[0], iteration)
            tb_writer.add_scalar(
                f"{stage}/deformation_rate",
                scene.gaussians._deformation_table.sum() / scene.gaussians.get_xyz.shape[0],
                iteration,
            )
            tb_writer.add_histogram(
                f"{stage}/scene/motion_histogram",
                scene.gaussians._deformation_accum.mean(dim=-1) / 100,
                iteration,
                max_bins=500,
            )

        torch.cuda.empty_cache()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    setup_seed(6666)
    # Set up command line argument parser
    # torch.set_default_tensor_type('torch.FloatTensor')
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    hp = ModelHiddenParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    gpu_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip()[0])
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000 + gpu_id)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[i * 50 for i in range(2000)])
    parser.add_argument(
        "--save_iterations",
        nargs="+",
        type=int,
        default=[2000, 3000, 7_000, 8000, 9000, 14000, 20000, 30_000, 45000, 60000],
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--checkpoint_iterations", nargs="+", type=int, default=[3000, 6000, 10000, 20000, 30000, 60000]
    )
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--load_iteration", type=int, default=None)
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--configs", type=str, default="")

    args = parser.parse_args(sys.argv[1:])
    assert os.path.exists(args.start_checkpoint)
    if os.path.isdir(args.start_checkpoint):
        ckpts = sorted(glob(os.path.join(args.start_checkpoint, "best_*.pth")))
        if ckpts:
            args.start_checkpoint = ckpts[-1]
        else:
            raise FileNotFoundError(f"No best checkpoint found in {args.start_checkpoint}")
    print(f"Starting from checkpoint: {args.start_checkpoint}")
    if args.configs:
        import mmcv

        from utils.params_utils import merge_hparams

        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    # print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    final_iteration = training(
        lp.extract(args),
        hp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args.expname,
    )

    # All done
    print("\nTraining complete.")

    torch.cuda.empty_cache()
    script_dir = Path(__file__).resolve().parent
    render_cmd = [
        sys.executable, str(script_dir / "render.py"), "--model_path", args.model_path,
        "--iteration", str(final_iteration), "--render_ref_time", "0",
    ]
    if args.configs:
        render_cmd.extend(["--configs", args.configs])
    for flag in ("predict_transient", "predict_color_deform", "convert_SHs_python", "do", "gs2d"):
        if getattr(args, flag):
            render_cmd.append(f"--{flag}")
    subprocess.run(render_cmd, shell=False, check=True)
    metrics_path = script_dir / "metrics.py"
    if metrics_path.is_file():
        subprocess.run([sys.executable, str(metrics_path), "--model_path", args.model_path], shell=False, check=True)
