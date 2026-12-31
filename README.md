# EG4D: Explicit Generation of 4D Object without Score Distillation (ICLR 2025)

![framework](./assets/framework.png)

> **EG4D: Explicit Generation of 4D Object without Score Distillation**
>
> Qi Sun∗, Zhiyang Guo∗, Ziyu Wan, Jing Nathan Yan, Shengming Yin, Wengang Zhou, Jing Liao, Houqiang Li

<a href='https://arxiv.org/abs/2405.18132v1'><img src='https://img.shields.io/badge/Paper-Arxiv-red'>

## News
+ 2025.2.14: Code released!
+ 2025.1.23: Accepted by ICLR 2025!
+ 2024.5.28: Released on the arXiv!

## Installation

```bash
git clone https://github.com/jasongzy/eg4d --recursive
cd eg4d
conda create -n eg4d python=3.10 
conda activate eg4d

conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt

# install customized modules
pip install -e ./submodules/generative-models
pip install -e ./submodules/diffusers
```

## Usage

Run the examples from the EG4D repository root.

### Stage I: View & Dynamic Generation

For `--version svd_xt`, download `svd_xt.safetensors` from <https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt> to `./submodules/generative-models/checkpoints/svd_xt.safetensors`.

Download SV3D checkpoint from <https://huggingface.co/stabilityai/sv3d> to `./submodules/generative-models/checkpoints/sv3d_p.safetensors`.

```bash
name=luigi
(
    cd ./submodules/generative-models &&
    python scripts/sampling/simple_video_sample.py --version svd_xt --resize \
        --input_path "../../data/images/${name}.png" --output_name "$name"
) &&
python prepare_dataset.py \
    --video_path "./submodules/generative-models/outputs/simple_video_sample/svd_xt/${name}.mp4" \
    --output_dir "./data/${name}" --ref --ref_ema --ref_strength 0.5
```

`prepare_dataset.py` uses the repository's `submodules/generative-models` by default, or a checkout specified with `--gm_path`. SV3D inherits `CUDA_VISIBLE_DEVICES` unless you pass `--gpu N`. Install `ffmpeg` for frame extraction; `--interp` additionally needs `ffprobe` and RIFE.

Use a fresh output directory (or an empty `multiviews` directory) for a new SV3D run. To reuse existing `multiviews/000000.mp4`, `000001.mp4`, ... orbit videos, pass `--skip_sv3d` with the original `--elevation`. If the views were already extracted, also pass `--skip_process_videos` (and `--interp` for interpolated views).

Each SV3D orbit must contain 21 views (84 after interpolation). New runs record the frame count and elevation in `multiviews/sampling.json`. For older data without this file, check the elevation yourself; without `dynamic.mp4` as well, a missing tail of the sequence cannot be detected.

### Stage II: Coarse 4D Reconstruction

```bash
name=luigi
python train.py \
    -s "./data/${name}/multiviews" \
    --configs arguments/sv4d.py \
    --expname "${name}-coarse" \
    --low_res_train
```

### Stage III: Diffusion Refinement

Put a plain-text prompt describing your subject in `prompt.txt` in the dataset directory passed to `-s`. Pass the Stage II **fine** checkpoint file (by default, `fine_30000.pth`); passing a directory only works if it contains a `best_*.pth` checkpoint.

```bash
name=luigi
python train_refine.py \
    -s "./data/${name}/multiviews" \
    --configs arguments/sv4d_refine.py \
    --expname "${name}-refine" \
    --start_checkpoint "./output/${name}-coarse/fine_30000.pth" \
    --do
```

## Citation

```bibtex
@inproceedings{sun2024eg4d,
  title={EG4D: Explicit Generation of 4D Object without Score Distillation},
  author={Qi Sun and Zhiyang Guo and Ziyu Wan and Jing Nathan Yan and Shengming Yin and Wengang Zhou and Jing Liao and Houqiang Li},
  booktitle={ICLR},
  year={2025}
}