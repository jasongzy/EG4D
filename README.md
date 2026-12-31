<h1 align="center">EG4D</h1>

<p align="center">
  <strong>Explicit Generation of 4D Object without Score Distillation</strong><br>
  ICLR 2025
</p>

<p align="center">
  <a href="https://qiisun.github.io/">Qi Sun</a><sup>*</sup> ·
  <a href="https://jasongzy.github.io/">Zhiyang Guo</a><sup>*</sup> ·
  <a href="http://raywzy.com/">Ziyu Wan</a> ·
  <a href="https://nathanyanjing.github.io/">Jing Nathan Yan</a> ·
  <a href="https://shengming-yin.github.io/">Shengming Yin</a><br>
  <a href="http://staff.ustc.edu.cn/~zhwg/">Wengang Zhou</a><sup>†</sup> ·
  <a href="https://www.cityu.edu.hk/stfprofile/jingliao.htm">Jing Liao</a><sup>†</sup> ·
  <a href="http://staff.ustc.edu.cn/~lihq/en/">Houqiang Li</a><br>
  <sub>* Equal contribution &nbsp; † Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://proceedings.iclr.cc/paper_files/paper/2025/hash/4c2eb991688a73864e42270d9246d4cb-Abstract-Conference.html"><strong>Paper</strong></a> ·
  <a href="https://arxiv.org/abs/2405.18132">arXiv</a> ·
  <a href="https://qiisun.github.io/assets/video/iclr25-eg4d.mp4"><strong>4D demo</strong></a> ·
  <a href="./gallery/README.md"><strong>Gallery</strong></a> ·
  <a href="#installation">Install</a> ·
  <a href="#pretrained-checkpoints">Checkpoints</a> ·
  <a href="#usage">Quick start</a> ·
  <a href="#citation">Cite</a>
</p>

<p align="center">
  <a href="./gallery/README.md"><img src="./assets/monkey-tiger.gif" width="768" alt="Single-view refinement previews of a monkey riding a bicycle and a tiger playing guitar"></a><br>
  <strong>Figure 3 subjects</strong> · Single-view SDXL-Turbo refinement targets, not 4D renders.<br>
  <a href="./gallery/README.md">See all six previews and how they were made →</a> · <sub>Powered by Stability AI</sub>
</p>

EG4D turns a single image into a moving 3D object you can render from different viewpoints. It generates motion and camera views, fits a dynamic Gaussian representation, then refines the result with an image diffusion model.

![EG4D pipeline: generate multi-view videos, reconstruct a 4D object, then refine its appearance](./assets/framework.png)

**Watch the paper results:** [Play the short 4D demo](https://qiisun.github.io/assets/video/iclr25-eg4d.mp4) or [download the ICLR supplement](https://proceedings.iclr.cc/paper_files/paper/2025/file/4c2eb991688a73864e42270d9246d4cb-Supplemental-Conference.zip) (82 MiB ZIP). In `supplementary-EG4D/EG4D-video.mp4`, jump to **01:07** for the authors' 4D renders.

## Installation

Use a CUDA-capable GPU and install FFmpeg for video processing. Clone both customized submodules with the repository:

```bash
git clone --recursive https://github.com/jasongzy/EG4D.git eg4d
cd eg4d
conda create -n eg4d python=3.10
conda activate eg4d

conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
pip install -e ./submodules/generative-models
pip install -e ./submodules/diffusers
```

## Pretrained checkpoints

| Stage | Hugging Face model | How it is loaded |
| --- | --- | --- |
| I: image to video | [SVD-XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) | `svd_xt.safetensors` for `--version svd_xt` |
| I: video to orbit views | [SV3D-P](https://huggingface.co/stabilityai/sv3d) | `sv3d_p.safetensors` (access required) |
| I: image conditioning | [OpenCLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) | Loaded by OpenCLIP |
| III: image refinement | [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) and [FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | Loaded by Diffusers on first use |

Request access on the SV3D model page and sign in with `hf auth login` (`huggingface-cli login` on older clients). From the repository root, download the two sampler files (about 18 GiB total):

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download

dest = "submodules/generative-models/checkpoints"
hf_hub_download("stabilityai/sv3d", "sv3d_p.safetensors", local_dir=dest)
hf_hub_download("stabilityai/stable-video-diffusion-img2vid-xt", "svd_xt.safetensors", local_dir=dest)
PY
```

If you already have a single-view video, skip the SVD-XT download. You still need SV3D-P to generate the other views. Stage II produces the scene-specific `fine_30000.pth` used by Stage III.

## Usage

Run each stage from the repository root. The example uses the [included image](./data/images/luigi.png). To start from a paper clip instead, follow the [video instructions](./gallery/README.md#start-from-a-paper-clip) and continue at Stage II.

### Stage I: View & Dynamic Generation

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

This writes the training data to `data/luigi/multiviews/`. Each input frame gets an orbit of 21 views.

<details>
<summary>GPU selection, interpolation and reusing existing views</summary>

`prepare_dataset.py` uses the repository's `submodules/generative-models` by default, or a checkout specified with `--gm_path`. SV3D inherits `CUDA_VISIBLE_DEVICES` unless you pass `--gpu N`. The `--interp` option additionally needs `ffprobe` and RIFE.

Use a fresh output directory (or an empty `multiviews` directory) for a new SV3D run. To reuse existing `multiviews/000000.mp4`, `000001.mp4`, ... orbit videos, pass `--skip_sv3d` with the original `--elevation`. If the views were already extracted, also pass `--skip_process_videos` (and `--interp` for interpolated views).

Each interpolated orbit must contain 84 views. New runs record the frame count and elevation in `multiviews/sampling.json`. For older data without this file, check the elevation yourself; without `dynamic.mp4` as well, a missing tail of the sequence cannot be detected.

</details>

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

Write a one-line description of the subject in `data/luigi/multiviews/prompt.txt` (the directory passed to `-s`). Use the Stage II **fine** checkpoint file below. A directory works only if it contains a `best_*.pth` checkpoint.

```bash
name=luigi
python train_refine.py \
    -s "./data/${name}/multiviews" \
    --configs arguments/sv4d_refine.py \
    --expname "${name}-refine" \
    --start_checkpoint "./output/${name}-coarse/fine_30000.pth" \
    --do
```

**Output:** Stage III automatically renders the final model. Look for `output/luigi-refine/video/ours_<iteration>/video_rgb.mp4` and the individual frames in the adjacent `renders/` directory.

**Optional fixed noise:** Add `--refine_seed 42` to reuse the same SDXL noise across frames of each view, regardless of camera sampling order. Different views use separate random streams. If `view_index` is missing, the camera UID is used instead. Omitting the flag or passing `--refine_seed -1` keeps the original random sampling behavior.

<details>
<summary>Release history</summary>

- 2025-02-14: Code released.
- 2025-01-23: Accepted at ICLR 2025.
- 2024-05-28: Preprint released on arXiv.

</details>

## Citation

```bibtex
@inproceedings{sun2024eg4d,
  title={EG4D: Explicit Generation of 4D Object without Score Distillation},
  author={Qi Sun and Zhiyang Guo and Ziyu Wan and Jing Nathan Yan and Shengming Yin and Wengang Zhou and Jing Liao and Houqiang Li},
  booktitle={ICLR},
  year={2025}
}
```