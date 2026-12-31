# EG4D gallery

[Project home](../README.md) · [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4c2eb991688a73864e42270d9246d4cb-Abstract-Conference.html) · [Run a paper clip](#start-from-a-paper-clip)

**Looking for the paper's 4D renders?** [Play the authors' short demo](https://qiisun.github.io/assets/video/iclr25-eg4d.mp4) or open `supplementary-EG4D/EG4D-video.mp4` at **01:07** in the [ICLR supplement](https://proceedings.iclr.cc/paper_files/paper/2025/file/4c2eb991688a73864e42270d9246d4cb-Supplemental-Conference.zip) (82 MiB ZIP).

## Single-view refinement

We ran SDXL-Turbo on six single-view clips from the supplement. The GIFs show the resulting refinement targets, **not** renders from a trained 4D model. The figure numbers point to the same subjects in the paper.

<p align="center">
  <img src="../assets/astronaut-horse.gif" width="48%" alt="An astronaut riding a white horse">
  <img src="../assets/bear-armor.gif" width="48%" alt="A brown bear in steel armor"><br>
  <strong>Astronaut on horseback</strong> (Fig. 7) · <strong>Armored bear</strong> (Fig. 18)
</p>

<p align="center">
  <img src="../assets/monkey-tiger.gif" width="96%" alt="A monkey riding a red bicycle and a tiger playing an acoustic guitar"><br>
  <strong>Monkey on a bicycle</strong> (Fig. 3) · <strong>Tiger with a guitar</strong> (Figs. 3 and 8)
</p>

<p align="center">
  <img src="../assets/refinement.gif" width="96%" alt="A cat in a blue coat and a rabbit in a red robe"><br>
  <strong>Cat in a blue coat</strong> · <strong>Rabbit in a red robe</strong>
</p>

<details>
<summary>How the previews were generated · inputs, prompts and settings</summary>

The filenames below match `supplementary-EG4D/videos/svd/` in the ZIP, including the spelling of `monky` and `tigger`. The bear clip came from CogVideoX-I2V, as noted in Figure 18.

| Input video | Frames | Prompt used for this run |
| --- | ---: | --- |
| `astronaut-horse.mp4` | 25 | an astronaut riding a white horse on a white background |
| `bear-armor-cogvideox.mp4` | 24 | a brown bear wearing steel armor on a white background |
| `monky-bike.mp4` | 25 | a monkey riding a red bicycle |
| `tigger-guitar.mp4` | 25 | a tiger playing an acoustic guitar on a white background |
| `cat.mp4` | 25 | a cat on a white background |
| `rabbit-svd.mp4` | 25 | a rabbit on a white background |

We ran [`train_step_diffusion`](../guidance/sdxl_utils.py) on each 576 × 576 frame with [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304) and the [FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd). We reset the seed to 42 per clip and used `view_index=1`, `refine_seed=42`, `step=10` (strength 0.11) and `guidance_scale=0`.

Each source frame served as `ref_image`. To isolate target generation, we used `pred_rgb = 0.93 * ref_image` in place of a Gaussian render and disabled masking (`pred_mask=False`). We exported the targets at 384 × 384 per subject and 10 fps, without view synthesis or Gaussian optimization. Powered by Stability AI.

</details>

## Start from a paper clip

For a **full 4D run**, [install EG4D](../README.md#installation) and [download SV3D-P](../README.md#pretrained-checkpoints). The supplied clips replace only the image-to-video step. Extract the ZIP into `data/` and run this from the repository root:

```bash
name=monkey-bike
python prepare_dataset.py \
    --video_path "./data/supplementary-EG4D/videos/svd/monky-bike.mp4" \
    --output_dir "./data/${name}" --ref --ref_ema --ref_strength 0.5
```

Continue with [Stage II](../README.md#stage-ii-coarse-4d-reconstruction) and [Stage III](../README.md#stage-iii-diffusion-refinement), replacing `name=luigi` with `name=monkey-bike` in both commands. Before Stage III, put `a monkey riding a red bicycle` in `data/monkey-bike/multiviews/prompt.txt`.
