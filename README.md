<div align="center">

# HandEdit

### A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing

[Paper](https://arxiv.org/abs/2608.12122) · [Project page](https://handedit.github.io/) · [Dataset](https://huggingface.co/datasets/HandEdit/HandEdit) · [Evaluation toolkit](#evaluation-toolkit)

</div>

<video src="https://handedit.github.io/assets/videos/teaser.mp4?v=15m" autoplay muted loop playsinline controls preload="metadata" poster="https://handedit.github.io/assets/videos/teaser-poster.jpg?v=15m" width="100%" title="HandEdit overview video"></video>

## Overview

HandEdit is a large-scale dataset and benchmark for replacing human hands and arms in egocentric images with specified dexterous robotic embodiments. It provides URDF-conditioned evaluation for both hand-only and hand-arm editing.

| Source datasets | Video clips | Editing instances | Robot embodiments |
|:--:|:--:|:--:|:--:|
| 5 | 100K | 15M+ | 23 |

![HandEdit dataset and benchmark overview](assets/handedit_teaser.png)

[Watch the HandEdit teaser (1:07)](https://handedit.github.io/assets/videos/teaser.mp4?v=15m)

## Dataset and benchmark

HandEdit draws on EgoDex, ARCTIC, OakInk2, HOI4D, and HO-Cap. The selected clips span **200+ scenes**, **600+ objects**, and **300+ tasks**. The benchmark covers 23 robot embodiments across two tracks:

- **Hand-only:** replace the visible human hand with one of [13 standalone robot hands](reference/hand-only/).
- **Hand-Arm:** replace the visible hand and arm with one of [10 hand-arm combinations](reference/hand-arm/).

The [full dataset and release metadata](https://huggingface.co/datasets/HandEdit/HandEdit) are available on Hugging Face.

## Pseudo-GT construction and quality

The pseudo-GT pipeline combines human-region segmentation, background restoration, kinematic retargeting, robot rendering, compositing, and foreground harmonization. Automatic checks and human screening are applied throughout the pipeline.

### Pseudo-GT quality audit

We uniformly sampled 5,000 frames from the 734,864 final non-kept ARCTIC frames and assigned one primary failure cause to each frame.

| Primary failure cause | Count | Share |
|---|---:|---:|
| Hand retargeting | 3,173&nbsp;/&nbsp;5,000 | 63.46% |
| Segmentation | 927&nbsp;/&nbsp;5,000 | 18.54% |
| Background restoration / inpainting | 586&nbsp;/&nbsp;5,000 | 11.72% |
| Rendering / compositing | 314&nbsp;/&nbsp;5,000 | 6.28% |

These percentages describe rejected ARCTIC frames only; they do not estimate residual errors in retained samples or failure rates in the other source datasets.

![Representative failures from the pseudo-GT pipeline](assets/readme/pseudo_gt_failure_examples.png)

### Virtual base for the Hand-Arm track

For each sequence and target embodiment, the robot base is selected once and then fixed for every frame. We evaluate 27 base candidates and discard those with IK-infeasible critical frames, joint-limit violations, or collisions. We inspect the top three valid sequence-level candidates and exclude sequences with no plausible placement.

Each clip is arranged as **human operation · robot third-person view · robot first-person view**.


**ARCTIC** — `s04__box_use_01_view0`, frames 39–326

<video src="https://github.com/user-attachments/assets/1c27b881-719b-4f2e-a9a2-2bb92f1730cf" autoplay muted loop playsinline controls preload="metadata" poster="assets/readme/virtual_base_arctic_accepted_poster.jpg" width="100%" title="Accepted ARCTIC fixed-base placement"></video>

**HO-Cap** — `subject7_20231023_163653`, frames 210–509

<video src="https://github.com/user-attachments/assets/6d25f0a0-c6b2-4240-ae95-f24e20fb6c15" autoplay muted loop playsinline controls preload="metadata" poster="assets/readme/virtual_base_hocap_accepted_poster.jpg" width="100%" title="Accepted HO-Cap fixed-base placement"></video>


### Harmonized pseudo-references

We train a lightweight Harmonizer on 10,000 natural egocentric hand images and apply it to the rendered robot region. It improves lighting, color, and boundary consistency while keeping robot pose and hand-object geometry unchanged. The final harmonized outputs serve as the pseudo-GT references for the official Hand-only and Hand-Arm benchmarks and subsequent experiments. Reference-based metrics use these harmonized outputs, rather than the intermediate unharmonized composites.

[Harmonizer inference wrapper and checkpoint](harmonizer/)

## Human-to-robot editing with LongCat-Image

As one use case, we LoRA-fine-tune LongCat-Image on aligned HandEdit pairs (rank 32, two epochs). The model replaces the human hand with an Inspire robot hand while retaining the object, contact, background, and viewpoint.

![Matched human input and LongCat-Image output](assets/readme/hand_editing_teaser.gif)

<details>
<summary>View all nine matched examples</summary>

![Nine matched human-to-robot editing examples](assets/readme/hand_editing_grid.jpg)

</details>

## Benchmark evaluation

We evaluate 11 representative image editors using generic similarity, VLM judgment, and embodiment-aware measures of hand removal, robot structure and identity, and interaction retention.

![Normalized comparison across the Hand-only and Hand-Arm tracks](assets/radar.png)

## Evaluation toolkit

### Install

```bash
conda create -n handedit-eval python=3.10 -y
conda activate handedit-eval
pip install -r requirements.txt
```

DINOv2 and CLIP checkpoints are not included. Download them separately and pass their local paths to `eval.py`.

<details>
<summary>Manifest format and evaluation commands</summary>

The evaluator reads one JSON object per line:

```json
{"id":"000001","replacement_scope":"hand-only","target_name":"Shadow Hand","src_path":"data/src/000001.png","pred_path":"data/pred/000001.png","gt_path":"data/gt/000001.png","gt_mask_path":"data/gt_mask/000001.png","test_mask_path":"data/pred_mask/000001.png","human_mask_path":"data/human_mask/000001.png","robot_mask_path":"data/robot_mask/000001.png","object_mask_path":"data/object_mask/000001.png","urdf_ref_paths":["data/urdf/shadow/view_0.png","data/urdf/shadow/view_1.png"],"urdf_mask_paths":["data/urdf_mask/shadow/view_0.png","data/urdf_mask/shadow/view_1.png"]}
```

For comparisons with the paper, `gt_path` and `--gt-root` must point to the final harmonized pseudo-GT references.

Build a manifest:

```bash
python build_manifest.py \
  --src-root data/src \
  --pred-root data/pred \
  --gt-root data/gt \
  --gt-mask-root data/gt_mask \
  --test-mask-root data/pred_mask \
  --human-mask-root data/human_mask \
  --robot-mask-root data/robot_mask \
  --object-mask-root data/object_mask \
  --replacement-scope hand-only \
  --target-name "Shadow Hand" \
  --urdf-refs data/urdf/shadow/view_0.png data/urdf/shadow/view_1.png \
  --urdf-masks data/urdf_mask/shadow/view_0.png data/urdf_mask/shadow/view_1.png \
  --out-manifest manifests/shadow_hand_only.jsonl
```

Run evaluation:

```bash
python eval.py \
  --manifest manifests/shadow_hand_only.jsonl \
  --experiment shadow_hand_only \
  --output-dir runs \
  --device cuda \
  --shape-model models/dinov2 \
  --clip-model models/clip
```

Results are written to `runs/<experiment>/metrics/`. Use a separate experiment directory for each model. Both `human_mask_path` and `robot_mask_path` are required for the masked ROI. Provide a `gt_mask_path` for the aligned pseudo-GT foreground, an `object_mask_path` for Interaction, and one `urdf_mask_paths` entry per render.

`reference/` contains the target illustrations, not a complete set of per-view foreground masks. For ID, supply the same ordered render and mask paths for each sample of a given target in the manifest. The first render is also used for SC. The example paths are illustrative.

</details>

### Evaluation protocol

- **Generic similarity:** PSNR, SSIM and LPIPS are reported for Full, ROI and Background. ROI PSNR uses foreground pixels; ROI SSIM and LPIPS use the padded crop. Background PSNR uses background pixels, while SSIM and LPIPS zero the edit region. FID is computed separately on Full and ROI, per dataset, task and track.
- **Removal and structure:** the edit mask is the union of human and robot masks. Removal counts skin-like pixels in that union. DINOv2 encodes the prediction and pseudo-GT with all pixels outside the union set to zero, without bounding-box cropping.
- **Identity:** CLIP compares the masked prediction (`robot_mask_path`) with every masked target render. Lab distance uses corresponding pixels in the robot and pseudo-GT foreground intersection without independently recentering the crops. The weights are 0.5 each and the Lab temperature is 25. Both components are required.
- **Interaction:** dilate the supplied object mask (12 four-connected iterations by default), then subtract the entire edit mask. Compute `1 - LPIPS` on the two full-resolution images zeroed outside that region. No surrounding-band substitute or score clipping is used.
- **Judgment:** `--vlm-mode online` sends source, edit, instruction and one target render for SC, and the edit alone for PQ. There are no extra crops, distractors or score caps. Each axis uses the normalized minimum of its complete integer ratings. VLM averages the per-image geometric means on the intersection. `merge` requires matching cached judgments. VLM is off by default.

Supply the original editing `instruction` for SC. When omitted, the builder and reader generate a default from the target and track. Online retries reuse complete axes and request only missing ones. For offline merging, use the same model name, input files, instructions and sample identifiers as the online run.

Undefined metrics are `null` in JSON; exact matches have PSNR `"inf"`. Inspect `per_sample.jsonl` for missing inputs and `summary.json` for each metric's valid count (`*_n`), paired SC/PQ means and joint count. Report coverage alongside averages. The optional `Fidelity` diagnostic is the harmonic mean of Shape and ID and requires both. Run the offline tests with `python -m unittest discover -s tests`.


## 📜 Citation
```bibtex
@article{yang2026handedit,
  title={HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing},
  author={Yang, Zhenjie and Jiao, Xingyu and Zhong, Guopeng and Yang, Shuzhe and Che, Shi and Wu, Chao and Jiang, Chenyu and Zhang, Dongjie and Zhang, Yideng and Zhang, Zheng and others},
  journal={arXiv preprint arXiv:2608.12122},
  year={2026}
}
```
