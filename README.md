<div align="center">

# 🚶 Will they cross?

### Testing off-the-shelf vision-language models on pedestrian crossing prediction

**Can a general-purpose VLM, with no task-specific training, tell whether a pedestrian is about to step into the road?**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-PaliGemma-FFD21E)
![Docker](https://img.shields.io/badge/Docker-CUDA_12.1-2496ED?logo=docker&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-JAAD_2.0-6a4ce2)
![Type](https://img.shields.io/badge/Undergraduate_research-CIS*4900-555555)

[📄 Read the report](docs/CIS4900_report.pdf) · [📊 Results](#-results) · [🔍 Findings](#-key-findings) · [⚙️ Reproduce](#%EF%B8%8F-reproduce)

<img src="docs/figures/target_pedestrian.jpg" width="720" alt="Dashcam frame from JAAD with the target pedestrian marked by a red bounding box">

<sub>The model sees the scene from the car, with the target pedestrian boxed in red, and must answer: <i>will this person start crossing in the next 1–2 seconds?</i></sub>

</div>

---

## 🧭 TL;DR

| | |
|---|---|
| **Task** | Binary action prediction: from a 16-frame observation clip, will the pedestrian **begin crossing within the next 30–60 frames (1–2 s)**? |
| **Models** | [PaliGemma 3B Mix 224](https://huggingface.co/google/paligemma-3b-mix-224) and [DeepSeek-VL2 Tiny](https://github.com/deepseek-ai/DeepSeek-VL2), **zero-shot**: inference only, no fine-tuning |
| **Data** | [JAAD 2.0](https://github.com/ykotseruba/JAAD): 346 urban driving videos at 30 fps; 267 pedestrians whose crossing behaviour is clearly annotated |
| **Best direct result** | DeepSeek-VL2 with three frames: **F1 0.24** |
| **Best overall** | DeepSeek-VL2 with a structured reasoning prompt: **recall 0.88, F1 0.58** on a 96-clip subsample |
| **Headline** | Off-the-shelf VLMs **are not reliable enough** for this safety-critical task yet, but **motion across multiple frames** and **explicit reasoning** clearly help |

> [!IMPORTANT]
> **Why accuracy is the wrong metric here.** Most clips are "not crossing", so a model that always answers **"No"** scores **0.93 accuracy** while catching **zero** crossings. Every result below is judged on precision, recall and F1 for the *crossing* class.

---

## 🛠️ How it works

<div align="center">
<img src="docs/figures/pipeline.png" width="760" alt="Pipeline: a 16-frame clip from a pedestrian track is fed to the VLM with a prompt; its prediction is checked against ground truth 30–60 frames after the clip ends">
</div>

```mermaid
flowchart LR
    A[JAAD video<br/>30 fps] --> B[Pedestrian track<br/>+ bounding boxes]
    B --> C[16-frame clips<br/>stop once crossing starts]
    C --> D{Visual input}
    D -->|1 image| E1[Middle frame]
    D -->|1 image| E2[4×4 montage]
    D -->|3 images| E3[First · middle · last]
    E1 & E2 & E3 --> F[VLM + text prompt<br/>walking/standing, looking/not]
    F --> G[Yes / No]
    H[Annotations<br/>frames +30 to +60] --> I[Ground truth]
    G & I --> J[Precision · Recall · F1]
```

1. **Build clips.** [`create_intention_db.py`](JAAD-JAAD_2.0/create_intention_db.py) parses the JAAD XML annotations, follows each behaviour-annotated pedestrian, and labels every frame with whether a crossing starts 30–60 frames later.
2. **Choose the visual input.** Each clip is shown to the model in one of three ways (below), with the target pedestrian marked in red.
3. **Prompt.** The text adds annotation context (walking or standing, looking at traffic or not, ego-vehicle view) and asks for a one-word **Yes/No**.
4. **Score.** Predictions are compared against the future-action labels.

### Three ways to show a clip to the model

| Single frame | 4×4 montage | First · middle · last |
|:---:|:---:|:---:|
| <img src="docs/figures/input_single_frame.jpg" width="260"> | <img src="docs/figures/input_montage_4x4.jpg" width="160"> | <img src="docs/figures/input_three_frames.jpg" width="300"> |
| Middle (8th) frame; no motion information | All 16 frames tiled into one image, for models that accept only one image | Three separate images, so the model can infer direction of motion |
| PaliGemma, DeepSeek-VL2 | PaliGemma | DeepSeek-VL2 |

---

## 📊 Results

<div align="center">
<img src="docs/figures/results_f1.png" width="640" alt="Bar chart of F1 by configuration: PaliGemma montage 0.00, PaliGemma single frame 0.17, DeepSeek-VL2 single frame 0.11, DeepSeek-VL2 three frames 0.24, DeepSeek-VL2 reasoning prompt 0.58 on a subsample">
</div>

### Direct Yes/No prediction (clip level)

| Model · input | Accuracy | Precision | Recall | **F1** |
|---|:---:|:---:|:---:|:---:|
| *Always "No" (blank image, text only)* | *0.93* | *0.00* | *0.00* | *0.00* |
| PaliGemma · single frame | 0.51 | 0.14 | 0.20 | 0.17 |
| PaliGemma · 4×4 montage | 0.93 | 0.00 | 0.00 | 0.00 |
| DeepSeek-VL2 · single frame | 0.57 | 0.06 | 0.40 | 0.11 |
| DeepSeek-VL2 · first + middle + last | 0.89 | 0.21 | 0.27 | **0.24** |

### Reasoning prompt (DeepSeek-VL2, three frames)

Instead of a bare Yes/No, the model was asked to answer in a fixed format, `Direction: … Reasoning: … Answer: …`, and its reasoning was read to decide the prediction.

| Setting | Clips | TP | FP | FN | TN | Precision | **Recall** | **F1** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Reasoning-based | 96 (15 random pedestrians) | 7 | 9 | 1 | 79 | 0.44 | **0.88** | **0.58** |

> [!NOTE]
> This run is a small, hand-scored subsample, so treat it as a promising signal rather than a benchmark number.

<details>
<summary><b>Example model reasoning</b></summary>

> **Predicted crossing:** *"The pedestrian appears to be preparing to cross the street, as indicated by their forward-leaning posture and the direction they are facing toward the roadway."*

> **Predicted not crossing:** *"The pedestrian is walking parallel to the road and does not show a clear turn toward the roadway. There is no visible forward movement or body shift that would suggest an immediate crossing."*

</details>

---

## 🔍 Key findings

- 🎞️ **Motion matters most.** Giving DeepSeek-VL2 three frames instead of one more than doubled F1 (0.11 → 0.24). **Direction of motion** was the most useful cue.
- 🧩 **More frames in one image is not the same as more information.** Tiling 16 frames into a 224×224 montage shrank each frame so much that PaliGemma collapsed to always answering "No".
- 🧠 **The model often reasons correctly, then answers wrongly.** In several cases the reasoning described a crossing while the final answer line said "No". Asking for structured reasoning raised recall to 0.88.
- ⚖️ **Class imbalance hides failure.** Text-only inputs and the montage both reach 0.93 accuracy with F1 of 0.
- 🚗 **Not deployment-ready.** Even the best direct configuration misses most crossings, which a safety-critical system cannot accept.

---

## ⚙️ Reproduce

> [!WARNING]
> Requires an NVIDIA GPU, Docker, and a [Hugging Face token](https://huggingface.co/settings/tokens) with access to PaliGemma (accept Google's licence on the model page first).

```bash
# 1. Build and start the container
./docker/build_docker.sh
./docker/run_docker.sh

# 2. Download the JAAD videos and annotations, then extract frames
cd JAAD-JAAD_2.0
bash download_clips.sh
git clone --depth 1 https://github.com/ykotseruba/JAAD /tmp/JAAD
cp -r /tmp/JAAD/annotations /tmp/JAAD/annotations_attributes \
      /tmp/JAAD/annotations_vehicle /tmp/JAAD/annotations_traffic .
bash split_clips_to_frames.sh

# 3. Build the labelled clip database
python create_intention_db.py

# 4. Run PaliGemma
export HF_TOKEN=your_token_here
python run_paligemma.py
```

Key settings at the top of [`run_paligemma.py`](JAAD-JAAD_2.0/run_paligemma.py): `FRAMES_PER_CLIP = 16`, `CLIP_STRIDE = 4`, `CENTER_INDEX = 7`, and `VIDEO_FILTER` (`None` runs every test video; set one ID such as `"video_0277"` for a quick test). Set `JAAD_BASE` if your data lives outside `JAAD-JAAD_2.0/`.

> [!NOTE]
> This repository contains the PaliGemma pipeline. The DeepSeek-VL2 experiments used the same clips, prompts and labels; their scripts are not included yet.

### Repository layout

```text
├── JAAD-JAAD_2.0/
│   ├── create_intention_db.py   # annotations → labelled 16-frame clips
│   ├── run_paligemma.py         # zero-shot PaliGemma inference + metrics
│   ├── jaad_data.py             # JAAD interface (MIT, Kotseruba et al.)
│   ├── download_clips.sh        # fetches the 346 JAAD videos
│   ├── split_clips_to_frames.sh # ffmpeg frame extraction
│   └── split_ids/               # official JAAD splits
├── docker/                      # CUDA 12.1 / PyTorch 2.3 environment
└── docs/
    ├── CIS4900_report.pdf       # full write-up
    └── figures/
```

---

## 🚀 Next steps

- [ ] Fine-tune a small VLM (for example with LoRA) on JAAD's training split and compare against the zero-shot numbers
- [ ] Feed short video clips to a video-native model instead of still frames
- [ ] Parse structured reasoning automatically, so the reasoning prompt can run on the full test set
- [ ] Compare with a specialised baseline from the [PedestrianActionBenchmark](https://github.com/ykotseruba/PedestrianActionBenchmark)
- [ ] Report confidence intervals for every metric

---

## 📚 References

- I. Kotseruba, A. Rasouli and J. K. Tsotsos, *Joint Attention in Autonomous Driving (JAAD)*, arXiv:1609.04741, 2016.
- A. Rasouli, I. Kotseruba and J. K. Tsotsos, *Are they going to cross? A benchmark dataset and baseline for pedestrian crosswalk behavior*, ICCV Workshops, 2017.
- I. Kotseruba and A. Rasouli, *A benchmark for evaluating pedestrian action prediction*, WACV, 2021.
- Google, [PaliGemma 3B Mix 224 model card](https://huggingface.co/google/paligemma-3b-mix-224), 2024.
- DeepSeek-AI, [DeepSeek-VL2](https://github.com/deepseek-ai/DeepSeek-VL2), 2024.

## 🙏 Acknowledgements

Undergraduate research project (CIS*4900), School of Computer Science, University of Guelph. JAAD annotations and `jaad_data.py` by Kotseruba et al. (MIT licence). Example frames in `docs/figures` come from the JAAD video clips by Rasouli, Kotseruba and Tsotsos, licensed under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/); red boxes and layouts added.

<div align="center">
<sub>Built by <a href="https://github.com/ShyaumBhardwaj">Shyaum Bhardwaj</a> · <a href="https://www.linkedin.com/in/shyaum-bhardwaj/">LinkedIn</a></sub>
</div>
