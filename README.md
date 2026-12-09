<div align="center">
  <img src="figures/logo.png" width="260"/>

  <h2>MMGenVC: Text-Infinity-GenVC</h2>
  <p>Zero-shot voice conversion whose target voice is given by a text description</p>
  <p>English | <a href="README_zh.md">中文</a></p>
</div>

## Overview

[GenVC](https://github.com/caizexin/GenVC) is a language-model-based zero-shot voice conversion (VC) system that takes the target voice from a reference recording. MMGenVC instead takes the target voice from a **text description**, for example:

> *"An American male speaks with a measured speed and a low-pitched, deep voice in a slightly clean environment."*

Feeding text (e5-large-v2) directly to the style perceiver did not work: a description has only about 20–60 tokens, far fewer than an audio or image prompt, and the text modality did not converge in training. MMGenVC therefore first turns the description into an image with the pretrained text-to-image model [Infinity](https://github.com/FoundationVision/Infinity), then uses that image as the style prompt:

<p align="center"><img src="figures/mmgenvc.png" width="100%"/></p>

The reference text prompt is first turned into an image by Infinity. The generated image tokens then go through the same Image-Audio Processing Module (style perceiver) used for reference voices and face images, and become the conditioning tokens of GenVC's causal language model. The language model reads these together with the content tokens of the source utterance and generates the audio tokens of the converted speech. This repository implements the text branch (left).

Changes from GenVC:

- A new `image_proj` (LayerNorm + Linear 768→d) projects CLIP features to the GPT width. They then go through the **same** perceiver as GenVC's audio prompt.
- The GPT can be initialised from `GenVC_small.pth`; `image_proj` is the only new parameter.
- The data sampler reshuffles all samples and all batches every epoch. An unshuffled VCTK block in the metafile had caused periodic loss oscillation.

## Repository layout

```
MultimodalGenVC/
├── train_multimodal_genVC.py        # train the GPT (text2image prompts)
├── train_multimodal_vocoder.py      # train HiFi-GAN
├── infer_multimodal.py              # inference / batch style alignment
├── multimodal_dataset.py            # dataset + fully shuffling batch sampler
├── configs/
│   ├── multimodal_configs.py        # config fields
│   └── multimodal_presets.py        # ★ data PATHS, default hyper-parameters, CLI flags
├── layers/
│   ├── multimodal_gpt.py            # GenVC GPT + image_proj
│   ├── modality_encoders.py         # frozen CLIP
│   └── ...                          # original GenVC modules
├── trainers/
│   ├── multimodal_gpt_trainer.py
│   └── multimodal_hifigan_trainer.py
├── infinity_tools/
│   ├── gen_speaker_images.py        # text → image (copy into Infinity/tools/)
│   └── gen_images.sh                # one-line generation script
├── samples/
│   ├── EF4_ENG_0112_1.wav, EM1_ENG_0037_1.wav   # source speech for testing
│   └── prompts.txt                  # 10 test descriptions
└── README_GenVC.md                  # original GenVC README
```

---

## 1. Environment setup

Infinity needs `torch>=2.5.1` and flash-attn, while GenVC needs `torch 2.3` and fairseq, so they cannot share an environment. You need **two conda environments**:

| Environment | Used for |
| --- | --- |
| `infinity` | Step 2: text → image |
| `mmgenvc` | Steps 3–5: training and inference |

### 1.1 MMGenVC environment

```bash
git clone https://github.com/ZihanZhang2002/MultimodalGenVC.git
cd MultimodalGenVC

conda create -n mmgenvc python=3.10 -y
conda activate mmgenvc

# Same order as GenVC: pip 20.3.4 is needed to install fairseq
pip install pip==20.3.4
pip install transformers==4.33.0
pip install fairseq
pip install torch==2.3.0 torchaudio==2.3.0
pip install -r requirements.txt
pip install -U huggingface_hub   # for downloading weights
```

Download the GenVC pretrained weights (DVAEs, ContentVec, GenVC_small) into `pre_trained/`:

```bash
huggingface-cli download ZexinCai/GenVC --include "pre_trained/*" --local-dir .
ls pre_trained
# acoustic_dvae.pth  content_dvae.pth  contentVec.pt  GenVC_small.pth  mel_stats.pth ...
```

CLIP (`openai/clip-vit-base-patch32`) is downloaded automatically on the first run. If your server has no internet access, download it on a machine that does and point `HF_HOME` to that cache.

### 1.2 Infinity environment

```bash
git clone https://github.com/FoundationVision/Infinity.git
cd Infinity

conda create -n infinity python=3.10 -y
conda activate infinity
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt      # includes flash_attn, which takes a while to build

# Weights: Infinity-2B, VAE, flan-t5-xl
huggingface-cli download FoundationVision/infinity infinity_2b_reg.pth infinity_vae_d32reg.pth --local-dir weights
mv weights/infinity_vae_d32reg.pth weights/infinity_vae_d32_reg.pth     # match the file name in scripts/infer.sh
huggingface-cli download google/flan-t5-xl --local-dir weights/flan-t5-xl

# Add this project's generation script
cp /path/to/MultimodalGenVC/infinity_tools/gen_speaker_images.py tools/
cp /path/to/MultimodalGenVC/infinity_tools/gen_images.sh .
```

---

## 2. Data preparation

### 2.1 Required files

| File | Line format | Content |
| --- | --- | --- |
| `train_wavs.txt` / `test_wavs.txt` | `wav_path\|spk` | Speech from the DreamVoice speakers (LibriTTS-R + VCTK) |
| `dv_spk2text.txt` | `spk\|gender\|prompt` (`spk\|prompt` also works) | Voice descriptions; a speaker may have several lines |
| `metadata.txt` | `spk\|gender\|prompt\|image_path` | Produced in step 2.2 |

Example:

```
# train_wavs.txt
/data/LibriTTS_R/train-clean-100/19/198/19_198_000000_000000.wav|19
/data/VCTK/wav48/p225/p225_001.wav|p225
# dv_spk2text.txt
19|female|A young female speaker with a bright, clear voice and a fast pace.
p225|female|A Southern English female with a soft, breathy voice.
```

Notes:

- `spk` must match between the wav lists and the description file. Speakers without an image are dropped at load time, and the number dropped is printed.
- The order of the wav lists does not matter: the sampler reshuffles everything every epoch.

### 2.2 Text → image (`infinity` environment)

```bash
conda activate infinity
cd /path/to/Infinity

# One GPU
bash gen_images.sh /path/to/dv_spk2text.txt metadata

# Several GPUs: one shard per GPU, then merge
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i bash gen_images.sh /path/to/dv_spk2text.txt metadata --num_shards 4 --shard_id $i &
done; wait
python3 tools/gen_speaker_images.py --prompt_file /path/to/dv_spk2text.txt --out_dir metadata \
    --pn 1M --model_path x --merge_only --num_shards 4
```

- Output: `metadata/images/<spk>_<line_index>.jpg` and `metadata/metadata.txt`.
- Re-running after an interruption skips images that already exist.
- Our DreamVoice set: 900 speakers and 9,240 descriptions, with one generated image per description (9,240 images).
- Optional: `--prompt_template "A close-up portrait photo of the speaker. {prompt}"` pushes the images towards faces.

### 2.3 Set the paths

Edit `PATHS` in [configs/multimodal_presets.py](configs/multimodal_presets.py):

```python
PATHS = dict(
    train_metafile="metafiles/dv_spk2text/train_wavs.txt",
    test_metafile="metafiles/dv_spk2text/test_wavs.txt",
    text2image_file="/path/to/Infinity/metadata/metadata.txt",
)
```

Or leave the file as is and override them on the command line with `--train_metafile`, `--test_metafile` and `--text2image_file`.

---

## 3. Train the GPT (`mmgenvc` environment)

```bash
conda activate mmgenvc
cd MultimodalGenVC
wandb login          # optional; otherwise add --no_wandb

CUDA_VISIBLE_DEVICES=0 python train_multimodal_genVC.py --run_name text_infinity_genvc
```

Defaults:

| Item | Value |
| --- | --- |
| Initialisation | `pre_trained/GenVC_small.pth` (`--gpt_checkpoint ''` trains from scratch) |
| Optimizer | AdamW, lr=1e-6, betas=(0.9, 0.96), weight decay=1e-6 |
| Learning rate | 6000 warm-up steps, MultiStepLR milestones=[14, 20] epochs, gamma=0.5 |
| Batch size / grad clip | 24 / 1.0 |
| Content-token length | 15–100 (1.2–8 s) |
| Vision encoder | `openai/clip-vit-base-patch32`, `select_layer=-1`, CLS + patch tokens |

Useful flags:

| Flag | Effect |
| --- | --- |
| `--mix_audio` | Also train with GenVC's own audio prompts (masking GT) so the GPT does not degrade |
| `--modality_upsample text2image=2` | With `--mix_audio`, use each text2image batch twice per epoch |
| `--batch_size` / `--lr` / `--epochs` | Override the defaults |
| `--restore_path exp/.../checkpoint_xxx.pth` | Resume training |
| `--output_path` | Output directory (default `exp/<run_name>`) |

Unrecognised flags are passed on to the Coqui Trainer.

On wandb, the main curves are `loss_mel_ce_text2image` and `top10acc_text2image`. Each epoch also logs an eval sample: the prompt image, the reconstruction, and a conversion to another sample's image. Samples are uploaded only after the mel CE drops below 4.0, because earlier Griffin-Lim audio is not informative.

## 4. Train the vocoder

Once the GPT is trained, train HiFi-GAN on its latents (about a week on one A100):

```bash
CUDA_VISIBLE_DEVICES=0 python train_multimodal_vocoder.py \
    --gpt_checkpoint exp/text_infinity_genvc/<run>/best_model.pth \
    --hifigan_checkpoint pre_trained/GenVC_small.pth      # optional: warm start from GenVC's vocoder
```

The vocoder is trained only on the speech in `train_metafile` (with audio prompts); it needs no images.

---

## 5. Inference (`mmgenvc` environment)

Inference has two steps: generate the images from the descriptions in the `infinity` environment, then convert in the `mmgenvc` environment.

**Two ways to load the model**

| Situation | Flags |
| --- | --- |
| Vocoder trained | `--model_path exp/..._hifigan/<run>/best_model.pth` |
| Vocoder not trained yet | `--gpt_path exp/text_infinity_genvc/<run>/best_model.pth --vocoder_path pre_trained/GenVC_small.pth` (borrows GenVC's HiFi-GAN) |

### 5.1 Batch test (Text2Audio Style Alignment)

Convert two source utterances with each of the 10 descriptions in `samples/prompts.txt`:

```bash
# ① text → image
conda activate infinity && cd /path/to/Infinity
bash gen_images.sh /path/to/MultimodalGenVC/samples/prompts.txt alignment_images

# ② image → speech
conda activate mmgenvc && cd /path/to/MultimodalGenVC
python infer_multimodal.py \
    --gpt_path exp/text_infinity_genvc/<run>/best_model.pth --vocoder_path pre_trained/GenVC_small.pth \
    --src_wav samples/EF4_ENG_0112_1.wav samples/EM1_ENG_0037_1.wav \
    --prompt_file samples/prompts.txt \
    --image_meta /path/to/Infinity/alignment_images/metadata.txt \
    --out_dir samples/alignment
```

Output:

```
samples/alignment/
├── EF4_ENG_0112_1/align_1.wav ... align_10.wav
├── EM1_ENG_0037_1/align_1.wav ... align_10.wav
└── manifest.tsv     # source / id / gender / prompt / image / output / gender_correct
```

The `gender_correct` column of `manifest.tsv` is left empty. Fill in True/False after listening to compute Gender Accuracy.

### 5.2 Single conversion

```bash
python infer_multimodal.py --model_path <ckpt> \
    --src_wav samples/EF4_ENG_0112_1.wav \
    --ref_gen_image /path/to/Infinity/alignment_images/images/10_9.jpg \
    --output_path samples/converted.wav
```

- `--ref_audio xxx.wav`: use GenVC's original audio reference as a baseline.
- `--top_k` (default 15) strongly affects quality and is worth tuning.
- `--seed`: makes sampling reproducible.

---

## FAQ

- **`ModuleNotFoundError: infinity`**: run `gen_images.sh` from the Infinity repository root, after copying `gen_speaker_images.py` into `Infinity/tools/`.
- **fairseq fails to install**: use Python 3.10 and run `pip install pip==20.3.4` first.
- **Periodic loss oscillation**: usually caused by data order. This project's sampler already reshuffles everything; if you use your own DataLoader, turn shuffling on.
- **`text2image: 0 utterances`**: the `spk` values in the wav list do not match the first column of `metadata.txt`.

## Acknowledgements

- [GenVC](https://github.com/caizexin/GenVC): the voice conversion backbone; its original README is in [README_GenVC.md](README_GenVC.md)
- [Infinity](https://github.com/FoundationVision/Infinity): the text-to-image model
- DreamVoice: the speaker voice descriptions
- [CLIP](https://huggingface.co/openai/clip-vit-base-patch32)

