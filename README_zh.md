<div align="center">
  <img src="figures/logo.png" width="260"/>

  <h2>MMGenVC：Text-Infinity-GenVC</h2>
  <p>用一句文字描述指定目标音色的零样本语音转换</p>
  <p><a href="README.md">English</a> | 中文</p>
</div>

## 简介

[GenVC](https://github.com/caizexin/GenVC) 是一个基于语言模型的零样本语音转换（VC）系统，目标音色由一段参考音频指定。MMGenVC 改为用**文字描述**来指定目标音色，例如：

> *"An American male speaks with a measured speed and a low-pitched, deep voice in a slightly clean environment."*

直接把文本（e5-large-v2）喂给 style perceiver 效果不好：一句描述只有约 20–60 个 token，比音频和图像少得多，text 模态训练不收敛。因此本项目先用预训练的文生图模型 [Infinity](https://github.com/FoundationVision/Infinity) 把描述生成一张图像，再把这张图像当作 style prompt：

```mermaid
flowchart LR
    T["说话人描述 (text)"] -->|Infinity-2B| I["生成图像"]
    I -->|"CLIP ViT-B/32 (冻结)<br/>50 tokens × 768"| P["image_proj<br/>768 → d"]
    P --> S["Style Perceiver<br/>32 latents"]
    SRC["源语音"] -->|"ContentVec + Content DVAE"| C["content tokens"]
    S --> G["GenVC GPT"]
    C --> G
    G -->|acoustic latents| V["HiFi-GAN"] --> O["转换后语音"]
```

GenVC 主干（GPT、DVAE、vocoder）保持不变：

<p align="center"><img src="figures/genVC.png" width="85%"/></p>

与 GenVC 相比的改动：

- 新增 `image_proj`（LayerNorm + Linear 768→d），把 CLIP 特征投影到 GPT 维度，然后送入与原 audio prompt **共用**的 perceiver。
- GPT 可以直接用 `GenVC_small.pth` 初始化，只有 `image_proj` 是新参数。
- 数据 sampler 每个 epoch 都把样本和 batch 全量重新打乱。之前 metafile 中 VCTK 部分没有 shuffle，导致 loss 周期性波动。

## 目录结构

```
MultimodalGenVC/
├── train_multimodal_genVC.py        # 训练 GPT（text2image prompt）
├── train_multimodal_vocoder.py      # 训练 HiFi-GAN
├── infer_multimodal.py              # 推理 / 批量 style alignment
├── multimodal_dataset.py            # 数据集 + 全量 shuffle 的 batch sampler
├── configs/
│   ├── multimodal_configs.py        # 配置项
│   └── multimodal_presets.py        # ★ 数据路径 PATHS、默认超参、命令行参数
├── layers/
│   ├── multimodal_gpt.py            # GenVC GPT + image_proj
│   ├── modality_encoders.py         # 冻结的 CLIP
│   └── ...                          # GenVC 原有模块
├── trainers/
│   ├── multimodal_gpt_trainer.py
│   └── multimodal_hifigan_trainer.py
├── infinity_tools/
│   ├── gen_speaker_images.py        # 文本 → 图像（需复制到 Infinity/tools/）
│   └── gen_images.sh                # 一键生成脚本
├── samples/
│   ├── EF4_ENG_0112_1.wav, EM1_ENG_0037_1.wav   # 测试用源语音
│   └── prompts.txt                  # 10 条测试描述
└── README_GenVC.md                  # GenVC 原 README
```

---

## 1. 环境配置

Infinity 需要 `torch>=2.5.1` 和 flash-attn，GenVC 需要 `torch 2.3` 和 fairseq，两者装不到同一个环境里，所以要建**两个 conda 环境**：

| 环境 | 用途 |
| --- | --- |
| `infinity` | 第 2 步：文本 → 图像 |
| `mmgenvc` | 第 3–5 步：训练和推理 |

### 1.1 MMGenVC 环境

```bash
git clone https://github.com/ZihanZhang2002/MultimodalGenVC.git
cd MultimodalGenVC

conda create -n mmgenvc python=3.10 -y
conda activate mmgenvc

# 顺序与 GenVC 一致：pip 20.3.4 才能顺利装上 fairseq
pip install pip==20.3.4
pip install transformers==4.33.0
pip install fairseq
pip install torch==2.3.0 torchaudio==2.3.0
pip install -r requirements.txt
pip install -U huggingface_hub   # 用于下载权重
```

下载 GenVC 预训练权重（DVAE、ContentVec、GenVC_small），放到 `pre_trained/`：

```bash
huggingface-cli download ZexinCai/GenVC --include "pre_trained/*" --local-dir .
ls pre_trained
# acoustic_dvae.pth  content_dvae.pth  contentVec.pt  GenVC_small.pth  mel_stats.pth ...
```

CLIP（`openai/clip-vit-base-patch32`）会在第一次运行时自动下载。如果服务器不能联网，先在能联网的机器上下载好，再设置 `HF_HOME` 指向缓存目录。

### 1.2 Infinity 环境

```bash
git clone https://github.com/FoundationVision/Infinity.git
cd Infinity

conda create -n infinity python=3.10 -y
conda activate infinity
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt      # 包含 flash_attn，编译需要一些时间

# 权重：Infinity-2B、VAE、flan-t5-xl
huggingface-cli download FoundationVision/infinity infinity_2b_reg.pth infinity_vae_d32reg.pth --local-dir weights
mv weights/infinity_vae_d32reg.pth weights/infinity_vae_d32_reg.pth     # 与 scripts/infer.sh 里的文件名对齐
huggingface-cli download google/flan-t5-xl --local-dir weights/flan-t5-xl

# 放入本项目的生成脚本
cp /path/to/MultimodalGenVC/infinity_tools/gen_speaker_images.py tools/
cp /path/to/MultimodalGenVC/infinity_tools/gen_images.sh .
```

---

## 2. 数据准备

### 2.1 需要的文件

| 文件 | 每行格式 | 说明 |
| --- | --- | --- |
| `train_wavs.txt` / `test_wavs.txt` | `wav_path\|spk` | DreamVoice 说话人的音频（LibriTTS-R + VCTK） |
| `dv_spk2text.txt` | `spk\|gender\|prompt`（也接受 `spk\|prompt`） | 每个说话人的音色描述，可以有多行 |
| `metadata.txt` | `spk\|gender\|prompt\|image_path` | 由 2.2 生成 |

例子：

```
# train_wavs.txt
/data/LibriTTS_R/train-clean-100/19/198/19_198_000000_000000.wav|19
/data/VCTK/wav48/p225/p225_001.wav|p225
# dv_spk2text.txt
19|female|A young female speaker with a bright, clear voice and a fast pace.
p225|female|A Southern English female with a soft, breathy voice.
```

注意：

- `spk` 必须在 wav 列表和描述文件之间一致。没有图像的说话人会在加载时被丢弃，丢了多少会打印出来。
- wav 列表的顺序无所谓，sampler 每个 epoch 都会全量打乱。

### 2.2 文本 → 图像（`infinity` 环境）

```bash
conda activate infinity
cd /path/to/Infinity

# 单卡
bash gen_images.sh /path/to/dv_spk2text.txt metadata

# 多卡：每张卡一个分片，全部跑完后合并
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i bash gen_images.sh /path/to/dv_spk2text.txt metadata --num_shards 4 --shard_id $i &
done; wait
python3 tools/gen_speaker_images.py --prompt_file /path/to/dv_spk2text.txt --out_dir metadata \
    --pn 1M --model_path x --merge_only --num_shards 4
```

- 输出：`metadata/images/<spk>_<行号>.jpg` 和 `metadata/metadata.txt`。
- 中断后重新运行会跳过已生成的图像。
- 我们的 DreamVoice 生成集：900 个说话人，9240 条描述，每条描述对应 9240 张图像中的一张。
- 可选：加 `--prompt_template "A close-up portrait photo of the speaker. {prompt}"`，让生成的图像更偏人脸。

### 2.3 填写路径

修改 [configs/multimodal_presets.py](configs/multimodal_presets.py) 里的 `PATHS`：

```python
PATHS = dict(
    train_metafile="metafiles/dv_spk2text/train_wavs.txt",
    test_metafile="metafiles/dv_spk2text/test_wavs.txt",
    text2image_file="/path/to/Infinity/metadata/metadata.txt",
)
```

也可以不改文件，在命令行用 `--train_metafile`、`--test_metafile`、`--text2image_file` 覆盖。

---

## 3. 训练 GPT（`mmgenvc` 环境）

```bash
conda activate mmgenvc
cd MultimodalGenVC
wandb login          # 可选；不用的话加 --no_wandb

CUDA_VISIBLE_DEVICES=0 python train_multimodal_genVC.py --run_name text_infinity_genvc
```

默认配置：

| 项目 | 值 |
| --- | --- |
| 初始化 | `pre_trained/GenVC_small.pth`（`--gpt_checkpoint ''` 从头训练） |
| 优化器 | AdamW，lr=1e-6，betas=(0.9, 0.96)，weight decay=1e-6 |
| 学习率 | warmup 6000 步，MultiStepLR milestones=[14, 20] epoch，gamma=0.5 |
| batch / grad clip | 24 / 1.0 |
| 内容 token 长度 | 15–100（1.2–8 秒） |
| 视觉编码器 | `openai/clip-vit-base-patch32`，`select_layer=-1`，保留 CLS + patch |

常用参数：

| 参数 | 作用 |
| --- | --- |
| `--mix_audio` | 同时用 GenVC 原本的 audio prompt（masking GT）训练，防止 GPT 退化 |
| `--modality_upsample text2image=2` | 配合 `--mix_audio`，让 text2image batch 每个 epoch 过两遍 |
| `--batch_size` / `--lr` / `--epochs` | 覆盖默认超参 |
| `--restore_path exp/.../checkpoint_xxx.pth` | 断点续训 |
| `--output_path` | 输出目录，默认 `exp/<run_name>` |

不认识的参数会传给 Coqui Trainer。

wandb 上主要看 `loss_mel_ce_text2image` 和 `top10acc_text2image`。每个 epoch 还会记录一组 eval 样本（prompt 图像、重建音频、换成其他图像后的转换音频）。mel CE 降到 4.0 以下后才会上传样本，因为之前的 Griffin-Lim 音频听不出什么。

## 4. 训练 Vocoder

GPT 训好后，在它的 latent 上训练 HiFi-GAN（单张 A100 约一周）：

```bash
CUDA_VISIBLE_DEVICES=0 python train_multimodal_vocoder.py \
    --gpt_checkpoint exp/text_infinity_genvc/<run>/best_model.pth \
    --hifigan_checkpoint pre_trained/GenVC_small.pth      # 可选：从 GenVC 的 vocoder 热启动
```

Vocoder 只用 `train_metafile` 里的音频训练（audio prompt），不需要图像。

---

## 5. 推理（`mmgenvc` 环境）

推理分两步：先在 `infinity` 环境把描述生成图像，再在 `mmgenvc` 环境做转换。

**加载模型的两种方式**

| 情况 | 参数 |
| --- | --- |
| vocoder 已训好 | `--model_path exp/..._hifigan/<run>/best_model.pth` |
| vocoder 还没训好 | `--gpt_path exp/text_infinity_genvc/<run>/best_model.pth --vocoder_path pre_trained/GenVC_small.pth`（借用 GenVC 的 HiFi-GAN） |

### 5.1 批量测试（Text2Audio Style Alignment）

用 `samples/prompts.txt` 里的 10 条描述，对两段源语音分别做转换：

```bash
# ① 文本 → 图像
conda activate infinity && cd /path/to/Infinity
bash gen_images.sh /path/to/MultimodalGenVC/samples/prompts.txt alignment_images

# ② 图像 → 语音
conda activate mmgenvc && cd /path/to/MultimodalGenVC
python infer_multimodal.py \
    --gpt_path exp/text_infinity_genvc/<run>/best_model.pth --vocoder_path pre_trained/GenVC_small.pth \
    --src_wav samples/EF4_ENG_0112_1.wav samples/EM1_ENG_0037_1.wav \
    --prompt_file samples/prompts.txt \
    --image_meta /path/to/Infinity/alignment_images/metadata.txt \
    --out_dir samples/alignment
```

输出：

```
samples/alignment/
├── EF4_ENG_0112_1/align_1.wav ... align_10.wav
├── EM1_ENG_0037_1/align_1.wav ... align_10.wav
└── manifest.tsv     # source / id / gender / prompt / image / output / gender_correct
```

`manifest.tsv` 的 `gender_correct` 列留空，听完手动填 True/False，统计得到 Gender Accuracy。

### 5.2 单条转换

```bash
python infer_multimodal.py --model_path <ckpt> \
    --src_wav samples/EF4_ENG_0112_1.wav \
    --ref_gen_image /path/to/Infinity/alignment_images/images/10_9.jpg \
    --output_path samples/converted.wav
```

- `--ref_audio xxx.wav`：用原 GenVC 的音频参考作对照。
- `--top_k`（默认 15）对音质影响较大，可以调。
- `--seed`：固定采样结果。

---

## 常见问题

- **`ModuleNotFoundError: infinity`**：`gen_images.sh` 必须在 Infinity 仓库根目录下运行，并且 `gen_speaker_images.py` 已经复制到 `Infinity/tools/`。
- **fairseq 装不上**：确认 Python 是 3.10，并且先执行了 `pip install pip==20.3.4`。
- **loss 周期性波动**：通常是数据顺序问题。本项目的 sampler 已经会全量打乱；如果你换了自己的 DataLoader，务必打开 shuffle。
- **`text2image: 0 utterances`**：wav 列表里的 `spk` 和 `metadata.txt` 第一列对不上。

## 致谢

- [GenVC](https://github.com/caizexin/GenVC)：语音转换主干，原说明见 [README_GenVC.md](README_GenVC.md)
- [Infinity](https://github.com/FoundationVision/Infinity)：文生图模型
- DreamVoice：说话人音色描述数据
- [CLIP](https://huggingface.co/openai/clip-vit-base-patch32)
