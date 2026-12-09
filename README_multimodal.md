# Text-Infinity-GenVC

用文字描述控制目标音色，流程如下：

```
说话人描述 (text) ──Infinity──▶ 图像 ──CLIP ViT-B/32──▶ image_proj ──▶ style perceiver ──▶ GenVC GPT ──▶ HiFi-GAN
```

纯文本（e5）只有约 20–60 个 token，perceiver 学不好。所以先用 Infinity 把描述生成一张图像，再用 CLIP 取 50 个 token（`select_layer=-1`，CLS + 7×7 patch）作为 style prompt。

GPT（content token → acoustic token）沿用 GenVC，可以用 `GenVC_small.pth` 初始化。新增的参数只有 `image_proj`（LayerNorm + Linear 768→d）。perceiver 与原 audio prompt 共用。

## 文件

```
../Infinity/tools/gen_speaker_images.py   描述 → 图像，输出 metadata.txt
configs/multimodal_configs.py             配置（CLIP 参数、text2image_file 等）
configs/multimodal_presets.py             路径 PATHS + 命令行参数
layers/modality_encoders.py               冻结的 CLIP + image processor
layers/multimodal_gpt.py                  MultiModalGPT = GenVC GPT + image_proj
layers/perceiver_encoder.py               (改) forward 增加 skip_proj
multimodal_dataset.py                     数据集 + 每个 epoch 全量打乱的 batch sampler
trainers/multimodal_gpt_trainer.py        GPT 训练
trainers/multimodal_hifigan_trainer.py    vocoder 训练 + 推理接口
inference/inference_utils.py              (改) synthesize_utt 可直接传入 cond_latent
train_multimodal_genVC.py / train_multimodal_vocoder.py / infer_multimodal.py
```

## 1. 生成图像（Infinity 环境）

```bash
cd ../Infinity
python3 tools/gen_speaker_images.py --prompt_file dv_spk2text.txt --out_dir metadata \
    --pn 1M --model_path weights/infinity_2b_reg.pth --vae_type 32 --vae_path weights/infinity_vae_d32_reg.pth \
    --text_encoder_ckpt weights/flan-t5-xl --cfg 4 --tau 0.5 --rope2d_normalized_by_hw 2 \
    --add_lvl_embeding_only_first_block 1 --rope2d_each_sa_layer 1 --use_scale_schedule_embedding 0 \
    --use_bit_label 1 --model_type infinity_2b --text_channels 2048 --apply_spatial_patchify 0
```

- 输入每行是 `spk|gender|prompt`（`spk|prompt` 也可以）。
- 输出：`metadata/images/*.jpg`，以及 `metadata/metadata.txt`（每行 `spk|gender|prompt|image_path`）。
- 多卡：每张卡各起一个进程，加 `--num_shards N --shard_id i`，全部跑完后再运行一次 `--merge_only` 合并。已生成的图像会自动跳过。
- `--prompt_template "A close-up portrait photo of the speaker. {prompt}"` 可以让生成结果更偏人脸，默认直接使用原描述。

## 2. 训练 GPT（GenVC 环境）

路径在 `configs/multimodal_presets.py` 的 `PATHS` 里改，也可以用同名命令行参数覆盖：

| 参数 | 每行格式 |
| --- | --- |
| `train_metafile` / `test_metafile`：DreamVoice 说话人的音频（LibriTTS-R + VCTK） | `wav_path\|spk` |
| `text2image_file`：第 1 步生成的 metadata.txt | `spk\|gender\|prompt\|image_path` |

没有对应图像的说话人会被丢弃，丢了多少会打印出来。一个说话人有多张图像时，训练时每次随机取一张。

```bash
CUDA_VISIBLE_DEVICES=0 python train_multimodal_genVC.py
# 可选：混入 GenVC 原本的 audio prompt（masking GT），防止 GPT 退化
CUDA_VISIBLE_DEVICES=0 python train_multimodal_genVC.py --mix_audio --run_name t2i_mix_audio
```

- 默认超参与 Notion 记录一致：batch=24，AdamW lr=1e-6，warmup=6000，MultiStepLR [14, 20]×0.5，grad clip=1.0。
- `--gpt_checkpoint ''`：从头训练。
- `--restore_path`：断点续训。
- 不认识的参数会交给 Coqui Trainer。
- wandb 会按 prompt 类型记录 `loss_mel_ce_text2image`、`top10acc_text2image`（加了 `--mix_audio` 时还有 `_audio`），并附上 eval 样本表（图像 + 重建 / 转换音频）。
- 每个 batch 只含一种 prompt 类型。每个 epoch 会把所有样本和 batch 全量重新打乱，不依赖 metafile 顺序（之前 VCTK 没 shuffle 导致 loss 周期性波动）。

## 3. 训练 Vocoder

```bash
CUDA_VISIBLE_DEVICES=0 python train_multimodal_vocoder.py \
    --gpt_checkpoint exp/text_infinity_genvc/<run>/best_model.pth [--hifigan_checkpoint pre_trained/GenVC_small.pth]
```

## 4. 推理 / Text2Audio Style Alignment

先在 Infinity 环境里用 `gen_speaker_images.py` 为 prompts.txt（每行 `id|gender|prompt`）生成图像，再运行：

```bash
python infer_multimodal.py --gpt_path exp/.../best_model.pth --vocoder_path pre_trained/GenVC_small.pth \
    --src_wav samples/EF4_ENG_0112_1.wav samples/EM1_ENG_0037_1.wav \
    --prompt_file prompts.txt --image_meta ../Infinity/alignment_images/metadata.txt --out_dir samples/alignment
```

- 输出 `<out_dir>/<源音频名>/align_<id>.wav` 和 `manifest.tsv`。`gender_correct` 列留空，听完手动标 True/False，用来算 Gender Accuracy。
- 单张图像：`--ref_gen_image xxx.jpg`。
- 对照：`--ref_audio xxx.wav`，用原 GenVC 的 audio prompt。
- 训好 vocoder 后改用 `--model_path`。

Infinity（torch 2.5 + flash_attn）和 GenVC（torch 2.3 + fairseq）的依赖不兼容，所以文本→图像和图像→语音分在两个环境里各跑一步。
