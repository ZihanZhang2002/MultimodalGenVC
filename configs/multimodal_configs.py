"""Configs for Text-Infinity-GenVC.

Pipeline: speaker description (text) --Infinity--> image --CLIP--> style perceiver --> GenVC GPT
"""
from dataclasses import dataclass, field
from typing import List

from configs.genVC_train_configs import GPTArgs, GPTTrainerConfig

# style-prompt types
TEXT2IMAGE = "text2image"  # Infinity image generated from the speaker description (the main one)
AUDIO = "audio"  # original GenVC prompt (masking GT), optional, see --mix_audio

ALL_MODALITIES = (TEXT2IMAGE, AUDIO)


@dataclass
class MultiModalGPTArgs(GPTArgs):
    # vision encoder (frozen) for the Infinity images
    vision_encoder_name: str = "openai/clip-vit-base-patch32"
    vision_encoder_dim: int = 768
    vision_select_layer: int = -1
    vision_select_feature: str = "cls_patch"  # "patch" drops CLS (LLaVA style), "cls_patch" keeps all 50 tokens


@dataclass
class MultiModalTrainerConfig(GPTTrainerConfig):
    model_args: MultiModalGPTArgs = field(default_factory=MultiModalGPTArgs)

    # [text2image] or [text2image, audio]
    modalities: List[str] = field(default_factory=lambda: [TEXT2IMAGE])

    # train_metafile / test_metafile (inherited): wavs of the described speakers (DreamVoice:
    # LibriTTS-R + VCTK), lines "wav_path|spk". Also used by the vocoder trainer.

    # Output of Infinity/tools/gen_speaker_images.py: lines "spk|gender|prompt|image_path"
    # (first field = spk, last field = image path; several images per speaker allowed)
    text2image_file: str = ""

    # each epoch: cap the number of batches per modality (0 = use every sample)
    max_batches_per_modality: int = 0
    # e.g. {"text2image": 2.0}: repeat that modality's batches inside an epoch. Missing keys = 1.0
    modality_upsample: dict = field(default_factory=lambda: {})
