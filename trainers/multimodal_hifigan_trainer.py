"""HiFi-GAN stage for Text-Infinity-GenVC + inference helpers.

Vocoder training is identical to GenVC (audio prompts, GPT frozen); only the GPT is the
text2image one so that its latents match the trained checkpoint. At inference the same object
turns an Infinity image (or an audio reference) into GPT prefix latents.
"""
import torch
from coqpit import Coqpit
from PIL import Image

from configs.multimodal_configs import AUDIO
from layers.modality_encoders import ImageProcessor, build_vision_encoder
from layers.multimodal_gpt import build_multimodal_gpt
from trainers.hifigan_trainer import HiFiGANTrainer
from trainers.multimodal_gpt_trainer import load_gpt_weights


class MultiModalHiFiGANTrainer(HiFiGANTrainer):
    def __init__(self, config: Coqpit):
        gpt_checkpoint = config.model_args.gpt_checkpoint
        config.model_args.gpt_checkpoint = None
        super().__init__(config)
        config.model_args.gpt_checkpoint = gpt_checkpoint

        self.gpt = build_multimodal_gpt(config)
        if gpt_checkpoint:
            load_gpt_weights(self.gpt, gpt_checkpoint)
        self.vision_encoder = None
        self.image_processor = None

    # ------------------------------------------------------------------ inference helpers
    def build_vision_encoder(self):
        """Load the frozen CLIP encoder (inference only)."""
        self.vision_encoder = build_vision_encoder(self.config.model_args).to(self.device).eval()
        self.image_processor = ImageProcessor(self.config.model_args.vision_encoder_name)

    @torch.no_grad()
    def get_image_cond_latents(self, image_path: str):
        if self.vision_encoder is None:
            self.build_vision_encoder()
        pixels = self.image_processor([Image.open(image_path).convert("RGB")]).to(self.device)
        feats, feat_mask = self.vision_encoder(pixels)
        return self.gpt.get_cond_latents("text2image", cond_feats=feats, cond_feat_mask=feat_mask)

    @torch.no_grad()
    def get_cond_latents(self, modality, prompt):
        """prompt: an Infinity image path (text2image) or an audio tensor (1, T) at config.audio.sample_rate."""
        if modality == AUDIO:
            return self.get_gpt_cond_latents(prompt.to(self.device), self.config.audio.sample_rate)
        return self.get_image_cond_latents(prompt)

    @staticmethod
    def init_from_config(config):
        return MultiModalHiFiGANTrainer(config)
