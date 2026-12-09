"""GenVC GPT decoder whose style prompt comes from an Infinity-generated image.

The GPT itself (content tokens -> acoustic tokens) is unchanged; only the style prompt
(32 perceiver latents prepended to the GPT input) is produced from the image:

    text2image : CLIP (B, 50, 768) --image_proj (768->d)--> PerceiverResampler (shared with audio)
    audio      : mel  (B, 80, T)   --proj_context (80->d)--> PerceiverResampler   (original GenVC)
"""
import random

import torch
import torch.nn as nn

from configs.multimodal_configs import AUDIO, TEXT2IMAGE
from layers.gpt import GPT

NUM_LATENTS = 32  # hard-coded in layers/gpt.py as well


class MultiModalGPT(GPT):
    def __init__(self, image_dim=768, **gpt_kwargs):
        super().__init__(**gpt_kwargs)
        self.image_proj = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, self.model_dim))

    # ------------------------------------------------------------------ style prompt
    @staticmethod
    def _perceiver_mask(feat_mask):
        """[latents | context] mask, see PerceiverResampler.forward."""
        if feat_mask is None:
            return None
        latent_mask = torch.ones(feat_mask.shape[0], NUM_LATENTS, dtype=torch.bool, device=feat_mask.device)
        return torch.cat([latent_mask, feat_mask.bool()], dim=-1)

    def get_style_emb(self, cond_input, return_latent=False, seq_lens=None, modality=AUDIO, feat_mask=None):
        """
        audio      : cond_input (b, 80, s) or (b, 1, 80, s); seq_lens in mel frames
        text2image : cond_input (b, N, 768) CLIP features; feat_mask (b, N)
        returns (b, d, 32), same as GPT.get_style_emb
        """
        if return_latent or modality == AUDIO:
            return super().get_style_emb(cond_input, return_latent=return_latent, seq_lens=seq_lens)
        x = self.image_proj(cond_input)
        latents = self.conditioning_perceiver(x, mask=self._perceiver_mask(feat_mask), skip_proj=True)
        return latents.transpose(1, 2)

    def get_cond_latents(self, modality, cond_mels=None, cond_lens=None, cond_feats=None, cond_feat_mask=None):
        """Returns GPT prefix latents (b, 32, d)."""
        if modality == AUDIO:
            seq_lens = None if cond_lens is None else cond_lens // self.perceiver_cond_length_compression
            return self.get_style_emb(cond_mels, seq_lens=seq_lens, modality=AUDIO).transpose(1, 2)
        return self.get_style_emb(cond_feats, modality=TEXT2IMAGE, feat_mask=cond_feat_mask).transpose(1, 2)

    # ------------------------------------------------------------------ training
    def forward(
        self,
        text_inputs,
        text_lengths,
        audio_codes,
        wav_lengths,
        cond_mels=None,
        cond_lens=None,
        cond_latents=None,
        return_attentions=False,
        return_latent=False,
        cond_modality=AUDIO,
        cond_feats=None,
        cond_feat_mask=None,
    ):
        """Same as GPT.forward plus `cond_modality` / `cond_feats` / `cond_feat_mask`.
        For the audio modality it is exactly the original GenVC path."""
        if cond_latents is None and cond_modality != AUDIO:
            cond_latents = self.get_cond_latents(cond_modality, cond_feats=cond_feats, cond_feat_mask=cond_feat_mask)
        if cond_latents is not None and cond_mels is None:
            # GPT.forward only reads cond_mels.shape[0] once cond_latents is given
            cond_mels = cond_latents
        return super().forward(
            text_inputs,
            text_lengths,
            audio_codes,
            wav_lengths,
            cond_mels=cond_mels,
            cond_lens=cond_lens,
            cond_latents=cond_latents,
            return_attentions=return_attentions,
            return_latent=return_latent,
        )

    @torch.no_grad()
    def eval_sample(self, text_inputs, text_lens, cond_latents):
        """cond_latents: (b, 32, d). Reconstructs sample 0 with its own prompt and converts it to
        the prompt of a random other sample in the batch."""
        self.init_gpt_for_inference()
        text_input = text_inputs[0][: text_lens[0]].unsqueeze(0)

        mel_code = self.generate(cond_latents[0:1], text_input)[0]
        mel_code = mel_code[(mel_code != self.stop_audio_token).nonzero().squeeze()]

        tgt_idx = random.randint(0, cond_latents.shape[0] - 1)
        cv_mel_code = self.generate(cond_latents[tgt_idx : tgt_idx + 1], text_input.clone())[0]
        cv_mel_code = cv_mel_code[(cv_mel_code != self.stop_audio_token).nonzero().squeeze()]

        del self.gpt_inference
        del self.gpt.wte
        return 0, mel_code, tgt_idx, cv_mel_code


def build_multimodal_gpt(config):
    a = config.model_args
    return MultiModalGPT(
        image_dim=a.vision_encoder_dim,
        layers=a.gpt_layers,
        model_dim=a.gpt_n_model_channels,
        start_text_token=a.gpt_start_text_token,
        stop_text_token=a.gpt_stop_text_token,
        heads=a.gpt_n_heads,
        max_text_tokens=a.gpt_max_text_tokens,
        max_mel_tokens=a.gpt_max_audio_tokens,
        max_prompt_tokens=a.gpt_max_prompt_tokens,
        number_text_tokens=a.gpt_number_text_tokens,
        num_audio_tokens=a.gpt_num_audio_tokens,
        start_audio_token=a.gpt_start_audio_token,
        stop_audio_token=a.gpt_stop_audio_token,
        code_stride_len=a.gpt_code_stride_len,
    )
