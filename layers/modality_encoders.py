"""Frozen CLIP ViT-B/32 encoder for the Infinity-generated speaker images.

Output fed to the style perceiver: (B, 50 or 49, 768) + mask; 50 = CLS + 7x7 patches @224.
"""
import torch
import torch.nn as nn
from transformers import CLIPImageProcessor, CLIPVisionModel


class ImageProcessor:
    """Lives in the dataset workers. PIL images -> (N, 3, 224, 224) float tensor."""

    def __init__(self, name: str):
        self.processor = CLIPImageProcessor.from_pretrained(name)

    def __call__(self, pil_images):
        return self.processor(images=pil_images, return_tensors="pt")["pixel_values"]


class FrozenVisionEncoder(nn.Module):
    def __init__(self, name: str, select_layer: int = -1, select_feature: str = "cls_patch"):
        super().__init__()
        self.model = CLIPVisionModel.from_pretrained(name)
        self.model.eval()
        self.model.requires_grad_(False)
        self.select_layer = select_layer
        assert select_feature in ("patch", "cls_patch"), select_feature
        self.select_feature = select_feature

    @torch.no_grad()
    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values, output_hidden_states=True)
        feats = out.hidden_states[self.select_layer]  # (B, 50, 768)
        if self.select_feature == "patch":
            feats = feats[:, 1:]
        mask = torch.ones(feats.shape[:2], dtype=torch.bool, device=feats.device)
        return feats, mask

    def train(self, mode: bool = True):  # always stay in eval mode
        return super().train(False)


def build_vision_encoder(model_args):
    return FrozenVisionEncoder(
        model_args.vision_encoder_name, model_args.vision_select_layer, model_args.vision_select_feature
    )
