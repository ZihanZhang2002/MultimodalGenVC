"""Trainer for Text-Infinity-GenVC (GPT stage)."""
from typing import Dict, List, Union

import torch
import torch.nn.functional as F
import torchaudio
import wandb
from coqpit import Coqpit
from torch.utils.data import DataLoader
from trainer.utils.distributed import get_rank

from configs.multimodal_configs import AUDIO, TEXT2IMAGE
from layers.modality_encoders import build_vision_encoder
from layers.multimodal_gpt import build_multimodal_gpt
from multimodal_dataset import ModalityBatchSampler, MultiModalVCDataset
from trainers.gpt_trainer import GPTTrainer


def load_gpt_weights(gpt, path, strict=False):
    """Load GPT weights from a GenVC / Multimodal GenVC checkpoint (Coqui format or raw state dict).
    strict=False so that a uni-modal GenVC checkpoint can initialise the multimodal model
    (the new image_proj is reported as missing and starts from random)."""
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if any(k.startswith("gpt.") for k in state):
        state = {k[len("gpt.") :]: v for k, v in state.items() if k.startswith("gpt.")}
    # the inference-only modules must not be loaded
    state = {k: v for k, v in state.items() if not k.startswith("gpt_inference.") and not k.startswith("gpt.wte.")}
    missing, unexpected = gpt.load_state_dict(state, strict=strict)
    print(f">> gpt weights restored from: {path}")
    if missing:
        print(f"   missing keys ({len(missing)}): {sorted({k.split('.')[0] for k in missing})}")
    if unexpected:
        print(f"   unexpected keys ({len(unexpected)}): {sorted({k.split('.')[0] for k in unexpected})}")


class MultiModalGPTTrainer(GPTTrainer):
    def __init__(self, config: Coqpit):
        # Build the GenVC parts (DVAEs, ContentVec, mel extractors) with the parent constructor,
        # without wandb and checkpoint loading, then swap in the multimodal GPT.
        gpt_checkpoint, use_wandb = config.model_args.gpt_checkpoint, config.use_wandb
        config.model_args.gpt_checkpoint, config.use_wandb = None, False
        super().__init__(config)
        config.model_args.gpt_checkpoint, config.use_wandb = gpt_checkpoint, use_wandb

        self.gpt = build_multimodal_gpt(config)
        if gpt_checkpoint:
            load_gpt_weights(self.gpt, gpt_checkpoint)

        self.vision_encoder = build_vision_encoder(config.model_args)

        self.eval_samples = {}  # modality -> list of logged objects
        self.eval_done = set()
        self.last_mel_loss = {}
        self.wandb_tables = {}
        if self.config.use_wandb and get_rank() == 0:
            wandb.init(project=config.wandb_project, name=config.wandb_run_name, config=config.to_dict())
            wandb.watch(self.gpt)

    # ------------------------------------------------------------------ data
    @torch.no_grad()
    def _compute_codes(self, batch):
        """target speech -> acoustic codes (GPT targets) and content codes (GPT inputs). Same as GenVC."""
        if self.config.audio.sample_rate != self.acoustic_sample_rate:
            acoustic_dvae_wav = torchaudio.functional.resample(
                batch["wav"],
                orig_freq=self.config.audio.sample_rate,
                new_freq=self.acoustic_sample_rate,
                lowpass_filter_width=64,
                rolloff=0.9475937167399596,
                resampling_method="kaiser_window",
                beta=14.769656459379492,
            )
        else:
            acoustic_dvae_wav = batch["wav"]
        dvae_mel_spec = self.torch_mel_spectrogram_dvae(acoustic_dvae_wav)
        batch["audio_codes"] = self.acoustic_dvae.get_codebook_indices(dvae_mel_spec)

        if self.config.audio.sample_rate != self.content_sample_rate:
            content_wav = torchaudio.functional.resample(
                batch["wav"], orig_freq=self.config.audio.sample_rate, new_freq=self.content_sample_rate
            )
        else:
            content_wav = batch["wav"]
        content_wav = F.pad(content_wav, (0, int(self.config.text_frame_rate * self.content_sample_rate)))
        content_feat = self.content_extractor.extract_content_features(content_wav.squeeze(1)).transpose(1, 2)
        batch["text_inputs"] = self.content_dvae.get_codebook_indices(content_feat)
        batch["text_lengths"] = batch["text_lengths"].to(torch.long)
        return batch

    @torch.no_grad()
    def format_batch_on_device(self, batch):
        batch = self._compute_codes(batch)
        if batch["modality"] == AUDIO:
            B, n, C, T = batch["conditioning"].size()
            mel = self.torch_mel_spectrogram_style_encoder(batch["conditioning"].view(B * n, C, T))
            batch["cond_mels"] = mel.view(B, n, mel.size(1), mel.size(2))
        else:  # TEXT2IMAGE
            batch["cond_feats"], batch["cond_feat_mask"] = self.vision_encoder(batch["cond_pixels"])
        return batch

    # ------------------------------------------------------------------ steps
    def forward(self, text_inputs, text_lengths, audio_codes, wav_lengths, cond_mels=None, cond_lens=None, **kwargs):
        return self.gpt(text_inputs, text_lengths, audio_codes, wav_lengths, cond_mels=cond_mels, cond_lens=cond_lens, **kwargs)

    def _cond_kwargs(self, batch):
        if batch["modality"] == AUDIO:
            return dict(cond_mels=batch["cond_mels"], cond_lens=batch["cond_lens"], cond_modality=AUDIO)
        return dict(cond_feats=batch["cond_feats"], cond_feat_mask=batch["cond_feat_mask"], cond_modality=TEXT2IMAGE)

    def train_step(self, batch, criterion):
        modality = batch["modality"]
        loss_text, loss_mel, top10acc, _ = self.forward(
            batch["text_inputs"], batch["text_lengths"], batch["audio_codes"], batch["wav_lengths"], **self._cond_kwargs(batch)
        )
        args = self.config.model_args
        loss_dict = {
            "loss_text_ce": loss_text,
            "loss_mel_ce": loss_mel,
            "loss": args.gpt_loss_text_ce_weight * loss_text + args.gpt_loss_mel_ce_weight * loss_mel,
            "top10acc": top10acc,
            # per-modality curves (the key diagnostic of these experiments)
            f"loss_mel_ce_{modality}": loss_mel.detach(),
            f"top10acc_{modality}": top10acc.detach(),
        }
        self.loss_dict = {k: v.item() for k, v in loss_dict.items()}
        self.last_mel_loss[modality] = self.loss_dict["loss_mel_ce"]
        return {"model_outputs": None}, loss_dict

    def eval_step(self, batch, criterion):
        modality = batch["modality"]
        if self.config.use_wandb and get_rank() == 0 and modality not in self.eval_done:
            self.eval_done.add(modality)
            try:
                self.generate_eval_sample(batch)
            except Exception as e:  # never kill training because of a logging sample
                print(f" > eval sample for {modality} failed: {e}")
        return self.train_step(batch, criterion)

    @torch.no_grad()
    def generate_eval_sample(self, batch):
        modality = batch["modality"]
        kw = self._cond_kwargs(batch)
        cond_latents = self.gpt.get_cond_latents(
            modality, kw.get("cond_mels"), kw.get("cond_lens"), kw.get("cond_feats"), kw.get("cond_feat_mask")
        )
        src_id, gen_code, tgt_id, cv_code = self.gpt.eval_sample(batch["text_inputs"], batch["text_lengths"], cond_latents)

        def to_wav(code):
            mel, _ = self.acoustic_dvae.decode(code.view(1, -1))
            return self.torch_mel_spectrogram_dvae.invert(mel).squeeze()

        sr = self.config.audio.sample_rate

        def prompt_obj(i):
            if modality == AUDIO:
                return wandb.Audio(batch["conditioning"][i].squeeze().cpu().numpy(), sample_rate=sr)
            return wandb.Image(batch["condition_path"][i])

        src = batch["wav"][src_id].squeeze().cpu().numpy()[: batch["wav_lengths"][src_id]]
        self.eval_samples[modality] = [
            wandb.Audio(src, sample_rate=sr),
            prompt_obj(src_id),
            wandb.Audio(to_wav(gen_code), sample_rate=sr),
            prompt_obj(tgt_id),
            wandb.Audio(to_wav(cv_code), sample_rate=sr),
        ]

    # ------------------------------------------------------------------ hooks
    def on_train_epoch_start(self, trainer):
        super().on_train_epoch_start(trainer)
        self.vision_encoder.to(self.device)
        self.vision_encoder.eval()
        self.eval_done = set()

    def on_epoch_end(self, trainer):
        if not (self.config.use_wandb and get_rank() == 0):
            return
        log_dict = {"epoch": trainer.epochs_done}
        for k, v in trainer.keep_avg_train.avg_values.items():
            if "loss" in k or "top10acc" in k:
                log_dict[k] = v
        for k, v in trainer.keep_avg_eval.avg_values.items():
            if "loss" in k or "top10acc" in k:
                log_dict["Eval_" + k] = v
        wandb.log(log_dict)

        # Griffin-Lim samples are only worth listening to once the mel CE is low enough
        for modality, row in self.eval_samples.items():
            if self.last_mel_loss.get(modality, 99.0) >= 4.0:
                continue
            if modality not in self.wandb_tables:
                self.wandb_tables[modality] = wandb.Table(
                    columns=["Source", "Own prompt", "Reconstructed", "Target prompt", "Converted"]
                )
            self.wandb_tables[modality].add_data(*row)
            wandb.log({f"{self.config.wandb_run_name} {modality} samples": self.wandb_tables[modality]})
        self.eval_samples = {}

    # ------------------------------------------------------------------ loader
    def get_data_loader(
        self,
        config: Coqpit,
        assets: Dict,
        is_eval: bool,
        samples: Union[List[Dict], List[List]],
        verbose: bool,
        num_gpus: int,
        rank: int = None,
    ) -> "DataLoader":
        dataset = MultiModalVCDataset(config, is_eval=is_eval)
        if num_gpus > 1:
            torch.distributed.barrier()
        sampler = ModalityBatchSampler(
            dataset.indices_by_modality,
            batch_size=config.eval_batch_size if is_eval else config.batch_size,
            shuffle=not is_eval,
            drop_last=True,
            seed=config.training_seed,
            num_replicas=max(num_gpus, 1),
            rank=rank if rank is not None else get_rank(),
            max_batches_per_modality=config.max_batches_per_modality,
            modality_upsample=None if is_eval else config.modality_upsample,
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=dataset.collate_fn,
            num_workers=config.num_eval_loader_workers if is_eval else config.num_loader_workers,
            pin_memory=False,
        )

    @staticmethod
    def init_from_config(config):
        return MultiModalGPTTrainer(config)
