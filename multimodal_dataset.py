"""Dataset for Text-Infinity-GenVC.

Every sample is (target speech, style prompt):
    text2image : an Infinity image generated from the speaker's DreamVoice description
    audio      : (optional, --mix_audio) a slice of the same utterance, original GenVC prompt

Batches contain a single prompt type; ModalityBatchSampler builds them and reshuffles
*everything* every epoch. Do not rely on the metafile order: an unshuffled VCTK block in the
metafile caused the periodic loss oscillation seen in the text-modal experiment.
"""
import random
import sys
from collections import defaultdict

import torch
import torch.utils.data
from PIL import Image

from configs.multimodal_configs import AUDIO, TEXT2IMAGE
from dataset import get_prompt_slice
from utils import load_audio

torch.set_num_threads(1)


# ---------------------------------------------------------------- metafile readers
def read_wav_list(path):
    """lines 'wav_path|spk' -> list of (wav_path, spk)"""
    items = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            items.append((parts[0], parts[1]))
    return items


def read_spk2values(path):
    """lines 'spk|...|value' -> {spk: [value, ...]} (first field = speaker, last field = value)"""
    spk2values = defaultdict(list)
    with open(path) as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 2 or not parts[-1]:
                continue
            spk2values[parts[0]].append(parts[-1])
    return dict(spk2values)


class MultiModalVCDataset(torch.utils.data.Dataset):
    def __init__(self, config, is_eval=False):
        model_args = config.model_args
        self.is_eval = is_eval
        self.sample_rate = config.audio.sample_rate
        self.text_frame_rate = config.text_frame_rate
        self.max_conditioning_length = model_args.max_conditioning_length
        self.min_conditioning_length = model_args.min_conditioning_length
        self.max_text_len = model_args.max_text_length
        self.min_text_len = model_args.min_text_length
        self.debug_failures = model_args.debug_loading_failures
        # content tokens: 20 ms frames, content DVAE compresses 4x -> 1 token = 0.08 s
        self.content2wavRatio = int(self.text_frame_rate * self.sample_rate) * 4

        split = "test" if is_eval else "train"
        wav_list = read_wav_list(config.test_metafile if is_eval else config.train_metafile)
        self.spk2images = read_spk2values(config.text2image_file)

        self.samples = []  # dicts: audio_file, spk, modality
        self.indices_by_modality = {}
        for modality in config.modalities:
            assert modality in (AUDIO, TEXT2IMAGE), f"unknown modality {modality}"
            indices, dropped = [], 0
            for wav_path, spk in wav_list:
                if modality == TEXT2IMAGE and spk not in self.spk2images:
                    dropped += 1
                    continue
                indices.append(len(self.samples))
                self.samples.append({"audio_file": wav_path, "spk": spk, "modality": modality})
            self.indices_by_modality[modality] = indices
            msg = f" > [{split}] {modality}: {len(indices)} utterances"
            if modality == TEXT2IMAGE:
                msg += f", {len(self.spk2images)} speakers with images, {dropped} utterances dropped (speaker has no image)"
            print(msg)

        from layers.modality_encoders import ImageProcessor

        self.image_processor = ImageProcessor(model_args.vision_encoder_name)

    def __len__(self):
        return len(self.samples)

    # ------------------------------------------------------------ loading
    def load_item(self, sample):
        audiopath, spk, modality = sample["audio_file"], sample["spk"], sample["modality"]
        wav = load_audio(audiopath, self.sample_rate)
        if wav is None:
            raise RuntimeError(f"could not load {audiopath}")
        res = {
            "wav": wav,
            "wav_lengths": torch.tensor(wav.shape[-1], dtype=torch.long),
            "filenames": audiopath,
            "spk": spk,
            "modality": modality,
        }
        if modality == AUDIO:  # masking GT prompt: slice of the same utterance
            cond, cond_len = get_prompt_slice(
                audiopath, self.max_conditioning_length, self.min_conditioning_length, self.sample_rate, self.is_eval
            )
            if cond is None:
                raise RuntimeError(f"could not load prompt {audiopath}")
            res.update(conditioning=cond.unsqueeze(1), cond_lens=torch.tensor(cond_len, dtype=torch.long), condition_path=audiopath)
        else:
            images = self.spk2images[spk]
            image_path = images[0] if self.is_eval else random.choice(images)
            img = Image.open(image_path).convert("RGB")
            res.update(cond_pixels=self.image_processor([img])[0], condition_path=image_path)
        return res

    def __getitem__(self, index):
        sample = self.samples[index]
        for _ in range(10):
            try:
                return self.load_item(sample)
            except Exception:
                if self.debug_failures:
                    print(f"error loading {sample['audio_file']} {sys.exc_info()}")
                # retry with another sample of the SAME modality to keep the batch homogeneous
                sample = self.samples[random.choice(self.indices_by_modality[sample["modality"]])]
        raise RuntimeError(f"too many loading failures for modality {sample['modality']}")

    # ------------------------------------------------------------ batching
    def collate_fn(self, batch):
        B = len(batch)
        modality = batch[0]["modality"]
        assert all(b["modality"] == modality for b in batch), "batches must contain a single prompt type"
        batch = {k: [dic[k] for dic in batch] for k in batch[0]}
        batch["modality"] = modality

        # ---- target speech: same random crop as dataset.VCWaveDataset.collate_fn
        batch["wav_lengths"] = torch.stack(batch["wav_lengths"])
        batch["text_lengths"] = batch["wav_lengths"] // self.content2wavRatio
        batch_wav_len = random.randint(self.min_text_len * self.content2wavRatio, self.max_text_len * self.content2wavRatio)
        batch_wav_len = min(batch_wav_len, batch["wav_lengths"].max().item())
        batch_text_len = batch_wav_len // self.content2wavRatio
        batch_wav_len = batch_text_len * self.content2wavRatio

        wav_padded = torch.zeros(B, 1, batch_wav_len)
        for i in range(B):
            wav = batch["wav"][i]
            gap = wav.shape[-1] - batch_wav_len
            if gap < 0:
                new_len = batch["wav_lengths"][i] // self.content2wavRatio * self.content2wavRatio
                wav_padded[i, :, :new_len] = wav[:, :new_len]
                batch["wav_lengths"][i] = new_len
                batch["text_lengths"][i] = new_len // self.content2wavRatio
            else:
                start = random.randint(0, gap)
                wav_padded[i, :] = wav[:, start : start + batch_wav_len]
                batch["wav_lengths"][i] = batch_wav_len
                batch["text_lengths"][i] = batch_text_len
        batch["wav"] = wav_padded

        # ---- style prompt
        if modality == AUDIO:
            batch["cond_lens"] = torch.stack(batch["cond_lens"])
            cond_len = torch.max(batch["cond_lens"])
            condition_wavs = torch.zeros(B, 1, 1, cond_len)
            for i in range(B):
                cond = batch["conditioning"][i]
                start = random.randint(0, cond.shape[-1] - cond_len)
                condition_wavs[i, :] = cond[:, :, start : start + cond_len]
                batch["cond_lens"][i] = cond_len
            batch["conditioning"] = condition_wavs
        else:
            batch["cond_pixels"] = torch.stack(batch["cond_pixels"])
        return batch


class ModalityBatchSampler(torch.utils.data.Sampler):
    """Yields lists of indices; each batch contains a single prompt type.

    Every epoch: shuffle the samples inside each modality, cut them into batches,
    optionally up-sample / cap per modality, then shuffle the order of all batches.
    """

    def __init__(
        self,
        indices_by_modality,
        batch_size,
        shuffle=True,
        drop_last=True,
        seed=1994,
        num_replicas=1,
        rank=0,
        max_batches_per_modality=0,
        modality_upsample=None,
    ):
        self.indices_by_modality = {m: list(v) for m, v in indices_by_modality.items() if len(v) > 0}
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.max_batches = max_batches_per_modality
        self.upsample = modality_upsample or {}
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self, rng):
        all_batches = []
        for modality in sorted(self.indices_by_modality):
            idx = list(self.indices_by_modality[modality])
            if self.shuffle:
                rng.shuffle(idx)
            batches = [idx[i : i + self.batch_size] for i in range(0, len(idx), self.batch_size)]
            if self.drop_last and batches and len(batches[-1]) < self.batch_size:
                batches = batches[:-1]
            if not batches:
                continue
            target = int(round(len(batches) * float(self.upsample.get(modality, 1.0))))
            if target > len(batches):
                batches = batches + [batches[rng.randrange(len(batches))] for _ in range(target - len(batches))]
            elif target < len(batches):
                batches = batches[:target]
            if self.max_batches > 0:
                batches = batches[: self.max_batches]
            all_batches.extend(batches)
        if self.shuffle:
            rng.shuffle(all_batches)
        # equal number of batches on every DDP rank
        n = len(all_batches) // self.num_replicas
        return all_batches[self.rank : n * self.num_replicas : self.num_replicas]

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = self._batches(rng)
        self.epoch += 1  # the Coqui trainer does not call set_epoch without DDP
        return iter(batches)

    def __len__(self):
        return len(self._batches(random.Random(self.seed + self.epoch)))
