"""Text-Infinity-GenVC inference: convert source speech to the voice described by a text, via the
Infinity image generated from that text.

Step 1 (Infinity env): text -> image
    cd ../Infinity && python3 tools/gen_speaker_images.py --prompt_file prompts.txt --out_dir alignment_images <model flags>
Step 2 (GenVC env): image -> voice conversion (this script)

Model loading
    --model_path   checkpoint of train_multimodal_vocoder.py (GPT + HiFi-GAN), or
    --gpt_path + --vocoder_path
                   GPT from train_multimodal_genVC.py and the HiFi-GAN of another checkpoint
                   (e.g. pre_trained/GenVC_small.pth) until the vocoder is trained.

Single prompt
    python infer_multimodal.py --model_path ckpt.pth --src_wav samples/EF4_ENG_0112_1.wav \
        --ref_gen_image ../Infinity/alignment_images/images/1_0.jpg --output_path samples/converted.wav

Style-alignment table ("Text2Audio Style Alignment")
    python infer_multimodal.py --model_path ckpt.pth \
        --src_wav samples/EF4_ENG_0112_1.wav samples/EM1_ENG_0037_1.wav \
        --prompt_file prompts.txt --image_meta ../Infinity/alignment_images/metadata.txt --out_dir samples/alignment
    prompts.txt lines "id|gender|prompt"; image_meta lines "id|gender|prompt|image_path"
    -> out_dir/<src>/align_<id>.wav + manifest.tsv
"""
import argparse
import os

import torch
import torchaudio

from configs.multimodal_configs import AUDIO, TEXT2IMAGE, MultiModalTrainerConfig
from configs.vocoder_configs import BaseVocoderConfig
from inference.inference_utils import synthesize_utt
from layers.stream_generator import init_stream_support
from trainers.multimodal_hifigan_trainer import MultiModalHiFiGANTrainer
from utils import load_audio

init_stream_support()


@torch.inference_mode()
def model_init(model_path, device, vocoder_path=None):
    ckpt = torch.load(model_path, map_location="cpu")
    config = MultiModalTrainerConfig().new_from_dict(ckpt["config"])
    voc_ckpt = None
    if vocoder_path:
        voc_ckpt = torch.load(vocoder_path, map_location="cpu")
        config.vocoder_config = BaseVocoderConfig().new_from_dict(voc_ckpt["config"]["vocoder_config"])
    config.use_wandb = False
    config.acoustic_dvae_checkpoint = None
    config.content_dvae_checkpoint = None
    config.model_args.gpt_checkpoint = None
    config.model_args.hifigan_checkpoint = None
    config.is_inference = True

    model = MultiModalHiFiGANTrainer.init_from_config(config)
    # a GPT-trainer checkpoint also stores the frozen CLIP (vision_encoder.*); it is rebuilt on demand
    model.load_state_dict(ckpt["model"], strict=False)
    if voc_ckpt is not None:
        hifigan_state = {k[len("hifigan.") :]: v for k, v in voc_ckpt["model"].items() if k.startswith("hifigan.")}
        model.hifigan.load_state_dict(hifigan_state, strict=True)
        print(f">> hifigan weights restored from: {vocoder_path}")

    for m in (model.gpt, model.content_dvae, model.hifigan, model.content_extractor.model):
        m.eval()
        m.to(device)
    model.gpt.init_gpt_for_inference()
    return model, config


def convert(model, src_wav, cond_latent, top_k):
    model.config.top_k = top_k
    wav = synthesize_utt(model, src_wav, None, cond_latent=cond_latent)
    return wav.unsqueeze(0).detach().cpu()


def read_table(path):
    with open(path) as f:
        return [parts for parts in (line.strip().split("|") for line in f) if len(parts) >= 3]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", help="vocoder checkpoint, or the GPT checkpoint with --vocoder_path")
    p.add_argument("--gpt_path", help="alias of --model_path for a GPT-only checkpoint")
    p.add_argument("--vocoder_path", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--src_wav", nargs="+", default=["samples/EF4_ENG_0112_1.wav"])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ref_gen_image", help="Infinity image generated from a speaker description")
    g.add_argument("--prompt_file", help="'id|gender|prompt' lines, batch mode (needs --image_meta)")
    g.add_argument("--ref_audio", help="sanity check with GenVC's original audio prompt")
    p.add_argument("--image_meta", default="../Infinity/metadata/metadata.txt")
    p.add_argument("--output_path", default="samples/converted.wav")
    p.add_argument("--out_dir", default="samples/alignment")
    p.add_argument("--top_k", type=int, default=15)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    model_path = args.model_path or args.gpt_path
    assert model_path, "--model_path or --gpt_path is required"
    model, config = model_init(model_path, args.device, args.vocoder_path)
    sr = config.audio.sample_rate
    srcs = [(path, load_audio(path, model.content_sample_rate)) for path in args.src_wav]

    if not args.prompt_file:
        if args.ref_audio:
            cond_latent = model.get_cond_latents(AUDIO, load_audio(args.ref_audio, sr))
        else:
            cond_latent = model.get_cond_latents(TEXT2IMAGE, args.ref_gen_image)
        for i, (path, src) in enumerate(srcs):
            torch.manual_seed(args.seed)
            out = args.output_path if len(srcs) == 1 else args.output_path.replace(".wav", f"_{i}.wav")
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            torchaudio.save(out, convert(model, src, cond_latent, args.top_k), sr)
            print(f"saved {out}")
        raise SystemExit(0)

    # ---- batch mode (style-alignment table)
    id2image = {row[0]: row[-1] for row in read_table(args.image_meta)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "manifest.tsv"), "w") as manifest:
        # gender_correct is left empty for manual (listening) annotation
        manifest.write("source\tid\tgender\tprompt\timage\toutput\tgender_correct\n")
        for pid, gender, *text in read_table(args.prompt_file):
            text = "|".join(text)
            if pid not in id2image:
                print(f"no Infinity image for prompt id {pid}, skipped")
                continue
            cond_latent = model.get_cond_latents(TEXT2IMAGE, id2image[pid])
            for path, src in srcs:
                torch.manual_seed(args.seed)
                sub = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0])
                os.makedirs(sub, exist_ok=True)
                out = os.path.join(sub, f"align_{pid}.wav")
                torchaudio.save(out, convert(model, src, cond_latent, args.top_k), sr)
                manifest.write(f"{path}\t{pid}\t{gender}\t{text}\t{id2image[pid]}\t{out}\t\n")
                print(f"saved {out}")
