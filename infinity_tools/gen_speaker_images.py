"""Generate one image per speaker-description prompt with Infinity (Text2Image for Multimodal GenVC).

Input  (--prompt_file): lines "spk|gender|prompt" (DreamVoice dv_spk2text style; "spk|prompt" also works)
Output (--out_dir):
    images/<spk>_<line_idx>.jpg
    metadata.txt   lines "spk|gender|prompt|image_path"   (read by MultimodalGenVC as text2image_file)

Run from the Infinity root, e.g. (same model flags as scripts/infer.sh):
    python3 tools/gen_speaker_images.py --prompt_file dv_spk2text.txt --out_dir metadata \
        --pn 1M --model_path weights/infinity_2b_reg.pth --vae_type 32 \
        --vae_path weights/infinity_vae_d32_reg.pth --text_encoder_ckpt weights/flan-t5-xl \
        --cfg 4 --tau 0.5 --rope2d_normalized_by_hw 2 --add_lvl_embeding_only_first_block 1 \
        --rope2d_each_sa_layer 1 --use_scale_schedule_embedding 0 --use_bit_label 1 \
        --model_type infinity_2b --text_channels 2048 --apply_spatial_patchify 0
Multi-GPU: launch one process per GPU with --num_shards N --shard_id i, then merge with --merge_only.
Re-running skips images that already exist.
"""
import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))  # Infinity root

import cv2
import torch
from torch.cuda.amp import autocast

from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from tools.run_infinity import add_common_arguments, gen_one_img, load_tokenizer, load_transformer, load_visual_tokenizer


def read_prompts(path):
    rows = []
    with open(path) as f:
        for idx, line in enumerate(f):
            parts = line.strip().split("|")
            if len(parts) < 2 or not parts[-1]:
                continue
            spk = parts[0]
            gender = parts[1] if len(parts) >= 3 else ""
            prompt = "|".join(parts[2:]) if len(parts) >= 3 else parts[1]
            rows.append((idx, spk, gender, prompt))
    return rows


def shard_meta_path(out_dir, shard_id, num_shards):
    return osp.join(out_dir, f"metadata.shard{shard_id}of{num_shards}.txt")


def merge(out_dir, num_shards):
    lines = []
    for i in range(num_shards):
        p = shard_meta_path(out_dir, i, num_shards)
        if osp.exists(p):
            lines += open(p).read().splitlines()
    # keep prompt-file order and drop duplicates from re-runs
    order = {}
    for line in lines:
        order[line] = order.get(line, len(order))
    with open(osp.join(out_dir, "metadata.txt"), "w") as f:
        f.write("\n".join(sorted(order, key=order.get)) + "\n")
    spks = {line.split("|")[0] for line in order}
    print(f"metadata.txt: {len(order)} images, {len(spks)} speakers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--out_dir", default="metadata")
    parser.add_argument(
        "--prompt_template",
        default="{prompt}",
        help="e.g. 'A close-up portrait photo of the speaker. {prompt}' to push the images towards faces "
        "(closer to the VoxCeleb2 face images the image perceiver is trained on)",
    )
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--merge_only", action="store_true")
    args = parser.parse_args()

    os.makedirs(osp.join(args.out_dir, "images"), exist_ok=True)
    if args.merge_only:
        merge(args.out_dir, args.num_shards)
        sys.exit(0)

    args.cfg = list(map(float, args.cfg.split(",")))
    if len(args.cfg) == 1:
        args.cfg = args.cfg[0]

    rows = read_prompts(args.prompt_file)[args.shard_id :: args.num_shards]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(rows)} prompts")

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]["scales"]
    scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

    meta_path = shard_meta_path(args.out_dir, args.shard_id, args.num_shards)
    with open(meta_path, "a") as meta:
        for n, (idx, spk, gender, prompt) in enumerate(rows):
            image_path = osp.abspath(osp.join(args.out_dir, "images", f"{spk}_{idx}.jpg"))
            if not osp.exists(image_path):
                with autocast(dtype=torch.bfloat16), torch.no_grad():
                    img = gen_one_img(
                        infinity,
                        vae,
                        text_tokenizer,
                        text_encoder,
                        args.prompt_template.format(prompt=prompt),
                        g_seed=args.seed + idx,  # different but reproducible per prompt
                        gt_leak=0,
                        gt_ls_Bl=None,
                        cfg_list=args.cfg,
                        tau_list=args.tau,
                        scale_schedule=scale_schedule,
                        cfg_insertion_layer=[args.cfg_insertion_layer],
                        vae_type=args.vae_type,
                        sampling_per_bits=args.sampling_per_bits,
                        enable_positive_prompt=args.enable_positive_prompt,
                    )
                cv2.imwrite(image_path, img.cpu().numpy())
            meta.write(f"{spk}|{gender}|{prompt}|{image_path}\n")
            meta.flush()
            if n % 50 == 0:
                print(f"[{n}/{len(rows)}] {image_path}")

    if args.num_shards == 1:
        merge(args.out_dir, 1)
