#!/bin/bash
# Text -> image with Infinity-2B. Run from the Infinity repo root (gen_speaker_images.py must be in Infinity/tools/).
#   bash gen_images.sh <prompt_file> <out_dir> [extra args, e.g. --num_shards 4 --shard_id 0]
# Model flags are the same as Infinity's scripts/infer.sh.
set -e
PROMPT_FILE=${1:?prompt file (spk|gender|prompt)}
OUT_DIR=${2:?output dir}
shift 2

python3 tools/gen_speaker_images.py \
    --prompt_file "${PROMPT_FILE}" \
    --out_dir "${OUT_DIR}" \
    --pn 1M \
    --model_type infinity_2b \
    --model_path weights/infinity_2b_reg.pth \
    --vae_type 32 \
    --vae_path weights/infinity_vae_d32_reg.pth \
    --text_encoder_ckpt weights/flan-t5-xl \
    --text_channels 2048 \
    --cfg 4 \
    --tau 0.5 \
    --use_scale_schedule_embedding 0 \
    --use_bit_label 1 \
    --checkpoint_type torch \
    --rope2d_normalized_by_hw 2 \
    --add_lvl_embeding_only_first_block 1 \
    --rope2d_each_sa_layer 1 \
    --apply_spatial_patchify 0 \
    --seed 1 \
    "$@"
