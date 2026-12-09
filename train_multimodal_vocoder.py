"""Train the HiFi-GAN vocoder on the latents of a trained Text-Infinity-GenVC GPT (~1 week on one A100).

The GPT is frozen; the vocoder is trained with audio prompts on train_metafile, which is the
same as GenVC (the vocoder only maps GPT latents to waveforms).

    CUDA_VISIBLE_DEVICES=0 python train_multimodal_vocoder.py \
        --gpt_checkpoint exp/text_infinity_genvc/<run>/best_model.pth \
        [--hifigan_checkpoint pre_trained/GenVC_small.pth]
"""
import argparse

from trainer import Trainer, TrainerArgs

from configs.multimodal_configs import AUDIO
from configs.multimodal_presets import add_common_args, build_config, build_model_args, parse_own_args
from configs.vocoder_configs import BaseVocoderConfig
from trainers.multimodal_hifigan_trainer import MultiModalHiFiGANTrainer

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--hifigan_checkpoint", default="", help="warm start, e.g. the GenVC_small vocoder")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    args = parse_own_args(parser)
    assert args.gpt_checkpoint, "--gpt_checkpoint (trained Text-Infinity-GenVC GPT) is required"

    config = build_config(
        args,
        build_model_args(args, hifigan_checkpoint=args.hifigan_checkpoint),
        [AUDIO],  # the vocoder only needs audio data
        vocoder_config=BaseVocoderConfig(),
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_loader_workers=24,
        epochs=args.epochs,
        print_step=50,
        plot_step=500,
        log_model_step=100,
        save_step=5000,
        print_eval=False,
        save_n_checkpoints=2,
        save_checkpoints=True,
        optimizer="AdamW",
        output_path=args.output_path or f"exp/{args.run_name}_hifigan",
        optimizer_wd_only_on_weights=True,
        lr=2e-4,
        optimizer_params={"betas": [0.8, 0.99], "eps": 1e-8, "weight_decay": 1e-6},
        weight_decay=1e-6,
        warmup_steps=1000,
        max_grad_norm=1.0,
    )
    config.wandb_project = args.wandb_project + "-vocoder"

    model = MultiModalHiFiGANTrainer.init_from_config(config)
    trainer = Trainer(TrainerArgs(restore_path=args.restore_path), config, model=model, output_path=config.output_path)
    trainer.fit()
