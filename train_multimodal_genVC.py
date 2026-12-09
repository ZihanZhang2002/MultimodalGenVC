"""Train the Text-Infinity-GenVC GPT: the style prompt is the Infinity image generated from the
speaker description (Infinity/tools/gen_speaker_images.py).

    CUDA_VISIBLE_DEVICES=0 python train_multimodal_genVC.py
    # also keep GenVC's own audio prompts in the mix
    CUDA_VISIBLE_DEVICES=0 python train_multimodal_genVC.py --mix_audio --run_name t2i_mix_audio
"""
import argparse

from trainer import Trainer, TrainerArgs

from configs.multimodal_presets import add_common_args, build_config, build_model_args, parse_own_args
from trainers.multimodal_gpt_trainer import MultiModalGPTTrainer

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--epochs", type=int, default=100)
    args = parse_own_args(parser)

    config = build_config(
        args,
        build_model_args(args),
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_loader_workers=24,
        num_eval_loader_workers=4,
        epochs=args.epochs,
        print_step=50,
        plot_step=500,
        log_model_step=100,
        save_step=5000,
        print_eval=False,
        save_n_checkpoints=2,
        save_checkpoints=True,
        optimizer="AdamW",
        output_path=args.output_path or f"exp/{args.run_name}",
        optimizer_wd_only_on_weights=True,
        lr=args.lr,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-6},
        lr_scheduler="MultiStepLR",
        lr_scheduler_params={"milestones": [14, 20], "gamma": 0.5, "last_epoch": -1},
        weight_decay=1e-6,
        warmup_steps=6000,
        max_grad_norm=1.0,
    )

    model = MultiModalGPTTrainer.init_from_config(config)
    trainer = Trainer(TrainerArgs(restore_path=args.restore_path), config, model=model, output_path=config.output_path)
    trainer.fit()
