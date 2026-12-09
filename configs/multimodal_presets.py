"""Paths and shared command-line arguments for Text-Infinity-GenVC.

Edit the PATHS block for your machine (or override each path on the command line).
"""
import sys

from configs.base_configs import BaseAudioConfig
from configs.genVC_train_configs import genVCAudioConfig
from configs.multimodal_configs import AUDIO, TEXT2IMAGE, MultiModalGPTArgs, MultiModalTrainerConfig
from configs.vae_config import VAEConfig

# ----------------------------------------------------------------------------- PATHS
MEL_NORM_FILE = "pre_trained/mel_stats.pth"
DVAE_CHECKPOINT = "pre_trained/acoustic_dvae.pth"
CONTENT_DVAE_CHECKPOINT = "pre_trained/content_dvae.pth"
CONTENTVEC_MODEL_PATH = "pre_trained/contentVec.pt"
# initialise the GPT from GenVC (image_proj starts from scratch)
GPT_CHECKPOINT = "pre_trained/GenVC_small.pth"

PATHS = dict(
    # wavs of the DreamVoice speakers (LibriTTS-R + VCTK), lines "wav_path|spk"
    train_metafile="metafiles/dv_spk2text/train_wavs.txt",
    test_metafile="metafiles/dv_spk2text/test_wavs.txt",
    # Infinity images generated from the descriptions, lines "spk|gender|prompt|image_path"
    text2image_file="../Infinity/metadata/metadata.txt",
)

# ----------------------------------------------------------------------------- DVAEs (same as GenVC)
acousticDVAE_config = VAEConfig(
    audio=BaseAudioConfig(dvae_sample_rate=24000),
    mel_norm_file=MEL_NORM_FILE,
    num_channels=80,
    num_tokens=1024,
    codebook_dim=512,
    hidden_dim=512,
    num_resnet_blocks=3,
    kernel_size=3,
    num_layers=2,
)
contentDVAE_config = VAEConfig(
    audio=BaseAudioConfig(dvae_sample_rate=16000),
    mel_norm_file=MEL_NORM_FILE,
    num_channels=256,
    num_tokens=256,
    codebook_dim=512,
    hidden_dim=512,
    num_resnet_blocks=3,
    kernel_size=3,
    num_layers=2,
)


def add_common_args(parser):
    parser.add_argument(
        "--mix_audio", action="store_true", help="also train with GenVC's own audio prompts (masking GT), as a regulariser"
    )
    parser.add_argument("--gpt_checkpoint", default=GPT_CHECKPOINT, help="'' to train the GPT from scratch")
    parser.add_argument("--restore_path", default=None, help="Coqui checkpoint to resume from")
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--run_name", default="text_infinity_genvc")
    parser.add_argument("--wandb_project", default="MultiModalGenVC")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--max_batches_per_modality", type=int, default=0)
    parser.add_argument(
        "--modality_upsample", nargs="*", default=[], metavar="MOD=F", help="e.g. text2image=2.0 (with --mix_audio)"
    )
    for k, v in PATHS.items():
        parser.add_argument(f"--{k}", default=v)
    return parser


def parse_own_args(parser):
    """Parse our flags and hand the rest of argv to the Coqui Trainer (which parses sys.argv itself)."""
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return args


def build_model_args(args, **overrides):
    return MultiModalGPTArgs(
        mel_norm_file=MEL_NORM_FILE,
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_start_text_token=256,
        gpt_stop_text_token=257,
        gpt_number_text_tokens=258,
        gpt_fix_condition_embeddings=False,
        gpt_use_masking_gt_prompt_approach=True,
        min_text_length=15,  # content tokens: 1.2 s
        max_text_length=100,  # 8 s
        gpt_n_heads=4,
        gpt_checkpoint=args.gpt_checkpoint or None,
        **overrides,
    )


def build_config(args, model_args, modalities=None, **trainer_kwargs):
    if modalities is None:
        modalities = [TEXT2IMAGE, AUDIO] if args.mix_audio else [TEXT2IMAGE]
    upsample = {}
    for item in args.modality_upsample:
        k, v = item.split("=")
        upsample[k] = float(v)
    return MultiModalTrainerConfig(
        contentvec_model_path=CONTENTVEC_MODEL_PATH,
        acoustic_dvae_checkpoint=DVAE_CHECKPOINT,
        content_dvae_checkpoint=CONTENT_DVAE_CHECKPOINT,
        model_args=model_args,
        audio=genVCAudioConfig(),
        content_dvae_config=contentDVAE_config,
        acoustic_dvae_config=acousticDVAE_config,
        modalities=list(modalities),
        max_batches_per_modality=args.max_batches_per_modality,
        modality_upsample=upsample,
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.run_name,
        run_name=args.run_name,
        **{k: getattr(args, k) for k in PATHS},
        **trainer_kwargs,
    )
