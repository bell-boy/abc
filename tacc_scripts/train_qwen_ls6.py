"""Train on a fixed snapshot with train/<task>/<episode> and pooled val/<episode>.

Run inside an LS6 A100 allocation from the repository root:
    python -m torch.distributed.run --standalone --nproc-per-node=3 \
        -m tacc_scripts.train_qwen_ls6 SNAPSHOT OUTPUT --wandb
The snapshot must also contain norm_stats.json and model.safetensors.
"""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument(
        "--batch-size", type=int,
        help="Examples per GPU (32 with --fla at 192 tokens, otherwise 20)",
    )
    parser.add_argument("--accumulation-steps", type=int, help="8 for the 32-example FLA preset, otherwise 1")
    parser.add_argument("--ddp-bucket-mb", type=int)
    parser.add_argument("--fla", action="store_true", help="Use Flash Linear Attention")
    parser.add_argument("--fp32-reduce", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    fast = args.fla and args.seq_len == 192
    if args.batch_size is None:
        args.batch_size = 32 if fast else 20
    if args.accumulation_steps is None:
        args.accumulation_steps = 8 if fast and args.batch_size == 32 else 1

    # LS6 A100s span CPU sockets. Allow direct PCIe transfers across them.
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["ABC_QWEN_FLA"] = "1" if args.fla else "0"
    if fast:
        os.environ.setdefault("NCCL_PROTO", "Simple")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    from abc_minimal.config import MixtureComponent, TrainConfig
    from abc_minimal.train_loop import main as train

    root = args.snapshot.resolve()
    tasks = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    if not tasks:
        parser.error("empty training snapshot")
    if (args.output / f"{args.steps}.pt").exists():
        parser.error("choose a new output directory to preserve the checkpoint")
    config = TrainConfig(
        policy="vla",
        cache_root=str(root),
        output_dir=str(args.output.resolve()),
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        ddp_bucket_mb=args.ddp_bucket_mb,
        num_workers=8,
        train_steps=args.steps,
        log_every=1,
        val_every=args.steps,
        ckpt_every=args.steps,
        log_wandb=args.wandb,
        ddp_bf16=not args.fp32_reduce,
        mixture=[
            MixtureComponent(f"train/{task}", "val", 1 / len(tasks), task)
            for task in tasks
        ],
    )
    backbone = config.vla_model.backbone
    backbone.name = "qwen3.5-0.8b"
    backbone.checkpoint = str(root / "model.safetensors")
    backbone.activation_checkpointing = False
    backbone.fixed_seq_len = args.seq_len
    train(config)


if __name__ == "__main__":
    main()
