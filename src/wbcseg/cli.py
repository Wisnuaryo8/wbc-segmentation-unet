"""Train, evaluate and run the U-Net white blood cell segmentation model (RepViT backbone by default)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import NORMALIZATION_CHOICES, find_pairs, load_split

DEFAULT_CONFIG = "configs/default.yaml"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wbcseg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, config_help: str) -> None:
        p.add_argument("--config", help=config_help)
        p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set train.epochs=5 (repeatable)")

    p_train = sub.add_parser("train", help="train, keep the best model, score it on the test split")
    common(p_train, f"YAML config (default: {DEFAULT_CONFIG})")

    checkpoint_config = (f"YAML config (default: the config.yaml saved next to the checkpoint, "
                         f"otherwise {DEFAULT_CONFIG})")
    p_eval = sub.add_parser("evaluate", help="score a checkpoint on labelled images")
    common(p_eval, checkpoint_config)
    p_eval.add_argument("--checkpoint", required=True, help="weights file (.pth)")
    source = p_eval.add_mutually_exclusive_group(required=True)
    source.add_argument("--split-file", help="splits/test.txt written by `wbcseg train`")
    source.add_argument("--image-dir", help="folder of images; masks come from --mask-dir")
    p_eval.add_argument("--mask-dir", help="folder of masks named <image name><mask_suffix>")
    p_eval.add_argument("--output-dir", default="outputs/evaluation")
    p_eval.add_argument("--normalization", choices=NORMALIZATION_CHOICES,
                        help="default: data.normalization from the config")
    p_eval.add_argument("--batch-size", type=int)
    p_eval.add_argument("--samples", type=int, default=5, help="random examples in predictions.png")
    p_eval.add_argument("--indices", type=int, nargs="+", help="show these dataset indices instead")
    p_eval.add_argument("--seed", type=int, default=0)

    p_pred = sub.add_parser("predict", help="segment a folder of images without masks")
    common(p_pred, checkpoint_config)
    p_pred.add_argument("--checkpoint", required=True)
    p_pred.add_argument("--input-dir", required=True)
    p_pred.add_argument("--output-dir", default="outputs/predictions")
    p_pred.add_argument("--normalization", choices=NORMALIZATION_CHOICES)

    sub.add_parser("backbones", help="list the backbones you can train with")

    p_check = sub.add_parser("check-backbone",
                             help="test whether a timm / Hugging Face model can be the U-Net encoder")
    common(p_check, f"YAML config for image size, classes and backbone_kwargs (default: {DEFAULT_CONFIG})")
    p_check.add_argument("name", help='timm model name, e.g. "convnext_tiny.fb_in1k" or "timm/convnext_tiny.fb_in1k"')
    p_check.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"),
                         help="default: data.image_size from the config")
    p_check.add_argument("--pretrained", action="store_true",
                         help="also download and load the pretrained weights (otherwise random weights)")

    args = parser.parse_args(argv)
    try:
        run(args, parser)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"wbcseg: error: {error}\n")


def pick_config(args: argparse.Namespace) -> str:
    if args.config:
        return args.config
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint:
        beside = Path(checkpoint).with_name("config.yaml")
        if beside.exists():
            print(f"Using {beside} (saved with the checkpoint)")
            return str(beside)
    return DEFAULT_CONFIG


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.command == "backbones":
        print_backbones()
        return
    if args.command == "check-backbone":
        check(args, parser)
        return

    config = load_config(pick_config(args), args.overrides)
    if args.command == "train":
        from .train import train

        train(config)
    elif args.command == "evaluate":
        from .evaluate import evaluate_pairs

        if args.split_file:
            pairs = load_split(args.split_file)
        else:
            if not args.mask_dir:
                parser.error("--image-dir needs --mask-dir")
            pairs, missing = find_pairs(args.image_dir, args.mask_dir, config["data"].get("mask_suffix", "_mask.png"))
            if missing:
                print(f"Warning: {len(missing)} images have no mask and are skipped")
        if not pairs:
            parser.error("no image/mask pairs found")
        evaluate_pairs(config, Path(args.checkpoint), pairs, args.output_dir, args.normalization,
                       args.batch_size, args.samples, args.indices, args.seed)
    elif args.command == "predict":
        from .predict import predict_folder

        predict_folder(config, args.checkpoint, args.input_dir, args.output_dir, args.normalization)


def print_backbones() -> None:
    from .backbones import DEFAULT_BACKBONE, list_file_display, load_list

    entries = load_list()
    width = max(len(e["name"]) for e in entries)
    print(f"Backbones in {list_file_display()}")
    print("Each one passed `wbcseg check-backbone --pretrained` at 320x320 (U-Net, 9 classes).\n")
    print(f"  {'name':<{width}}  {'family':<14} {'U-Net':>7}  note")
    for e in entries:
        mark = "*" if e["name"] == DEFAULT_BACKBONE else " "
        size = f"{e['params_m']:.1f}M" if e.get("params_m") else ""
        print(f"{mark} {e['name']:<{width}}  {e.get('family', ''):<14} {size:>7}  {e.get('note', '')}")
    print("\n* default. Train with another one: wbcseg train --set model.backbone=<name>")


def check(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from .backbones import check_backbone, normalize_name

    config_path = args.config or DEFAULT_CONFIG
    if args.config or Path(config_path).exists():
        config = load_config(config_path, args.overrides)
    else:
        config = {"data": {"image_size": [320, 320]}, "model": {"num_classes": 9, "in_channels": 3}}
    data_cfg, model_cfg = config["data"], config["model"]
    image_size = tuple(args.image_size or data_cfg["image_size"])

    print(f"Checking {normalize_name(args.name)} at {image_size[0]}x{image_size[1]}"
          f"{' with pretrained weights' if args.pretrained else ''} ...\n")
    result = check_backbone(args.name, image_size, model_cfg["num_classes"], model_cfg.get("in_channels", 3),
                            model_cfg.get("backbone_kwargs"), pretrained=args.pretrained)
    print(result.report())
    if not result.ok:
        parser.exit(1)


if __name__ == "__main__":
    main()
