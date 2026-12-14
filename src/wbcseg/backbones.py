"""The backbone list, and a check that tells whether a timm model can serve as the U-Net encoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_BACKBONE = "repvit_m1_5.dist_450e_in1k"
LIST_FILE = Path(__file__).with_name("backbones.yaml")
DEEPEST_STRIDE = 32  # the decoder upsamples 5 times by 2, so the deepest feature map must be 1/32 of the input


def list_file_display() -> str:
    """The list file path, relative to the working directory when it is inside it."""
    try:
        return LIST_FILE.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return str(LIST_FILE)


def normalize_name(name: str) -> str:
    """Accept what people copy from Hugging Face.

    "timm/convnext_tiny.fb_in1k", "hf-hub:timm/convnext_tiny.fb_in1k" and the page URL all become
    "convnext_tiny.fb_in1k". A timm model from another organisation stays "hf-hub:<org>/<name>".
    """
    name = name.strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
        if name.startswith(prefix):
            name = "/".join(name[len(prefix):].split("/")[:2])
    name = name.removeprefix("hf-hub:")
    if name.startswith("timm/"):
        return name[len("timm/"):]
    if "/" in name:
        return "hf-hub:" + name
    return name


def load_list(path: str | Path = LIST_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []
    names = [normalize_name(str(e["name"])) for e in entries]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"{path} lists these backbones twice: {', '.join(duplicates)}")
    for entry, name in zip(entries, names):
        entry["name"] = name
    return entries


def listed_names() -> list[str]:
    return [e["name"] for e in load_list()]


IMAGE_SIZE_TOKEN = "image_size"  # in a list entry's backbone_kwargs, replaced by data.image_size


def find_entry(name: str) -> dict | None:
    name = normalize_name(name)
    return next((e for e in load_list() if e["name"] == name), None)


def resolve_backbone_kwargs(name: str, image_size=None, extra: dict | None = None) -> dict:
    """timm.create_model arguments: the list entry's backbone_kwargs, overridden by `extra` (from the config)."""
    entry = find_entry(name) or {}
    kwargs = {**(entry.get("backbone_kwargs") or {}), **(extra or {})}
    for key, value in kwargs.items():
        if value == IMAGE_SIZE_TOKEN:
            if image_size is None:
                raise ValueError(f"Backbone {name!r} needs the image size for {key!r}")
            kwargs[key] = [int(v) for v in image_size]
    return kwargs


def require_listed(name: str) -> str:
    """Return the normalized name, or raise if it is not in the backbone list."""
    name = normalize_name(name)
    if name not in listed_names():
        raise ValueError(
            f"Backbone {name!r} is not in the backbone list ({list_file_display()}). "
            f"Run `wbcseg backbones` to see the list. To add a new one, run "
            f"`wbcseg check-backbone {name}` and, if it passes, add it to that file."
        )
    return name


def backbone_stats(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean and std the backbone was pretrained with (from its timm pretrained config)."""
    cfg = _pretrained_cfg(normalize_name(name))
    if cfg is None or not getattr(cfg, "mean", None) or not getattr(cfg, "std", None):
        raise ValueError(f"No pretrained mean/std known for backbone {name!r}; use normalization xception or imagenet")
    return tuple(float(v) for v in cfg.mean), tuple(float(v) for v in cfg.std)


def _pretrained_cfg(name: str):
    """timm's pretrained config (mean, std, hf_hub_id, url) for a model name, or None."""
    if name.startswith("hf-hub:"):
        import timm

        cfg = timm.create_model(name, pretrained=False).pretrained_cfg or {}
        return _HubCfg(cfg.get("mean"), cfg.get("std"), name.removeprefix("hf-hub:"))
    from timm.models import get_pretrained_cfg

    return get_pretrained_cfg(name)


@dataclass
class _HubCfg:
    mean: tuple | None
    std: tuple | None
    hf_hub_id: str
    url: None = None


@dataclass
class CheckResult:
    name: str
    image_size: tuple[int, int]
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reductions: list[int] = field(default_factory=list)
    channels: list[int] = field(default_factory=list)
    output_shape: tuple[int, ...] | None = None
    params_m: float | None = None
    hub_url: str | None = None
    kwargs: dict = field(default_factory=dict)
    in_list: bool = False

    @property
    def ok(self) -> bool:
        return not self.problems

    def report(self) -> str:
        h, w = self.image_size
        lines = [f"Backbone:      {self.name}"]
        if self.hub_url:
            lines.append(f"Weights:       {self.hub_url}")
        if self.kwargs:
            lines.append(f"timm args:     {self.kwargs}")
        if self.reductions:
            lines.append(f"Feature maps:  stride {self.reductions}, channels {self.channels}")
        if self.output_shape:
            lines.append(f"Output:        {list(self.output_shape)} for a 1x3x{h}x{w} input")
        if self.params_m is not None:
            lines.append(f"U-Net size:    {self.params_m:.1f}M parameters")
        for warning in self.warnings:
            lines.append(f"Warning:       {warning}")
        for problem in self.problems:
            lines.append(f"Problem:       {problem}")
        lines.append("")
        if self.ok and self.in_list:
            lines.append("PASS: this backbone works with the U-Net, and it is already in the backbone list.")
        elif self.ok:
            lines.append("PASS: this backbone works with the U-Net. Add it to the backbone list to use it:")
            lines.append(f"  {list_file_display()}")
            lines.append(f"  - name: {self.name}")
            if self.kwargs:
                lines.append(f"    backbone_kwargs: {self._kwargs_yaml()}")
        else:
            lines.append("FAIL: this backbone cannot be used as it is.")
        return "\n".join(lines)

    def _kwargs_yaml(self) -> str:
        """The kwargs as a YAML flow mapping for the list; the image size becomes the image_size token."""
        items = []
        for key, value in self.kwargs.items():
            if isinstance(value, (list, tuple)) and list(value) == list(self.image_size):
                value = IMAGE_SIZE_TOKEN
            text = yaml.safe_dump(value, default_flow_style=True).strip().removesuffix("...").strip()
            items.append(f"{key}: {text}")
        return "{" + ", ".join(items) + "}"


def check_backbone(
    name: str,
    image_size: tuple[int, int] = (320, 320),
    num_classes: int = 9,
    in_channels: int = 3,
    backbone_kwargs: dict | None = None,
    pretrained: bool = False,
) -> CheckResult:
    """Build the U-Net with `name` as encoder and test it on a blank image.

    The checks, in order:
    1. timm knows the model (Hugging Face models under huggingface.co/timm are timm models).
    2. Image height and width are multiples of 32.
    3. timm can return its intermediate feature maps (`features_only=True`).
    4. Those feature maps form a pyramid the decoder can use: 4 or 5 levels, each half the size of
       the one before, the last at 1/32 of the input (strides 4-8-16-32 or 2-4-8-16-32).
    5. A forward pass at `image_size` works and returns (1, num_classes, height, width).

    With `pretrained=True` the real weights are downloaded and loaded too; otherwise the encoder
    gets random weights, which is enough for the shape checks.
    """
    import timm
    import torch

    from .model import build_model

    name = normalize_name(name)
    height, width = image_size
    result = CheckResult(name, (height, width), in_list=name in listed_names())

    if not name.startswith("hf-hub:"):
        if not timm.is_model(name):
            similar = timm.list_models(f"*{name.split('.')[0][:6]}*")[:8]
            result.problems.append(
                "timm does not know this name. Copy the model id from huggingface.co/timm without the "
                "'timm/' prefix" + (f". Similar names: {', '.join(similar)}" if similar else "")
            )
            return result
        try:
            cfg = _pretrained_cfg(name)
        except RuntimeError as error:  # unknown pretrained tag, e.g. "resnet50.not_a_tag"
            tags = timm.list_pretrained(f"{name.split('.')[0]}.*")[:8]
            result.problems.append(_first_line(error) + (f" Available: {', '.join(tags)}" if tags else ""))
            return result
        if cfg is None or not (getattr(cfg, "hf_hub_id", None) or getattr(cfg, "url", None)):
            result.warnings.append("no pretrained weights; training would start from random weights")
        elif getattr(cfg, "hf_hub_id", None):
            result.hub_url = f"https://huggingface.co/{cfg.hf_hub_id}"
    else:
        result.hub_url = f"https://huggingface.co/{name.removeprefix('hf-hub:')}"

    size_ok = height % DEEPEST_STRIDE == 0 and width % DEEPEST_STRIDE == 0
    if not size_ok:
        fix = nearest_valid_size((height, width))
        result.problems.append(
            f"image size {height}x{width} is not a multiple of 32, so the upsampled maps cannot line up "
            f"with the skip connections; use e.g. {fix[0]}x{fix[1]}"
        )

    try:
        result.kwargs = resolve_backbone_kwargs(name, (height, width), backbone_kwargs)
    except ValueError as error:
        result.problems.append(str(error))
        return result
    try:
        model = build_model(name, num_classes, in_channels, pretrained=pretrained,
                            backbone_kwargs=backbone_kwargs, check_list=False, image_size=(height, width)).eval()
    except Exception as error:  # timm raises many different types here
        what = "build it or load its pretrained weights" if pretrained else "build it"
        result.problems.append(f"timm cannot {what} with features_only=True: {_first_line(error)}")
        return result

    info = model.encoder.feature_info
    result.reductions = [int(r) for r in info.reduction()]
    result.channels = [int(c) for c in info.channels()]
    result.params_m = sum(p.numel() for p in model.parameters()) / 1e6

    reductions = result.reductions
    problems_before = len(result.problems)
    if len(reductions) not in (4, 5):
        result.problems.append(f"it gives {len(reductions)} feature maps; the decoder needs 4 or 5")
    if reductions and reductions[-1] != DEEPEST_STRIDE:
        result.problems.append(
            f"its deepest feature map is 1/{reductions[-1]} of the input; the decoder needs 1/32"
        )
    if any(b != 2 * a for a, b in zip(reductions, reductions[1:])):
        result.problems.append(
            f"feature map strides {reductions} do not double from level to level (plain ViTs, for "
            "example, keep one stride), so skip connections cannot line up"
        )

    pyramid_ok = len(result.problems) == problems_before
    if size_ok:
        try:
            with torch.no_grad():
                out = model(torch.zeros(1, in_channels, height, width))
            result.output_shape = tuple(out.shape)
            if result.output_shape != (1, num_classes, height, width):
                result.problems.append(
                    f"output shape {list(out.shape)} differs from the mask shape {[1, num_classes, height, width]}"
                )
        except Exception as error:
            result.problems.append(f"forward pass at {height}x{width} failed: {_first_line(error)}")
            message = str(error)
            if pyramid_ok and any(sign in message for sign in FIXED_SIZE_SIGNS):
                result.problems.append(
                    "the model is tied to the input size it was trained at (often the number in its name, "
                    "e.g. _224 or _256). Some models accept another size: "
                    f'--set "model.backbone_kwargs.img_size=[{height},{width}]"'
                )
            elif pyramid_ok and "must match except in dimension 1" in message:
                result.problems.append(
                    "the encoder's feature maps do not fit the decoder's skip connections. Swin-style models "
                    "return channels-last maps; --set model.backbone_kwargs.feature_cls=getter may fix that"
                )
    return result


# Error text that means "this model only runs at the input size it was built for".
FIXED_SIZE_SIGNS = (
    "doesn't match model",            # ViT, Swin: "Input height (320) doesn't match model (224)"
    "divisible by window",            # MaxViT: "height (80) must be divisible by window (7)"
    "must match the size of tensor",  # LeViT, EfficientFormer, CoAtNet: attention bias of a fixed size
    "mat1 and mat2",                  # "mat1 and mat2 shapes cannot be multiplied"
    "cannot be multiplied",
)


def nearest_valid_size(image_size) -> tuple[int, int]:
    h, w = (max(DEEPEST_STRIDE, round(v / DEEPEST_STRIDE) * DEEPEST_STRIDE) for v in image_size)
    return h, w


def _first_line(error: Exception) -> str:
    text = str(error).strip().splitlines()
    return f"{type(error).__name__}: {text[0] if text else ''}"[:300]
