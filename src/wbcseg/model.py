"""U-Net with a timm backbone, built through Wisnuaryo8/pretrained-backbones-unet."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .backbones import normalize_name, require_listed, resolve_backbone_kwargs


def build_model(
    backbone: str,
    num_classes: int,
    in_channels: int = 3,
    pretrained: bool = True,
    backbone_kwargs: dict | None = None,
    check_list: bool = True,
    image_size: tuple[int, int] | list[int] | None = None,
) -> nn.Module:
    """U-Net with `backbone` as encoder. The network returns raw logits of shape (N, num_classes, H, W).

    `backbone` must be in the backbone list (src/wbcseg/backbones.yaml) unless `check_list` is False.
    `backbone_kwargs` go to timm.create_model on top of the list entry's own; `image_size` fills in
    entries that need it (models built for one input size).
    The thesis notebooks also passed activation="softmax"; that library only uses the argument in
    the optional center block, which is disabled, so it never changed the output and is left out.
    """
    import backbones_unet.model.unet as unet_module

    name = require_listed(backbone) if check_list else normalize_name(backbone)
    # The library only accepts names from its own list; ours is the one that counts here.
    if name not in unet_module.__available_models__:
        unet_module.__available_models__.append(name)
    return unet_module.Unet(
        backbone=name,
        in_channels=in_channels,
        num_classes=num_classes,
        pretrained=pretrained,
        backbone_kwargs=resolve_backbone_kwargs(name, image_size, backbone_kwargs),
    )


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def save_weights(model: nn.Module, path: str | Path) -> None:
    """Save a plain state_dict, the same format as the thesis checkpoint."""
    torch.save(unwrap(model).state_dict(), path)


def load_weights(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Load a state_dict saved by this repo or by the thesis notebooks (with or without DataParallel)."""
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    unwrap(model).load_state_dict(state)
    return model


def load_model(config: dict, checkpoint: str | Path, device: torch.device) -> nn.Module:
    """Build the model from `config["model"]` without downloading encoder weights, then load `checkpoint`."""
    m = config["model"]
    model = build_model(m["backbone"], m["num_classes"], m.get("in_channels", 3), pretrained=False,
                        backbone_kwargs=m.get("backbone_kwargs"), image_size=config["data"]["image_size"])
    try:
        load_weights(model, checkpoint, device)
    except RuntimeError as error:
        raise RuntimeError(
            f"{checkpoint} does not fit backbone {m['backbone']!r}. It was probably trained with another "
            f"backbone: pass the config.yaml of the run that produced it with --config."
        ) from error
    return model.to(device).eval()
