"""Backbone list, name handling and the compatibility check."""

import pytest

from wbcseg.backbones import (
    DEFAULT_BACKBONE,
    check_backbone,
    load_list,
    nearest_valid_size,
    normalize_name,
    require_listed,
    resolve_backbone_kwargs,
)
from wbcseg.data import NORMALIZATION, resolve_normalization


@pytest.mark.parametrize("raw, expected", [
    ("repvit_m1_5.dist_450e_in1k", "repvit_m1_5.dist_450e_in1k"),
    ("timm/convnext_tiny.fb_in1k", "convnext_tiny.fb_in1k"),
    ("hf-hub:timm/convnext_tiny.fb_in1k", "convnext_tiny.fb_in1k"),
    ("https://huggingface.co/timm/convnext_tiny.fb_in1k", "convnext_tiny.fb_in1k"),
    ("https://huggingface.co/timm/convnext_tiny.fb_in1k/tree/main", "convnext_tiny.fb_in1k"),
    ("  someone/custom_model ", "hf-hub:someone/custom_model"),
])
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_list_is_valid():
    entries = load_list()
    names = [e["name"] for e in entries]
    assert DEFAULT_BACKBONE in names
    assert len(names) == len(set(names))
    for e in entries:
        assert e.get("family") and e.get("params_m", 0) > 0, e["name"]


def test_unlisted_backbone_is_refused_with_a_hint():
    with pytest.raises(ValueError, match="check-backbone resnet18.a1_in1k"):
        require_listed("timm/resnet18.a1_in1k")


def test_list_kwargs_get_the_image_size():
    kwargs = resolve_backbone_kwargs("swin_tiny_patch4_window7_224.ms_in1k", (256, 256), {"drop_path_rate": 0.1})
    assert kwargs == {"img_size": [256, 256], "feature_cls": "getter", "drop_path_rate": 0.1}
    assert resolve_backbone_kwargs(DEFAULT_BACKBONE, (320, 320)) == {}
    with pytest.raises(ValueError, match="image size"):
        resolve_backbone_kwargs("swin_tiny_patch4_window7_224.ms_in1k", None)


def test_backbone_normalization_comes_from_timm():
    mean, std = resolve_normalization("backbone", DEFAULT_BACKBONE)
    assert (mean, std) == NORMALIZATION["imagenet"]
    assert resolve_normalization("xception", DEFAULT_BACKBONE) == NORMALIZATION["xception"]


def test_nearest_valid_size():
    assert nearest_valid_size((255, 255)) == (256, 256)
    assert nearest_valid_size((300, 10)) == (288, 32)


def test_unknown_names_fail_without_building_anything():
    result = check_backbone("repvit_m1_5_typo")
    assert not result.ok and "timm does not know this name" in result.problems[0]
    result = check_backbone("resnet50.not_a_tag")
    assert not result.ok and "Invalid pretrained tag" in result.problems[0]


@pytest.mark.slow
@pytest.mark.parametrize("entry", load_list(), ids=lambda e: e["name"])
def test_every_listed_backbone_passes(entry):
    result = check_backbone(entry["name"], (320, 320), num_classes=9)
    assert result.ok, result.report()
    assert result.output_shape == (1, 9, 320, 320)
    assert result.params_m == pytest.approx(entry["params_m"], abs=0.06)


@pytest.mark.slow
@pytest.mark.parametrize("name, expected", [
    ("vit_small_patch16_224.augreg_in21k_ft_in1k", "do not double"),   # plain ViT: one stride
    ("shvit_s1.in1k", "deepest feature map is 1/64"),                   # stride 16-32-64
    ("levit_128s.fb_dist_in1k", "deepest feature map is 1/64"),
    ("efficientformer_l1.snap_dist_in1k", "tied to the input size"),    # attention bias for 224 only
    ("swinv2_tiny_window8_256.ms_in1k", ""),                            # listed, but not at 255
])
def test_incompatible_backbones_are_rejected(name, expected):
    size = (255, 255) if expected == "" else (320, 320)
    result = check_backbone(name, size)
    assert not result.ok
    assert any(expected in p for p in result.problems), result.report()
