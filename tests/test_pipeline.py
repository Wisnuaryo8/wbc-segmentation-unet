"""End-to-end: build real U-Nets (random weights), train briefly, evaluate, predict."""

import json

import pytest
import torch
import yaml

from wbcseg.cli import main
from wbcseg.losses import ComboLoss
from wbcseg.model import build_model, load_weights, save_weights

pytestmark = pytest.mark.slow
BACKBONE = "repvit_m1_5.dist_450e_in1k"


def test_model_output_shape_and_checkpoint_round_trip(tmp_path):
    model = build_model(BACKBONE, num_classes=9, pretrained=False).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 9, 64, 64)

    # Thesis checkpoints were saved from inside DataParallel; both forms must load.
    path = tmp_path / "weights.pth"
    torch.save({f"module.{k}": v for k, v in model.state_dict().items()}, path)
    other = load_weights(build_model(BACKBONE, num_classes=9, pretrained=False).eval(), path)
    with torch.no_grad():
        assert torch.allclose(other(x), logits, atol=1e-5)
    save_weights(other, path)
    assert not any(k.startswith("module.") for k in torch.load(path, weights_only=True))


def test_combo_loss_is_finite_and_differentiable():
    logits = torch.randn(2, 9, 16, 16, requires_grad=True)
    target = torch.randint(0, 9, (2, 16, 16))
    loss = ComboLoss()(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_cli_train_evaluate_predict(toy_dataset, tmp_path, monkeypatch):
    images, masks = toy_dataset
    config = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    config["data"].update(image_dir=str(images), mask_dir=str(masks), image_size=[64, 64],
                          val_fraction=0.25, test_fraction=0.25, num_workers=0)
    config["model"]["pretrained"] = False
    config["train"].update(epochs=2, batch_size=2)
    config["output_dir"] = str(tmp_path / "run")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    main(["train", "--config", str(config_path)])
    run = tmp_path / "run"
    for name in ("best_model.pth", "history.json", "training_curves.png", "config.yaml",
                 "splits/train.txt", "splits/val.txt", "splits/test.txt",
                 "test/metrics.json", "test/metrics.md", "test/confusion_matrix.png", "test/predictions.png"):
        assert (run / name).exists(), name
    history = json.loads((run / "history.json").read_text())
    assert len(history["train_loss"]) == 2

    main(["evaluate", "--config", str(config_path), "--checkpoint", str(run / "best_model.pth"),
          "--image-dir", str(images), "--mask-dir", str(masks), "--normalization", "imagenet",
          "--indices", "0", "3", "--output-dir", str(tmp_path / "eval")])
    report = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert report["images"] == 12 and report["normalization"] == "imagenet"
    assert 0 <= report["mean_dice"] <= 1

    main(["predict", "--config", str(config_path), "--checkpoint", str(run / "best_model.pth"),
          "--input-dir", str(images), "--output-dir", str(tmp_path / "pred")])
    written = sorted(p.name for p in (tmp_path / "pred").iterdir())
    assert "img_00_mask.png" in written and "img_00_overlay.png" in written
    assert len(written) == 2 * 13


def test_other_backbone_end_to_end(toy_dataset, tmp_path, capsys):
    """Train with a non-RepViT backbone; evaluate and predict pick up its config.yaml by themselves."""
    images, masks = toy_dataset
    run_root = tmp_path / "outputs"
    main(["train", "--config", "configs/default.yaml",
          "--set", f"data.image_dir={images}", "--set", f"data.mask_dir={masks}",
          "--set", "data.image_size=[64, 64]", "--set", "data.normalization=backbone",
          "--set", "data.val_fraction=0.25", "--set", "data.test_fraction=0.25", "--set", "data.num_workers=0",
          "--set", "model.backbone=timm/mobilenetv3_large_100.ra_in1k", "--set", "model.pretrained=false",
          "--set", "train.epochs=1", "--set", "train.batch_size=2",
          "--set", f"output_dir={run_root.as_posix()}/{{backbone}}"])
    run = run_root / "mobilenetv3_large_100.ra_in1k"
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["model"]["backbone"] == "mobilenetv3_large_100.ra_in1k"
    assert saved["output_dir"] == str(run)

    # No --config: the config.yaml next to the checkpoint is used, so the backbone matches.
    main(["evaluate", "--checkpoint", str(run / "best_model.pth"), "--split-file", str(run / "splits" / "test.txt"),
          "--samples", "1", "--output-dir", str(tmp_path / "eval")])
    assert "saved with the checkpoint" in capsys.readouterr().out
    report = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert report["backbone"] == "mobilenetv3_large_100.ra_in1k" and report["normalization"] == "backbone"

    # Loading these weights into the default RepViT model must fail with a clear message.
    with pytest.raises(SystemExit) as exit_info:
        main(["predict", "--config", "configs/default.yaml", "--set", "data.image_size=[64, 64]",
              "--checkpoint", str(run / "best_model.pth"), "--input-dir", str(images),
              "--output-dir", str(tmp_path / "pred")])
    assert exit_info.value.code == 2
    assert "trained with another backbone" in capsys.readouterr().err
