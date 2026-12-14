# White blood cell segmentation with U-Net and RepViT

Code and results of my undergraduate thesis: **[THESIS TITLE]**, [UNIVERSITY], [YEAR].

A U-Net with a RepViT-M1.5 encoder labels every pixel of a blood smear image as background or
one of eight white blood cell types. On the held-out test split it reaches a macro Dice of
**0.9717** and a macro IoU of **0.9454**.

RepViT is the default encoder, not the only one: you can train the same U-Net with any backbone
from the [backbone list](#choosing-a-backbone), or [add a model from Hugging Face](#adding-a-backbone-from-hugging-face).

![Test split: input, ground truth, prediction](results/test_split_predictions.jpg)

*Figure from the thesis training notebook. Lymphoblasts show up white because that notebook had no
color for class 8.*

## Results

Best checkpoint (epoch 95 of 100) on the test split: 795 images that were not used for training
or for picking the checkpoint.

| Class | Dice | IoU |
| --- | ---: | ---: |
| Background | 0.9988 | 0.9976 |
| Eosinophil | 0.9809 | 0.9625 |
| Erythroblast | 0.9670 | 0.9361 |
| Lymphocyte | 0.9475 | 0.9002 |
| Monocyte | 0.9678 | 0.9377 |
| Myeloblast | 0.9785 | 0.9579 |
| Neutrophil | 0.9649 | 0.9321 |
| Basophil | 0.9856 | 0.9716 |
| Lymphoblast | 0.9545 | 0.9129 |
| **Macro average** | **0.9717** | **0.9454** |

Lymphocytes and lymphoblasts score lowest.

- [`results/test_split_metrics.md`](results/test_split_metrics.md): where these numbers come from.
- [`results/training_log.csv`](results/training_log.csv): loss, learning rate and validation Dice
  per class for all 100 epochs; [`training_log.txt`](results/training_log.txt) is the raw log.
- [`results/training_curves.png`](results/training_curves.png): the training curves figure.

![Training curves](results/training_curves.png)

## Classes

Mask pixel values are class ids.

| Id | Class | Thesis label | Color |
| ---: | --- | --- | --- |
| 0 | Background | Background | black |
| 1 | Eosinophil | Eosinofil | green |
| 2 | Erythroblast | Erytrhoblast | blue |
| 3 | Lymphocyte | Limfosit | yellow |
| 4 | Monocyte | Monosit | magenta |
| 5 | Myeloblast | Myeloblast | purple |
| 6 | Neutrophil | Neutrofil | teal |
| 7 | Basophil | Basofil | red |
| 8 | Lymphoblast | Limfoblast | light blue |

## Dataset

[DATASET SOURCE]. Training used 7,946 image/mask pairs, split 80/10/10 into 6,356 training,
795 validation and 795 test images. A separate set of 942 labelled images was used for extra
testing.

## Pipeline

```
images + masks
      |
wbcseg train      pair files, split 80/10/10, train, keep the best epoch,
      |           score it on the test split
best_model.pth
      |
      +-- wbcseg evaluate   metrics per class, confusion matrix, example predictions
      +-- wbcseg predict    a mask and a colored overlay for each new image
```

Training, as in the thesis run:

1. **Pairing.** `abc.jpg` in the image folder goes with `abc_mask.png` in the mask folder.
2. **Split.** 10% test first, then 10% of the whole set for validation, seed 42. This selects the
   same files as the thesis notebook; a unit test checks it.
3. **Preprocessing.** Resize to 320 x 320 (bilinear for images, nearest for masks), scale to
   [0, 1], then normalize with mean 0.5 and std 0.5.
4. **Model.** U-Net decoder on `repvit_m1_5.dist_450e_in1k` from timm, encoder pretrained on
   ImageNet, built with [pretrained-backbones-unet](https://github.com/Wisnuaryo8/pretrained-backbones-unet).
   Other encoders: see [Choosing a backbone](#choosing-a-backbone).
5. **Optimization.** Loss = 0.5 x Dice + 0.5 x cross-entropy. AdamW, learning rate 1e-4 with a
   cosine schedule down to 1e-6, batch size 32, 100 epochs.
6. **Selection.** The weights with the best validation macro Dice are saved, then scored on the
   test split.

## Quick start

### On Kaggle

This is how the thesis was run (2x Tesla T4, about 4.3 hours for 100 epochs). Import the
notebooks into Kaggle and set the input paths in their second section:

- [`notebooks/1_train.ipynb`](notebooks/1_train.ipynb): train and score on the test split.
- [`notebooks/2_evaluate.ipynb`](notebooks/2_evaluate.ipynb): score a checkpoint on a labelled
  folder, then segment new images.

### Locally

Python 3.10 or newer.

```bash
git clone https://github.com/Wisnuaryo8/wbc-segmentation-repvit-unet.git
cd wbc-segmentation-repvit-unet
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA version
pip install -e ".[dev]"
```

Data layout:

```
dataset/
  images/   abc.jpg, def.png, ...
  masks/    abc_mask.png, def_mask.png, ...   (grayscale, pixel value = class id)
```

Train:

```bash
wbcseg train --set data.image_dir=dataset/images --set data.mask_dir=dataset/masks
```

On a GPU with 8 GB or less, add `--set train.batch_size=8 --set train.amp=true`.

Evaluate a checkpoint on a labelled folder, or on the test split of a training run:

```bash
wbcseg evaluate --checkpoint outputs/repvit_m1_5.dist_450e_in1k/best_model.pth \
    --image-dir test/images --mask-dir test/masks --output-dir outputs/evaluation

wbcseg evaluate --checkpoint outputs/repvit_m1_5.dist_450e_in1k/best_model.pth \
    --split-file outputs/repvit_m1_5.dist_450e_in1k/splits/test.txt
```

Segment new images:

```bash
wbcseg predict --checkpoint outputs/repvit_m1_5.dist_450e_in1k/best_model.pth \
    --input-dir new_images --output-dir outputs/predictions
```

`python -m wbcseg ...` works the same as `wbcseg ...`.

### What a training run writes

```
outputs/repvit_m1_5.dist_450e_in1k/    one folder per backbone
  config.yaml            settings actually used; evaluate and predict read it
  splits/                train.txt, val.txt, test.txt (image and mask paths)
  best_model.pth         weights of the best epoch
  history.json           per-epoch loss, Dice and IoU, updated every epoch
  training_curves.png
  test/
    metrics.json         Dice, IoU, precision, recall per class, confusion matrix
    metrics.md           the same as a table
    confusion_matrix.png
    predictions.png
```

`evaluate` and `predict` build the model from the `config.yaml` next to the checkpoint, so they
use the backbone the checkpoint was trained with. Pass `--config` only for checkpoints that have
none, such as the thesis checkpoint.

## Choosing a backbone

The encoder (backbone) is the pretrained network that turns the image into feature maps; the
U-Net decoder turns those back into a mask. The default is the thesis encoder,
`repvit_m1_5.dist_450e_in1k`. To train with another one, pick a name from the list:

```bash
wbcseg backbones                     # print the list
wbcseg train --set model.backbone=convnext_tiny.fb_in22k_ft_in1k \
    --set data.image_dir=dataset/images --set data.mask_dir=dataset/masks
```

Each run writes to `outputs/<backbone>/`, so runs with different backbones do not overwrite each
other.

The list is [`src/wbcseg/backbones.yaml`](src/wbcseg/backbones.yaml). Every entry passed
`wbcseg check-backbone --pretrained` at 320 x 320: its ImageNet weights load and the U-Net turns a
320 x 320 image into a 9 x 320 x 320 mask. Only RepViT-M1.5 was trained on the blood cell data;
the others have not been benchmarked on it.

| Backbone | Family | U-Net params |
| --- | --- | ---: |
| [`repvit_m0_9.dist_450e_in1k`](https://huggingface.co/timm/repvit_m0_9.dist_450e_in1k) | RepViT | 7.4M |
| [`repvit_m1_1.dist_450e_in1k`](https://huggingface.co/timm/repvit_m1_1.dist_450e_in1k) | RepViT | 10.9M |
| [`repvit_m1_5.dist_450e_in1k`](https://huggingface.co/timm/repvit_m1_5.dist_450e_in1k) (default) | RepViT | 16.7M |
| [`repvit_m2_3.dist_450e_in1k`](https://huggingface.co/timm/repvit_m2_3.dist_450e_in1k) | RepViT | 26.0M |
| [`resnet34.a1_in1k`](https://huggingface.co/timm/resnet34.a1_in1k) | ResNet | 24.4M |
| [`resnet50.a1_in1k`](https://huggingface.co/timm/resnet50.a1_in1k) | ResNet | 32.5M |
| [`efficientnet_b0.ra_in1k`](https://huggingface.co/timm/efficientnet_b0.ra_in1k) | EfficientNet | 5.8M |
| [`efficientnet_b3.ra2_in1k`](https://huggingface.co/timm/efficientnet_b3.ra2_in1k) | EfficientNet | 12.6M |
| [`mobilenetv3_large_100.ra_in1k`](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k) | MobileNetV3 | 6.7M |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k) | MobileNetV4 | 11.1M |
| [`mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k`](https://huggingface.co/timm/mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k) | MobileNetV4 | 12.5M |
| [`ghostnetv2_100.in1k`](https://huggingface.co/timm/ghostnetv2_100.in1k) | GhostNetV2 | 3.0M |
| [`efficientvit_b1.r224_in1k`](https://huggingface.co/timm/efficientvit_b1.r224_in1k) | EfficientViT | 6.8M |
| [`fastvit_t8.apple_in1k`](https://huggingface.co/timm/fastvit_t8.apple_in1k) | FastViT | 5.8M |
| [`edgenext_small.usi_in1k`](https://huggingface.co/timm/edgenext_small.usi_in1k) | EdgeNeXt | 7.7M |
| [`convnext_tiny.fb_in22k_ft_in1k`](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k) | ConvNeXt | 31.9M |
| [`convnextv2_tiny.fcmae_ft_in22k_in1k`](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k) | ConvNeXt V2 | 32.0M |
| [`pvt_v2_b1.in1k`](https://huggingface.co/timm/pvt_v2_b1.in1k) | PVT v2 | 16.8M |
| [`caformer_s18.sail_in1k`](https://huggingface.co/timm/caformer_s18.sail_in1k) | MetaFormer | 26.5M |
| [`swin_tiny_patch4_window7_224.ms_in1k`](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k) ¹ | Swin | 31.6M |
| [`swinv2_tiny_window8_256.ms_in1k`](https://huggingface.co/timm/swinv2_tiny_window8_256.ms_in1k) ¹ | Swin V2 | 31.7M |
| [`maxvit_tiny_tf_224.in1k`](https://huggingface.co/timm/maxvit_tiny_tf_224.in1k) ¹ | MaxViT | 33.3M |

¹ Built for one input size; the list entry sets `img_size` to `data.image_size` (and Swin's
feature layout), so it runs at 320 x 320.

The thesis run normalized images with mean and std 0.5 (`data.normalization: xception`), and that
stays the default so results are comparable. For a new backbone you can use the statistics it was
pretrained with instead: `--set data.normalization=backbone`.

## Adding a backbone from Hugging Face

Every model on [huggingface.co/timm](https://huggingface.co/timm) is a timm model and can be
tried. The model id without `timm/` is the name: `timm/resnet18.a1_in1k` becomes
`resnet18.a1_in1k`. The part after the dot is the pretrained weight tag.

1. **Check it.** Paste the id or the page URL:

   ```bash
   wbcseg check-backbone https://huggingface.co/timm/resnet18.a1_in1k --pretrained
   ```

   ```
   Backbone:      resnet18.a1_in1k
   Weights:       https://huggingface.co/timm/resnet18.a1_in1k
   Feature maps:  stride [2, 4, 8, 16, 32], channels [64, 64, 128, 256, 512]
   Output:        [1, 9, 320, 320] for a 1x3x320x320 input
   U-Net size:    14.3M parameters

   PASS: this backbone works with the U-Net. Add it to the backbone list to use it:
     src/wbcseg/backbones.yaml
     - name: resnet18.a1_in1k
   ```

   Without `--pretrained` the check uses random weights, which is faster and enough for the shape
   checks. Use `--image-size H W` to check another input size.

2. **Add it to the list** if it passes. Copy the lines it prints into
   `src/wbcseg/backbones.yaml` and fill in `family` and `params_m` (the U-Net size):

   ```yaml
   - name: resnet18.a1_in1k
     family: ResNet
     params_m: 14.3
   ```

3. **Train** with `--set model.backbone=resnet18.a1_in1k`. Training refuses backbones that are not
   in the list and tells you to run the check first.

### What a backbone needs

The U-Net joins the encoder's feature maps to the decoder through skip connections, so the sizes
have to line up exactly. `check-backbone` tests all of this and says which rule failed.

| Requirement | Why | Fails, for example |
| --- | --- | --- |
| **Image size is a multiple of 32.** 256 and 320 work; 255 does not. | The encoder halves the image 5 times (2^5 = 32). 255 does not halve evenly, so an upsampled map ends up one pixel off from its skip connection. | `data.image_size=[255, 255]` |
| **4 or 5 feature maps, each half the size of the one before, the last at 1/32 of the input.** Strides 4, 8, 16, 32 (or 2, 4, 8, 16, 32). | The decoder doubles the size at each step and needs a skip connection of the matching size. | Plain ViT (stride 16 at every level), SHViT and LeViT (16, 32, 64) |
| **Not tied to one input size.** | Some transformers are built for the size they were trained at, often the number in the name (`_224`, `_256`). At 224 the deepest map is 7 x 7 (224 / 32); at 320 it is 10 x 10, which does not fit a part sized for 7 x 7. | `efficientformer_l1`: "The size of tensor a (100) must match the size of tensor b (49)", that is 10 x 10 against 7 x 7. ViT: "Input height (320) doesn't match model (224)" |
| **Output is `[N, 9, H, W]`,** the same shape as the masks. | The loss compares the output with the mask pixel by pixel. | Any of the failures above |
| **timm can return feature maps** (`features_only=True`) and the weight tag exists. | That is how the encoder's intermediate maps are read. | `resnet50.not_a_tag` (unknown tag), a typo in the name (the check suggests close names) |

Some fixed-size models accept another size through `backbone_kwargs`, which go straight to
`timm.create_model`. The check suggests this when it applies; test it like this:

```bash
wbcseg check-backbone swin_base_patch4_window7_224.ms_in22k_ft_in1k \
    --set "model.backbone_kwargs={img_size: [320, 320], feature_cls: getter}"
```

If it passes, the printed list entry includes `backbone_kwargs: {img_size: image_size, ...}`;
`image_size` there is replaced by `data.image_size`, so the entry keeps working if you train at
another size.

## Configuration

Everything lives in [`configs/default.yaml`](configs/default.yaml). Override any value with
`--set section.key=value`, for example `--set train.epochs=50`,
`--set model.backbone=efficientnet_b3.ra2_in1k` or `--set "data.image_size=[256, 256]"`.

## Model weights

Weights are not stored in git. The thesis checkpoint
(`repvit_m1_5.dist_450e_in1k_unet_best_dice_val.pth`) is a Kaggle model: [ADD LINK]. Checkpoints
saved by this repo and by the thesis notebooks load the same way.

## Changes from the thesis notebooks

The original notebooks are kept in [`notebooks/original/`](notebooks/original/) with outputs
removed. The model, split, preprocessing, loss, optimizer, schedule and training metrics are
unchanged. Fixed or added:

- **Test preprocessing.** The original test notebook normalized images with ImageNet statistics,
  but the model was trained with mean and std 0.5. Evaluation now uses the training setting;
  `--normalization imagenet` reproduces the old behaviour.
- **Mean scores.** The original test notebook turned scores of exactly 0 into NaN and dropped
  them from the mean, which inflates the average when a class is missed completely. Macro averages
  now skip a class only when it appears in neither the ground truth nor the prediction, the same
  rule torchmetrics used during training (checked by a unit test).
- **Figures.** The training notebook had no color for Lymphoblast (drawn white) and undid the
  normalization with ImageNet statistics, so displayed images were slightly off.
- **`activation="softmax"`** was passed to the model but had no effect: pretrained-backbones-unet
  only uses it in the center block, which is disabled. The network outputs logits, which is what
  the loss expects, so the argument is dropped.
- **Added:** precision, recall, pixel accuracy and a confusion matrix; split files; a
  per-epoch `history.json`; a `predict` command; seeding. The thesis run did not seed PyTorch, so
  a new run will not match the numbers above to the last digit.

## Tests

```bash
pytest -m "not slow"   # data pairing, split, normalization, metrics, backbone names (seconds)
pytest -m slow         # builds every listed backbone, rejects incompatible ones, and runs
                       # train, evaluate and predict on toy data with RepViT and MobileNetV3
```

## Repository layout

```
configs/      training settings
notebooks/    Kaggle notebooks; original/ holds the thesis notebooks
results/      thesis results: metrics, training log, figures
src/wbcseg/   data, model, loss, metrics, training, evaluation, prediction, CLI;
              backbones.yaml is the backbone list, backbones.py the compatibility check
tests/
```

## Acknowledgements

- RepViT: A. Wang et al., "RepViT: Revisiting Mobile CNN From ViT Perspective", CVPR 2024.
- Encoders and pretrained weights: [timm](https://github.com/huggingface/pytorch-image-models).
- U-Net builder: [pretrained-backbones-unet](https://github.com/mberkay0/pretrained-backbones-unet)
  by mberkay0, used through [my fork](https://github.com/Wisnuaryo8/pretrained-backbones-unet).
- Dice loss: [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
