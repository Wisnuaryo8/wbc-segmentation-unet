# White blood cell segmentation with U-Net and RepViT

Code for my undergraduate thesis, *White Blood Cell Segmentation Using Modified U-Net on Embedded
Artificial Intelligence*, Electronics and Instrumentation, Universitas Gadjah Mada.

A U-Net labels every pixel of a blood smear image as background or one of eight white blood cell
types. With a RepViT-M1.5 encoder, the thesis model reaches a macro Dice of **0.9717** and a macro
IoU of **0.9454** on 795 held-out test images.

The encoder is not fixed to RepViT: pick another one from the [backbone list](#choosing-a-backbone),
or [add a model from Hugging Face](#adding-a-backbone-from-hugging-face) after a one-command
compatibility check.

![Blood smear images, ground truth masks and the thesis model's predictions](results/examples.png)

*Four images from the separate test set and the thesis model's predictions, cropped from the thesis
test notebook. None of the four contains a lymphocyte.*

## Results

The thesis checkpoint is the epoch with the best validation Dice, 95 of 100. It was scored on the
test split: 795 images used neither for training nor for picking the checkpoint. The dataset is
private (see [Data and classes](#data-and-classes)), so these numbers are a record of the thesis
run.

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

![Loss and Dice per epoch of the thesis run](results/training.png)

*The thesis run on Kaggle: 2x Tesla T4, 100 epochs in 4.3 hours. The dotted line marks the saved
epoch.*

Everything behind these numbers is in [`results/`](results/):

- [`test_split_metrics.md`](results/test_split_metrics.md): where the table comes from.
- [`training_log.csv`](results/training_log.csv): loss, learning rate and validation Dice per class
  for every epoch. [`training_log.txt`](results/training_log.txt) is the raw log.
- [`make_figures.py`](results/make_figures.py): rebuilds the two figures above from those files.
- `training_curves.png`, `test_split_predictions.jpg` and `test_set_*.jpg`: the figures as they
  came out of the thesis notebooks.

## Quick start

You need Python 3.10 or newer and a PyTorch build for your hardware.

```bash
git clone https://github.com/Wisnuaryo8/wbc-segmentation-repvit-unet.git
cd wbc-segmentation-repvit-unet
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# PyTorch for your hardware; cu121 is CUDA 12.1, see pytorch.org for other versions
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev]"
```

The thesis dataset is not public, so train on your own images and masks. Put them in two folders.
`abc.jpg` pairs with `abc_mask.png`, and a mask is a grayscale PNG whose pixel values are
[class ids](#data-and-classes).

```
dataset/
  images/   abc.jpg, def.png, ...
  masks/    abc_mask.png, def_mask.png, ...
```

Train, then score the model on labelled images and segment new ones:

```bash
wbcseg train --set data.image_dir=dataset/images --set data.mask_dir=dataset/masks

wbcseg evaluate --checkpoint outputs/repvit_m1_5.dist_450e_in1k/best_model.pth \
    --image-dir test/images --mask-dir test/masks --output-dir outputs/evaluation

wbcseg predict --checkpoint outputs/repvit_m1_5.dist_450e_in1k/best_model.pth \
    --input-dir new_images --output-dir outputs/predictions
```

- On a GPU with 8 GB or less, add `--set train.batch_size=8 --set train.amp=true` to `train`.
- To score the test split of a training run instead of a folder, give `evaluate`
  `--split-file outputs/<backbone>/splits/test.txt` in place of `--image-dir` and `--mask-dir`.
- `python -m wbcseg` works the same as `wbcseg`.

### On Kaggle

The thesis ran on Kaggle. Import a notebook, add your data as input, and set the paths in its
`Data` or `Inputs` cell:

- [`notebooks/1_train.ipynb`](notebooks/1_train.ipynb): train, then score on the test split.
- [`notebooks/2_evaluate.ipynb`](notebooks/2_evaluate.ipynb): score a checkpoint on a labelled
  folder, then segment new images.

## Choosing a backbone

The backbone is the encoder: a pretrained network that turns the image into feature maps, which
the U-Net decoder turns back into a mask. The default is the thesis encoder,
`repvit_m1_5.dist_450e_in1k`. To train with another one, use a name from the list:

```bash
wbcseg backbones                     # print the list
wbcseg train --set model.backbone=convnext_tiny.fb_in22k_ft_in1k \
    --set data.image_dir=dataset/images --set data.mask_dir=dataset/masks
```

Each run writes to `outputs/<backbone>/`. `evaluate` and `predict` rebuild the model from the
`config.yaml` saved next to the checkpoint, so a checkpoint always loads with the backbone it was
trained with.

The list is [`src/wbcseg/backbones.yaml`](src/wbcseg/backbones.yaml). Every entry passed
`wbcseg check-backbone --pretrained` at 320 x 320: its ImageNet weights load, and the U-Net turns a
320 x 320 image into a 9 x 320 x 320 mask. Only RepViT-M1.5 has been trained on the blood cell
data; the others have not been benchmarked on it.

<details>
<summary>The 22 backbones in the list</summary>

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

¹ Built for one input size. The list entry sets `img_size` to `data.image_size` (and Swin's
feature layout), so it runs at 320 x 320.

</details>

The thesis normalized images with mean and std 0.5 (`data.normalization: xception`), and that
stays the default so new runs compare with the thesis. With another backbone you can switch to the
statistics it was pretrained with: `--set data.normalization=backbone`.

## Adding a backbone from Hugging Face

Every model on [huggingface.co/timm](https://huggingface.co/timm) is a timm model and can be tried.
Its name is the model id without `timm/`: `timm/resnet18.a1_in1k` becomes `resnet18.a1_in1k`. The
part after the dot is the pretrained weight tag.

1. Check the model. The id and the page URL both work:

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
   checks. `--image-size H W` checks another input size.

2. If it passes, copy the printed lines into `src/wbcseg/backbones.yaml` and add `family` and
   `params_m` (the U-Net size):

   ```yaml
   - name: resnet18.a1_in1k
     family: ResNet
     params_m: 14.3
   ```

3. Train with `--set model.backbone=resnet18.a1_in1k`. Training refuses backbones that are not in
   the list and tells you to run the check first.

### What a backbone needs

The U-Net joins each encoder feature map to the decoder through a skip connection, so the sizes
have to line up exactly. `check-backbone` tests every rule below and names the one that failed.

| Requirement | Why | Fails, for example |
| --- | --- | --- |
| The image size is a multiple of 32: 256 and 320 work, 255 does not. | The encoder halves the image 5 times (2^5 = 32). 255 does not halve evenly, so an upsampled map ends up one pixel off from its skip connection. | `data.image_size=[255, 255]` |
| 4 or 5 feature maps, each half the size of the one before, the last at 1/32 of the input (strides 4, 8, 16, 32 or 2, 4, 8, 16, 32). | The decoder doubles the size at each step and needs a skip connection of the matching size. | Plain ViT (stride 16 at every level), SHViT and LeViT (16, 32, 64) |
| The model is not tied to one input size. | Some transformers are built for the size they were trained at, often the number in the name (`_224`, `_256`). At 224 the deepest map is 7 x 7 (224 / 32); at 320 it is 10 x 10, which does not fit a layer sized for 7 x 7. | `efficientformer_l1`: "The size of tensor a (100) must match the size of tensor b (49)", that is 10 x 10 against 7 x 7. ViT: "Input height (320) doesn't match model (224)" |
| The output is `[N, 9, H, W]`, the shape of the masks. | The loss compares the output with the mask pixel by pixel. | Any of the failures above |
| timm can return the feature maps (`features_only=True`), and the weight tag exists. | That is how the encoder's intermediate maps are read. | `resnet50.not_a_tag` (unknown tag), a typo in the name (the check suggests close names) |

Some fixed-size models accept another size through `backbone_kwargs`, which go straight to
`timm.create_model`. The check suggests this when it applies. To test it:

```bash
wbcseg check-backbone swin_base_patch4_window7_224.ms_in22k_ft_in1k \
    --set "model.backbone_kwargs={img_size: [320, 320], feature_cls: getter}"
```

If it passes, the printed list entry includes `backbone_kwargs: {img_size: image_size, ...}`. The
word `image_size` there is replaced by `data.image_size`, so the entry keeps working when you train
at another size.

## How the thesis model was trained

These are the defaults in [`configs/default.yaml`](configs/default.yaml).

1. Images and masks are paired by file name.
2. 10% of the pairs go to the test split, then 10% of the whole set to validation, with seed 42.
   This picks the same files as the thesis notebook, and a unit test checks it.
3. Images are resized to 320 x 320 (bilinear; masks nearest), scaled to [0, 1] and normalized with
   mean 0.5 and std 0.5.
4. The model is a U-Net decoder on `repvit_m1_5.dist_450e_in1k` from timm, with the encoder
   pretrained on ImageNet, built with
   [pretrained-backbones-unet](https://github.com/Wisnuaryo8/pretrained-backbones-unet).
5. The loss is 0.5 x Dice + 0.5 x cross-entropy. AdamW with learning rate 1e-4 and a cosine
   schedule down to 1e-6, batch size 32, 100 epochs.
6. The weights with the best validation macro Dice are kept and scored on the test split.

Any setting can be changed with `--set section.key=value`, for example `--set train.epochs=50` or
`--set "data.image_size=[256, 256]"`. A training run writes:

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

## Data and classes

The thesis used 7,946 image/mask pairs, split into 6,356 training, 795 validation and 795 test
images, plus a separate set of 942 labelled images for extra testing. It is a private dataset from
my lecturer and may not be shared, so it is not in this repository.

Mask pixel values are class ids:

| Id | Class | Thesis label | Mask color |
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

## Model weights

The trained thesis model is not published. Train your own with `wbcseg train` or
[`notebooks/1_train.ipynb`](notebooks/1_train.ipynb): the run saves `best_model.pth`, which
`evaluate` and `predict` take as `--checkpoint`.

A checkpoint saved by the original thesis notebooks has no `config.yaml` next to it. It loads with
`configs/default.yaml`, which matches the thesis model.

## Changes from the thesis notebooks

The original notebooks are in [`notebooks/original/`](notebooks/original/), with outputs removed.
The model, split, preprocessing, loss, optimizer, schedule and training metrics are unchanged.
What changed:

- The original test notebook normalized images with ImageNet statistics, but the model was trained
  with mean and std 0.5. Evaluation now uses the training setting; `--normalization imagenet`
  reproduces the old behaviour.
- The original test notebook turned scores of exactly 0 into NaN and dropped them from the mean,
  which inflates the average when a class is missed completely. Macro averages now skip a class
  only when it appears in neither the ground truth nor the prediction, the rule torchmetrics used
  during training. A unit test checks this.
- The training notebook had no color for Lymphoblast, so it was drawn white, and it undid the
  normalization with ImageNet statistics, so displayed images were slightly off. Both are fixed in
  the figures this repo writes.
- The notebooks passed `activation="softmax"` to the model, but pretrained-backbones-unet only uses
  it in the center block, which is disabled. The network outputs logits, which is what the loss
  expects, so the argument is gone.
- New: any backbone from the list, precision, recall, pixel accuracy and a confusion matrix, split
  files, a per-epoch `history.json`, a `predict` command, and seeding. The thesis run did not seed
  PyTorch, so a new run will not match the numbers above to the last digit.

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

## License

The code is under the [MIT License](LICENSE). The pretrained encoder weights are downloaded from
Hugging Face and keep their own licenses, listed on each model page.
