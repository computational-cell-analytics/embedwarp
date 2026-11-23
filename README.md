# embedwarp

EmbedWarp: Transform the Embedding, Not the Input

A foundation model for segmentation encodes an image once, and its decoders work on that embedding. When the
view changes (the image is rotated or magnified), the embedding has to be computed again, which is the expensive
step. EmbedWarp predicts the embedding of the transformed view from the embedding of the original view, with a
small network instead of a second encoder pass.

- `EmbedWarp2d` warps the embedding of an image, for an in-plane rotation and a magnification.
- `EmbedWarp3d` warps the embedding of a volume, for a rotation about any axis.

## Installation

```bash
pip install -e .
```

The package itself needs `torch` and `numpy`. Training also needs `torch-em`, `python-elf`, `imageio`,
`torchvision` and `tensorboard`. The micro-sam2 encoder of the examples needs
[micro-sam](https://github.com/computational-cell-analytics/micro-sam) with its `v2` models.

## Inference with a trained model

```python
import torch

from embedwarp.model import load_embedwarp
from embedwarp.inference import warp_embedding_2d

model = load_embedwarp("lm2d.pt", device="cuda")
# embedding: the (B, C, h, w) embedding of the image from the encoder the model was trained for.
warped, mask = warp_embedding_2d(model, embedding, angles_deg=torch.tensor([30.0], device="cuda"))
```

`warp_embedding_3d` does the same for the `(B, C, d, h, w)` embedding of a volume. `scripts/warp_2d.py` and
`scripts/warp_3d.py` run the whole path with micro-sam2 (uSAM2) on an image or a volume, and compare the result
with the embedding the encoder computes for the transformed view.

The released models are trained for the image encoder of micro-sam2 (`hvit_s_cells`):

| Model | Class | Data |
|---|---|---|
| `lm2d.pt` | `EmbedWarp2d` | light microscopy, 2D |
| `lm3d.pt` | `EmbedWarp3d` | light microscopy, 3D |
| `em3d.pt` | `EmbedWarp3d` | electron microscopy, 3D |

## Training on your own data

```bash
python scripts/train_2d.py --name my-embedwarp2d --train_images "data/train/*.tif" --val_images "data/val/*.tif"
python scripts/train_3d.py --name my-embedwarp3d --train_volumes "data/train/*.h5" --val_volumes "data/val/*.h5" --key raw
```

Training needs images or volumes only, no labels: the frozen encoder gives the target. Both scripts are thin
wrappers around `embedwarp.training.train_embedwarp` and the datasets in `embedwarp.data`.

## Training for a new encoder

EmbedWarp is trained for one encoder. To use another one, implement `embedwarp.encoder.Encoder`:

```python
from embedwarp.encoder import Encoder


class MyEncoder(Encoder):
    embed_dim = 256

    def encode(self, inputs):
        # inputs: (B, C, H, W) intensities in [0, 255] -> the (B, embed_dim, h, w) embedding
        ...
```

`embedwarp.encoder.USAM2Encoder` is the example for micro-sam2. `embedwarp.encoder.SliceEncoder` turns an image
encoder into an encoder of volumes, slice by slice; an encoder that is volumetric itself takes
`(B, C, D, H, W)` inputs directly.

## Rotated and magnified views in the micro-sam2 annotator

`embedwarp` is also a napari plugin for [micro-sam](https://github.com/computational-cell-analytics/micro-sam).
micro-sam is installed and used as always; nothing in it changes. With `embedwarp` installed next to it, napari
has the widget `Plugins > EmbedWarp > View for micro-sam2`:

1. Start the annotator of micro-sam and compute the embeddings there, for an image or a volume.
2. Open the widget, choose a rotation and a magnification, and apply the view.
3. Annotate in the new view with the annotator's own tools. The segmentations follow every view and come back in
   the original orientation with `Original view`.

The embeddings of a view come from EmbedWarp (give the widget the checkpoint), from resampling the embeddings,
or from encoding the transformed data again. `scripts/annotator.py` starts the annotator with the widget docked.

The plugin supports embeddings that are not tiled. EmbedWarp predicts the embedding the decoders of micro-sam2
read first; the two finer feature levels of its prompt decoder are resampled.
