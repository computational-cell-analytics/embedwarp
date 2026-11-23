# embedwarp

EmbedWarp: Transform the Embedding, Not the Input

EmbedWarp predicts the embedding a foundation model computes for a rotated or magnified view from the embedding of
the original view, with a small network instead of a second encoder pass. `EmbedWarp2d` works on images,
`EmbedWarp3d` on volumes.

## Installation

```bash
git clone https://github.com/computational-cell-analytics/embedwarp
cd embedwarp
conda env create -f environment.yaml
conda activate embedwarp
pip install -e .
```

This installs [micro-sam](https://github.com/computational-cell-analytics/micro-sam) 2 from conda-forge, for the
micro-sam2 encoder and the annotator plugin. On a computer with an NVIDIA GPU, add `"pytorch=*=cuda*"` to
`environment.yaml`, so that conda does not install the CPU version of PyTorch.

## Inference

```python
from embedwarp.model import load_embedwarp
from embedwarp.inference import warp_embedding_2d

model = load_embedwarp("embedwarp_lm_2d.pt", device="cuda")
warped, mask = warp_embedding_2d(model, embedding, angles_deg)
```

`warp_embedding_3d` does the same for volumes. `scripts/warp_2d.py` and `scripts/warp_3d.py` run the whole path
with micro-sam2.

| Model | Encoder | Data |
|---|---|---|
| `embedwarp_lm_2d.pt` | micro-sam2 (`hvit_s_cells`) | light microscopy, 2D |
| `embedwarp_lm_3d.pt` | micro-sam2 (`hvit_s_cells`) | light microscopy, 3D |
| `embedwarp_em_3d.pt` | micro-sam2 (`hvit_s_cells`) | electron microscopy, 3D |
| `embedwarp_medical_imaging.pt` | nnInteractive | medical imaging, 3D |

## Training

```bash
python scripts/train_2d.py --name my-embedwarp2d --train_images "train/*.tif" --val_images "val/*.tif"
python scripts/train_3d.py --name my-embedwarp3d --train_volumes "train/*.h5" --val_volumes "val/*.h5" --key raw
```

Training needs no labels: the frozen encoder gives the target. For another encoder, implement
`embedwarp.encoder.Encoder`; `MicroSAM2Encoder` is the example.

## Views in the micro-sam2 annotator

With embedwarp installed next to micro-sam, napari has the widget `Plugins > EmbedWarp > View for micro-sam2`.
It rotates and magnifies the view of a running annotator, for images and volumes: the image, the segmentations and
the embeddings follow, and the annotator segments in the new view.

`examples/annotator_2d.py` and `examples/annotator_3d.py` start the annotator with the widget docked on example
data, `scripts/annotator.py` on your own.
