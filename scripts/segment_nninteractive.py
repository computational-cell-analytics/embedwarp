"""Segment an object in a rotated view of a medical volume with nnInteractive, from one embedding of the view.

The view is the 192 mm cube around a point on the object, read on a 1 mm grid in (z, y, x) order. It is embedded
once. For the rotated view the embedding is rotated (EmbedWarp and the prompt adapter), and the object is segmented
from a click at the centre. The result is compared with the segmentation from encoding the rotated view again.

Usage: python scripts/segment_nninteractive.py --volume ct.nii.gz --point 243 279 555 --angles 30 0 0 \
    --model_dir nnInteractive_v1.0 --adapter nninteractive_adapter.pt --checkpoint embedwarp_medical_imaging.pt
"""

import argparse

import numpy as np
import nibabel as nib

import torch

from embedwarp.model import load_embedwarp
from embedwarp.nninteractive.network import PATCH_SIZE
from embedwarp.geometry import center_view, get_affine_3d, sample_view_3d
from embedwarp.nninteractive.volume import normalization_stats, read_canvas
from embedwarp.nninteractive import MODES, ViewSegmenter, load_adapter, load_nninteractive

CANVAS_SHAPE = (288, 288, 288)


def parse_args():
    parser = argparse.ArgumentParser(description="Segment an object in a rotated view with nnInteractive")
    parser.add_argument("--volume", required=True, help="Path to the NIfTI volume")
    parser.add_argument("--point", type=int, nargs=3, required=True, help="A voxel on the object, as stored (x y z)")
    parser.add_argument(
        "--angles", type=float, nargs=3, default=(30.0, 0.0, 0.0), metavar=("Z", "Y", "X"), help="Rotation in degrees"
    )
    parser.add_argument("--mode", default="hybrid", choices=MODES, help="How the embedding is rotated")
    parser.add_argument("--model_dir", required=True, help="Folder of the pretrained nnInteractive model")
    parser.add_argument("--adapter", required=True, help="Path to the prompt adapter (nninteractive_adapter.pt)")
    parser.add_argument("--checkpoint", required=True, help="Path to EmbedWarp3d (embedwarp_medical_imaging.pt)")
    parser.add_argument("--output", default=None, help="Optional .npz file for the rotated view and its masks")
    return parser.parse_args()


def dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = load_nninteractive(args.model_dir, device=device)
    segmenter = ViewSegmenter(
        network, load_adapter(network, args.adapter), load_embedwarp(args.checkpoint, device=device)
    )

    image = nib.load(args.volume)
    # NIfTI stores (x, y, z); the models are trained on (z, y, x) volumes.
    volume = np.asarray(image.dataobj).astype("float32").transpose(2, 1, 0)
    voxel_size = image.header.get_zooms()[:3][::-1]
    mean, std = normalization_stats(volume)
    canvas = read_canvas((volume - mean) / std, args.point[::-1], CANVAS_SHAPE, voxel_size)
    canvas = torch.from_numpy(canvas)[None, None].to(device)

    view = center_view(canvas, PATCH_SIZE)
    center = [size // 2 for size in PATCH_SIZE]
    embedding = segmenter.embed(view)
    original = segmenter.segment(embedding, [center])

    affine = get_affine_3d(torch.tensor([args.angles], device=device), PATCH_SIZE, device=device)
    rotated_view = sample_view_3d(canvas, affine, PATCH_SIZE)
    rotated_embedding, valid = segmenter.rotate(embedding, args.angles, PATCH_SIZE, args.mode, CANVAS_SHAPE)
    valid = valid[0, 0] > 0.5
    prediction = segmenter.segment(rotated_embedding, [center]) & valid
    reference = segmenter.segment(segmenter.embed(rotated_view), [center]) & valid

    print(f"Rotation (z, y, x) {tuple(args.angles)} degrees, mode {args.mode}")
    print(f"Object in the original view: {int(original.sum())} voxels")
    print(f"Object in the rotated view: {int(prediction.sum())} voxels")
    print(f"Dice to the segmentation from encoding the rotated view again: {dice(prediction, reference):.4f}")

    if args.output is not None:
        np.savez_compressed(
            args.output, view=rotated_view[0, 0].cpu().numpy(), mask=prediction.cpu().numpy(),
            reference=reference.cpu().numpy(),
        )
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
