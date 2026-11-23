"""Warp the embedding of a volume with a trained EmbedWarp3d, instead of encoding the rotated volume again.

The view is the centre of the volume. Its slice-wise embedding from micro-sam2 (uSAM2) is warped to the rotated
view, and compared with the embedding of that view from the encoder, the result EmbedWarp replaces.

Usage: python scripts/warp_3d.py --volume volume.h5 --key raw --checkpoint embedwarp_lm_3d.pt --angles 30 0 0
"""

import argparse

import numpy as np

import torch
import torch.nn.functional as F

from embedwarp.model import load_embedwarp
from embedwarp.data import ContextVolumeDataset
from embedwarp.inference import warp_embedding_3d
from embedwarp.encoder import SliceEncoder, MicroSAM2Encoder
from embedwarp.geometry import apply_affine, center_view, get_affine_3d, sample_view_3d


def parse_args():
    parser = argparse.ArgumentParser(description="Warp the embedding of a volume with EmbedWarp3d")
    parser.add_argument("--volume", required=True, help="Path to the volume")
    parser.add_argument("--key", default=None, help="Internal path of the data in the file, e.g. for hdf5")
    parser.add_argument("--checkpoint", required=True, help="Path to the EmbedWarp3d checkpoint")
    parser.add_argument(
        "--angles", type=float, nargs=3, default=(30.0, 0.0, 0.0), metavar=("Z", "Y", "X"), help="Rotation in degrees"
    )
    parser.add_argument(
        "--view_shape", type=int, nargs=3, default=(64, 512, 512), metavar=("D", "H", "W"), help="Shape of the view"
    )
    parser.add_argument(
        "--canvas_shape", type=int, nargs=3, default=(96, 736, 736), metavar=("D", "H", "W"),
        help="Shape of the context canvas around the view, which the rotated view is read from",
    )
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model of the encoder")
    parser.add_argument("--output", default=None, help="Optional .npz file for the warped embedding and its mask")
    return parser.parse_args()


def masked_cosine(a, b, mask):
    return float((F.cosine_similarity(a.float(), b.float(), dim=1) * mask[:, 0]).sum() / mask.sum())


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_encoder = MicroSAM2Encoder(args.model_type, device=device)
    encoder = SliceEncoder(image_encoder, target_size=image_encoder.image_size)
    model = load_embedwarp(args.checkpoint, device=device)

    view_shape = tuple(args.view_shape)
    dataset = ContextVolumeDataset([args.volume], key=args.key, canvas_shape=args.canvas_shape, fixed_positions=True)
    canvas, background_value = (item[None].to(device) for item in dataset[0])

    angles = torch.tensor([args.angles], device=device)
    affine = get_affine_3d(angles, view_shape, device=device)
    view = center_view(canvas, view_shape)
    transformed_view = sample_view_3d(canvas, affine, view_shape, background=background_value.view(1, 1, 1, 1, 1))

    with torch.autocast(device.type, dtype=torch.bfloat16):
        embedding = encoder(view)
        background = encoder.encode_uniform(background_value, view_shape)
        prediction, mask = warp_embedding_3d(model, embedding, angles, view_shape, background=background)
        reference = encoder(transformed_view)
        resampled = apply_affine(embedding, affine, background=background)

    print(f"Rotation (z, y, x) {tuple(args.angles)} degrees")
    embedwarp_score = masked_cosine(prediction, reference, mask)
    resampling_score = masked_cosine(resampled, reference, mask)
    print("Cosine similarity to the encoder's embedding of the rotated view:")
    print(f"EmbedWarp: {embedwarp_score:.4f}")
    print(f"Resampling the embedding: {resampling_score:.4f}")

    if args.output is not None:
        np.savez_compressed(args.output, embedding=prediction[0].float().cpu().numpy(), mask=mask[0, 0].cpu().numpy())
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
