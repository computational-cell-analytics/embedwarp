"""Warp the embedding of an image with a trained EmbedWarp2d, instead of encoding the transformed image again.

The view is the centre of the image. Its embedding from micro-sam2 (uSAM2) is warped to the rotated and magnified
view, and compared with the embedding of that view from the encoder, the result EmbedWarp replaces.

Usage: python scripts/warp_2d.py --image image.tif --checkpoint embedwarp_lm_2d.pt --angle 30 --scale 1.5
"""

import argparse

import numpy as np
import imageio.v3 as imageio

import torch
import torch.nn.functional as F

from embedwarp.model import load_embedwarp
from embedwarp.data.image import build_canvas
from embedwarp.encoder import MicroSAM2Encoder
from embedwarp.inference import warp_embedding_2d
from embedwarp.geometry import apply_affine, get_affine_2d, sample_view_2d


def parse_args():
    parser = argparse.ArgumentParser(description="Warp the embedding of an image with EmbedWarp2d")
    parser.add_argument("--image", required=True, help="Path to the image")
    parser.add_argument("--checkpoint", required=True, help="Path to the EmbedWarp2d checkpoint")
    parser.add_argument("--angle", type=float, default=30.0, help="Rotation in degrees")
    parser.add_argument("--scale", type=float, default=1.0, help="Magnification")
    parser.add_argument("--view_size", type=int, default=512, help="Side length of the view in image pixels")
    parser.add_argument("--context_factor", type=float, default=2.0, help="Canvas size relative to the view")
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model of the encoder")
    parser.add_argument("--output", default=None, help="Optional .npz file for the warped embedding and its mask")
    return parser.parse_args()


def masked_cosine(a, b, mask):
    return float((F.cosine_similarity(a.float(), b.float(), dim=1) * mask[:, 0]).sum() / mask.sum())


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = MicroSAM2Encoder(args.model_type, device=device)
    model = load_embedwarp(args.checkpoint, device=device)

    image = imageio.imread(args.image)
    image = image[..., 0] if image.ndim == 3 else image
    view_size = min(args.view_size, *image.shape)
    center = (image.shape[0] // 2, image.shape[1] // 2)
    canvas, _, background_value = build_canvas(image, center, view_size, args.context_factor, encoder.image_size)
    canvas = canvas[None].to(device)

    angles = torch.tensor([args.angle], device=device)
    scales = torch.tensor([args.scale], device=device)
    view = sample_view_2d(canvas, torch.zeros_like(angles), None, args.context_factor, encoder.image_size)
    transformed_view = sample_view_2d(canvas, angles, scales, args.context_factor, encoder.image_size)

    embedding = encoder(view)
    background = encoder.encode_uniform(torch.tensor([background_value], device=device), view.shape[2:])
    prediction, mask = warp_embedding_2d(model, embedding, angles, scales, background=background)

    reference = encoder(transformed_view)
    resampled = apply_affine(embedding, get_affine_2d(angles, scales, device=device), background=background)
    print(f"Rotation {args.angle} degrees, magnification {args.scale}")
    embedwarp_score = masked_cosine(prediction, reference, mask)
    resampling_score = masked_cosine(resampled, reference, mask)
    print("Cosine similarity to the encoder's embedding of the transformed view:")
    print(f"EmbedWarp: {embedwarp_score:.4f}")
    print(f"Resampling the embedding: {resampling_score:.4f}")

    if args.output is not None:
        np.savez_compressed(args.output, embedding=prediction[0].float().cpu().numpy(), mask=mask[0, 0].cpu().numpy())
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
