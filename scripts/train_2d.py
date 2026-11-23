"""Train EmbedWarp2d on your own images, for the image encoder of micro-sam2 (uSAM2).

Usage: python scripts/train_2d.py --name my-embedwarp2d --train_images "data/train/*.tif" --val_images "data/val/*.tif"

To train for another encoder, replace USAM2Encoder with your own `embedwarp.encoder.Encoder`.
"""

import argparse
from glob import glob
from argparse import BooleanOptionalAction

from embedwarp.model import EmbedWarp2d
from embedwarp.data import ContextImageDataset
from embedwarp.encoder import USAM2Encoder
from embedwarp.training import get_loader, train_embedwarp


def parse_args():
    parser = argparse.ArgumentParser(description="Train EmbedWarp2d on your own images")
    parser.add_argument("--name", required=True, help="Name of the run")
    parser.add_argument("--train_images", required=True, help="Glob pattern of the training images")
    parser.add_argument("--val_images", required=True, help="Glob pattern of the validation images")
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model of the encoder")
    parser.add_argument("--encoder_checkpoint", default=None, help="Custom weights of the encoder")
    parser.add_argument("--save_root", default=None, help="Folder for checkpoints/ and logs/ (default: here)")
    parser.add_argument("--n_iterations", type=int, default=50000, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=16, help="Images per training step")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=16, help="Data loading workers")
    parser.add_argument("--view_size", type=int, default=512, help="Side length of the views in image pixels")
    parser.add_argument("--context_factor", type=float, default=2.0, help="Canvas size relative to the view")
    parser.add_argument(
        "--scale_range", type=float, nargs=2, default=(0.5, 2.0), metavar=("MIN", "MAX"),
        help="Range of the magnifications that are trained with the rotations",
    )
    parser.add_argument("--hidden_dim", type=int, default=128, help="Channels of the residual network")
    parser.add_argument("--num_blocks", type=int, default=4, help="Number of FiLM residual blocks")
    parser.add_argument("--compile", action=BooleanOptionalAction, default=True, help="Compile model and encoder")
    parser.add_argument("--resume", action=BooleanOptionalAction, default=True, help="Continue an existing run")
    return parser.parse_args()


def main():
    args = parse_args()
    encoder = USAM2Encoder(args.model_type, checkpoint_path=args.encoder_checkpoint, compile_encoder=args.compile)
    model = EmbedWarp2d(
        in_channels=encoder.embed_dim, hidden_dim=args.hidden_dim, num_blocks=args.num_blocks, condition_scale=True
    )

    dataset_kwargs = {
        "view_size": args.view_size, "target_size": encoder.image_size, "context_factor": args.context_factor,
    }
    train_dataset = ContextImageDataset(sorted(glob(args.train_images)), **dataset_kwargs)
    val_dataset = ContextImageDataset(sorted(glob(args.val_images)), random_center=False, **dataset_kwargs)
    print(f"Training images: {len(train_dataset)}, validation images: {len(val_dataset)}")

    best_checkpoint = train_embedwarp(
        name=args.name, model=model, encoder=encoder,
        train_loader=get_loader(train_dataset, args.batch_size, args.num_workers, shuffle=True),
        val_loader=get_loader(val_dataset, args.batch_size, min(args.num_workers, 4), shuffle=False),
        n_iterations=args.n_iterations, lr=args.lr, save_root=args.save_root, resume=args.resume,
        compile_model=args.compile, context_factor=args.context_factor, view_size=encoder.image_size,
        scale_range=tuple(args.scale_range),
    )
    print(f"Best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
