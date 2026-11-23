"""Train EmbedWarp3d on your own volumes, for the image encoder of micro-sam2 (uSAM2) applied slice by slice.

Usage: python scripts/train_3d.py --name my-embedwarp3d --train_volumes "data/train/*.h5" \
    --val_volumes "data/val/*.h5" --key raw

To train for another encoder, replace the encoder with your own `embedwarp.encoder.Encoder` of volumes.
"""

import argparse
from glob import glob
from argparse import BooleanOptionalAction

from embedwarp.model import EmbedWarp3d
from embedwarp.data import ContextVolumeDataset
from embedwarp.encoder import SliceEncoder, USAM2Encoder
from embedwarp.training import get_loader, train_embedwarp


def parse_args():
    parser = argparse.ArgumentParser(description="Train EmbedWarp3d on your own volumes")
    parser.add_argument("--name", required=True, help="Name of the run")
    parser.add_argument("--train_volumes", required=True, help="Glob pattern of the training volumes")
    parser.add_argument("--val_volumes", required=True, help="Glob pattern of the validation volumes")
    parser.add_argument("--key", default=None, help="Internal path of the data in each file, e.g. for hdf5")
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model of the encoder")
    parser.add_argument("--encoder_checkpoint", default=None, help="Custom weights of the encoder")
    parser.add_argument("--save_root", default=None, help="Folder for checkpoints/ and logs/ (default: here)")
    parser.add_argument("--n_iterations", type=int, default=50000, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=4, help="Volumes per training step")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=16, help="Data loading workers")
    parser.add_argument("--samples_per_epoch", type=int, default=2000, help="Training canvases per epoch")
    parser.add_argument("--val_samples", type=int, default=16, help="Validation canvases")
    parser.add_argument(
        "--view_shape", type=int, nargs=3, default=(64, 512, 512), metavar=("D", "H", "W"), help="Shape of the views"
    )
    parser.add_argument(
        "--canvas_shape", type=int, nargs=3, default=(96, 736, 736), metavar=("D", "H", "W"),
        help="Shape of the context canvas around each view",
    )
    parser.add_argument("--slice_batch_size", type=int, default=16, help="Slices per encoder pass")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Channels of the residual network")
    parser.add_argument("--num_blocks", type=int, default=4, help="Number of FiLM residual blocks")
    parser.add_argument("--compile", action=BooleanOptionalAction, default=True, help="Compile model and encoder")
    parser.add_argument("--resume", action=BooleanOptionalAction, default=True, help="Continue an existing run")
    return parser.parse_args()


def main():
    args = parse_args()
    image_encoder = USAM2Encoder(
        args.model_type, checkpoint_path=args.encoder_checkpoint, compile_encoder=args.compile
    )
    encoder = SliceEncoder(image_encoder, target_size=image_encoder.image_size, slice_batch_size=args.slice_batch_size)
    model = EmbedWarp3d(
        in_channels=encoder.embed_dim, hidden_dim=args.hidden_dim, num_blocks=args.num_blocks, mask_residual=True
    )

    train_dataset = ContextVolumeDataset(
        sorted(glob(args.train_volumes)), key=args.key, canvas_shape=args.canvas_shape,
        n_samples=args.samples_per_epoch,
    )
    val_dataset = ContextVolumeDataset(
        sorted(glob(args.val_volumes)), key=args.key, canvas_shape=args.canvas_shape, n_samples=args.val_samples,
        fixed_positions=True,
    )
    print(f"Training volumes: {len(train_dataset.volume_paths)}, validation volumes: {len(val_dataset.volume_paths)}")

    best_checkpoint = train_embedwarp(
        name=args.name, model=model, encoder=encoder,
        train_loader=get_loader(train_dataset, args.batch_size, args.num_workers, shuffle=True),
        val_loader=get_loader(val_dataset, args.batch_size, min(args.num_workers, 4), shuffle=False),
        n_iterations=args.n_iterations, lr=args.lr, save_root=args.save_root, resume=args.resume,
        compile_model=args.compile, view_shape=tuple(args.view_shape), mixed_precision_dtype="bfloat16",
    )
    print(f"Best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
