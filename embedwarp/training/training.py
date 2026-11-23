import os

import torch
from torch.utils.data import DataLoader

from ..model import EmbedWarp3d
from .logger import EmbedWarpLogger
from .loss import MaskedEmbeddingLoss
from .trainer import EmbedWarp2dTrainer, EmbedWarp3dTrainer


def get_loader(dataset, batch_size, num_workers, shuffle):
    """A data loader for the training of EmbedWarp.

    drop_last keeps the batch shape constant for a compiled model. The workers are spawned, since forked workers
    can inherit a broken threading state.
    """
    worker_kwargs = {}
    if num_workers > 0:
        worker_kwargs = {"persistent_workers": True, "multiprocessing_context": "spawn"}
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True,
        drop_last=shuffle and len(dataset) > batch_size, **worker_kwargs
    )


def get_remaining_iterations(checkpoint_folder, n_iterations):
    """The iterations a run still has to train, given the latest checkpoint in its folder."""
    latest = os.path.join(checkpoint_folder, "latest.pt")
    if not os.path.exists(latest):
        return n_iterations
    return n_iterations - torch.load(latest, map_location="cpu", weights_only=False)["iteration"]


def train_embedwarp(
    name, model, encoder, train_loader, val_loader, n_iterations, lr=5e-4, save_root=None, device=None,
    resume=True, mixed_precision=True, compile_model=True, log_image_interval=100, **trainer_kwargs
):
    """Trains EmbedWarp for an encoder, on your own data.

    The best and the latest checkpoint go to <save_root>/checkpoints/<name>, the tensorboard logs to
    <save_root>/logs/<name>. Load the trained model with `embedwarp.model.load_embedwarp`.

    Args:
        name: The name of the run.
        model: The EmbedWarp2d or EmbedWarp3d to train.
        encoder: The frozen encoder, see `embedwarp.encoder.Encoder`. For EmbedWarp3d an encoder of volumes,
            e.g. an image encoder in `embedwarp.encoder.SliceEncoder`.
        train_loader: The loader of the training canvases, see `embedwarp.data`.
        val_loader: The loader of the validation canvases.
        n_iterations: The number of training iterations.
        lr: The learning rate of AdamW. It is halved when the validation loss stops improving.
        save_root: The folder for the checkpoints and logs. By default the current folder.
        device: The device to train on.
        resume: Whether to continue from the latest checkpoint of the run when there is one.
        mixed_precision: Whether to train with mixed precision.
        compile_model: Whether to compile the model.
        log_image_interval: The iterations between the image panels that are logged.
        trainer_kwargs: Further arguments of `EmbedWarp2dTrainer` or `EmbedWarp3dTrainer`, e.g. scale_range.

    Returns:
        The path to the best checkpoint.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_folder = os.path.join(save_root or ".", "checkpoints", name)
    best_checkpoint = os.path.join(checkpoint_folder, "best.pt")
    can_resume = resume and os.path.exists(os.path.join(checkpoint_folder, "latest.pt"))
    iterations = get_remaining_iterations(checkpoint_folder, n_iterations) if can_resume else n_iterations
    if iterations <= 0:
        print(f"{name} already reached {n_iterations} iterations.")
        return best_checkpoint

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    trainer_cls = EmbedWarp3dTrainer if isinstance(model, EmbedWarp3d) else EmbedWarp2dTrainer
    trainer = trainer_cls(
        name=name, save_root=save_root, train_loader=train_loader, val_loader=val_loader, model=model,
        loss=MaskedEmbeddingLoss(), metric=MaskedEmbeddingLoss(), optimizer=optimizer, lr_scheduler=lr_scheduler,
        device=device, logger=EmbedWarpLogger, log_image_interval=log_image_interval,
        mixed_precision=mixed_precision, compile_model=compile_model, **trainer_kwargs
    )
    trainer.encoder = encoder
    trainer.fit(iterations=iterations, load_from_checkpoint="latest" if can_resume else None)
    return best_checkpoint
