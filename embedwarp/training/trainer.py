import time

import numpy as np

import torch

from torch_em.trainer import DefaultTrainer
from torch_em.util import get_constructor_arguments

from ..geometry import (
    center_view, get_affine_3d, sample_log_uniform_scales, sample_realistic_angles, sample_view_2d, sample_view_3d,
    valid_mask_2d, valid_mask_3d,
)


class EmbedWarpTrainerBase(DefaultTrainer):
    """The training and validation loops of EmbedWarp.

    Every step draws a transform, encodes the original and the transformed view with the frozen encoder and
    trains the model to predict the second embedding from the first. Assign the encoder to `encoder` after
    construction; it is not a constructor argument, so that the trainer stays serializable.
    """
    # The validation draws the same positions and transforms in every epoch.
    validation_seed = 0

    class Serializer(DefaultTrainer.Serializer):
        def dump_data_loader(self, kwarg_name):
            # Only the arguments of the loader, not the dataset, so that the checkpoint stays portable.
            loader = getattr(self.trainer, kwarg_name)
            if loader is not None:
                self.init_data[f"{kwarg_name}_kwargs"] = get_constructor_arguments(loader)

    def __init__(self, scale_range=None, scale_prob=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale_range = scale_range
        self.scale_prob = scale_prob
        self.encoder = None

    def sample_scales(self, batch_size):
        if self.scale_range is None:
            return None
        return sample_log_uniform_scales(batch_size, self.scale_range, device=self.device, scale_prob=self.scale_prob)

    def _step(self, batch, forward_context):
        raise NotImplementedError

    def _train_epoch_impl(self, progress, forward_context, backprop):
        self.model.train()
        n_iter = 0
        t_per_iter = time.time()
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            loss, view, target, prediction = self._step(batch, forward_context)
            backprop(loss)

            self._iteration += 1
            n_iter += 1
            if self.logger is not None:
                lr = self.optimizer.param_groups[0]["lr"]
                self.logger.log_train(self._iteration, loss.item(), lr, view, target, prediction)
            if self._iteration >= self.max_iteration:
                break
            progress.update(1)
        return (time.time() - t_per_iter) / max(n_iter, 1)

    def _validate_impl(self, forward_context):
        numpy_state = np.random.get_state()
        devices = [self.device] if torch.device(self.device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            np.random.seed(self.validation_seed)
            torch.manual_seed(self.validation_seed)
            try:
                return self._validate_seeded(forward_context)
            finally:
                np.random.set_state(numpy_state)

    def _validate_seeded(self, forward_context):
        self.model.eval()
        loss_val, n_iter, last = 0.0, 0, None
        with torch.no_grad():
            for batch in self.val_loader:
                loss, view, target, prediction = self._step(batch, forward_context)
                loss_val += loss.item()
                n_iter += 1
                last = (view, target, prediction)
        loss_val /= max(n_iter, 1)
        if self.logger is not None and last is not None:
            self.logger.log_validation(self._iteration, loss_val, loss_val, *last)
        return loss_val


class EmbedWarp2dTrainer(EmbedWarpTrainerBase):
    """Trains EmbedWarp2d on views of images, for rotations and optional magnifications.

    The batches are (canvas, content mask, background intensity), see `embedwarp.data.ContextImageDataset`.
    The original and the transformed view are both sampled from the canvas.

    Args:
        context_factor: The side length of the canvas relative to the view.
        view_size: The side length of the views, i.e. the input size of the encoder.
        scale_range: The (min, max) range of the magnifications. By default rotations only.
        scale_prob: The fraction of the samples that get a magnification.
        kwargs: The arguments of `torch_em.trainer.DefaultTrainer`.
    """
    def __init__(self, context_factor=2.0, view_size=1024, **kwargs):
        super().__init__(**kwargs)
        self.context_factor = context_factor
        self.view_size = view_size
        # torch_em serializes the arguments of the trainer from here.
        self._kwargs = kwargs

    def _step(self, batch, forward_context):
        canvas, content, background_value = (item.to(self.device, non_blocking=True) for item in batch)
        canvas, content = canvas.float(), content.float()
        batch_size = canvas.size(0)
        angles = torch.rand(batch_size, device=self.device) * 360.0
        scales = self.sample_scales(batch_size)

        with forward_context():
            with torch.no_grad():
                view = sample_view_2d(canvas, torch.zeros_like(angles), None, self.context_factor, self.view_size)
                target_view = sample_view_2d(canvas, angles, scales, self.context_factor, self.view_size)
                embedding = self.encoder(view)
                target = self.encoder(target_view)
                background = self.encoder.encode_uniform(background_value, (self.view_size, self.view_size))
                content_view = sample_view_2d(
                    content, angles, scales, self.context_factor, self.view_size, mode="nearest"
                )
                valid_mask = valid_mask_2d(content_view, angles, scales, embedding.size(-1))

            prediction = self.model(embedding, angles, scales=scales, mask=valid_mask, background=background)
            loss = self.loss(prediction, target, valid_mask)
        return loss, view, target, prediction


class EmbedWarp3dTrainer(EmbedWarpTrainerBase):
    """Trains EmbedWarp3d on views of volumes, for rotations and optional magnifications.

    The batches are (canvas, background intensity), see `embedwarp.data.ContextVolumeDataset`. The original
    view is the centre of the canvas, the transformed view a resampling of the canvas that is rigid in voxel
    units.

    Args:
        view_shape: The (D, H, W) shape of the views.
        max_tilt: The largest oblique tilt in degrees, see `embedwarp.geometry.sample_realistic_angles`.
        scale_range: The (min, max) range of the magnifications. By default rotations only.
        scale_prob: The fraction of the samples that get a magnification.
        kwargs: The arguments of `torch_em.trainer.DefaultTrainer`.
    """
    def __init__(self, view_shape=(64, 512, 512), max_tilt=30.0, **kwargs):
        super().__init__(**kwargs)
        self.view_shape = tuple(view_shape)
        self.max_tilt = max_tilt
        # torch_em serializes the arguments of the trainer from here.
        self._kwargs = kwargs

    def _step(self, batch, forward_context):
        canvas, background_value = (item.to(self.device, non_blocking=True) for item in batch)
        canvas = canvas.float()
        batch_size = canvas.size(0)
        angles = sample_realistic_angles(batch_size, device=self.device, max_tilt=self.max_tilt)
        scales = self.sample_scales(batch_size)
        affine = get_affine_3d(angles, self.view_shape, scales, device=self.device)

        with forward_context():
            with torch.no_grad():
                view = center_view(canvas, self.view_shape)
                fill = background_value.float().view(batch_size, 1, 1, 1, 1)
                target_view = sample_view_3d(canvas, affine, self.view_shape, background=fill)
                embedding = self.encoder(view)
                target = self.encoder(target_view)
                background = self.encoder.encode_uniform(background_value, self.view_shape)
                valid_mask = valid_mask_3d(affine, self.view_shape, canvas.shape[2:], embedding.shape[2:])

            prediction = self.model(
                embedding, angles, scales=scales, affine=affine, mask=valid_mask, background=background
            )
            loss = self.loss(prediction, target, valid_mask)
        return loss, view, target, prediction
