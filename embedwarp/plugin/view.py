"""Rotated and magnified views of an image or volume for micro-sam2, without changing micro-sam.

micro-sam2 computes the embeddings of the data once, and its decoders read them. A view transforms the data and
its embeddings together, so that the segmentation of micro-sam2 works in the transformed view as it does in the
original one. The embeddings of the view come from EmbedWarp, from resampling the embeddings, or from the encoder.
"""

import numpy as np

import torch

from ..inference import warp_embedding_3d
from ..geometry import apply_affine, get_affine_2d, get_affine_3d, invert_affine

# How the embeddings of a view are obtained.
MODES = ("embedwarp", "resample", "encode")


def to_tensor(data, device):
    if torch.is_tensor(data):
        return data.detach().to(device).float()
    return torch.as_tensor(np.asarray(data), device=device).float()


def predictor_device(predictor):
    device = predictor.device
    return torch.device(device() if callable(device) else device)


class View:
    """The transforms of one image or volume: its data, its label images and its embeddings.

    Args:
        predictor: The micro-sam2 predictor.
        data: The image or volume.
        embeddings: The embeddings of the data from `micro_sam.v2.util.precompute_image_embeddings`.
        model: The trained EmbedWarp model for the 'embedwarp' mode.
    """
    def __init__(self, predictor, data, embeddings, model=None):
        self.predictor = predictor
        self.data = np.asarray(data)
        self.embeddings = embeddings
        self.device = predictor_device(predictor)
        self.model = None if model is None else model.to(self.device).eval()
        self.background = None

    def get_affine(self, angles, scale):
        raise NotImplementedError

    def to_volume(self, array):
        """The data or a label image as a (1, C, *spatial) tensor."""
        raise NotImplementedError

    def from_volume(self, tensor, with_channels=False):
        """The array of a (1, C, *spatial) tensor, without the channel axis unless with_channels."""
        raise NotImplementedError

    def get_embeddings(self, affine, angles, scale, mode, view_data):
        raise NotImplementedError

    def transform_data(self, affine):
        tensor = self.to_volume(self.data)
        fill = tensor.flatten(2).median(dim=2).values.view(1, -1, *([1] * (tensor.ndim - 2)))
        with_channels = self.data.ndim > self.spatial_dims
        view = self.from_volume(apply_affine(tensor, affine, background=fill), with_channels)
        if np.issubdtype(self.data.dtype, np.integer):
            view = np.round(view)
        return view.astype(self.data.dtype)

    def transform_labels(self, labels, affine):
        labels = np.asarray(labels)
        view = apply_affine(self.to_volume(labels), affine, mode="nearest")
        return self.from_volume(view).astype(labels.dtype)

    def get_valid_mask(self, affine):
        """Where the view shows the data, at the resolution of the data."""
        ones = torch.ones_like(self.to_volume(self.data)[:, :1])
        return self.from_volume(apply_affine(ones, affine, mode="nearest")) > 0.5

    def get_view(self, angles, scale=1.0, mode="embedwarp"):
        """The data and the embeddings of the view after rotating by angles and magnifying by scale.

        Args:
            angles: The rotation in degrees: one angle for an image, the (z, y, x) angles for a volume.
            scale: The magnification.
            mode: How the embeddings of the view are obtained: 'embedwarp' predicts them from the embeddings
                of the data, 'resample' resamples those, 'encode' runs the encoder on the transformed data.

        Returns:
            The transformed data.
            The embeddings of the view, in the layout of micro-sam2.
            The mask of the region where the view shows the data.
        """
        if mode not in MODES:
            raise ValueError(f"Expected mode to be one of {MODES}, got {mode!r}.")
        if mode == "embedwarp" and self.model is None:
            raise ValueError("The 'embedwarp' mode needs a trained EmbedWarp model.")
        affine = self.get_affine(angles, scale)
        with torch.no_grad():
            view_data = self.transform_data(affine)
            view_embeddings = self.get_embeddings(affine, angles, scale, mode, view_data)
            valid_mask = self.get_valid_mask(affine)
        return view_data, view_embeddings, valid_mask

    def get_view_data(self, angles, scale=1.0):
        """The transformed data without its embeddings, fast enough to follow a slider."""
        with torch.no_grad():
            return self.transform_data(self.get_affine(angles, scale))

    def to_view(self, labels, angles, scale=1.0):
        """Transforms a label image of the data to the view."""
        return self.transform_labels(labels, self.get_affine(angles, scale))

    def to_original(self, labels, angles, scale=1.0):
        """Transforms a label image of the view back to the data."""
        return self.transform_labels(labels, invert_affine(self.get_affine(angles, scale)))


class View2d(View):
    """The views of an image, (H, W) or (H, W, C), for the image predictor of micro-sam2."""
    spatial_dims = 2

    def get_affine(self, angles, scale):
        angles = torch.tensor([float(angles)], device=self.device)
        scales = torch.tensor([float(scale)], device=self.device)
        return get_affine_2d(angles, scales, view_shape=self.data.shape[:2], device=self.device)

    def to_volume(self, array):
        tensor = to_tensor(array, self.device)
        return tensor[None, None] if tensor.ndim == 2 else tensor.permute(2, 0, 1)[None]

    def from_volume(self, tensor, with_channels=False):
        tensor = tensor[0].permute(1, 2, 0) if with_channels else tensor[0, 0]
        return tensor.cpu().numpy()

    def encode(self, image):
        """The embeddings micro-sam2 computes for an image, read back from its predictor."""
        from micro_sam.v2.util import encode_image

        encode_image(self.predictor, image)
        features = self.predictor.get_image_embedding()
        return features, list(self.predictor._features["high_res_feats"])

    def get_background(self):
        """The embeddings of an empty image with the median intensity of the image."""
        from micro_sam.v2.normalization import to_image

        if self.background is None:
            median = np.median(to_image(self.data).reshape(-1, 3), axis=0)
            uniform = np.broadcast_to(median.astype("uint8"), (256, 256, 3)).copy()
            self.background = self.encode(uniform)
        return self.background

    def get_embeddings(self, affine, angles, scale, mode, view_data):
        from micro_sam.v2.util import set_precomputed
        from micro_sam.v2.normalization import to_image

        if mode == "encode":
            features, high_res_feats = self.encode(to_image(view_data))
        else:
            background, background_levels = self.get_background()
            features = to_tensor(self.embeddings["features"], self.device)
            if mode == "embedwarp":
                angles = torch.tensor([float(angles)], device=self.device)
                scales = torch.tensor([float(scale)], device=self.device)
                mask = apply_affine(torch.ones_like(features[:, :1]), affine, mode="nearest")
                features = self.model(features, angles, scales=scales, affine=affine, mask=mask, background=background)
            else:
                features = apply_affine(features, affine, background=background)
            # EmbedWarp predicts the embedding the decoders read first; the finer levels are resampled.
            high_res_feats = [
                apply_affine(to_tensor(level, self.device), affine, background=level_background)
                for level, level_background in zip(self.embeddings["high_res_feats"], background_levels)
            ]
        view_embeddings = {
            "features": features.float().cpu().numpy(), "high_res_feats": high_res_feats,
            "input_size": self.embeddings["input_size"], "original_size": self.embeddings["original_size"],
        }
        set_precomputed(self.predictor, view_embeddings)
        return view_embeddings


class View3d(View):
    """The views of a volume, (D, H, W), for the video predictor of micro-sam2.

    The rotation is rigid in voxel units. The embeddings of the whole volume are held in memory.
    """
    spatial_dims = 3

    def __init__(self, predictor, data, embeddings, model=None):
        super().__init__(predictor, data, embeddings, model)
        self.norm_bounds = None

    def get_affine(self, angles, scale):
        angles = torch.tensor([[float(angle) for angle in angles]], device=self.device)
        scales = torch.tensor([float(scale)], device=self.device)
        return get_affine_3d(angles, self.data.shape, scales, device=self.device)

    def to_volume(self, array):
        return to_tensor(array, self.device)[None, None]

    def from_volume(self, tensor, with_channels=False):
        return tensor[0, 0].cpu().numpy()

    def encode(self, volume):
        """The embeddings micro-sam2 computes for a volume, normalized like the volume of this view."""
        from micro_sam.v2.util import precompute_image_embeddings
        from micro_sam.v2.batched_inference import _volume_normalization_bounds

        if self.norm_bounds is None:
            self.norm_bounds = _volume_normalization_bounds(self.data)
        return precompute_image_embeddings(self.predictor, volume, ndim=3, norm_bounds=self.norm_bounds, verbose=False)

    def get_background(self):
        """The embeddings of an empty slice with the median intensity of the volume."""
        if self.background is None:
            uniform = np.full((2, 256, 256), np.median(self.data), dtype=self.data.dtype)
            embeddings = self.encode(uniform)
            self.background = [self.to_stack(level[:1]) for level in (embeddings["features"], *embeddings["fpn"])]
        return self.background

    def to_stack(self, level):
        """The features of the slices, (D, ..., C, h, w), as a (1, C, D, h, w) tensor."""
        level = to_tensor(level[:], self.device)
        return level.reshape(level.shape[0], *level.shape[-3:]).permute(1, 0, 2, 3)[None]

    def from_stack(self, stack, like):
        return stack[0].permute(1, 0, 2, 3).reshape(like.shape).float().cpu()

    def get_embeddings(self, affine, angles, scale, mode, view_data):
        if mode == "encode":
            return dict(self.encode(view_data))
        if mode == "embedwarp" and float(scale) != 1.0:
            raise ValueError("The EmbedWarp3d models are trained for rotations only: use scale 1.")

        background, *background_levels = self.get_background()
        features = self.to_stack(self.embeddings["features"])
        if mode == "embedwarp":
            angles = torch.tensor([[float(angle) for angle in angles]], device=self.device)
            features, _ = warp_embedding_3d(self.model, features, angles, self.data.shape, background=background)
        else:
            features = apply_affine(features, affine, background=background)
        # EmbedWarp predicts the embedding the decoders read first; the finer levels are resampled.
        fpn = [
            self.from_stack(apply_affine(self.to_stack(level), affine, background=level_background), level)
            for level, level_background in zip(self.embeddings["fpn"], background_levels)
        ]
        return {
            "features": self.from_stack(features, self.embeddings["features"]).numpy(), "fpn": fpn,
            "pos_enc": self.embeddings["pos_enc"], "input_size": self.embeddings["input_size"],
            "original_size": self.embeddings["original_size"],
        }
