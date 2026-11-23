import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import apply_affine, as_2d_scales, as_3d_angles, as_3d_scales, get_affine_2d, get_rotation_extents_3d


def fourier_features(theta, num_frequencies):
    """[sin(k * theta), cos(k * theta)] for k = 1..num_frequencies, concatenated along the last axis."""
    features = []
    for k in range(1, num_frequencies + 1):
        features.append(torch.sin(k * theta))
        features.append(torch.cos(k * theta))
    return torch.cat(features, dim=-1)


class MaskedGroupNorm(nn.Module):
    """GroupNorm whose statistics come from the valid region of a transformed feature map only.

    The padding a transform leaves would otherwise pull the mean and variance with it, and by an amount that
    depends on the transform.
    """
    def __init__(self, num_groups, num_channels, eps=1e-5):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x, mask=None):
        if mask is None:
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)

        shape = x.shape
        batch, channels = shape[0], shape[1]
        per_group = channels // self.num_groups

        x_grouped = x.reshape(batch, self.num_groups, per_group, -1)
        mask_grouped = mask.reshape(batch, 1, 1, -1)

        # Clamped so a sample that is entirely padding cannot divide by zero.
        valid = torch.clamp_min(mask_grouped.sum(dim=-1, keepdim=True) * per_group, 1.0)
        mean = (x_grouped * mask_grouped).sum(dim=(2, 3), keepdim=True) / valid
        centered = x_grouped - mean
        var = ((centered * mask_grouped) ** 2).sum(dim=(2, 3), keepdim=True) / valid

        x_norm = (centered / torch.sqrt(var + self.eps)).reshape(shape)
        param_shape = (1, channels) + (1,) * (x.dim() - 2)
        return (x_norm * self.weight.view(param_shape)) + self.bias.view(param_shape)


class FiLMBlockNd(nn.Module):
    """Residual convolution block that the transform condition modulates (FiLM)."""
    conv_cls = None
    spatial_dims = None

    def __init__(self, hidden_dim, condition_dim):
        super().__init__()
        self.conv1 = self.conv_cls(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.gn1 = MaskedGroupNorm(8, hidden_dim)
        self.act1 = nn.GELU()

        self.conv2 = self.conv_cls(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.gn2 = MaskedGroupNorm(8, hidden_dim)

        self.film_gen = nn.Linear(condition_dim, 2 * hidden_dim)
        self.act2 = nn.GELU()

    def forward(self, x, condition, mask=None):
        h = self.conv1(x)
        h = self.gn1(h, mask)
        h = self.act1(h)
        h = self.conv2(h)
        h = self.gn2(h, mask)

        gamma, beta = torch.chunk(self.film_gen(condition), 2, dim=1)
        param_shape = (gamma.size(0), gamma.size(1)) + (1,) * self.spatial_dims
        h = ((1.0 + gamma.view(param_shape)) * h) + beta.view(param_shape)
        return self.act2(x + h)


class FiLMBlock2d(FiLMBlockNd):
    conv_cls = nn.Conv2d
    spatial_dims = 2


class FiLMBlock3d(FiLMBlockNd):
    conv_cls = nn.Conv3d
    spatial_dims = 3


class EmbedWarpNd(nn.Module):
    """Predicts the encoder's embedding of a transformed view from the embedding of the original view.

    The embedding is resampled with the transform, and the network adds a residual on top that is conditioned on
    the transform. Subclasses fix the dimensionality and how the transform is encoded.

    Args:
        in_channels: The channels of the embedding.
        hidden_dim: The channels of the residual network.
        num_blocks: The number of FiLM residual blocks.
        num_frequencies: The Fourier frequencies that encode each angle.
        mask_residual: Whether to confine the residual to the valid region.
        condition_scale: Whether the log magnification is part of the condition. Needed for a model that is
            trained with magnifications.
    """
    conv_cls = None
    block_cls = None
    spatial_dims = None
    num_scale_axes = None

    def __init__(
        self, in_channels=256, hidden_dim=64, num_blocks=4, num_frequencies=8, mask_residual=False,
        condition_scale=False,
    ):
        super().__init__()
        self.init_kwargs = {
            "in_channels": in_channels, "hidden_dim": hidden_dim, "num_blocks": num_blocks,
            "num_frequencies": num_frequencies, "mask_residual": mask_residual, "condition_scale": condition_scale,
        }
        self.num_frequencies = num_frequencies
        self.mask_residual = mask_residual
        self.condition_scale = condition_scale

        condition_dim = self.get_condition_dim(num_frequencies) + (self.num_scale_axes if condition_scale else 0)
        # The coordinate channels: the source position of every output location and its log sampling scale.
        self.proj_in = self.conv_cls(in_channels + self.spatial_dims + 1, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([self.block_cls(hidden_dim, condition_dim) for _ in range(num_blocks)])
        self.proj_out = self.conv_cls(hidden_dim, in_channels, kernel_size=1)

        # The model starts as the plain resampling of the embedding.
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    @staticmethod
    def get_condition_dim(num_frequencies):
        raise NotImplementedError

    def get_condition(self, angles_deg):
        raise NotImplementedError

    def get_scale_condition(self, scales, batch_size):
        raise NotImplementedError

    def get_affine(self, embedding, angles_deg, scales):
        raise NotImplementedError

    def coord_grid(self, x, affine):
        """The (B, d + 1, ...) coordinate channels: where every output location samples the input, in the
        normalized frame of the input, and the log of the input distance one output step covers."""
        affine = affine.to(x.dtype)
        grid = F.affine_grid(affine, size=x.shape, align_corners=False)
        linear = affine[..., :-1].float()
        sigma = linear.det().abs().pow(1.0 / linear.size(-1)).to(x.dtype)
        sigma = sigma.view(-1, *([1] * self.spatial_dims)).expand(grid.shape[:-1])
        return torch.cat([grid, sigma.log()[..., None]], dim=-1).movedim(-1, 1)

    def forward(self, embedding, angles_deg, scales=None, affine=None, mask=None, background=None):
        """Warps the embedding of the original view to the transformed view.

        Args:
            embedding: The embedding of the original view, (B, C, H, W) or (B, C, D, H, W).
            angles_deg: The rotation in degrees, (B,) in 2d and (B, 3) ordered (z, y, x) in 3d.
            scales: The optional magnification, see `embedwarp.geometry`.
            affine: The normalized affine of the transform. Derived from the angles and scales in 2d. Required
                in 3d, see `embedwarp.geometry.get_affine_3d`.
            mask: The region where the output is defined. By default the region the original view covers.
            background: The encoder's embedding of an empty input, which fills the region the original view
                does not cover. Zero is not a neutral value in embedding space.

        Returns:
            The predicted embedding of the transformed view.
        """
        if affine is None:
            affine = self.get_affine(embedding, angles_deg, scales)
        if background is not None:
            embedding = embedding - background

        resampled = apply_affine(embedding, affine)
        if mask is None:
            mask = apply_affine(torch.ones_like(embedding[:, :1]), affine)
        elif mask.shape[2:] != resampled.shape[2:]:
            mask = F.interpolate(mask.float(), size=resampled.shape[2:], mode="nearest")

        condition = self.get_condition(angles_deg)
        if self.condition_scale:
            scale_condition = self.get_scale_condition(scales, resampled.size(0))
            condition = torch.cat([condition, scale_condition.to(condition)], dim=1)

        x = self.proj_in(torch.cat([resampled, self.coord_grid(resampled, affine)], dim=1))
        for block in self.blocks:
            x = block(x, condition, mask=mask)
        residual = self.proj_out(x)
        if self.mask_residual:
            residual = residual * mask

        output = resampled + residual
        return output if background is None else output + background


class EmbedWarp2d(EmbedWarpNd):
    """EmbedWarp for the embedding of an image, for an in-plane rotation and a magnification."""
    conv_cls = nn.Conv2d
    block_cls = FiLMBlock2d
    spatial_dims = 2
    num_scale_axes = 1

    @staticmethod
    def get_condition_dim(num_frequencies):
        return 2 * num_frequencies + 1

    def get_condition(self, angles_deg):
        theta = angles_deg * (math.pi / 180.0)
        extent = theta.cos().abs() + theta.sin().abs()
        return torch.cat([fourier_features(theta[:, None], self.num_frequencies), extent[:, None]], dim=1)

    def get_scale_condition(self, scales, batch_size):
        return as_2d_scales(1.0 if scales is None else scales, batch_size).log()[:, None]

    def get_affine(self, embedding, angles_deg, scales):
        return get_affine_2d(angles_deg, scales, device=embedding.device)


class EmbedWarp3d(EmbedWarpNd):
    """EmbedWarp for the embedding of a volume, for a rotation by three (z, y, x) angles and a magnification."""
    conv_cls = nn.Conv3d
    block_cls = FiLMBlock3d
    spatial_dims = 3
    num_scale_axes = 3

    @staticmethod
    def get_condition_dim(num_frequencies):
        return 6 * num_frequencies + 3

    def get_condition(self, angles_deg):
        theta = as_3d_angles(angles_deg) * (math.pi / 180.0)
        return torch.cat([fourier_features(theta, self.num_frequencies), get_rotation_extents_3d(angles_deg)], dim=1)

    def get_scale_condition(self, scales, batch_size):
        return as_3d_scales(1.0 if scales is None else scales, batch_size).log()

    def get_affine(self, embedding, angles_deg, scales):
        raise ValueError(
            "EmbedWarp3d needs the affine of the transform, which depends on the shape of the view: "
            "see embedwarp.geometry.get_affine_3d."
        )
