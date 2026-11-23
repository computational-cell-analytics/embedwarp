"""Warping an embedding with a trained EmbedWarp model, so the transformed view needs no second encoder pass."""

import torch

from .geometry import get_affine_3d, valid_mask_3d, view_mask_2d


@torch.no_grad()
def warp_embedding_2d(model, embedding, angles_deg, scales=None, background=None):
    """Predicts the embedding of a rotated and magnified image from the embedding of the image.

    Args:
        model: The trained EmbedWarp2d.
        embedding: The (B, C, h, w) embedding of the image.
        angles_deg: The (B,) rotation in degrees.
        scales: The optional (B,) magnification. Only for a model that is trained with magnifications.
        background: The encoder's embedding of an empty image, which fills the region the image does not cover.
            See `embedwarp.encoder.Encoder.encode_uniform`.

    Returns:
        The predicted (B, C, h, w) embedding of the transformed image.
        The (B, 1, h, w) mask of the region the image covers, where the prediction is defined.
    """
    mask = view_mask_2d(angles_deg, scales, embedding.size(-1), device=embedding.device)
    prediction = model(embedding, angles_deg, scales=scales, mask=mask, background=background)
    return prediction, mask


@torch.no_grad()
def warp_embedding_3d(model, embedding, angles_deg, view_shape, scales=None, background=None):
    """Predicts the embedding of a rotated volume from the embedding of the volume.

    Args:
        model: The trained EmbedWarp3d.
        embedding: The (B, C, d, h, w) embedding of the volume.
        angles_deg: The (B, 3) rotation in degrees, ordered (z, y, x). A (B,) tensor rotates in plane.
        view_shape: The (D, H, W) shape of the volume in voxels. The rotation is rigid in these units.
        scales: The optional magnification. Only for a model that is trained with magnifications.
        background: The encoder's embedding of an empty volume, which fills the region the volume does not cover.
            See `embedwarp.encoder.Encoder.encode_uniform`.

    Returns:
        The predicted (B, C, d, h, w) embedding of the transformed volume.
        The (B, 1, d, h, w) mask of the region the volume covers, where the prediction is defined.
    """
    affine = get_affine_3d(angles_deg, view_shape, scales, device=embedding.device)
    mask = valid_mask_3d(affine, view_shape, view_shape, embedding.shape[2:])
    prediction = model(embedding, angles_deg, scales=scales, affine=affine, mask=mask, background=background)
    return prediction, mask
