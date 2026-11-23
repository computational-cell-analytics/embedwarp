"""The transforms EmbedWarp works with: rotations and magnifications of a view, as normalized affines.

A view is a window into a larger canvas (the surrounding image or volume). Transforming the view resamples the
canvas, so the content keeps its size and the corners show real neighbouring content instead of padding.

A scale s is a magnification of the content: s > 1 zooms in, s < 1 zooms out. All affines are the inverse maps
that `torch.nn.functional.affine_grid` expects, in normalized [-1, 1] coordinates ordered (x, y[, z]).
"""

import math

import torch
import torch.nn.functional as F


def as_2d_scales(scales, batch_size):
    """The 2d magnification as a (B,) tensor. A float applies to every sample."""
    scales = torch.as_tensor(scales, dtype=torch.float32)
    if scales.ndim == 0:
        return scales.expand(batch_size)
    if scales.shape != (batch_size,):
        raise ValueError(f"Expected 2d scales of shape ({batch_size},), got {tuple(scales.shape)}.")
    return scales


def as_3d_scales(scales, batch_size):
    """The 3d magnification as a (B, 3) tensor ordered (z, y, x). A float or (B,) tensor is isotropic."""
    scales = torch.as_tensor(scales, dtype=torch.float32)
    if scales.ndim == 0:
        scales = scales.expand(batch_size)
    if scales.ndim == 1:
        return scales[:, None].expand(-1, 3)
    if scales.shape != (batch_size, 3):
        raise ValueError(
            f"Expected 3d scales of shape ({batch_size},) or ({batch_size}, 3), got {tuple(scales.shape)}."
        )
    return scales


def as_3d_angles(angles_deg):
    """The 3d angles as a (B, 3) tensor ordered (z, y, x). A (B,) tensor is an in-plane (z) rotation."""
    if angles_deg.ndim == 1:
        zeros = torch.zeros_like(angles_deg)
        return torch.stack([angles_deg, zeros, zeros], dim=1)
    if angles_deg.ndim != 2 or angles_deg.shape[1] != 3:
        raise ValueError(f"Expected 3d angles of shape (B,) or (B, 3), got {tuple(angles_deg.shape)}.")
    return angles_deg


def get_affine_2d(angles_deg, scales=None, view_shape=None, device=None):
    """The (B, 2, 3) affine of a rotation by angles_deg (B,) and an optional magnification (B,).

    For a view that is not square, pass its (H, W) shape, so that the rotation is rigid in pixel units.
    """
    batch_size = angles_deg.size(0)
    theta = angles_deg * (math.pi / 180.0)
    cos, sin = torch.cos(theta), torch.sin(theta)
    affine = torch.zeros(batch_size, 2, 3, dtype=torch.float32, device=device)
    affine[:, 0, 0] = cos
    affine[:, 0, 1] = sin
    affine[:, 1, 0] = -sin
    affine[:, 1, 1] = cos
    if view_shape is not None:
        half = torch.tensor(tuple(view_shape)[::-1], dtype=torch.float32, device=device) / 2
        affine[:, :, :2] = affine[:, :, :2] * half[None, None, :] / half[None, :, None]
    if scales is not None:
        affine = affine / as_2d_scales(scales, batch_size).to(device=device, dtype=torch.float32)[:, None, None]
    return affine


def invert_affine(affine):
    """The affine of the inverse transform, for a (B, d, d + 1) affine without translation."""
    inverse = torch.zeros_like(affine)
    inverse[:, :, :-1] = torch.linalg.inv(affine[:, :, :-1])
    return inverse


def to_padded_frame_affine(affine, extent):
    """An affine of the data in the normalized coordinates of a frame that holds the data at its top left.

    An encoder that pads the data to a square at the bottom and right sees it in such a frame. extent is the
    (d,) size of the data relative to the frame per axis, ordered (x, y[, z]). The transform stays about the
    centre of the data, and the frame affine resamples a grid of the frame, such as an embedding.
    """
    dims = extent.numel()
    extent = extent.to(device=affine.device, dtype=affine.dtype)
    matrix, translation = affine[:, :, :dims], affine[:, :, dims]
    frame_matrix = extent[None, :, None] * matrix / extent[None, None, :]
    eye = torch.eye(dims, device=affine.device, dtype=affine.dtype)[None]
    offset = (extent - 1.0)[None, :, None]
    frame_translation = extent[None] * translation + ((eye - frame_matrix) @ offset)[..., 0]
    return torch.cat([frame_matrix, frame_translation[..., None]], dim=2)


def get_rotation_matrices_3d(angles_deg):
    """The (B, 3, 3) right-handed rotation matrices R = Rz @ Ry @ Rx for (z, y, x) angles in degrees.

    Coordinates are ordered (x, y, z), so the z rotation acts in the H-W plane of a (D, H, W) volume.
    """
    angles = as_3d_angles(angles_deg) * (math.pi / 180.0)
    cz, sz = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
    cy, sy = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
    cx, sx = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])
    one, zero = torch.ones_like(cz), torch.zeros_like(cz)

    def build(rows):
        return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)

    rot_z = build([[cz, -sz, zero], [sz, cz, zero], [zero, zero, one]])
    rot_y = build([[cy, zero, sy], [zero, one, zero], [-sy, zero, cy]])
    rot_x = build([[one, zero, zero], [zero, cx, -sx], [zero, sx, cx]])
    return rot_z @ rot_y @ rot_x


def get_rotation_angle_3d(angles_deg):
    """The (B,) angle in degrees of the rotation that the (z, y, x) angles give together."""
    # In float64 on the CPU, since MPS has no float64.
    rotation = get_rotation_matrices_3d(angles_deg.detach().cpu().double())
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(torch.clamp((trace - 1) / 2, -1.0, 1.0))).float().to(angles_deg.device)


def get_rotation_extents_3d(angles_deg):
    """The (B, 3) extent the unit cube gains per axis under the rotation: sum_j |R_ij|."""
    return get_rotation_matrices_3d(angles_deg).abs().sum(dim=-1)


def get_affine_3d(angles_deg, view_shape, scales=None, device=None):
    """The (B, 3, 4) affine of a rotation and an optional magnification that are rigid in voxel units.

    The transform is built in voxel offsets from the centre of a (D, H, W) view and conjugated with its half
    extents. Every tensor that covers the same field of view (the raw view, its embedding, a mask) is resampled
    with the same affine, whatever its own resolution.
    """
    rotation = get_rotation_matrices_3d(angles_deg).to(device=device, dtype=torch.float32)
    linear = rotation.transpose(1, 2)
    if scales is not None:
        magnification = as_3d_scales(scales, rotation.size(0)).to(device=device, dtype=torch.float32).flip(-1)
        linear = linear / magnification[:, :, None]
    half = torch.tensor(tuple(view_shape)[::-1], dtype=torch.float32, device=device) / 2
    affine = torch.zeros(rotation.size(0), 3, 4, dtype=torch.float32, device=device)
    affine[:, :, :3] = linear * half[None, None, :] / half[None, :, None]
    return affine


def apply_affine(tensor, affine, background=None, mode="bilinear"):
    """Resamples a (B, C, ...) tensor with a normalized affine, padding with background (or zero)."""
    grid = F.affine_grid(affine.to(tensor.dtype), size=tensor.shape, align_corners=False)
    if background is None:
        return F.grid_sample(tensor, grid, mode=mode, padding_mode="zeros", align_corners=False)
    shifted = F.grid_sample(tensor - background, grid, mode=mode, padding_mode="zeros", align_corners=False)
    return shifted + background


def sample_log_uniform_scales(batch_size, scale_range, device=None, scale_prob=1.0):
    """Draws (B,) magnifications log-uniformly from scale_range = (min, max), so s and 1 / s are equally likely.

    With scale_prob < 1 the remaining samples keep s = 1.
    """
    low, high = (math.log(v) for v in scale_range)
    scales = torch.exp(torch.empty(batch_size, device=device).uniform_(low, high))
    if scale_prob < 1.0:
        scales[torch.rand(batch_size, device=device) >= scale_prob] = 1.0
    return scales


def sample_realistic_angles(batch_size, device=None, in_plane_prob=0.6, permutation_prob=0.25, max_tilt=30.0):
    """Draws (B, 3) angles from the rotations users apply to volumes.

    Three regimes, mixed by probability: a continuous in-plane rotation about z, a 90 degree rotation about
    any axis (orthogonal reslicing), and an oblique tilt about y or x of at most max_tilt degrees.
    """
    angles = torch.zeros(batch_size, 3, device=device)
    draw = torch.rand(batch_size, device=device)
    index = torch.arange(batch_size, device=device)

    in_plane = draw < in_plane_prob
    permutation = (draw >= in_plane_prob) & (draw < in_plane_prob + permutation_prob)
    tilt = draw >= in_plane_prob + permutation_prob

    angles[in_plane, 0] = torch.rand(int(in_plane.sum()), device=device) * 360.0

    n_permutation = int(permutation.sum())
    permutation_axis = torch.randint(0, 3, (n_permutation,), device=device)
    quarter_turns = torch.randint(1, 4, (n_permutation,), device=device).float()
    angles[index[permutation], permutation_axis] = quarter_turns * 90.0

    n_tilt = int(tilt.sum())
    tilt_axis = torch.randint(1, 3, (n_tilt,), device=device)
    angles[index[tilt], tilt_axis] = (torch.rand(n_tilt, device=device) * 2.0 - 1.0) * max_tilt
    return angles


def sample_view_2d(canvas, angles_deg, scales, context_factor, view_size, mode="bilinear"):
    """The (B, C, view_size, view_size) view of a (B, C, S, S) canvas after rotating and magnifying about its centre.

    The canvas covers context_factor times the view. Angles 0 and scales None give the original view.
    """
    scales = torch.ones(canvas.size(0), device=canvas.device) if scales is None else scales
    affine = get_affine_2d(angles_deg, scales * context_factor, device=canvas.device)
    grid = F.affine_grid(affine, (canvas.size(0), canvas.size(1), view_size, view_size), align_corners=False)
    return F.grid_sample(canvas.float(), grid, mode=mode, padding_mode="border", align_corners=False)


def view_mask_2d(angles_deg, scales, size, device=None):
    """The (B, 1, size, size) mask of the output locations whose source lies inside the original view."""
    ones = torch.ones(angles_deg.size(0), 1, size, size, device=device)
    return apply_affine(ones, get_affine_2d(angles_deg, scales, device=device), mode="nearest")


def valid_mask_2d(content_view, angles_deg, scales, size):
    """Where EmbedWarp2d's output is defined, at size: inside the original view and inside real content.

    content_view is the sample_view_2d of the canvas content mask.
    """
    inside_view = view_mask_2d(angles_deg, scales, size, device=content_view.device)
    content = F.interpolate(content_view.float(), size=size, mode="area") > 0.999
    return inside_view * content.float()


def view_to_canvas_affine(affine, view_shape, canvas_shape):
    """A view-normalized affine in the normalized coordinates of a canvas with the same centre."""
    ratio = torch.tensor([v / c for v, c in zip(view_shape[::-1], canvas_shape[::-1])], device=affine.device)
    return affine * ratio[None, :, None]


def center_view(canvas, view_shape):
    """The original view: the central crop of a (..., Dc, Hc, Wc) canvas."""
    starts = [(c - v) // 2 for c, v in zip(canvas.shape[-3:], view_shape)]
    slices = tuple(slice(start, start + size) for start, size in zip(starts, view_shape))
    return canvas[(..., *slices)]


def sample_view_3d(canvas, affine, view_shape, background=None, mode="bilinear"):
    """The transformed (B, C, *view_shape) view of a (B, C, Dc, Hc, Wc) canvas, padded with background."""
    canvas_affine = view_to_canvas_affine(affine, view_shape, canvas.shape[2:])
    size = (canvas.size(0), canvas.size(1)) + tuple(view_shape)
    grid = F.affine_grid(canvas_affine.to(canvas.dtype), size=size, align_corners=False)
    offset = 0.0 if background is None else background
    sampled = F.grid_sample(canvas - offset, grid, mode=mode, padding_mode="zeros", align_corners=False)
    return sampled + offset


def valid_mask_3d(affine, view_shape, canvas_shape, output_shape):
    """Where EmbedWarp3d's output is defined, at output_shape: inside the original view and inside the canvas.

    Pass canvas_shape = view_shape when there is no canvas around the view.
    """
    size = (affine.size(0), 1) + tuple(output_shape)
    inside_view = F.affine_grid(affine, size=size, align_corners=False).abs().le(1).all(dim=-1)
    canvas_affine = view_to_canvas_affine(affine, view_shape, canvas_shape)
    inside_canvas = F.affine_grid(canvas_affine, size=size, align_corners=False).abs().le(1).all(dim=-1)
    return (inside_view & inside_canvas).unsqueeze(1).float()
