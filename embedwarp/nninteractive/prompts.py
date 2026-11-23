import torch

from .network import NUM_INTERACTION_CHANNELS

PREV_SEG_CHANNEL = 0
# The channels of the positive and the negative points.
POINT_CHANNELS = (3, 4)
POINT_RADIUS = 4


def point_strel():
    """The ball nnInteractive stamps for a point."""
    from nnInteractive.interaction.point import build_point

    return build_point((POINT_RADIUS,) * 3, True, False).float()


def draw_points(interactions, points, labels):
    """Stamps points into the point channels of a (7, D, H, W) interaction tensor, in place.

    The points are (z, y, x) voxel positions, the labels 1 for a positive and 0 for a negative point.
    """
    strel = point_strel().to(interactions.device, interactions.dtype)
    half = strel.shape[0] // 2
    shape = interactions.shape[1:]
    for point, label in zip(points, labels):
        channel = POINT_CHANNELS[0] if label else POINT_CHANNELS[1]
        lows = [int(round(p)) - half for p in point]
        target = tuple(slice(max(low, 0), min(low + strel.shape[0], s)) for low, s in zip(lows, shape))
        source = tuple(slice(t.start - low, t.stop - low) for t, low in zip(target, lows))
        if any(t.stop <= t.start for t in target):
            continue
        view = interactions[(channel, *target)]
        torch.maximum(view, strel[source], out=view)
    return interactions


def build_interactions(shape, points, labels, prev_seg=None, device=None):
    """The (7, D, H, W) interaction tensor of point prompts and, optionally, the previous segmentation."""
    interactions = torch.zeros((NUM_INTERACTION_CHANNELS, *shape), device=device)
    if prev_seg is not None:
        interactions[PREV_SEG_CHANNEL] = torch.as_tensor(prev_seg, device=device).float()
    return draw_points(interactions, points, labels)
