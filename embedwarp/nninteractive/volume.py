import numpy as np


def normalization_stats(volume):
    """The mean and standard deviation nnInteractive normalizes with: over the bounding box of the nonzero voxels."""
    slices = []
    for axis in range(volume.ndim):
        other = tuple(a for a in range(volume.ndim) if a != axis)
        nonzero = np.flatnonzero(np.any(volume != 0, axis=other))
        slices.append(slice(nonzero[0], nonzero[-1] + 1))
    crop = np.asarray(volume[tuple(slices)]).astype("float64")
    return float(crop.mean()), float(crop.std())


def read_crop(volume, center, shape, fill=0.0):
    """The crop of the given shape around center, filled with fill outside the volume."""
    starts = [int(c) - s // 2 for c, s in zip(center, shape)]
    source = tuple(slice(max(st, 0), min(st + s, size)) for st, s, size in zip(starts, shape, volume.shape))
    target = tuple(slice(sl.start - st, sl.stop - st) for sl, st in zip(source, starts))
    data = np.asarray(volume[source])
    crop = np.full(shape, fill, dtype=data.dtype)
    crop[target] = data
    return crop


def resample_axis(data, axis, positions, order):
    """Samples data along one axis at fractional positions, linearly (order 1) or at the nearest voxel (order 0)."""
    if order == 0:
        return np.take(data, np.clip(np.round(positions).astype(int), 0, data.shape[axis] - 1), axis=axis)
    lower = np.clip(np.floor(positions).astype(int), 0, max(data.shape[axis] - 2, 0))
    upper = np.minimum(lower + 1, data.shape[axis] - 1)
    weight = np.clip(positions - lower, 0, 1).astype("float32")
    weight = weight.reshape([-1 if a == axis else 1 for a in range(data.ndim)])
    return np.take(data, lower, axis=axis) * (1 - weight) + np.take(data, upper, axis=axis) * weight


def read_canvas(volume, center, shape, voxel_size, spacing=1.0, order=1, fill=0.0):
    """The crop around center on an isotropic grid, so that rotating it rotates the body physically.

    Args:
        volume: The (D, H, W) volume.
        center: The centre of the crop in voxels of the volume.
        shape: The shape of the crop on the isotropic grid.
        voxel_size: The size of the voxels of the volume in mm, per axis.
        spacing: The spacing of the isotropic grid in mm.
        order: 1 for the linear interpolation of an image, 0 for the nearest voxel of a label image.
        fill: The value outside the volume.

    Returns:
        The crop.
    """
    positions = [c + (np.arange(size) - size // 2) * spacing / v for c, size, v in zip(center, shape, voxel_size)]
    # Only the part of the sampled box inside the volume is read, plus one voxel of fill for the interpolation.
    starts = [max(int(np.floor(p.min())), -1) for p in positions]
    box = [
        max(min(int(np.floor(p.max())) + 2, size + 1) - start, 1)
        for p, size, start in zip(positions, volume.shape, starts)
    ]
    data = read_crop(volume, [start + b // 2 for start, b in zip(starts, box)], box, fill)
    for axis, (p, start, b) in enumerate(zip(positions, starts, box)):
        local = p - start
        outside = (local < 0) | (local > b - 1)
        data = resample_axis(data, axis, local, order)
        if outside.any():
            data[(slice(None),) * axis + (outside,)] = fill
    return np.ascontiguousarray(data.astype("float32") if order == 1 else data)
