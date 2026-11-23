import numpy as np

# The exact percentiles of a whole canvas are slow; a strided subsample of this size is practically identical.
PERCENTILE_SAMPLE_SIZE = 2 ** 22


def normalize_volume(volume, percentiles=(2.0, 99.0)):
    """Normalizes a volume to [0, 255], clipping at the percentiles of its intensities.

    Args:
        volume: The volume, a float tensor.
        percentiles: The lower and upper percentile that map to 0 and 255.

    Returns:
        The normalized volume.
    """
    volume = volume.float()
    array = volume.numpy()
    step = max(1, int(np.ceil((array.size / PERCENTILE_SAMPLE_SIZE) ** (1 / 3))))
    lower, upper = np.percentile(array[..., ::step, ::step, ::step], percentiles)
    volume = (volume - float(lower)) / (float(upper) - float(lower) + 1e-7)
    return volume.clamp(0.0, 1.0) * 255.0
