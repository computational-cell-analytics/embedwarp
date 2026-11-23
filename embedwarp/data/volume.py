import numpy as np

import torch
from torch.utils.data import Dataset

from elf.io import open_file

from .normalization import normalize_volume


class ContextVolumeDataset(Dataset):
    """The training data of EmbedWarp3d: canvases cut from volumes, whose centre is the view.

    Returns the (1, D, H, W) canvas, normalized to [0, 255], and its background intensity (the median).

    Args:
        volume_paths: The paths to the volumes, in any format `elf.io.open_file` reads.
        key: The internal path of the data in each file, e.g. for hdf5 or zarr.
        canvas_shape: The (D, H, W) shape of the canvases. Every volume has to be at least this large.
        n_samples: The length of the dataset. By default the number of volumes.
        fixed_positions: Whether sample i always has the same position, for validation. By default the
            positions are drawn at random.
        percentiles: The percentiles of the canvas intensities that map to 0 and 255.
    """
    def __init__(
        self, volume_paths, key=None, canvas_shape=(96, 736, 736), n_samples=None, fixed_positions=False,
        percentiles=(2.0, 99.0),
    ):
        self.volume_paths = volume_paths
        self.key = key
        self.canvas_shape = tuple(canvas_shape)
        self.n_samples = len(volume_paths) if n_samples is None else n_samples
        self.fixed_positions = fixed_positions
        self.percentiles = percentiles

    def __len__(self):
        return self.n_samples

    def get_start(self, shape, index):
        if any(s < c for s, c in zip(shape, self.canvas_shape)):
            raise ValueError(f"The volume of shape {tuple(shape)} is smaller than the canvas {self.canvas_shape}.")
        random = np.random.RandomState(index) if self.fixed_positions else np.random
        return [int(random.randint(0, s - c + 1)) for s, c in zip(shape, self.canvas_shape)]

    def __getitem__(self, index):
        path = self.volume_paths[index % len(self.volume_paths)]
        with open_file(path, "r") as f:
            data = f if self.key is None else f[self.key]
            start = self.get_start(data.shape, index)
            canvas = data[tuple(slice(s, s + c) for s, c in zip(start, self.canvas_shape))]
        canvas = normalize_volume(torch.from_numpy(np.asarray(canvas).astype("float32")), self.percentiles)
        return canvas[None], canvas.median()
