import numpy as np
import imageio.v3 as imageio

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def build_canvas(image, center, view_size, context_factor, target_size):
    """Cuts the context canvas around center = (row, column) of an image.

    The canvas covers context_factor times the view. It holds the image where the image exists and the median
    intensity of the image (its background) elsewhere. The intensities are normalized to [0, 255] over the view.

    Args:
        image: The (H, W) image.
        center: The centre of the view in the image.
        view_size: The side length of the view in pixels of the image.
        context_factor: The side length of the canvas relative to the view.
        target_size: The side length the view is resized to, i.e. the input size of the encoder.

    Returns:
        The (1, S, S) canvas with S = context_factor * target_size.
        The (1, S, S) mask of the canvas region that holds the image.
        The background intensity.
    """
    size = int(round(view_size * context_factor))
    half = size // 2
    top, left = center[0] - half, center[1] - half
    rows = slice(max(top, 0), min(top + size, image.shape[0]))
    cols = slice(max(left, 0), min(left + size, image.shape[1]))
    target_rows = slice(rows.start - top, rows.stop - top)
    target_cols = slice(cols.start - left, cols.stop - left)

    half_view = view_size // 2
    view = image[center[0] - half_view:center[0] + half_view, center[1] - half_view:center[1] + half_view]
    low, high = float(view.min()), float(view.max())
    content = np.clip((image[rows, cols].astype("float32") - low) / max(high - low, 1e-7) * 255.0, 0, 255)
    background = float(np.median(content))

    canvas = np.full((size, size), background, dtype="float32")
    canvas[target_rows, target_cols] = content
    mask = np.zeros((size, size), dtype="float32")
    mask[target_rows, target_cols] = 1.0

    scale_size = int(round(target_size * context_factor))
    canvas = F.interpolate(torch.from_numpy(canvas)[None, None], size=scale_size, mode="bilinear", align_corners=False)
    mask = F.interpolate(torch.from_numpy(mask)[None, None], size=scale_size, mode="nearest")
    return canvas[0], mask[0], background


class ContextImageDataset(Dataset):
    """The training data of EmbedWarp2d: views of images with their surrounding context.

    Returns the canvas, the mask of its image content and its background intensity, see `build_canvas`.

    Args:
        image_paths: The paths to the images. Only the first channel of a multi-channel image is used.
        view_size: The side length of the view in pixels of the image. Clamped to the size of smaller images.
        target_size: The side length the view is resized to, i.e. the input size of the encoder.
        context_factor: The side length of the canvas relative to the view.
        random_center: Whether to draw the position of the view at random (for training) or to centre it.
    """
    def __init__(self, image_paths, view_size=512, target_size=1024, context_factor=2.0, random_center=True):
        self.image_paths = image_paths
        self.view_size = view_size
        self.target_size = target_size
        self.context_factor = context_factor
        self.random_center = random_center

    def __len__(self):
        return len(self.image_paths)

    def get_center(self, shape, view_size):
        half = view_size // 2
        if not self.random_center:
            return shape[0] // 2, shape[1] // 2
        return tuple(int(np.random.randint(half, max(s - half, half) + 1)) for s in shape)

    def __getitem__(self, index):
        image = imageio.imread(self.image_paths[index])
        image = image[..., 0] if image.ndim == 3 else image
        view_size = min(self.view_size, *image.shape)
        center = self.get_center(image.shape, view_size)
        canvas, mask, background = build_canvas(image, center, view_size, self.context_factor, self.target_size)
        return canvas, mask, torch.tensor(background)
