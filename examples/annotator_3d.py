"""The micro-sam2 annotator with the EmbedWarp widget, on an example volume of neurons in EM.

Choose a rotation in the 'EmbedWarp' widget (in plane, or a tilt about y or x) and annotate in the view.
The volume is a cube from sample A of CREMI (https://cremi.org) with isotropic 16 nm voxels: its 4 nm pixels are
downscaled and its 40 nm slices interpolated, so that a tilt is a rotation of the tissue.

Usage: python examples/annotator_3d.py
"""

import os
import argparse

from scipy import ndimage
from skimage.transform import downscale_local_mean

import napari

from elf.io import open_file

from torch_em.data.datasets.electron_microscopy.cremi import get_cremi_paths

from micro_sam.util import get_cache_directory

from embedwarp.plugin.widget import view_annotator

DATA_CACHE = os.path.join(get_cache_directory(), "sample_data", "cremi")
CUBE_SIZE = 192
# The voxel size of CREMI is (40, 4, 4) nm; the cube has 16 nm voxels.
DOWNSCALE = 4
UPSAMPLE = 2.5


def load_volume():
    path = get_cremi_paths(DATA_CACHE, samples=("A",), download=True)[0]
    with open_file(path, "r") as f:
        raw = f["volumes/raw"]
        depth, size = int(round(CUBE_SIZE / UPSAMPLE)) + 1, CUBE_SIZE * DOWNSCALE
        start = [(raw.shape[0] - depth) // 2] + [(s - size) // 2 for s in raw.shape[1:]]
        crop = raw[start[0]:start[0] + depth, start[1]:start[1] + size, start[2]:start[2] + size]
    crop = downscale_local_mean(crop, (1, DOWNSCALE, DOWNSCALE))
    volume = ndimage.zoom(crop, (UPSAMPLE, 1, 1), order=1)[:CUBE_SIZE]
    return volume.clip(0, 255).astype("uint8")


def parse_args():
    parser = argparse.ArgumentParser(description="The annotator with rotated views of a volume")
    parser.add_argument("--checkpoint", default="embedwarp_em_3d", help="Released EmbedWarp3d or path to one")
    return parser.parse_args()


def main():
    args = parse_args()
    view_annotator(load_volume(), args.checkpoint, ndim=3)
    napari.run()


if __name__ == "__main__":
    main()
