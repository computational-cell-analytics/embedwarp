"""The micro-sam2 annotator with the EmbedWarp view widget, on an example volume of cell nuclei.

Choose a rotation in the 'EmbedWarp view' widget (in plane, or a tilt about y or x), apply the view and annotate
in it. The volume is the centre of a small crop from https://doi.org/10.1186/s12859-022-04737-4, small enough in
plane that micro-sam does not tile its embeddings, which the view does not support.

Usage: python examples/annotator_3d.py --checkpoint embedwarp_lm_3d.pt
"""

import os
import argparse

import napari
import imageio.v3 as imageio

from micro_sam.util import get_cache_directory
from micro_sam.sample_data import fetch_nucleus_3d_example_data

from embedwarp.plugin.widget import view_annotator

DATA_CACHE = os.path.join(get_cache_directory(), "sample_data")
# micro-sam tiles the embeddings of larger slices by default.
VIEW_SIZE = 768


def parse_args():
    parser = argparse.ArgumentParser(description="The annotator with rotated views of a volume")
    parser.add_argument("--checkpoint", default=None, help="Path to the EmbedWarp3d checkpoint (embedwarp_lm_3d.pt)")
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model")
    return parser.parse_args()


def main():
    args = parse_args()
    volume = imageio.imread(fetch_nucleus_3d_example_data(DATA_CACHE))
    start = [(size - VIEW_SIZE) // 2 for size in volume.shape[1:]]
    volume = volume[:, start[0]:start[0] + VIEW_SIZE, start[1]:start[1] + VIEW_SIZE]
    view_annotator(volume, args.checkpoint, ndim=3, model_type=args.model_type)
    napari.run()


if __name__ == "__main__":
    main()
