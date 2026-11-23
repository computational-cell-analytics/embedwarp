"""The micro-sam2 annotator with the EmbedWarp view widget, on an example image from LIVECell.

Compute nothing by hand: the annotator opens with the embeddings of the image. Choose a rotation and a
magnification in the 'EmbedWarp view' widget, apply the view and annotate in it.
See https://doi.org/10.1038/s41592-021-01249-6 for details on the data.

Usage: python examples/annotator_2d.py --checkpoint embedwarp_lm_2d.pt
"""

import os
import argparse

import napari
import imageio.v3 as imageio

from micro_sam.util import get_cache_directory
from micro_sam.sample_data import fetch_livecell_example_data

from embedwarp.plugin.widget import view_annotator

DATA_CACHE = os.path.join(get_cache_directory(), "sample_data")


def parse_args():
    parser = argparse.ArgumentParser(description="The annotator with rotated and magnified views of a 2d image")
    parser.add_argument("--checkpoint", default=None, help="Path to the EmbedWarp2d checkpoint (embedwarp_lm_2d.pt)")
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model")
    return parser.parse_args()


def main():
    args = parse_args()
    image = imageio.imread(fetch_livecell_example_data(DATA_CACHE))
    view_annotator(image, args.checkpoint, model_type=args.model_type)
    napari.run()


if __name__ == "__main__":
    main()
