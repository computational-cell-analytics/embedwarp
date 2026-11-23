"""Start the micro-sam2 annotator with the EmbedWarp view widget docked next to it.

The widget is also a napari plugin: once embedwarp is installed, it is in the Plugins menu of napari and attaches
to an annotator of micro-sam that was started in any other way.

Usage: python scripts/annotator.py --image image.tif --checkpoint lm2d.pt
       python scripts/annotator.py --image volume.h5 --key raw --checkpoint lm3d.pt
"""

import argparse

import napari

from elf.io import open_file

from micro_sam.sam_annotator.annotator import annotator

from embedwarp.plugin.widget import ViewWidget


def parse_args():
    parser = argparse.ArgumentParser(description="The micro-sam2 annotator with rotated and magnified views")
    parser.add_argument("--image", required=True, help="Path to the image or volume")
    parser.add_argument("--key", default=None, help="Internal path of the data in the file, e.g. for hdf5")
    parser.add_argument("--checkpoint", default=None, help="Path to the EmbedWarp checkpoint")
    parser.add_argument("--model_type", default="hvit_s_cells", help="micro-sam2 model")
    parser.add_argument("--ndim", type=int, default=None, choices=[2, 3], help="Spatial dimensions of the data")
    return parser.parse_args()


def main():
    args = parse_args()
    with open_file(args.image, "r") as f:
        image = f[args.key][:]
    viewer = annotator(image, ndim=args.ndim, model_type=args.model_type, return_viewer=True)
    widget = ViewWidget(viewer)
    if args.checkpoint is not None:
        widget.checkpoint.setText(args.checkpoint)
    viewer.window.add_dock_widget(widget, name="EmbedWarp view")
    napari.run()


if __name__ == "__main__":
    main()
