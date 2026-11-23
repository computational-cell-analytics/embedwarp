"""Couples the views of `embedwarp.plugin.view` to a running micro-sam2 annotator, through its shared state."""

import numpy as np

from .view import View2d, View3d

# The label layers of the annotator that follow the view.
LABEL_LAYERS = ("committed_objects", "auto_segmentation")
IDENTITY = ((0.0, 0.0, 0.0), 1.0)
# The micro-sam2 model whose embeddings the released EmbedWarp models are trained on.
MODEL_TYPE = "hvit_s_cells"


class AnnotatorView:
    """Shows a rotated and magnified view in the micro-sam2 annotator of a napari viewer.

    The annotator keeps its predictor and embeddings in `micro_sam.sam_annotator._state.AnnotatorState`. This
    replaces the image and the embeddings there with the ones of the view, so prompts are drawn in the view and
    the segmentation of the annotator runs unchanged. Segmentations follow the view and are kept in the original
    orientation in between.

    Args:
        viewer: The napari viewer the annotator runs in.
    """
    def __init__(self, viewer):
        self.viewer = viewer
        self.view = None
        self.signature = None
        self.transform = IDENTITY
        self.originals = {}
        self.shown = {}

    def get_state(self):
        from micro_sam.sam_annotator._state import AnnotatorState

        state = AnnotatorState()
        if state.image_embeddings is None or state.predictor is None:
            raise RuntimeError("Compute the embeddings in the micro-sam annotator first.")
        model_type = getattr(state.predictor, "model_type", None)
        if model_type != MODEL_TYPE:
            raise RuntimeError(
                f"EmbedWarp needs the embeddings of {MODEL_TYPE}, not {model_type}: choose the model 'Microscopy' "
                "of size 'small' in micro-sam and compute the embeddings again."
            )
        return state

    def attach(self, state, model):
        """Takes the data and embeddings the annotator holds as the original ones, once per image."""
        if self.view is not None and state.data_signature == self.signature:
            self.view.model = None if model is None else model.to(self.view.device).eval()
            return
        if state.image_embeddings.get("input_size") is None:
            raise RuntimeError("The view does not support tiled embeddings.")
        image_layer = self.viewer.layers[state.get_image_name(self.viewer)]
        # The embeddings of a volume hold the feature levels of the video predictor.
        view_cls = View3d if "fpn" in state.image_embeddings else View2d
        self.view = view_cls(state.predictor, image_layer.data, state.image_embeddings, model)
        self.image_layer = image_layer
        self.signature = state.data_signature
        self.transform = IDENTITY
        self.originals, self.shown = {}, {}

    def get_angles(self, angles):
        return tuple(angles) if self.view.spatial_dims == 3 else angles[0]

    def get_transform(self, angles, scale):
        angles = tuple(float(angle) for angle in angles)
        if self.view.spatial_dims == 2:
            angles = (angles[0], 0.0, 0.0)
        return angles, float(scale)

    def preview(self, angles=(0.0, 0.0, 0.0), scale=1.0):
        """Shows the image of the view without its embeddings, while the view is being chosen."""
        state = self.get_state()
        if self.view is None or state.data_signature != self.signature:
            self.attach(state, None)
        transform = self.get_transform(angles, scale)
        if transform == IDENTITY:
            self.image_layer.data = self.view.data
        else:
            self.image_layer.data = self.view.get_view_data(self.get_angles(transform[0]), transform[1])

    def store_labels(self):
        """Writes what changed in the label layers of the current view back to the original orientation."""
        angles, scale = self.transform
        for name in LABEL_LAYERS:
            if name not in self.viewer.layers:
                continue
            current = np.asarray(self.viewer.layers[name].data)
            if self.transform == IDENTITY or name not in self.originals:
                self.originals[name] = current.copy()
                continue
            changed = current != self.shown[name]
            if not changed.any():
                continue
            region = self.view.to_original(changed.astype("uint8"), self.get_angles(angles), scale) > 0
            restored = self.view.to_original(current, self.get_angles(angles), scale)
            self.originals[name][region] = restored[region]

    def show_labels(self):
        angles, scale = self.transform
        for name, original in self.originals.items():
            shown = original
            if self.transform != IDENTITY:
                shown = self.view.to_view(original, self.get_angles(angles), scale)
            self.shown[name] = shown.copy()
            self.viewer.layers[name].data = shown
            self.viewer.layers[name].refresh()

    def set_view(self, angles=(0.0, 0.0, 0.0), scale=1.0, mode="embedwarp", model=None):
        """Shows the view after rotating by angles and magnifying by scale.

        Args:
            angles: The rotation in degrees, ordered (z, y, x). An image uses the first angle only.
            scale: The magnification.
            mode: How the embeddings of the view are obtained, see `embedwarp.plugin.view.View.get_view`.
            model: The trained EmbedWarp model for the 'embedwarp' mode.
        """
        from micro_sam.sam_annotator import util as vutil

        state = self.get_state()
        self.attach(state, model)
        self.store_labels()

        transform = self.get_transform(angles, scale)
        angles = transform[0]
        if transform == IDENTITY:
            data, embeddings = self.view.data, self.view.embeddings
        else:
            data, embeddings, _ = self.view.get_view(self.get_angles(angles), scale, mode)
        self.transform = transform

        self.image_layer.data = data
        self.show_labels()
        vutil.clear_annotations(self.viewer)

        state.image_embeddings = embeddings
        state.autoseg_state = None
        if self.view.spatial_dims == 2:
            from micro_sam.v2.util import set_precomputed
            set_precomputed(state.predictor, embeddings)
        else:
            from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D
            state.interactive_segmenter = PromptableSegmentation3D(
                predictor=state.predictor, volume=data, volume_embeddings=embeddings,
                device=state.interactive_segmenter.device,
            )

    def get_original_labels(self, name="committed_objects"):
        """The label layer in the original orientation, including what was segmented in the current view."""
        self.store_labels()
        return self.originals[name]
