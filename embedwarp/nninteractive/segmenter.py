import torch

from .prompts import build_interactions
from .network import PATCH_SIZE, autocast_dtype, encode_levels
from ..geometry import apply_affine, get_affine_3d, get_rotation_angle_3d, valid_mask_3d

# How the embedding of a rotated view is obtained.
MODES = ("hybrid", "embedwarp", "restage", "resample")


class ViewSegmenter:
    """Promptable segmentation of a view and of its rotations with nnInteractive, from one embedding of the view.

    The view is embedded once, without prompts. Its embedding is rotated instead of encoding the rotated view
    again, and the prompt adapter segments from the embedding and point prompts.

    Args:
        network: The pretrained network of nnInteractive, see `load_nninteractive`.
        adapter: The trained prompt adapter, see `load_adapter`.
        model: The trained EmbedWarp3d for the embeddings of nnInteractive (embedwarp_medical_imaging.pt).
        hybrid_angle: The rotation angle in degrees up to which the 'hybrid' mode uses 'restage'.
    """
    def __init__(self, network, adapter, model=None, hybrid_angle=60.0):
        self.network = network
        self.adapter = adapter
        self.model = model
        self.hybrid_angle = hybrid_angle
        self.device = next(network.parameters()).device
        self.levels = [*adapter.image_levels, adapter.embed_stage]
        self.backgrounds = {}

    @torch.no_grad()
    def autocast(self):
        """Mixed precision on a GPU, CUDA or MPS."""
        dtype = autocast_dtype(self.device)
        return torch.autocast(self.device.type, dtype=dtype, enabled=self.device.type in ("cuda", "mps"))

    def embed(self, view):
        """The embedding of a normalized (1, 1, D, H, W) view: the levels the adapter reads, the embedding last."""
        with self.autocast():
            levels = encode_levels(self.network, view, stop=self.adapter.embed_stage)
        return [levels[level].float() for level in self.levels]

    def get_background(self, shape):
        """The embedding of an empty view, which fills the region a rotated view does not cover."""
        if shape not in self.backgrounds:
            self.backgrounds[shape] = self.embed(torch.zeros((1, 1, *shape), device=self.device))
        return self.backgrounds[shape]

    @torch.no_grad()
    def rotate(self, embedding, angles, view_shape=PATCH_SIZE, mode="hybrid", canvas_shape=None):
        """The embedding of the view after rotating it by angles.

        Args:
            embedding: The embedding of the view from `embed`.
            angles: The (z, y, x) rotation in degrees.
            view_shape: The (D, H, W) shape of the view. The rotation is rigid in its voxels.
            mode: 'embedwarp' predicts the embedding with EmbedWarp3d. 'restage' rotates the finer level and
                encodes the embedding from it with the last encoder stage. 'hybrid' uses 'restage' for rotations
                up to hybrid_angle and 'embedwarp' beyond. 'resample' only rotates the features.
            canvas_shape: The shape of the image the view is the centre of, if it is larger than the view.

        Returns:
            The embedding of the rotated view.
            The (1, 1, D, H, W) mask of the region the rotated view shows of the original one.
        """
        if mode not in MODES:
            raise ValueError(f"Expected mode to be one of {MODES}, got {mode!r}.")
        angles = torch.as_tensor(angles, dtype=torch.float32, device=self.device).view(1, 3)
        affine = get_affine_3d(angles, view_shape, device=self.device)
        backgrounds = self.get_background(tuple(view_shape))
        rotated = [apply_affine(level, affine, background=bg) for level, bg in zip(embedding, backgrounds)]

        if mode == "hybrid":
            mode = "restage" if float(get_rotation_angle_3d(angles)) <= self.hybrid_angle else "embedwarp"
        if mode == "embedwarp":
            if self.model is None:
                raise ValueError("The 'embedwarp' mode needs a trained EmbedWarp3d.")
            mask = valid_mask_3d(affine, view_shape, canvas_shape or view_shape, embedding[-1].shape[2:])
            rotated[-1] = self.model(embedding[-1], angles, affine=affine, mask=mask, background=backgrounds[-1])
        elif mode == "restage":
            if self.levels[-2:] != [self.adapter.embed_stage - 1, self.adapter.embed_stage]:
                raise ValueError("The 'restage' mode needs an adapter that reads the level below the embedding.")
            rotated[-1] = self.network.encoder.stages[self.adapter.embed_stage](rotated[-2])
        return rotated, valid_mask_3d(affine, view_shape, canvas_shape or view_shape, view_shape)

    @torch.no_grad()
    def segment(self, embedding, points, labels=None, prev_seg=None):
        """Segments the object at point prompts from the embedding of a view.

        Args:
            embedding: The embedding of the view, from `embed` or `rotate`.
            points: The (z, y, x) voxel positions of the points in the view.
            labels: 1 for a positive and 0 for a negative point. By default all points are positive.
            prev_seg: The previous (D, H, W) segmentation of the object, when the points correct it.

        Returns:
            The (D, H, W) mask of the object.
        """
        labels = [1] * len(points) if labels is None else labels
        shape = tuple(size * 2 ** self.adapter.embed_stage for size in embedding[-1].shape[2:])
        interactions = build_interactions(shape, points, labels, prev_seg, device=self.device)[None]
        with self.autocast():
            logits = self.adapter(embedding, interactions)
        return logits[0].argmax(0).bool()
