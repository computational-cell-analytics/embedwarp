import torch

from .embedwarp import EmbedWarp2d, EmbedWarp3d

MODEL_CLASSES = {"EmbedWarp2d": EmbedWarp2d, "EmbedWarp3d": EmbedWarp3d}
COMPILED_PREFIX = "_orig_mod."


def strip_compiled_prefix(state):
    """Drops the prefix torch.compile adds to the parameter names of a compiled model."""
    return {key.removeprefix(COMPILED_PREFIX): value for key, value in state.items()}


def load_embedwarp(checkpoint_path, device=None):
    """Loads a trained EmbedWarp model, a released one or one from `embedwarp.training`.

    The checkpoint stores the class and the architecture of the model, so nothing else is needed.

    Args:
        checkpoint_path: The path to the checkpoint.
        device: The device for the model.

    Returns:
        The model, in evaluation mode.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    init = checkpoint["init"]
    model_cls = MODEL_CLASSES[init["model_class"].rsplit(".", 1)[-1]]
    model = model_cls(**init["model_kwargs"])
    model.load_state_dict(strip_compiled_prefix(checkpoint["model_state"]))
    return model.to(device).eval()


def export_embedwarp(checkpoint_path, export_path):
    """Writes the model of a training checkpoint to a small checkpoint without the training state."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    init = checkpoint["init"]
    export = {
        "init": {"model_class": init["model_class"].rsplit(".", 1)[-1], "model_kwargs": init["model_kwargs"]},
        "model_state": strip_compiled_prefix(checkpoint["model_state"]),
    }
    torch.save(export, export_path)
