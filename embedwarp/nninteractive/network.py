import torch

# The window nnInteractive segments, and the encoder level whose features are the embedding.
PATCH_SIZE = (192, 192, 192)
EMBED_STAGE = 2
NUM_INTERACTION_CHANNELS = 7


def autocast_dtype(device):
    """bfloat16 where the GPU computes it natively (Ampere and newer), float16 otherwise."""
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_nninteractive(model_dir, device=None):
    """Loads the pretrained network of nnInteractive, frozen and in evaluation mode.

    Args:
        model_dir: The folder of the pretrained nnInteractive model, e.g. nnInteractive_v1.0.
        device: The device for the network.

    Returns:
        The network.
    """
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    session = nnInteractiveInferenceSession(device=device, use_torch_compile=False, verbose=False, do_autozoom=True)
    session.initialize_from_trained_model_folder(model_dir)
    network = session.network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return network


def encode_levels(network, image, stop=EMBED_STAGE):
    """The encoder levels 0 to stop of a normalized (B, 1, D, H, W) image without prompts."""
    interactions = image.new_zeros((image.size(0), NUM_INTERACTION_CHANNELS, *image.shape[2:]))
    x = network.encoder.stem(torch.cat([image, interactions], dim=1))
    levels = []
    for stage in network.encoder.stages[:stop + 1]:
        x = stage(x)
        levels.append(x)
    return levels
