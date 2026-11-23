import torch


def get_device(device=None):
    """The given device, else CUDA, MPS or the CPU, whichever is available first."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
