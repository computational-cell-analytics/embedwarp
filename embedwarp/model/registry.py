"""The released weights: each is downloaded once from the GitHub release and kept in a cache."""

import os

import pooch

RELEASE_URL = "https://github.com/computational-cell-analytics/embedwarp/releases/download/model-weights"
# The SHA-256 hash of every released file, <name>.pt.
MODELS = {
    "embedwarp_lm_2d": "35da2c6275c8b3bad60a5c16d87f326a2cf9511f47afe85cbcd2898b5885d1d9",
    "embedwarp_lm_3d": "887e60be94dba9e02f8d14b73ddc86c94f659c7ad2580b5ed93b37f3fe4db633",
    "embedwarp_em_3d": "7c19eafba1c2619ad92ef8ed37bdc4d404579acb42b539be9479d54dfae3c22c",
    "embedwarp_medical_imaging": "c17f1aa7a6fa6692377b60c17be019550d072d505d8147056f3d62f6e38974f2",
    "nninteractive_adapter": "25c134f0163ed78e2dcd444a178aa281d4edd0d460d0a2aa33b06f33471cddd1",
}


def get_cache_directory():
    """The folder the released weights are downloaded to. Set EMBEDWARP_CACHEDIR to choose another one."""
    return os.path.expanduser(os.environ.get("EMBEDWARP_CACHEDIR") or pooch.os_cache("embedwarp"))


def get_checkpoint(checkpoint):
    """The path to a checkpoint, downloading it when it is the name of released weights.

    Args:
        checkpoint: The path to a checkpoint, or the name of released weights, see `MODELS`.

    Returns:
        The path to the checkpoint.
    """
    checkpoint = os.fspath(checkpoint)
    if os.path.exists(checkpoint):
        return checkpoint
    if checkpoint not in MODELS:
        raise ValueError(f"{checkpoint!r} is neither a file nor the name of released weights: {sorted(MODELS)}.")
    file_name = f"{checkpoint}.pt"
    return pooch.retrieve(
        url=f"{RELEASE_URL}/{file_name}", known_hash=f"sha256:{MODELS[checkpoint]}", fname=file_name,
        path=os.path.join(get_cache_directory(), "models"), progressbar=True,
    )
