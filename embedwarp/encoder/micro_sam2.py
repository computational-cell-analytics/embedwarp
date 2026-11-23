import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Encoder

# The pixel statistics of SAM for intensities in [0, 255].
PIXEL_MEAN = (123.675, 116.28, 103.53)
PIXEL_STD = (58.395, 57.12, 57.375)


class SAM2ImageEmbedding(nn.Module):
    """The image embedding of a SAM2 model, as its image predictor stores it."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        levels = self.model.forward_image(x)["backbone_fpn"][-self.model.num_feature_levels:]
        features = levels[-1]
        if self.model.directly_add_no_mem_embed:
            features = features + self.model.no_mem_embed.view(1, -1, 1, 1)
        return features


class MicroSAM2Encoder(Encoder):
    """The image encoder of micro-sam2 (uSAM2), the example of an encoder for EmbedWarp.

    It maps a 1024 x 1024 image to a 64 x 64 embedding with 256 channels. Wrap it in
    `embedwarp.encoder.SliceEncoder` to encode volumes slice by slice.

    Args:
        model_type: The name of the micro-sam2 model.
        device: The device for the encoder.
        checkpoint_path: The optional path to custom weights of the model.
        compile_encoder: Whether to compile the encoder. Training spends most of its time in the encoder.
    """
    embed_dim = 256

    def __init__(self, model_type="hvit_s_cells", device=None, checkpoint_path=None, compile_encoder=False):
        from micro_sam.v2.util import get_sam2_model

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = get_sam2_model(model_type=model_type, device=self.device, checkpoint_path=checkpoint_path)
        self.image_size = model.image_size
        self.network = SAM2ImageEmbedding(model).to(self.device).eval()
        for param in self.network.parameters():
            param.requires_grad = False
        if compile_encoder:
            self.network = torch.compile(self.network)

    def preprocess(self, images):
        """Normalizes (B, 1 or 3, H, W) images in [0, 255] and pads them to the resolution of the model."""
        if images.size(1) == 1:
            images = images.repeat(1, 3, 1, 1)
        mean = torch.tensor(PIXEL_MEAN, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        std = torch.tensor(PIXEL_STD, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        images = (images - mean) / std
        pad_h = self.image_size - images.shape[-2]
        pad_w = self.image_size - images.shape[-1]
        return F.pad(images, (0, pad_w, 0, pad_h))

    @torch.no_grad()
    def encode(self, inputs):
        return self.network(self.preprocess(inputs))
