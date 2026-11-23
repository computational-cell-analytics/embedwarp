import torch
import torch.nn.functional as F


class Encoder:
    """The frozen encoder whose embeddings EmbedWarp warps.

    EmbedWarp is trained for one encoder: it learns to predict what that encoder returns for a transformed input.
    To train it for a new encoder, subclass this and implement `encode`, see `embedwarp.encoder.MicroSAM2Encoder`.

    The inputs hold intensities in [0, 255], with the shape (B, C, H, W) for an image encoder and
    (B, C, D, H, W) for an encoder of volumes. The embeddings have the shape (B, embed_dim, ...).
    """
    embed_dim = None

    def encode(self, inputs):
        raise NotImplementedError

    def __call__(self, inputs):
        return self.encode(inputs)

    def encode_uniform(self, values, shape):
        """The embeddings of empty inputs of the given spatial shape that are filled with the (B,) values.

        EmbedWarp fills the region the original view does not cover with this background embedding.
        """
        inputs = values.float().view(-1, 1, *([1] * len(shape))).expand(-1, 1, *shape)
        return self.encode(inputs)


class SliceEncoder(Encoder):
    """Encodes a volume slice by slice with an image encoder: (B, 1, D, H, W) -> (B, embed_dim, D, h, w).

    Args:
        encoder: The image encoder.
        target_size: The side length the slices are resized to. They have to be square.
        slice_batch_size: The number of slices per encoder pass.
    """
    def __init__(self, encoder, target_size=1024, slice_batch_size=16):
        self.encoder = encoder
        self.embed_dim = encoder.embed_dim
        self.target_size = target_size
        self.slice_batch_size = slice_batch_size

    def encode(self, inputs):
        batch_size, _, depth, height, width = inputs.shape
        if height != width:
            raise ValueError(f"Expected square slices, got {(height, width)}; the resize would distort them.")
        slices = inputs.reshape(batch_size * depth, 1, height, width)
        size = (self.target_size, self.target_size)
        slices = F.interpolate(slices, size=size, mode="bilinear", align_corners=False)
        embedding = torch.cat([self.encoder(chunk) for chunk in slices.split(self.slice_batch_size)])
        return embedding.reshape(batch_size, depth, *embedding.shape[1:]).permute(0, 2, 1, 3, 4)

    def encode_uniform(self, values, shape):
        # Every slice of an empty volume has the same embedding, so one slice broadcasts over the depth.
        return self.encoder.encode_uniform(values, (self.target_size, self.target_size)).unsqueeze(2)
