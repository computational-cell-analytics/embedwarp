import copy

import torch
import torch.nn as nn

from ..model.registry import get_checkpoint
from .network import NUM_INTERACTION_CHANNELS


def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.InstanceNorm3d(out_channels, affine=True),
        nn.LeakyReLU(inplace=True),
    )


class PromptAdapter(nn.Module):
    """Encodes the prompts and fuses them into the embedding of nnInteractive.

    A prompt pyramid encodes the interaction channels at the resolutions of the encoder levels 0 to the embedding.
    Its coarsest level is fused into the embedding. The finer levels replace the image skips the decoder reads
    below the embedding; at image_levels the image features of that level are added.

    Args:
        level_channels: The channels of the encoder levels 0 to the embedding.
        hidden_channels: The channels of the fusion block.
        image_levels: The levels whose image features the adapter reads next to the embedding.
    """
    def __init__(self, level_channels=(32, 64, 128), hidden_channels=None, image_levels=()):
        super().__init__()
        self.level_channels = tuple(level_channels)
        self.image_levels = tuple(image_levels)
        hidden_channels = hidden_channels or self.level_channels[-1]
        in_channels = [NUM_INTERACTION_CHANNELS, *self.level_channels[:-1]]
        self.prompt_encoder = nn.ModuleList([
            conv_block(c_in, c_out, stride=1 if i == 0 else 2)
            for i, (c_in, c_out) in enumerate(zip(in_channels, self.level_channels))
        ])
        embed_channels = self.level_channels[-1]
        self.fuse = nn.Sequential(
            conv_block(2 * embed_channels, hidden_channels), conv_block(hidden_channels, hidden_channels),
            nn.Conv3d(hidden_channels, embed_channels, 3, padding=1),
        )
        self.skips = nn.ModuleList([nn.Conv3d(c, c, 1) for c in self.level_channels[:-1]])
        self.image_skips = nn.ModuleDict()
        for level in self.image_levels:
            channels = self.level_channels[level]
            self.image_skips[str(level)] = nn.Sequential(
                conv_block(channels, channels), nn.Conv3d(channels, channels, 3, padding=1)
            )

    def forward(self, embedding, interactions, image_features=()):
        x = interactions.to(embedding.dtype)
        pyramid = []
        for block in self.prompt_encoder:
            x = block(x)
            pyramid.append(x)
        fused = embedding + self.fuse(torch.cat([embedding, pyramid[-1]], dim=1))
        skips = [skip(level) for skip, level in zip(self.skips, pyramid[:-1])]
        for level, features in zip(self.image_levels, image_features):
            skips[level] = skips[level] + self.image_skips[str(level)](features.to(embedding.dtype))
        return skips + [fused]


class PromptableNNInteractive(nn.Module):
    """nnInteractive with a prompt-free embedding: decodes an embedding and prompts, without the image.

    nnInteractive itself reads the prompts at its input, so none of its features is free of them. Here the
    embedding is the encoder level `embed_stage` of the image without prompts, the adapter fuses the prompts into
    it, and the deeper encoder stages and the decoder of nnInteractive segment.

    Args:
        network: The pretrained network of nnInteractive.
        embed_stage: The encoder level of the embedding.
        adapter_kwargs: The arguments of `PromptAdapter`.
    """
    def __init__(self, network, embed_stage, adapter_kwargs):
        super().__init__()
        self.embed_stage = embed_stage
        channels = [stage.output_channels for stage in network.encoder.stages[:embed_stage + 1]]
        self.adapter = PromptAdapter(level_channels=channels, **adapter_kwargs)
        self.deep_stages = network.encoder.stages[embed_stage + 1:]
        # The decoder holds a reference to the encoder, which must not be copied with it.
        encoder, network.decoder.encoder = network.decoder.encoder, None
        self.decoder = copy.deepcopy(network.decoder)
        network.decoder.encoder = encoder

    @property
    def image_levels(self):
        return self.adapter.image_levels

    def forward(self, embedding, interactions):
        """The logits for the embedding levels (the image levels of the adapter, then the embedding) and prompts."""
        *image_features, embedding = embedding
        skips = self.adapter(embedding, interactions, image_features)
        x = skips[-1]
        for stage in self.deep_stages:
            x = stage(x)
            skips.append(x)
        return self.decoder(skips)


def load_adapter(network, checkpoint="nninteractive_adapter", device=None):
    """Loads the trained prompt adapter around the pretrained network of nnInteractive.

    Args:
        network: The pretrained network, see `load_nninteractive`.
        checkpoint: The name of the released adapter, or the path to an adapter checkpoint.
        device: The device for the adapter. By default the device of the network.

    Returns:
        The PromptableNNInteractive, in evaluation mode.
    """
    state = torch.load(get_checkpoint(checkpoint), map_location="cpu", weights_only=False)
    model = PromptableNNInteractive(network, state["embed_stage"], state["adapter_kwargs"])
    model.adapter.load_state_dict(state["adapter"])
    model.decoder.load_state_dict(state["decoder"])
    return model.to(device or next(network.parameters()).device).eval()
