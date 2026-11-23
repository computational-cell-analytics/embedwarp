import os

import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter

from torch_em.trainer.logger_base import TorchEmLogger


def normalize01(tensor):
    tensor = tensor.detach().float().cpu()
    tensor = tensor - tensor.min()
    maximum = tensor.max()
    return tensor / maximum if maximum > 0 else tensor


def embeddings_to_rgb(embeddings):
    """The first three principal components of (C, H, W) embeddings as RGB, in one basis for all of them."""
    stacked = torch.cat([embedding.detach().float().cpu() for embedding in embeddings], dim=-1)
    flat = stacked.flatten(1).T
    _, _, components = torch.pca_lowrank(flat - flat.mean(dim=0), q=3)
    rgb = normalize01((flat @ components).T.reshape(3, *stacked.shape[1:]))
    width = embeddings[0].shape[-1]
    return [rgb[..., i * width:(i + 1) * width] for i in range(len(embeddings))]


class EmbedWarpLogger(TorchEmLogger):
    """Logs the loss and panels of the view, the target embedding and the predicted embedding to tensorboard.

    Volumes are shown at their central slice.
    """
    def __init__(self, trainer, save_root, **unused_kwargs):
        super().__init__(trainer, save_root)
        self.log_dir = os.path.join(save_root or ".", "logs", trainer.name)
        os.makedirs(self.log_dir, exist_ok=True)
        self.tb = SummaryWriter(self.log_dir)
        self.log_image_interval = trainer.log_image_interval

    def log_panel(self, step, tag, view, target, prediction):
        if view.ndim == 5:
            view, target, prediction = (x[:, :, x.shape[2] // 2] for x in (view, target, prediction))
        view = normalize01(view[0])
        tiles = [view.repeat(3, 1, 1) if view.size(0) == 1 else view, *embeddings_to_rgb([target[0], prediction[0]])]
        tiles = [F.interpolate(tile[None], size=(256, 256), mode="nearest")[0] for tile in tiles]
        self.tb.add_image(tag=f"{tag}/view_target_prediction", img_tensor=make_grid(tiles, padding=4), global_step=step)

    def log_train(self, step, loss, lr, view, target, prediction):
        self.tb.add_scalar("train/loss", loss, step)
        self.tb.add_scalar("train/learning_rate", lr, step)
        if step % self.log_image_interval == 0:
            self.log_panel(step, "train", view, target, prediction)

    def log_validation(self, step, metric, loss, view, target, prediction):
        self.tb.add_scalar("validation/loss", loss, step)
        self.log_panel(step, "validation", view, target, prediction)
