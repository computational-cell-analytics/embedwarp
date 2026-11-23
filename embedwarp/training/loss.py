import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedEmbeddingLoss(nn.Module):
    """The mean squared error between two embeddings over the region where the prediction is defined.

    Args:
        cosine_weight: The weight of an additional cosine distance term over the same region.
    """
    def __init__(self, cosine_weight=0.0):
        super().__init__()
        self.cosine_weight = cosine_weight
        self.init_kwargs = {"cosine_weight": cosine_weight}

    def forward(self, prediction, target, valid_mask):
        num_valid = valid_mask.sum() * prediction.size(1)
        if num_valid == 0:
            return torch.tensor(0.0, device=prediction.device, requires_grad=True)
        loss = (F.mse_loss(prediction, target, reduction="none") * valid_mask).sum() / num_valid
        if self.cosine_weight == 0.0:
            return loss
        cosine = F.cosine_similarity(prediction, target, dim=1)
        mask = valid_mask[:, 0]
        return loss + self.cosine_weight * (1.0 - (cosine * mask).sum() / mask.sum())
