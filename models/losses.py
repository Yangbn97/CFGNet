import torch
import torch.nn.functional as F
from torch import nn


class FocalLossWithOHEM(nn.Module):
    """Focal loss with online hard example mining for infrared small targets."""
    def __init__(self, alpha=0.5, gamma=2.0, ohem_ratio=0.3, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ohem_ratio = ohem_ratio
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):

        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')

        probs = torch.sigmoid(logits)

        p_t = probs * targets + (1 - probs) * (1 - targets)

        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal_weight = alpha_t * torch.pow((1 - p_t + self.eps), self.gamma)
        focal_loss_map = focal_weight * bce_loss

        focal_loss_flat = focal_loss_map.view(-1)
        num_pixels = focal_loss_flat.size(0)

        top_k = max(1, int(num_pixels * self.ohem_ratio))

        hard_loss, _ = torch.topk(focal_loss_flat, top_k)

        return hard_loss.mean()
