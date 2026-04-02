import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Focal loss is sensitive to reduced-precision under autocast.
        # Run the loss in float32 even if the forward path uses AMP.
        inputs = inputs.float()
        targets = targets.float()

        eps = 1e-7
        inputs = torch.clamp(inputs, eps, 1. - eps)

        p_t = torch.where(targets == 1, inputs, 1 - inputs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        loss = -1 * alpha_t * torch.pow(1 - p_t, self.gamma) * torch.log(p_t)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
