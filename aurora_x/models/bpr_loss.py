"""
aurora_x/models/bpr_loss.py

Bayesian Personalised Ranking loss.

Given user vector u, a positive item p and a negative item n the loss
encourages dot(u, p) > dot(u, n) by a margin.  Using a soft version via
log-sigmoid keeps gradients smooth throughout training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BPRLoss(nn.Module):
    """
    Soft BPR: L = -mean( log σ( dot(u,p) - dot(u,n) ) )

    Parameters
    ----------
    margin : float
        Shift applied to the score difference before the sigmoid.  A small
        positive margin (e.g. 1.0) adds a safety buffer.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        u_vec: torch.Tensor,
        pos_vec: torch.Tensor,
        neg_vec: torch.Tensor,
    ) -> torch.Tensor:
        pos_score = (u_vec * pos_vec).sum(dim=-1)
        neg_score = (u_vec * neg_vec).sum(dim=-1)
        loss = -F.logsigmoid(pos_score - neg_score - self.margin)
        return loss.mean()
