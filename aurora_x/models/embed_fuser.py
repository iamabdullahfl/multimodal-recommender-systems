"""
aurora_x/models/embed_fuser.py

The core Aurora-X model.  BERT-base encodes item text; ResNet-50 encodes the
item image.  Both branch outputs are concatenated and fed through a small MLP
that projects down to the shared 256-dim embedding space.

User embeddings are learned lookup vectors of the same dimension — simple and
it works well enough at this scale.

Architecture summary
---------------------
text  → BERT-base [CLS] → 768-d
image → ResNet-50 avgpool → 2048-d
concat → [3072-d] → Linear(512) → ReLU → Dropout → Linear(256) → L2-norm
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import BertModel

from aurora_x.config import ModelConfig


class TextBranch(nn.Module):
    """Wraps BERT-base and returns the [CLS] token embedding."""

    def __init__(self, model_name: str, freeze: bool):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return out.last_hidden_state[:, 0, :]


class VisionBranch(nn.Module):
    """ResNet-50 with the final FC stripped — returns 2048-d pooled features."""

    def __init__(self, freeze: bool):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.feat = nn.Sequential(*list(backbone.children())[:-1])
        if freeze:
            for p in self.feat.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.feat(x).flatten(1)


class FusionMLP(nn.Module):
    """Concat → 512 → ReLU → Dropout → 256 → L2-norm."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class AuroraX(nn.Module):
    """
    Full Aurora-X multimodal recommender.

    Parameters
    ----------
    cfg : ModelConfig
    n_users : int
        Number of users in the dataset; sets the user embedding table size.
    n_items : int
        Number of items; used only to validate index inputs.
    """

    _TEXT_DIM = 768
    _VIS_DIM = 2048

    def __init__(self, cfg: ModelConfig, n_users: int, n_items: int):
        super().__init__()
        self.cfg = cfg
        self.n_items = n_items

        self.text_enc = TextBranch(cfg.text_encoder, cfg.freeze_text)
        self.vis_enc = VisionBranch(cfg.freeze_vision)
        self.fuser = FusionMLP(
            in_dim=self._TEXT_DIM + self._VIS_DIM,
            hidden=cfg.fusion_hidden,
            out_dim=cfg.embed_dim,
            dropout=cfg.dropout,
        )
        self.user_emb = nn.Embedding(n_users, cfg.embed_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)

    def encode_item(self, txt: dict, img: torch.Tensor) -> torch.Tensor:
        """Return a 256-dim L2-normalised item embedding."""
        t_feat = self.text_enc(
            txt["input_ids"], txt["attention_mask"], txt.get("token_type_ids")
        )
        v_feat = self.vis_enc(img)
        return self.fuser(torch.cat([t_feat, v_feat], dim=-1))

    def forward(self, batch: dict):
        """
        Compute BPR scores for a training batch.

        Returns
        -------
        user_vec, pos_vec, neg_vec : torch.Tensor
            All have shape (B, embed_dim).
        """
        u_vec = F.normalize(self.user_emb(batch["user_id"]), dim=-1)

        pos_vec = self.encode_item(batch["pos_txt"], batch["pos_img"])
        neg_vec = self.encode_item(batch["neg_txt"], batch["neg_img"])

        return u_vec, pos_vec, neg_vec
