"""
aurora_x/data/catalogue.py

Loads the raw items.json + interactions.json produced by generate_data.py,
builds train / val / test splits, and exposes a PyTorch Dataset for the
BPR training loop.
"""

import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import BertTokenizer

from aurora_x.config import DataConfig


def load_catalogue(raw_dir: str) -> Tuple[List[dict], List[dict]]:
    """Read items and interactions from disk, return them as plain lists."""
    with open(os.path.join(raw_dir, "items.json")) as f:
        items = json.load(f)
    with open(os.path.join(raw_dir, "interactions.json")) as f:
        interactions = json.load(f)
    return items, interactions


def split_interactions(
    interactions: List[dict],
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Chronological split — last val_frac+test_frac interactions go to eval."""
    data = sorted(interactions, key=lambda r: r["timestamp"])
    n = len(data)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    train = data[: n - n_val - n_test]
    val = data[n - n_val - n_test : n - n_test]
    test = data[n - n_test :]
    return train, val, test


def build_user_history(interactions: List[dict]) -> Dict[int, List[int]]:
    """Map each user_id to the list of item_ids they interacted with."""
    hist: Dict[int, List[int]] = defaultdict(list)
    for row in interactions:
        hist[row["user_id"]].append(row["item_id"])
    return dict(hist)


class _ImageTransform:
    """Minimal image pre-processing — resize + normalize, no albumentations dep."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, h: int = 224, w: int = 224):
        self.h = h
        self.w = w

    def __call__(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB").resize((self.w, self.h))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - self._MEAN) / self._STD
        return torch.from_numpy(arr).permute(2, 0, 1)


class BPRDataset(Dataset):
    """
    Yields (user_id, pos_item_idx, neg_item_idx) triples for BPR training.

    Each __getitem__ call samples n_negatives random negatives that the user
    has *not* interacted with, and returns one triple per positive.  The
    actual text / image tensors are loaded lazily so the Dataset stays light.
    """

    def __init__(
        self,
        interactions: List[dict],
        all_user_history: Dict[int, List[int]],
        items: List[dict],
        cfg: DataConfig,
        tokenizer: BertTokenizer,
        n_negatives: int = 4,
        seed: int = 42,
    ):
        self.interactions = interactions
        self.history = all_user_history
        self.items = items
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.n_neg = n_negatives
        self.n_items = len(items)
        self._img = _ImageTransform(cfg.img_h, cfg.img_w)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.interactions)

    def _encode_text(self, text: str) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            text,
            max_length=self.cfg.text_max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def _load_item(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        item = self.items[idx]
        txt = self._encode_text(item["description"])
        img = self._img(item["image_path"])
        return txt, img

    def __getitem__(self, idx: int):
        row = self.interactions[idx]
        uid = row["user_id"]
        pos = row["item_id"]

        seen = set(self.history.get(uid, []))
        neg_candidates = [i for i in range(self.n_items) if i not in seen]
        neg = self._rng.choice(neg_candidates)

        pos_txt, pos_img = self._load_item(pos)
        neg_txt, neg_img = self._load_item(neg)

        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "pos_item": torch.tensor(pos, dtype=torch.long),
            "neg_item": torch.tensor(neg, dtype=torch.long),
            "pos_txt": pos_txt,
            "pos_img": pos_img,
            "neg_txt": neg_txt,
            "neg_img": neg_img,
        }
