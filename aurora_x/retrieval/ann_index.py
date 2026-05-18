"""
aurora_x/retrieval/ann_index.py

Thin wrapper around a FAISS flat inner-product index.

All item embeddings are built once (either at the end of training or on
demand via the /reindex endpoint) and stored in-memory.  The index is also
serialised to disk so the Flask server can reload it without re-running the
model on the full catalogue.
"""

import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np
import torch

from aurora_x.config import FAISSConfig


class ItemIndex:
    """
    Wraps a FAISS IndexFlatIP with item_id bookkeeping.

    Parameters
    ----------
    cfg : FAISSConfig
    embed_dim : int
    """

    def __init__(self, cfg: FAISSConfig, embed_dim: int):
        self.cfg = cfg
        self.dim = embed_dim
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(embed_dim)
        self._item_ids: List[int] = []

    def build(self, item_ids: List[int], embeddings: np.ndarray):
        """
        Populate the index from a (N, D) float32 embedding matrix.

        Embeddings are L2-normalised before insertion so inner product
        equals cosine similarity.
        """
        assert embeddings.dtype == np.float32
        faiss.normalize_L2(embeddings)
        self._index.reset()
        self._index.add(embeddings)
        self._item_ids = list(item_ids)

    def query(self, vec: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Return the top_k closest items for a single query vector.

        Parameters
        ----------
        vec : np.ndarray
            Shape (D,) or (1, D), float32.
        top_k : int

        Returns
        -------
        list of (item_id, score) pairs sorted by descending score.
        """
        q = vec.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)
        scores, idxs = self._index.search(q, top_k)
        results = [
            (self._item_ids[i], float(scores[0][rank]))
            for rank, i in enumerate(idxs[0])
            if i != -1
        ]
        return results

    def save(self, path: str):
        """Persist index + id mapping to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self._index, path + ".faiss")
        with open(path + ".ids", "wb") as f:
            pickle.dump(self._item_ids, f)

    def load(self, path: str):
        """Reload a previously saved index."""
        self._index = faiss.read_index(path + ".faiss")
        with open(path + ".ids", "rb") as f:
            self._item_ids = pickle.load(f)

    @property
    def n_indexed(self) -> int:
        return self._index.ntotal


def build_item_embeddings(
    model,
    items: List[dict],
    tokenizer,
    cfg_data,
    device: str = "cpu",
    batch_size: int = 32,
) -> Tuple[List[int], np.ndarray]:
    """
    Run the Aurora-X item encoder over the full catalogue and return
    (item_ids, embeddings) where embeddings has shape (N, embed_dim).
    """
    from aurora_x.data.catalogue import _ImageTransform

    model.eval()
    img_tfm = _ImageTransform(cfg_data.img_h, cfg_data.img_w)

    all_ids, all_vecs = [], []

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]

            imgs = torch.stack([img_tfm(it["image_path"]) for it in batch_items])
            texts = tokenizer(
                [it["description"] for it in batch_items],
                max_length=cfg_data.text_max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            imgs = imgs.to(device)
            texts = {k: v.to(device) for k, v in texts.items()}

            vecs = model.encode_item(texts, imgs).cpu().numpy()
            all_ids.extend(it["item_id"] for it in batch_items)
            all_vecs.append(vecs)

    return all_ids, np.vstack(all_vecs).astype(np.float32)
