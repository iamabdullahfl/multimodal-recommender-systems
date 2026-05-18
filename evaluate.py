"""
evaluate.py

Run Precision@10, Recall@10, and NDCG@10 on the held-out test split.

    python evaluate.py --ckpt checkpoints/epoch_020.pt [--raw_dir data/raw]
"""

import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import BertTokenizer

from aurora_x.config import get_config
from aurora_x.data.catalogue import load_catalogue, split_interactions
from aurora_x.models.embed_fuser import AuroraX
from aurora_x.retrieval.ann_index import ItemIndex, build_item_embeddings
from aurora_x.retrieval.ranking_metrics import evaluate
from aurora_x.serving.storage import load_checkpoint, latest_checkpoint


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--raw_dir", default="data/raw")
    p.add_argument("--k", type=int, default=10)
    return p.parse_args()


def main():
    args = _parse_args()
    cfg = get_config()
    device = cfg.train.device

    items, interactions = load_catalogue(args.raw_dir)
    _, _, test_ints = split_interactions(
        interactions, cfg.data.val_frac, cfg.data.test_frac, cfg.data.seed
    )

    tokenizer = BertTokenizer.from_pretrained(cfg.model.text_encoder)
    model = AuroraX(cfg.model, n_users=cfg.data.n_users, n_items=cfg.data.n_items)

    ckpt_path = args.ckpt or latest_checkpoint(cfg.train.checkpoint_dir)
    if ckpt_path is None:
        raise FileNotFoundError("no checkpoint found — run train.py first")

    metrics_from_ckpt = load_checkpoint(model, ckpt_path, device=device)
    model.eval()
    print(f"loaded  {ckpt_path}")
    if metrics_from_ckpt:
        print(f"saved val metrics: {metrics_from_ckpt}")

    item_ids, embeddings = build_item_embeddings(
        model, items, tokenizer, cfg.data, device=device
    )
    idx = ItemIndex(cfg.faiss, cfg.model.embed_dim)
    idx.build(item_ids, embeddings)

    gt = defaultdict(set)
    for row in test_ints:
        gt[row["user_id"]].add(row["item_id"])

    recommended = {}
    for uid in gt:
        with torch.no_grad():
            u_vec = F.normalize(
                model.user_emb(torch.tensor([uid]).to(device)), dim=-1
            ).squeeze(0).cpu().numpy()
        hits = idx.query(u_vec, top_k=args.k)
        recommended[uid] = [h[0] for h in hits]

    results = evaluate(recommended, dict(gt), k=args.k)
    print("\ntest set results")
    for metric, val in results.items():
        print(f"  {metric}: {val:.4f}")


if __name__ == "__main__":
    main()
