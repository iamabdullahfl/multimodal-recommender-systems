"""
train.py

End-to-end training script for Aurora-X.

    python train.py [--raw_dir data/raw] [--epochs 20] [--device cpu]

Expects generate_data.py to have been run first.  Saves a checkpoint every
eval_every epochs and prints Precision@10, Recall@10, NDCG@10 on the val
split.  After training finishes, the FAISS index is built from the best
checkpoint and saved alongside it.
"""

import argparse
import os
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from aurora_x.config import get_config
from aurora_x.data.catalogue import (
    BPRDataset,
    build_user_history,
    load_catalogue,
    split_interactions,
)
from aurora_x.models.bpr_loss import BPRLoss
from aurora_x.models.embed_fuser import AuroraX
from aurora_x.retrieval.ann_index import ItemIndex, build_item_embeddings
from aurora_x.retrieval.ranking_metrics import evaluate
from aurora_x.serving.storage import save_checkpoint


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="data/raw")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    return p.parse_args()


def _collate(batch):
    """Stack batch items — text dicts need special handling."""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if isinstance(batch[0][k], dict):
            out[k] = {sk: torch.stack([b[k][sk] for b in batch]) for sk in batch[0][k]}
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def _build_ground_truth(interactions):
    gt = defaultdict(set)
    for row in interactions:
        gt[row["user_id"]].add(row["item_id"])
    return dict(gt)


def _run_eval(model, items, tokenizer, interactions, cfg, device):
    item_ids, embeddings = build_item_embeddings(
        model, items, tokenizer, cfg.data, device=device
    )
    idx = ItemIndex(cfg.faiss, cfg.model.embed_dim)
    idx.build(item_ids, embeddings)

    gt = _build_ground_truth(interactions)
    recommended = {}
    for uid in gt:
        with torch.no_grad():
            import torch.nn.functional as F
            u_vec = F.normalize(
                model.user_emb(torch.tensor([uid]).to(device)), dim=-1
            ).squeeze(0).cpu().numpy()
        hits = idx.query(u_vec, top_k=10)
        recommended[uid] = [h[0] for h in hits]

    return evaluate(recommended, gt, k=10)


def main():
    args = _parse_args()
    cfg = get_config()

    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.device:
        cfg.train.device = args.device

    device = cfg.train.device
    items, interactions = load_catalogue(args.raw_dir)
    train_ints, val_ints, _ = split_interactions(
        interactions, cfg.data.val_frac, cfg.data.test_frac, cfg.data.seed
    )
    all_history = build_user_history(interactions)

    tokenizer = BertTokenizer.from_pretrained(cfg.model.text_encoder)

    train_ds = BPRDataset(
        train_ints, all_history, items, cfg.data, tokenizer,
        n_negatives=cfg.train.n_negatives, seed=cfg.data.seed,
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=0, collate_fn=_collate,
    )

    model = AuroraX(cfg.model, n_users=cfg.data.n_users, n_items=cfg.data.n_items)
    model = model.to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.train.lr
    )
    criterion = BPRLoss(margin=cfg.train.bpr_margin)

    best_ndcg = -1.0
    best_ckpt = None

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor)
                    else {sk: sv.to(device) for sk, sv in v.items()})
                for k, v in batch.items()
            }
            optimizer.zero_grad()
            u_vec, pos_vec, neg_vec = model(batch)
            loss = criterion(u_vec, pos_vec, neg_vec)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"epoch {epoch:03d}  loss={avg_loss:.4f}", end="")

        if epoch % cfg.train.eval_every == 0:
            model.eval()
            metrics = _run_eval(model, items, tokenizer, val_ints, cfg, device)
            ndcg = metrics[f"NDCG@10"]
            print(
                f"  P@10={metrics['Precision@10']:.4f}"
                f"  R@10={metrics['Recall@10']:.4f}"
                f"  NDCG@10={ndcg:.4f}",
                end="",
            )
            ckpt_path = save_checkpoint(
                model, optimizer, epoch, metrics, cfg.train.checkpoint_dir
            )
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_ckpt = ckpt_path

        print()

    print(f"\ntraining done.  best NDCG@10={best_ndcg:.4f}  ckpt={best_ckpt}")

    print("building FAISS index from best checkpoint …")
    from aurora_x.serving.storage import load_checkpoint as _load_ckpt
    if best_ckpt:
        _load_ckpt(model, best_ckpt, device=device)
    model.eval()
    item_ids, embeddings = build_item_embeddings(
        model, items, tokenizer, cfg.data, device=device
    )
    final_idx = ItemIndex(cfg.faiss, cfg.model.embed_dim)
    final_idx.build(item_ids, embeddings)
    idx_out = os.path.join(cfg.train.checkpoint_dir, "item_index")
    final_idx.save(idx_out)
    print(f"index saved → {idx_out}.faiss  ({final_idx.n_indexed} items)")


if __name__ == "__main__":
    main()
