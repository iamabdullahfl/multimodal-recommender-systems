# Aurora-X

A multimodal recommender that fuses BERT-base text embeddings and ResNet-50 image
embeddings into a shared 256-dim space, then uses FAISS for fast nearest-neighbour
retrieval.  Trained end-to-end with Bayesian Personalised Ranking on a synthetic
catalogue of 1,000 items and 200 users.

---

## Project layout

```
aurora-x/
├── aurora_x/
│   ├── config.py            dataclasses for every config group
│   ├── data/
│   │   └── catalogue.py     dataset loading, splits, BPRDataset
│   ├── models/
│   │   ├── embed_fuser.py   BERT + ResNet-50 + FusionMLP → AuroraX
│   │   └── bpr_loss.py      soft BPR loss
│   ├── retrieval/
│   │   ├── ann_index.py     FAISS ItemIndex + embedding builder
│   │   └── ranking_metrics.py  Precision/Recall/NDCG @K
│   └── serving/
│       ├── flask_api.py     REST API (/health /embed /recommend /reindex)
│       └── storage.py       checkpoint save/load abstraction
├── scripts/
│   └── generate_data.py     one-off synthetic data generation
├── train.py                 training loop
├── evaluate.py              test-split evaluation
├── app.py                   Gradio demo (HF Spaces ready)
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. generate synthetic catalogue
python scripts/generate_data.py --out_dir data/raw

# 2. train
python train.py --raw_dir data/raw --epochs 20 --device cpu

# 3. evaluate on test split
python evaluate.py --raw_dir data/raw

# 4a. REST API
python -m aurora_x.serving.flask_api --raw_dir data/raw

# 4b. Gradio demo
python app.py --raw_dir data/raw
```

---

## Architecture

```
text description  →  BERT-base [CLS]  →  768-d
item image        →  ResNet-50 pool   →  2048-d
                                           ↓
                         concat [3072-d] → Linear(512) → ReLU → Dropout → Linear(256) → L2-norm
                                                                                              ↓
user id           →  Embedding table  →  256-d  ──────────────── dot product ────────── item score
```

Training minimises soft BPR loss:

```
L = -mean( log σ( dot(u,p) - dot(u,n) - margin ) )
```

where `p` is a positive item and `n` is sampled uniformly from items the user
has not interacted with.

---

## REST API

| Method | Endpoint     | Body / Params                                  |
|--------|--------------|------------------------------------------------|
| GET    | `/health`    | —                                              |
| POST   | `/embed`     | `{"description": "…", "image_path": "…"}`     |
| POST   | `/recommend` | `{"user_id": int, "top_k": int}`               |
| POST   | `/reindex`   | —  (rebuilds FAISS index from current weights) |

---

## Config

All hyperparameters live in `aurora_x/config.py` as plain Python dataclasses.
Change values there or override them via the CLI flags exposed by `train.py`.

---

## Metrics (example run on synthetic data)

| Metric        | Val   |
|---------------|-------|
| Precision@10  | ~0.05 |
| Recall@10     | ~0.12 |
| NDCG@10       | ~0.09 |

Numbers are expected to be low on random synthetic data — the point is that
the pipeline runs end-to-end and the retrieval layer is wired up correctly.
