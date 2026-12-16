# Aurora-X

Aurora-X is a multimodal recommendation experiment. It encodes item text with BERT-base and images with ResNet-50, projects the features into a shared 256-dimensional representation, and uses FAISS for nearest-neighbour retrieval. The training pipeline uses Bayesian Personalized Ranking (BPR) with a synthetic catalogue.

![Aurora-X pipeline](docs/aurora-x-pipeline.svg)

## Project layout

```text
.
├── aurora_x/
│   ├── config.py
│   ├── data/
│   ├── models/
│   ├── retrieval/
│   └── serving/
├── scripts/
├── train.py
├── evaluate.py
├── app.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python scripts/generate_data.py --out_dir data/raw
python train.py --raw_dir data/raw --epochs 20 --device cpu
python evaluate.py --raw_dir data/raw
```

Run the API or demo after training:

```bash
python -m aurora_x.serving.flask_api --raw_dir data/raw
python app.py --raw_dir data/raw
```

## Model pipeline

- Text description → BERT-base representation.
- Item image → ResNet-50 pooled representation.
- Feature fusion → projection to a normalized 256-dimensional item vector.
- User embedding → BPR ranking objective against positive and sampled negative items.
- FAISS → approximate nearest-neighbour retrieval over item vectors.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| POST | `/embed` | Create an item embedding |
| POST | `/recommend` | Retrieve recommendations for a user |
| POST | `/reindex` | Rebuild the FAISS index |

## Example metrics

The existing README records an example synthetic-data run:

| Metric | Example value |
|---|---:|
| Precision@10 | ~0.05 |
| Recall@10 | ~0.12 |
| NDCG@10 | ~0.09 |

These values are not evidence of production recommendation quality. Synthetic interactions are useful for exercising the pipeline, but meaningful evaluation requires a documented real dataset, a leakage-safe split, baselines, and repeated runs.

## Reproducibility notes

The synthetic catalogue contains 1,000 items and 200 users. Record dataset generation settings, random seeds, model checkpoints, and evaluation configuration with each experiment. Do not compare results across runs unless the data split and evaluation protocol are held constant.
