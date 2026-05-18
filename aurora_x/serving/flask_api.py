"""
aurora_x/serving/flask_api.py

Flask REST API for Aurora-X.

Endpoints
---------
GET  /health            liveness probe
POST /embed             encode a single item (text + image path) → 256-d vector
POST /recommend         user_id + optional query item → ranked item list
POST /reindex           rebuild the FAISS index from the current model weights

Run with:
    python -m aurora_x.serving.flask_api --ckpt checkpoints/epoch_020.pt
"""

import argparse
import base64
import os

import numpy as np
import torch
from flask import Flask, jsonify, request
from transformers import BertTokenizer

from aurora_x.config import get_config
from aurora_x.data.catalogue import _ImageTransform, load_catalogue
from aurora_x.models.embed_fuser import AuroraX
from aurora_x.retrieval.ann_index import ItemIndex, build_item_embeddings
from aurora_x.serving.storage import load_checkpoint, latest_checkpoint

app = Flask(__name__)

_state = {}


def _get_state(key):
    return _state[key]


@app.route("/health", methods=["GET"])
def health():
    """Returns 200 if the server is up and the index has been built."""
    idx: ItemIndex = _state.get("index")
    return jsonify({"status": "ok", "indexed_items": idx.n_indexed if idx else 0})


@app.route("/embed", methods=["POST"])
def embed():
    """
    Encode a single item.

    Request JSON
    ------------
    {
        "description": "Vintage headphones with noise cancellation.",
        "image_path": "data/raw/images/42.jpg"
    }

    Response JSON
    -------------
    { "embedding": [float, ...] }   (256 values)
    """
    body = request.get_json(force=True)
    desc = body.get("description", "")
    img_path = body.get("image_path", "")

    model: AuroraX = _state["model"]
    tokenizer: BertTokenizer = _state["tokenizer"]
    cfg = _state["cfg"]

    enc = tokenizer(
        desc,
        max_length=cfg.data.text_max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    img_tfm = _ImageTransform(cfg.data.img_h, cfg.data.img_w)
    img = img_tfm(img_path).unsqueeze(0)

    with torch.no_grad():
        vec = model.encode_item(enc, img).squeeze(0).cpu().numpy()

    return jsonify({"embedding": vec.tolist()})


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Return top-K items for a user.

    Request JSON
    ------------
    {
        "user_id": 7,
        "top_k": 10          (optional, default from config)
    }

    Response JSON
    -------------
    { "user_id": 7, "recommendations": [ {"item_id": int, "score": float}, ... ] }
    """
    body = request.get_json(force=True)
    uid = int(body["user_id"])
    top_k = int(body.get("top_k", _state["cfg"].server.top_k))

    model: AuroraX = _state["model"]
    idx: ItemIndex = _state["index"]
    cfg = _state["cfg"]

    if uid >= model.n_items:
        return jsonify({"error": f"user_id {uid} out of range"}), 400

    with torch.no_grad():
        u_vec = torch.nn.functional.normalize(
            model.user_emb(torch.tensor([uid])), dim=-1
        ).squeeze(0).cpu().numpy()

    hits = idx.query(u_vec, top_k=top_k)
    recs = [{"item_id": item_id, "score": score} for item_id, score in hits]
    return jsonify({"user_id": uid, "recommendations": recs})


@app.route("/reindex", methods=["POST"])
def reindex():
    """
    Rebuild the FAISS index from the current model weights.

    This is a blocking call — for large catalogues run it offline instead.
    """
    model: AuroraX = _state["model"]
    tokenizer = _state["tokenizer"]
    items = _state["items"]
    cfg = _state["cfg"]
    idx: ItemIndex = _state["index"]

    item_ids, embeddings = build_item_embeddings(
        model, items, tokenizer, cfg.data, device=cfg.train.device
    )
    idx.build(item_ids, embeddings)
    idx_path = os.path.join(cfg.train.checkpoint_dir, "item_index")
    idx.save(idx_path)

    return jsonify({"status": "ok", "indexed_items": idx.n_indexed})


def _load_server_state(ckpt_path: str | None, raw_dir: str):
    cfg = get_config()
    items, _ = load_catalogue(raw_dir)

    tokenizer = BertTokenizer.from_pretrained(cfg.model.text_encoder)
    model = AuroraX(cfg.model, n_users=cfg.data.n_users, n_items=cfg.data.n_items)

    if ckpt_path:
        load_checkpoint(model, ckpt_path, device=cfg.train.device)
    model.eval()

    idx = ItemIndex(cfg.faiss, cfg.model.embed_dim)
    idx_path = os.path.join(cfg.train.checkpoint_dir, "item_index")
    if os.path.exists(idx_path + ".faiss"):
        idx.load(idx_path)
    else:
        item_ids, embeddings = build_item_embeddings(
            model, items, tokenizer, cfg.data, device=cfg.train.device
        )
        idx.build(item_ids, embeddings)
        idx.save(idx_path)

    _state.update(
        {"model": model, "tokenizer": tokenizer, "items": items, "index": idx, "cfg": cfg}
    )


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--raw_dir", default="data/raw")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5000)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    ckpt = args.ckpt or latest_checkpoint("checkpoints")
    _load_server_state(ckpt, args.raw_dir)
    app.run(host=args.host, port=args.port)
