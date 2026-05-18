"""
app.py

Gradio demo for Aurora-X — HuggingFace Spaces compatible.

    python app.py [--ckpt checkpoints/epoch_020.pt] [--raw_dir data/raw]

The demo exposes two tabs:
    1. Recommend — enter a user ID, get a ranked item list with descriptions.
    2. Embed Item — paste a description + image path, see the 256-d embedding.
"""

import argparse
import os

import gradio as gr
import torch
import torch.nn.functional as F
from transformers import BertTokenizer

from aurora_x.config import get_config
from aurora_x.data.catalogue import _ImageTransform, load_catalogue
from aurora_x.models.embed_fuser import AuroraX
from aurora_x.retrieval.ann_index import ItemIndex, build_item_embeddings
from aurora_x.serving.storage import latest_checkpoint, load_checkpoint

_state = {}


def _setup(ckpt_path, raw_dir):
    cfg = get_config()
    items, _ = load_catalogue(raw_dir)
    tokenizer = BertTokenizer.from_pretrained(cfg.model.text_encoder)
    model = AuroraX(cfg.model, n_users=cfg.data.n_users, n_items=cfg.data.n_items)

    if ckpt_path and os.path.exists(ckpt_path):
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

    _state.update(
        {"model": model, "tokenizer": tokenizer, "items": items, "index": idx, "cfg": cfg}
    )


def _recommend(user_id: int, top_k: int):
    model: AuroraX = _state["model"]
    idx: ItemIndex = _state["index"]
    items = _state["items"]
    cfg = _state["cfg"]

    uid = int(user_id)
    if uid < 0 or uid >= cfg.data.n_users:
        return f"user_id must be between 0 and {cfg.data.n_users - 1}"

    with torch.no_grad():
        u_vec = F.normalize(
            model.user_emb(torch.tensor([uid])), dim=-1
        ).squeeze(0).cpu().numpy()

    hits = idx.query(u_vec, top_k=int(top_k))
    lines = []
    for rank, (item_id, score) in enumerate(hits, 1):
        desc = items[item_id]["description"]
        lines.append(f"{rank}. [item {item_id}] {desc}  (score: {score:.4f})")
    return "\n".join(lines)


def _embed_item(description: str, image_path: str):
    model: AuroraX = _state["model"]
    tokenizer = _state["tokenizer"]
    cfg = _state["cfg"]

    if not os.path.exists(image_path):
        return f"image not found: {image_path}"

    enc = tokenizer(
        description,
        max_length=cfg.data.text_max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    img = _ImageTransform(cfg.data.img_h, cfg.data.img_w)(image_path).unsqueeze(0)
    with torch.no_grad():
        vec = model.encode_item(enc, img).squeeze(0).cpu().numpy()

    preview = ", ".join(f"{v:.4f}" for v in vec[:8])
    return f"embedding (first 8 of {len(vec)} dims): [{preview}, …]"


def build_demo():
    with gr.Blocks(title="Aurora-X") as demo:
        gr.Markdown("## Aurora-X — Multimodal Recommender")

        with gr.Tab("Recommend"):
            uid_in = gr.Number(label="User ID", value=0, precision=0)
            topk_in = gr.Slider(1, 20, value=10, step=1, label="Top-K")
            rec_btn = gr.Button("Get Recommendations")
            rec_out = gr.Textbox(label="Results", lines=12)
            rec_btn.click(_recommend, inputs=[uid_in, topk_in], outputs=rec_out)

        with gr.Tab("Embed Item"):
            desc_in = gr.Textbox(label="Description", placeholder="Vintage headphones …")
            img_in = gr.Textbox(label="Image path", placeholder="data/raw/images/0.jpg")
            emb_btn = gr.Button("Encode")
            emb_out = gr.Textbox(label="Embedding preview")
            emb_btn.click(_embed_item, inputs=[desc_in, img_in], outputs=emb_out)

    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--raw_dir", default="data/raw")
    args = p.parse_args()

    ckpt = args.ckpt or latest_checkpoint("checkpoints")
    _setup(ckpt, args.raw_dir)
    build_demo().launch()
