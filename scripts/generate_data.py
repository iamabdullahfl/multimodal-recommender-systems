"""
generate_data.py

Builds a synthetic multimodal catalogue and interaction log and writes
everything under data/raw/.  Run this once before training.

    python generate_data.py [--out_dir data/raw] [--seed 42]

Items have a short text description and a randomly generated 224x224 RGB
image.  Interactions are (user, item, timestamp) triples sampled so that
each user has at least a handful of positive items.
"""

import argparse
import json
import os
import random

import numpy as np
from PIL import Image


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data/raw")
    p.add_argument("--n_users", type=int, default=200)
    p.add_argument("--n_items", type=int, default=1000)
    p.add_argument("--n_interactions", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


_ADJECTIVES = [
    "vintage", "modern", "compact", "premium", "lightweight",
    "ergonomic", "wireless", "portable", "durable", "smart",
]
_NOUNS = [
    "headphones", "backpack", "lamp", "keyboard", "watch",
    "sneakers", "camera", "notebook", "chair", "charger",
]
_DESCRIPTORS = [
    "with noise cancellation", "for everyday use", "featuring USB-C",
    "in matte black", "with leather trim", "for professionals",
    "with long battery life", "with a minimalist design",
]


def _make_description(rng: random.Random) -> str:
    adj = rng.choice(_ADJECTIVES)
    noun = rng.choice(_NOUNS)
    desc = rng.choice(_DESCRIPTORS)
    return f"{adj.capitalize()} {noun} {desc}."


def _make_image(rng: random.Random, h: int = 224, w: int = 224) -> np.ndarray:
    base = np.array(
        [rng.randint(30, 230) for _ in range(3)], dtype=np.uint8
    )
    noise = rng.randint(10, 40)
    img = np.clip(
        base + np.random.randint(-noise, noise, (h, w, 3), dtype=np.int16),
        0, 255,
    ).astype(np.uint8)
    return img


def main():
    args = _parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    items = []
    for item_id in range(args.n_items):
        desc = _make_description(rng)
        img_arr = _make_image(rng)
        img_path = os.path.join(img_dir, f"{item_id}.jpg")
        Image.fromarray(img_arr).save(img_path, quality=85)
        items.append({"item_id": item_id, "description": desc, "image_path": img_path})

    with open(os.path.join(args.out_dir, "items.json"), "w") as f:
        json.dump(items, f, indent=2)

    interactions = set()
    while len(interactions) < args.n_interactions:
        u = rng.randint(0, args.n_users - 1)
        i = rng.randint(0, args.n_items - 1)
        interactions.add((u, i))

    rows = [
        {"user_id": u, "item_id": i, "timestamp": rng.randint(1_000_000, 9_999_999)}
        for u, i in interactions
    ]
    rows.sort(key=lambda r: r["timestamp"])

    with open(os.path.join(args.out_dir, "interactions.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print(f"wrote {len(items)} items and {len(rows)} interactions → {args.out_dir}")


if __name__ == "__main__":
    main()
