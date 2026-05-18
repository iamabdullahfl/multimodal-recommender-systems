"""
aurora_x/serving/storage.py

Save and load model checkpoints.  Currently writes to a local path; swapping
to S3 or GCS is a one-function change — just replace _write/_read with boto3
or google-cloud-storage calls and keep the public API identical.
"""

import os

import torch


def save_checkpoint(model, optimizer, epoch: int, metrics: dict, ckpt_dir: str):
    """
    Write a checkpoint file named by epoch number.

    Parameters
    ----------
    model : AuroraX
    optimizer : torch.optim.Optimizer
    epoch : int
    metrics : dict   e.g. {"NDCG@10": 0.34}
    ckpt_dir : str
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )
    return path


def load_checkpoint(model, path: str, optimizer=None, device: str = "cpu"):
    """
    Load a checkpoint into model (and optionally optimizer) in-place.

    Returns the saved metrics dict so callers can log it.
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt.get("metrics", {})


def latest_checkpoint(ckpt_dir: str) -> str | None:
    """Return the path of the most recently saved checkpoint, or None."""
    if not os.path.isdir(ckpt_dir):
        return None
    pts = sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".pt"))
    return os.path.join(ckpt_dir, pts[-1]) if pts else None
