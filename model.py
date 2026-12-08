"""Frozen XLM-R features and saved classifier heads."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LABELS = ["Player", "Team", "Transactions", "Game", "Fan_Discussion", "Other"]
COLS = [f"V3_{label}" for label in LABELS]
ENCODER = "FacebookAI/xlm-roberta-base"
REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
MAX_LENGTH = 128
BATCH_SIZE = 8


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def make_head(kind="mlp"):
    if kind == "linear":
        return nn.Linear(768, 6)
    if kind != "mlp":
        raise ValueError(f"Unsupported head: {kind}")
    return nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 6))


class Encoder:
    def __init__(self):
        torch.set_num_threads(6)
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
        self.model = AutoModel.from_pretrained(ENCODER, revision=REVISION)
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = self.tokenizer(texts[start:start + BATCH_SIZE], truncation=True,
                                   padding=True, max_length=MAX_LENGTH, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)  # (B, T, 1)
            vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return np.concatenate(vectors)


def load_model(name):
    config = json.loads((ROOT / "models" / "manifest.json").read_text())
    info = config[name]
    path = ROOT / "models" / info["file"]
    if sha256(path) != info["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path.name}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "key" in info:
        saved = {"model": saved["models"][info["key"]],
                 "thresholds": saved["thresholds"][info["key"]]}
    if saved["thresholds"] != info["thresholds"]:
        raise ValueError(f"Threshold mismatch: {name}")
    return saved


@torch.inference_mode()
def probabilities(saved, features):
    model = saved["model"]
    head = make_head(model["kind"])
    head.load_state_dict(model["head"])
    x = (torch.from_numpy(features) - model["mean"]) / model["scale"]
    return head.eval()(x).sigmoid().numpy()
