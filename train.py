"""Fit a new V5-style classifier from the training and validation splits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import COLS, Encoder, make_head


def train_model(train_x, train_y, val_x, val_y):
    torch.manual_seed(363)
    mean = train_x.mean(0)
    scale = np.maximum(train_x.std(0), 1e-5)
    x = torch.from_numpy((train_x - mean) / scale)
    vx = torch.from_numpy((val_x - mean) / scale)
    y, vy = torch.from_numpy(train_y), torch.from_numpy(val_y)
    head = make_head()
    weights = ((len(y) - y.sum(0)) / y.sum(0).clamp(min=1)).clamp(max=4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights)
    val_loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    best, stale = float("inf"), 0
    for epoch in range(1, 41):
        head.train()
        total = 0.0
        for idx in torch.randperm(len(x)).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            val_bce = val_loss_fn(head(vx), vy).item()
        row = dict(epoch=epoch, train_objective=total / len(x), val_bce=val_bce)
        history.append(row)
        print(f"epoch {epoch:2d} | train {row['train_objective']:.4f} | val {val_bce:.4f}")
        if val_bce < best - 1e-4:
            best, stale = val_bce, 0
            state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            stale += 1
            if stale == 6:
                break
    return dict(kind="mlp", head=state, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)), history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train, val = [pd.read_csv(path) for path in (args.train, args.validation)]
    assert set(train.row_key).isdisjoint(val.row_key)
    enc = Encoder()
    head, history = train_model(enc.encode(train.Text.tolist()), train[COLS].to_numpy(dtype=np.float32),
                               enc.encode(val.Text.tolist()), val[COLS].to_numpy(dtype=np.float32))
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save({"model": head}, args.out / "refit_head.pt")
    pd.DataFrame(history).to_csv(args.out / "training.csv", index=False)
