"""Evaluate fixed model decisions by language and test set."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss, multilabel_confusion_matrix,
                             precision_recall_fscore_support, precision_score, recall_score)

from model import ROOT, COLS, LABELS, Encoder, load_model, probabilities


def evaluate(frame, prob, thresholds):
    y = frame[COLS].to_numpy(dtype=int)
    pred = prob >= thresholds
    scores = dict(n=len(y), macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                  micro_f1=f1_score(y, pred, average="micro", zero_division=0),
                  micro_precision=precision_score(y, pred, average="micro", zero_division=0),
                  micro_recall=recall_score(y, pred, average="micro", zero_division=0),
                  exact_match=accuracy_score(y, pred), hamming_loss=hamming_loss(y, pred),
                  reference_mean_labels=y.sum(1).mean(), predicted_mean_labels=pred.sum(1).mean(),
                  over_labeled_n=int((pred.sum(1) > y.sum(1)).sum()))
    p, r, f1, support = precision_recall_fscore_support(y, pred, zero_division=0)
    counts = multilabel_confusion_matrix(y, pred)
    per_class = []
    for i, label in enumerate(LABELS):
        tn, fp, fn, tp = counts[i].ravel()
        per_class.append(dict(label=label, precision=p[i], recall=r[i], f1=f1[i], support=support[i],
                              tp=tp, fp=fp, fn=fn, tn=tn, recall_estimable=bool(support[i])))
    return scores, per_class


def report(frame, names, out):
    out.mkdir(parents=True, exist_ok=True)
    eligible = frame["Eligible"] if "Eligible" in frame else frame.Relevance.eq("Relevant")
    frame = frame[frame.Relevance.eq("Relevant") & eligible].reset_index(drop=True)
    x = Encoder().encode(frame.Text.tolist())
    metrics, labels, predictions, errors = [], [], [], []
    for name in names:
        saved = load_model(name)
        p = probabilities(saved, x)
        thresholds = np.asarray(saved["thresholds"])
        pred = p >= thresholds
        rows = frame[["row_key", "language", "role", *COLS]].copy()
        rows["model"] = name
        for j, label in enumerate(LABELS):
            rows[f"score_{label}"] = p[:, j]
            rows[f"pred_{label}"] = pred[:, j].astype(int)
        predictions.append(rows)
        y = frame[COLS].to_numpy(dtype=bool)
        for i, j in zip(*np.where(y != pred)):
            errors.append(dict(model=name, row_key=frame.row_key.iat[i], split=frame.role.iat[i],
                               language=frame.language.iat[i], label=LABELS[j],
                               error="FP" if pred[i, j] else "FN", score=p[i, j]))
        for split in frame.role.unique():
            for lang in ("en", "es", "pt", "pooled"):
                mask = frame.role.eq(split) & (frame.language.eq(lang) if lang != "pooled" else True)
                if not mask.any():
                    continue
                stats, details = evaluate(frame[mask], p[mask], thresholds)
                key = dict(model=name, split=split, language=lang)
                metrics.append({**key, **stats})
                labels.extend({**key, **detail} for detail in details)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(labels).to_csv(out / "per_class.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "errors.csv", index=False)
    print(pd.DataFrame(metrics).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["V5"])
    args = parser.parse_args()
    report(pd.read_csv(args.data), args.models, args.out)
