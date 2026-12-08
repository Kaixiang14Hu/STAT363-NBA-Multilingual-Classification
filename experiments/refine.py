"""Validation-only L2 selection and exploratory paired multilingual comparison."""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import torch

from run import CONFIG, HERE, LABELS, SPLITS, detail, feature_cache, read, scores


def probabilities(x, head):
    logits = ((x - head["mean"]) / head["scale"]) @ head["weight"].T + head["bias"]
    return torch.from_numpy(logits).sigmoid().numpy()


def risk_curve(y, probs, threshold):
    predictions = probs >= threshold
    eligible = predictions.any(1)
    distance = np.abs(probs - threshold).min(1)
    errors = (predictions != y).any(1)
    for margin in sorted({0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50,
                          *distance[eligible].tolist()}):
        retained = eligible & (distance > margin)
        kept = int(retained.sum())
        missed = int((errors & retained).sum())
        yield {"margin": margin, "accepted": kept, "errors": missed,
               "coverage": kept / len(y), "review_rate": 1 - kept / len(y),
               "risk": missed / kept if kept else None,
               "zero_error_upper95": 1 - 0.05 ** (1 / kept) if kept and missed == 0 else None}


def main():
    started = perf_counter()
    out = HERE / "results" / "refinement"
    out.mkdir(parents=True)
    torch.set_num_threads(CONFIG["cpu_threads"])
    train_name, val_name = "en_train_iteration2", "en_val"
    train, val = [read(SPLITS / f"{name}.csv") for name in (train_name, val_name)]
    features = feature_cache({train_name: train, val_name: val}, "cpu", out)
    y, vy = [frame[LABELS].to_numpy(dtype=int) for frame in (train, val)]
    x = features[train_name]
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    x = (x - mean) / scale
    prevalence = y.mean(0)
    pos_weight = np.clip((1 - prevalence) / prevalence, 1, CONFIG["pos_weight_cap"])
    revision = json.loads((HERE / "model" / "metadata.json").read_text())
    with np.load(HERE / "model" / "classifier.npz", allow_pickle=False) as saved:
        original = dict(saved)
    models = {"exported_weighted": original}
    rows, logs = [], []
    for weighted in (False, True):
        for c in (0.001, 0.01, 0.1, 1.0):
            name = f"l2_{'weighted' if weighted else 'unweighted'}_{c:g}"
            start = perf_counter()
            estimators = [
                LogisticRegression(C=c, solver="lbfgs", max_iter=1000).fit(
                    x, y[:, j], sample_weight=np.where(y[:, j] == 1, pos_weight[j], 1)
                    if weighted else None)
                for j in range(len(LABELS))
            ]
            models[name] = {"mean": mean, "scale": scale,
                            "weight": np.vstack([est.coef_[0] for est in estimators]),
                            "bias": np.array([est.intercept_[0] for est in estimators])}
            logs.append({"model": name, "seconds": perf_counter() - start,
                         "observation": "Original classifier overpredicts on held-out examples",
                         "hypothesis": "Stronger L2 can reduce large logits or prediction errors",
                         "change": {"C": c, "weighted": weighted},
                         "expected": "Improved validation macro-F1 or unweighted BCE"})
    for name, model in models.items():
        probs = probabilities(features[val_name], model)
        p = np.clip(probs.astype(np.float64), 1e-10, 1 - 1e-10)
        bce = float((-vy * np.log(p) - (1 - vy) * np.log1p(-p)).mean())
        thresholds = [revision["threshold"]] if name == "exported_weighted" else CONFIG["thresholds"]
        for threshold in thresholds:
            rows.append({"model": name, "bce": bce,
                         "mean_distance_from_half": float(np.abs(probs - 0.5).mean()),
                         **scores(vy, probs, threshold)[2]})
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "validation_grid.csv", index=False)
    ranked = grid[grid.model.ne("exported_weighted")].assign(
        distance=lambda frame: (frame.threshold - 0.5).abs()).sort_values(
        ["macro_f1", "micro_f1", "bce", "distance", "model", "threshold"],
        ascending=[False, False, True, True, True, True])
    selected = ranked.iloc[0].to_dict()
    fixed = {"exported_weighted": revision["threshold"], selected["model"]: selected["threshold"]}
    # Even with zero errors, at least 29 independent released cases are needed
    # for a one-sided 95% binomial upper bound below 10%. This is a planning floor.
    min_zero_error_n = math.ceil(math.log(0.05) / math.log(0.90))
    selection = {"selected": selected, "frozen_operating_points": fixed,
                 "selection_rule": "validation macro-F1, micro-F1, BCE, distance to 0.5, name, threshold",
                 "risk_gate": {"maximum_accepted_exact_set_error": 0.10,
                               "confidence": 0.95, "minimum_zero_error_cases": min_zero_error_n,
                               "validation_rows": len(val), "auto_release": False},
                 "test_use": "exploratory post-hoc comparison on previously inspected frozen tests"}
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    np.savez_compressed(out / "candidate_classifier.npz", **models[selected["model"]])
    candidate_meta = {key: revision[key] for key in
                      ("model", "labels", "max_length", "review_margin", "encoder_revision",
                       "scope", "train_sha256", "val_sha256")}
    candidate_meta.update(threshold=selected["threshold"], candidate=selected["model"],
                          auto_release=False)
    (out / "candidate_metadata.json").write_text(json.dumps(candidate_meta, indent=2))
    for log in logs:
        log["actual"] = ranked[ranked.model.eq(log["model"])].iloc[0].to_dict()
    split_names = ("en_test", "es_test", "pt_test")
    tests = {name: read(SPLITS / f"{name}.csv") for name in split_names}
    tests_x = feature_cache(tests, "cpu", out)
    metrics, risks = [], []
    for name, threshold in fixed.items():
        val_probs = probabilities(features[val_name], models[name])
        for split, frame in {val_name: val, **tests}.items():
            x_split = tests_x.get(split)
            probs = val_probs if split == val_name else probabilities(x_split, models[name])
            result = detail(frame, probs, threshold, f"{name}_{split}", out)
            metrics.append({"model": name, "split": split, **result})
            risks.extend({"model": name, "split": split, **row}
                         for row in risk_curve(frame[LABELS].to_numpy(dtype=int), probs, threshold))
    pd.DataFrame(metrics).to_csv(out / "same_model_metrics.csv", index=False)
    risk = pd.DataFrame(risks)
    risk.to_csv(out / "risk_coverage.csv", index=False)
    (out / "experiment_log.json").write_text(json.dumps(
        {"experiments": logs, "wall_seconds": perf_counter() - started}, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharex=True, sharey=True, layout="constrained")
    for ax, split in zip(axes, (val_name, *split_names)):
        for name in fixed:
            data = risk[risk.split.eq(split) & risk.model.eq(name) & risk.accepted.gt(0)]
            ax.plot(data.coverage, data.risk, ".-", label=name)
        ax.axhline(0.1, linestyle="--", color="gray", linewidth=1)
        ax.set(title=split, xlabel="Coverage", xlim=(0, 1), ylim=(0, 1.05))
    axes[0].set_ylabel("Exact-set error among accepted")
    axes[-1].legend(fontsize=7)
    fig.savefig(out / "risk_coverage.png", dpi=160)
    plt.close(fig)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
