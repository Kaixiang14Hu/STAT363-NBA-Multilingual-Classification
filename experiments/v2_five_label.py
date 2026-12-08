"""Preserve six-label provenance and compare mapped vs direct five-label heads."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             multilabel_confusion_matrix, precision_recall_fscore_support)
import torch
from transformers.utils import cached_file

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from run import CONFIG, Encoder, HERE, LABELS, MODEL, ROOT, SPLITS, feature_cache, normalized, read, sha

TOPICS = ["Basketball_Performance", "Coaching_Strategy", "Roster_Transactions",
          "Fan_Experience", "General_Fan_Discussion"]
MAPPING = dict(zip(TOPICS, [("Player", "Game"), ("Coaching",), ("Roster",),
                           ("Fan_Experience",), ("Other",)]))
PREFIX = [f"Five_{label}" for label in TOPICS]
SPLIT_NAMES = ("en_train_iteration2", "en_val", "en_test", "es_test", "pt_test")
CODE = dict(zip("PCRGFO", LABELS))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def map_five(frame):
    mapped = pd.DataFrame({key: frame[list(old)].max(axis=1) for key, old in MAPPING.items()})
    return mapped


def integrate(out):
    src = HERE / "results/refinement/blind_annotation_120.csv"
    expected = json.loads((src.parent / "blind_sample_manifest.json").read_text())["sample_sha256"]
    assert sha(src) == expected, "Blind CSV differs from its frozen sampling manifest"
    blind = read(src)
    manual = pd.read_csv(BASE / "human_50.csv")
    assert len(blind) == 120 and blind["Tweet Id"].is_unique
    assert manual.Row.tolist() == list(range(1, 51))
    assert blind[["Relevant", *LABELS]].isna().all().all()
    new = blind.drop(columns=["Relevant", *LABELS, "Notes"]).copy()
    new["Source_Row"] = np.arange(1, 121)
    new["Source_File"] = str(src.relative_to(ROOT))
    new = new.merge(manual, left_on="Source_Row", right_on="Row", how="left", validate="one_to_one")
    assert new.Source_Row.tolist() == list(range(1, 121))
    new = new.drop(columns="Row")
    new["Relevance"] = new.Human_Labels.map(lambda code: {"X": "Exclude", "U": "Unclear"}.get(code, "Relevant")
                                           if pd.notna(code) else "Unannotated")
    assert new.Relevance.value_counts().to_dict() == dict(Unannotated=70, Relevant=39, Exclude=4, Unclear=7)
    for label in LABELS:
        new[label] = pd.Series(pd.NA, index=new.index, dtype="Int64")
    for i, code in new.Human_Labels.dropna().items():
        if code not in ("X", "U"):
            active = {CODE[c] for c in code.split("+")}
            new.loc[i, LABELS] = [int(label in active) for label in LABELS]
    new["Annotation_Source"] = np.where(new.Human_Labels.notna(), "Human", "Unannotated")
    new["Annotation_Quality"] = np.where(new.Human_Labels.notna(), "Needs_Reassessment", "Unannotated")
    new["Cohort"] = np.where(new.Human_Labels.notna(), "New_Human_50", "Reserved_70")
    existing = []
    for name in ("combined_600_revised", "iteration1_annotation_revised", "iteration2_annotation_draft"):
        path = ROOT / "data" / f"{name}.csv"
        frame = read(path)
        frame["Source_File"] = str(path.relative_to(ROOT))
        frame["Source_Row"] = np.arange(1, len(frame) + 1)
        frame["Annotation_Source"] = frame.Annotation_Status.map(
            {"Reviewed": "Human_Reviewed", "Draft": "AI_Assisted"}).fillna("Unverified")
        frame["Cohort"] = frame.Annotation_Source
        frame["Annotation_Quality"] = frame.Annotation_Status
        # Canonical six-label view omits irrelevant topics. Upstream files retain original values.
        frame.loc[frame.Relevance.ne("Relevant"), LABELS] = pd.NA
        existing.append(frame)
    db = pd.concat([*existing, new], ignore_index=True)
    valid = db[LABELS].isin([0, 1]).all(axis=1) & db[LABELS].fillna(0).sum(axis=1).gt(0)
    assert valid[db.Relevance.eq("Relevant")].all()
    db[LABELS] = db[LABELS].astype("Int64")
    db[PREFIX] = map_five(db[LABELS]).astype("Int64").to_numpy()
    db["Normalized_Text"] = db.Text.fillna("").map(normalized)
    db["Duplicate_ID"] = db["Tweet Id"].duplicated(keep=False)
    db["Duplicate_Normalized_Text"] = db.Normalized_Text.ne("") & db.Normalized_Text.duplicated(keep=False)
    db["Mapping_Status"] = np.where(db.Relevance.eq("Relevant"), "Provisional", "")
    f_o = db[["Fan_Experience", "Other"]].fillna(0).eq(1).any(axis=1)
    db["Mapping_Audit_Flag"] = np.where(f_o, "Audit_Fan_Experience_or_Other", "")
    db["Training_Eligibility"] = ""
    mask = db.Cohort.eq("New_Human_50") & db.Relevance.eq("Relevant")
    db.loc[mask, "Training_Eligibility"] = np.where(db.loc[mask, "language"].eq("en"),
                                                    "English_pending_review", "Joint_only_pending_review")
    db.to_csv(out / "annotation_master.csv", index=False)
    new_rows = db[db.Cohort.eq("New_Human_50")]
    info = ["Source_Row", "Tweet Id", "Text", "language", "Relevance", "Human_Labels",
            "Annotation_Source", "Annotation_Quality"]
    new_rows[info + LABELS].to_csv(out / "human_50_six.csv", index=False)
    new_rows[info + PREFIX].to_csv(out / "human_50_five.csv", index=False)
    queue = new_rows[info + PREFIX + ["Mapping_Audit_Flag", "Training_Eligibility",
                                      "Duplicate_ID", "Duplicate_Normalized_Text"]].copy()
    for field in ("Reviewed_Relevance", *[f"Reviewed_{label}" for label in TOPICS], "Reviewer_Notes"):
        queue[field] = ""
    queue.to_csv(out / "review_queue.csv", index=False)
    summary = {
        "source_counts": db.Cohort.value_counts().to_dict(),
        "duplicate_id_rows": int(db.Duplicate_ID.sum()),
        "duplicate_normalized_text_rows": int(db.Duplicate_Normalized_Text.sum()),
        "new_duplicate_id_rows": int(new_rows.Duplicate_ID.sum()),
        "new_duplicate_normalized_text_rows": int(new_rows.Duplicate_Normalized_Text.sum()),
        "new_relevance_by_language": new_rows.groupby("language").Relevance.value_counts().unstack(fill_value=0).to_dict("index"),
        "reserved_language_counts": db[db.Cohort.eq("Reserved_70")].language.value_counts().to_dict(),
        "mapping_audit_flags": {g: int(df.Mapping_Audit_Flag.ne("").sum())
                                for g, df in db.groupby("Cohort")},
        "source_hashes": {file: sha(ROOT / file) for file in db.Source_File.unique()},
        "human_raw_sha256": sha(BASE / "human_50.csv"),
    }
    save_json(out / "integration_audit.json", summary)
    return db


def label_statistics(db, out):
    stats = {}
    for cohort in ("Human_Reviewed", "AI_Assisted", "New_Human_50"):
        frame = db[db.Cohort.eq(cohort)]
        relevant = frame[frame.Relevance.eq("Relevant")]
        y = relevant[LABELS].to_numpy(dtype=int)
        co = y.T @ y
        counts = y.sum(axis=0)
        union = counts[:, None] + counts[None, :] - co

        def matrix_ratio(denominator):
            matrix = np.divide(co, denominator, out=np.full_like(co, np.nan, dtype=float),
                               where=denominator != 0)
            return pd.DataFrame(matrix, index=LABELS, columns=LABELS).T.to_json(orient="index")

        stats[cohort] = {
            "rows": len(frame), "relevant_for_topic_stats": len(y),
            "relevance": frame.Relevance.value_counts().to_dict(),
            "source": frame.Annotation_Source.value_counts().to_dict(),
            "quality": frame.Annotation_Quality.value_counts().to_dict(),
            "counts": dict(zip(LABELS, counts.tolist())),
            "prevalence": dict(zip(LABELS, (counts / len(y)).tolist())),
            "co_occurrence": pd.DataFrame(co, index=LABELS, columns=LABELS).to_dict("index"),
            "conditional_row_is_given": json.loads(matrix_ratio(counts[None, :])),
            "jaccard": json.loads(matrix_ratio(union)),
            "labels_per_comment": pd.Series(y.sum(1)).value_counts().sort_index().to_dict(),
            "by_language": {lang: {"relevant_n": len(sub), "counts": sub[LABELS].sum().to_dict(),
                                   "prevalence": sub[LABELS].mean().to_dict()}
                            for lang, sub in relevant.groupby("language")},
            "fan_or_other_by_language": {
                lang: {"fan": int(sub.Fan_Experience.sum()), "other": int(sub.Other.sum()),
                       "both": int((sub.Fan_Experience.eq(1) & sub.Other.eq(1)).sum())}
                for lang, sub in relevant.groupby("language")
            },
        }
    save_json(out / "six_label_statistics.json", stats)


def logits(features, model):
    return ((features - model["mean"]) / model["scale"]) @ model["weight"].T + model["bias"]


def bce(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_direct(train_x, y, val_x, vy, c=0.01):
    mean, scale = train_x.mean(0), np.maximum(train_x.std(0), 1e-5)
    x = (train_x - mean) / scale
    vx = (val_x - mean) / scale
    x = np.column_stack((x, np.ones(len(x))))
    vx = np.column_stack((vx, np.ones(len(vx))))
    shape = (x.shape[1], y.shape[1])
    penalty = 1 / (c * len(y))
    trace = []

    def objective(params):
        w = params.reshape(shape)
        z = x @ w
        loss = y.shape[1] * bce(y, z) + 0.5 * penalty * np.square(w[:-1]).sum()
        grad = x.T @ (expit(z) - y) / len(y)
        grad[:-1] += penalty * w[:-1]
        return loss, grad.ravel()

    def callback(params):
        w = params.reshape(shape)
        trace.append({"iteration": len(trace), "train_bce": bce(y, x @ w),
                      "validation_bce": bce(vy, vx @ w)})

    init = np.zeros(np.prod(shape))
    callback(init)
    result = minimize(objective, init, method="L-BFGS-B", jac=True, callback=callback,
                      options={"maxiter": 1000, "gtol": 1e-4, "ftol": 64 * np.finfo(float).eps})
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x.reshape(shape)
    return {"mean": mean, "scale": scale, "weight": w[:-1].T, "bias": w[-1]}, trace


def mapped_logits(z):
    return np.column_stack([z[:, [LABELS.index(label) for label in old]].max(1)
                            for old in MAPPING.values()])


def evaluate(frame, truth, prob, threshold, label_names=TOPICS):
    pred = prob >= threshold
    precision, recall, f1, support = precision_recall_fscore_support(truth, pred, zero_division=0)
    cm = multilabel_confusion_matrix(truth, pred)
    metrics = {"n": len(frame), "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
               "micro_f1": f1_score(truth, pred, average="micro", zero_division=0),
               "hamming_loss": hamming_loss(truth, pred), "exact_match": accuracy_score(truth, pred)}
    by_label = [{"label": label, "precision": precision[i], "recall": recall[i], "f1": f1[i],
                 "support": int(support[i]), **dict(zip(("tn", "fp", "fn", "tp"), cm[i].ravel().tolist()))}
                for i, label in enumerate(label_names)]
    mask = (truth != pred).any(1)
    errors = []
    for i in np.flatnonzero(mask):
        errors.append({"id": frame["Tweet Id"].iloc[i], "text": frame.Text.iloc[i],
                       "gold": "|".join(np.array(label_names)[truth[i].astype(bool)]),
                       "predicted": "|".join(np.array(label_names)[pred[i]]),
                       "false_positive": "|".join(np.array(label_names)[pred[i] & ~truth[i].astype(bool)]),
                       "false_negative": "|".join(np.array(label_names)[~pred[i] & truth[i].astype(bool)])})
    return metrics, by_label, errors


def experiments(out):
    start = perf_counter()
    frozen = json.loads((HERE / "frozen.sha256.json").read_text())
    assert all(sha(ROOT / path) == expected for path, expected in frozen.items())
    frames = {split: read(SPLITS / f"{split}.csv") for split in SPLIT_NAMES}
    train_name, val_name = SPLIT_NAMES[:2]
    assert len(frames[train_name]) == 360 and frames[train_name].language.eq("en").all()
    labels = {split: map_five(frame).to_numpy(dtype=int) for split, frame in frames.items()}
    torch.set_num_threads(CONFIG["cpu_threads"])
    source = HERE / "results/refinement"
    meta = json.loads((source / "candidate_metadata.json").read_text())
    snapshot = Path(cached_file(MODEL, "config.json", local_files_only=True)).parent
    assert meta["encoder_revision"] == snapshot.name
    assert sha(SPLITS / f"{train_name}.csv") == meta["train_sha256"]
    assert sha(SPLITS / f"{val_name}.csv") == meta["val_sha256"]
    assert meta["candidate"] == "l2_unweighted_0.01"
    with np.load(source / "candidate_classifier.npz", allow_pickle=False) as bundle:
        a = dict(bundle)
    feats = feature_cache({split: frames[split] for split in SPLIT_NAMES[:2]}, "cpu", out)
    validation = frames[val_name]
    vy = labels[val_name]
    fit_start = perf_counter()
    b, trace = fit_direct(feats[train_name], labels[train_name], feats[val_name], vy)
    fit_seconds = perf_counter() - fit_start
    assert np.array_equal(b["mean"], a["mean"]) and np.array_equal(b["scale"], a["scale"])
    models = {"A_mapped_six": a, "B_direct_five": b}

    def model_logits(name, features):
        z = logits(features, models[name])
        return mapped_logits(z) if name == "A_mapped_six" else z

    grid = []
    val_logits = {name: model_logits(name, feats[val_name]) for name in models}
    for name, z in val_logits.items():
        probs = expit(z)
        for threshold in CONFIG["thresholds"]:
            metrics, _, _ = evaluate(validation, vy, probs, threshold)
            grid.append({"model": name, "threshold": threshold, "unweighted_bce": bce(vy, z), **metrics})
    grid = pd.DataFrame(grid)
    grid.to_csv(out / "validation_thresholds.csv", index=False)
    chosen = (grid.assign(distance=(grid.threshold - meta["threshold"]).abs())
              .sort_values(["macro_f1", "micro_f1", "distance", "threshold"],
                           ascending=[False, False, True, True]).drop_duplicates("model"))
    thresholds = dict(zip(chosen.model, chosen.threshold))
    fixed = meta["threshold"]
    save_json(out / "selection.json", {
        "validation_selected": thresholds, "matched_fixed_threshold": fixed,
        "rule": "Macro-F1, Micro-F1, distance to existing threshold, lower threshold",
        "train_rows": len(frames[train_name]), "train_language": "en", "test_use": "exploratory",
        "C": "Pending human review of new English Relevant examples",
        "joint": "Pending adjudicated Spanish/Portuguese training examples and independent evaluation"
    })
    save_json(out / "model.json", {
        "labels": TOPICS, "mapping": MAPPING, "encoder_revision": snapshot.name, "model": MODEL,
        "max_length": CONFIG["max_length"], "pooling": "attention-mask mean",
        "threshold": thresholds["B_direct_five"], "regularization_C": 0.01,
        "training_rows": len(frames[train_name]), "train_sha256": meta["train_sha256"],
        "val_sha256": meta["val_sha256"], "evaluation_labels": "Provisional mapping",
        "auto_release": False
    })
    np.savez_compressed(out / "model.npz", **b)
    feats.update(feature_cache({split: frames[split] for split in SPLIT_NAMES[2:]}, "cpu", out))
    metrics_rows, label_rows, error_rows = [], [], []
    for name in models:
        for split in SPLIT_NAMES[1:]:
            z = model_logits(name, feats[split])
            for rule, threshold in (("matched", fixed), ("validation_selected", thresholds[name])):
                ident = {"model": name, "split": split, "rule": rule, "threshold": threshold}
                metrics, by_label, errors = evaluate(frames[split], labels[split], expit(z), threshold)
                metrics_rows.append({**ident, **metrics, "unweighted_bce": bce(labels[split], z)})
                label_rows.extend({**ident, **row} for row in by_label)
                error_rows.extend({**ident, **row} for row in errors)
    pd.DataFrame(metrics_rows).to_csv(out / "experiment_metrics.csv", index=False)
    pd.DataFrame(label_rows).to_csv(out / "per_class_and_confusion.csv", index=False)
    pd.DataFrame(error_rows).to_csv(out / "errors.csv", index=False)
    curve = pd.DataFrame(trace)
    curve.to_csv(out / "training_validation_curve.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(curve.iteration, curve.train_bce, label="Train BCE")
    ax.plot(curve.iteration, curve.validation_bce, label="Validation BCE")
    ax.set(xlabel="L-BFGS iteration", ylabel="Unweighted BCE", title="Experiment B: five-label L2 head")
    ax.legend()
    fig.savefig(out / "training_validation_curve.png", dpi=160)
    plt.close(fig)
    save_json(out / "experiment_log.json", {
        "A": {"observation": "Original Player and Game labels can overlap",
              "modification": "Max of Player/Game logits, equivalent to OR at a common threshold",
              "expected_effect": "Five-label comparison without retraining",
              "actual_result": [m for m in metrics_rows if m["model"] == "A_mapped_six"],
              "limitations": "Max is a score, not a calibrated union probability; no new fit or curve"},
        "B": {"observation": "Separate heads were trained on overlapping Player and Game targets",
              "modification": "Train five unweighted L2 logistic heads, same 360 examples and frozen embeddings",
              "expected_effect": "Reduce errors attributable to separately learning merged topics",
              "actual_result": [m for m in metrics_rows if m["model"] == "B_direct_five"],
              "limitations": "Provisional mapping, 14 validation rows, inspected tests, optimizer implementation differs",
              "fit_seconds": fit_seconds, "iterations": len(trace) - 1},
        "C": {"status": "pending human quality review; no new rows used"},
        "multilingual_joint": {"status": "pending independent training and evaluation pools"},
        "wall_seconds": perf_counter() - start
    })


def predict(out, texts, csv_path):
    meta = json.loads((out / "model.json").read_text())
    assert meta["max_length"] == CONFIG["max_length"] and meta["labels"] == TOPICS
    frame = read(csv_path) if csv_path else pd.DataFrame({"Text": texts})
    if "Text" not in frame or frame.empty or frame.Text.fillna("").str.strip().eq("").any():
        raise ValueError("Provide a nonempty Text column without blank rows")
    snapshot = Path(cached_file(meta["model"], "config.json", revision=meta["encoder_revision"],
                                local_files_only=True)).parent
    torch.set_num_threads(CONFIG["cpu_threads"])
    x = Encoder("cpu", snapshot=snapshot)(frame)
    with np.load(out / "model.npz", allow_pickle=False) as model:
        probs = expit(logits(x, model))
    for i, label in enumerate(TOPICS):
        frame[f"Probability_{label}"] = probs[:, i]
        frame[label] = (probs[:, i] >= meta["threshold"]).astype(int)
    frame["Needs_Review"] = True
    frame.to_csv(sys.stdout, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "five_label")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", action="append")
    inputs.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.text or args.input:
        predict(args.output, args.text, args.input)
        return
    args.output.mkdir(parents=True)
    label_statistics(integrate(args.output), args.output)
    experiments(args.output)


if __name__ == "__main__":
    main()
