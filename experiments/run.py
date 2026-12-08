"""Audit legacy inputs, tune on en_val, then score fixed operating points."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.utils import cached_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = json.loads((HERE / "config.json").read_text())
LABELS = CONFIG["labels"]
CHECKPOINTS = ROOT / "checkpoints"
SPLITS = ROOT / "data" / "splits"
MODEL = CONFIG["model"]
SEED = CONFIG["seed"]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return pd.read_csv(path, dtype={"Tweet Id": str})


def scores(y, probs, threshold):
    pred = probs >= threshold
    review = (np.abs(probs - threshold) <= CONFIG["review_margin"]).any(1) | ~pred.any(1)
    return pred, review, {
        "n": len(y), "threshold": threshold,
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y, pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y, pred, average="micro", zero_division=0),
        "hamming_loss": hamming_loss(y, pred),
        "exact_match": accuracy_score(y, pred),
        "review_count": int(review.sum()), "review_rate": float(review.mean()),
        "empty_count": int((~pred.any(1)).sum()),
        "unreviewed_errors": int(((y != pred).any(1) & ~review).sum()),
    }


def normalized(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"https?://\S+|@\w+|^rt\b", " ", value)
    return " ".join(re.findall(r"\w+", value))


def audit(frames, out):
    paths = [*SPLITS.glob("*.csv"), *CHECKPOINTS.glob("*best_model.pt"),
             *CHECKPOINTS.glob("*training_history.csv"), *CHECKPOINTS.glob("*predictions.csv")]
    paths.extend((ROOT / "data").glob("*.csv"))
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
    original = ROOT.parent / "体育评论数据分析" / "Mavericks.csv"
    manifest[str(original)] = sha(original)
    lock_path = HERE / "frozen.sha256.json"
    frozen = {f"data/splits/{split}.csv": manifest[f"data/splits/{split}.csv"]
              for split in CONFIG["holdouts"]}
    if lock_path.exists():
        assert json.loads(lock_path.read_text()) == frozen, "Frozen split changed"
    else:
        with lock_path.open("x") as handle:
            json.dump(frozen, handle, indent=2)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    audit_lineage(frames, out, original)
    summary = []
    for name, frame in frames.items():
        assert frame["Tweet Id"].is_unique and frame["Text"].notna().all(), name
        assert frame[LABELS].isin([0, 1]).all().all() and frame[LABELS].sum(1).gt(0).all(), name
        assert frame.language.eq(name.split("_")[0]).all(), name
        if name in CONFIG["holdouts"]:
            assert len(frame) == CONFIG["holdouts"][name], name
        summary.append({"split": name, "rows": len(frame),
                        "statuses": frame.Annotation_Status.value_counts().to_dict(),
                        **frame[LABELS].sum().to_dict()})
    pd.DataFrame(summary).to_csv(out / "split_audit.csv", index=False)
    pairs = []
    names = list(frames)
    training = set(CONFIG["training"].values())
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if left in training and right in training:
                continue
            a, b = frames[left], frames[right]
            assert not set(a["Tweet Id"]) & set(b["Tweet Id"]), (left, right)
            assert not set(a.Text) & set(b.Text), (left, right)
            x = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(
                pd.concat([a.Text, b.Text]).map(normalized))
            similarity = (x[:len(a)] @ x[len(a):].T).toarray()
            for row, col in zip(*np.where(similarity >= CONFIG["near_duplicate_cosine"])):
                pairs.append([left, right, a["Tweet Id"].iloc[row], b["Tweet Id"].iloc[col],
                              similarity[row, col]])
    pd.DataFrame(pairs, columns=["split_a", "split_b", "id_a", "id_b", "cosine"]).to_csv(
        out / "near_duplicates.csv", index=False)


def audit_lineage(frames, out, original):
    data = ROOT / "data"
    base = read(data / "combined_600.csv").set_index("Tweet Id")
    revised = read(data / "combined_600_revised.csv").set_index("Tweet Id")
    pilot = set(read(data / "pilot_180.csv")["Tweet Id"])
    raw = pd.read_csv(original, usecols=["language"])
    fields = ["Relevance", "Annotation_Status", *LABELS]
    summary = {
        "raw_rows": len(raw),
        "raw_language_counts": raw.language.fillna("(missing)").value_counts().to_dict(),
        "files": {}, "lineage": {},
    }
    for path in sorted(data.glob("*.csv")):
        frame = read(path)
        counts = {
            col: frame[col].fillna("(missing)").value_counts().to_dict()
            for col in ("Relevance", "Annotation_Status", "Sampling_Group") if col in frame
        }
        summary["files"][path.name] = {"rows": len(frame), "columns": list(frame), **counts}
    for name, frame in frames.items():
        keyed = frame.set_index("Tweet Id")
        common = keyed.index.intersection(base.index).intersection(revised.index)
        summary["lineage"][name] = {
            "pilot_matches": len(set(keyed.index) & pilot),
            "common_combined_rows": len(common),
            "original_combined_differing_rows": int(
                keyed.loc[common, fields].ne(base.loc[common, fields]).any(axis=1).sum()),
            "revised_combined_differing_rows": int(
                keyed.loc[common, fields].ne(revised.loc[common, fields]).any(axis=1).sum()),
        }
    (out / "data_lineage.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


class Encoder:
    def __init__(self, device, checkpoint=None, snapshot=MODEL):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            with torch.device("meta"):
                self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(MODEL, local_files_only=True))
                self.head = nn.Linear(self.encoder.config.hidden_size, len(LABELS))
            self.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()
                                          if k.startswith("encoder.")}, assign=True)
            self.head.load_state_dict({k.removeprefix("classifier."): v for k, v in state.items()
                                       if k.startswith("classifier.")}, assign=True)
            # RoBERTa has nonpersistent position and token-type buffers.
            for module in self.encoder.modules():
                if hasattr(module, "position_ids") and module.position_ids.is_meta:
                    module.position_ids = torch.arange(module.position_ids.shape[1]).unsqueeze(0)
                    module.token_type_ids = torch.zeros_like(module.position_ids)
            self.head.to(device).eval()
        else:
            self.encoder = AutoModel.from_pretrained(snapshot, local_files_only=True)
            self.head = None
        self.encoder.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, frame):
        outputs = []
        texts = frame.Text.tolist()
        size = CONFIG["batch_size"]
        for start in range(0, len(texts), size):
            batch = self.tokenizer(texts[start:start + size], padding=True, truncation=True,
                                   max_length=CONFIG["max_length"], return_tensors="pt")
            hidden = self.encoder(**batch.to(self.device)).last_hidden_state
            if self.head is None:
                mask = batch.attention_mask.unsqueeze(-1)
                result = (hidden * mask).sum(1) / mask.sum(1)
            else:
                result = self.head(hidden[:, 0]).sigmoid()
            outputs.append(result.cpu().numpy())
        return np.concatenate(outputs)


def feature_cache(frames, device, out):
    cache = {}
    encoder = None
    snapshot = Path(cached_file(MODEL, "config.json", local_files_only=True)).parent
    revision = snapshot.name
    for name, frame in frames.items():
        start = perf_counter()
        # Immutable Hugging Face snapshot plus exact split bytes and pooling settings.
        key = hashlib.sha256(f"{MODEL}:{revision}:{torch.__version__}:{version('transformers')}:{sha(SPLITS / (name + '.csv'))}:"
                             f"{CONFIG['max_length']}:mean:v1:{device}".encode()).hexdigest()[:20]
        dest = HERE / "cache" / f"{name}-{key}.npy"
        dest.parent.mkdir(exist_ok=True)
        hit = dest.exists()
        if not hit:
            encoder = encoder or Encoder(device, snapshot=snapshot)
            temp = out / f"{key}.npy"
            np.save(temp, encoder(frame))
            temp.replace(dest)
        cache[name] = np.load(dest, allow_pickle=False)
        assert cache[name].shape[0] == len(frame) and np.isfinite(cache[name]).all()
        print(f"Features {name}: {'cache' if hit else 'encoded'}, {perf_counter()-start:.2f}s", flush=True)
    return cache


def fit_head(x, y, vx, vy, weighted):
    torch.manual_seed(SEED)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    x, vx = [torch.from_numpy((a - mean) / scale) for a in (x, vx)]
    y, vy = [torch.as_tensor(a, dtype=torch.float32) for a in (y, vy)]
    head = nn.Linear(x.shape[1], len(LABELS))
    counts = y.sum(0).clamp(min=1)
    weights = ((len(y) - counts) / counts).clamp(1, CONFIG["pos_weight_cap"])
    loss = nn.BCEWithLogitsLoss(pos_weight=weights if weighted else None)
    common_loss = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(head.parameters(), lr=CONFIG["head_learning_rate"])
    history = []
    best = float("inf")
    for epoch in range(1, CONFIG["head_epochs"] + 1):
        start = perf_counter()
        opt.zero_grad()
        train_loss = loss(head(x), y)
        train_loss.backward()
        opt.step()
        with torch.no_grad():
            val_loss = common_loss(head(vx), vy).item()
        history.append([epoch, train_loss.item(), val_loss, perf_counter() - start])
        if val_loss < best:
            best = val_loss
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)

    @torch.inference_mode()
    def predict(features):
        return head(torch.from_numpy((features - mean) / scale)).sigmoid().numpy()

    fitted = {"mean": mean, "scale": scale,
              "weight": best_state["weight"].numpy(), "bias": best_state["bias"].numpy()}
    return predict, history, weights.tolist() if weighted else [1] * len(LABELS), fitted


def curves(histories, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, history in histories.items():
        axis = axes[int(name.startswith("frozen"))]
        marker = "o" if len(history) <= 3 else None
        axis.plot(history.Epoch, history.Val_Loss, marker=marker, label=f"{name} val")
        axis.plot(history.Epoch, history.Train_Loss, marker=marker, linestyle="--", label=f"{name} train")
        axis.set(xlabel="Epoch", ylabel="Loss")
    for axis in axes:
        axis.legend(fontsize=8)
    axes[0].set_title("Existing fine-tuning")
    axes[0].set_xticks([1, 2, 3])
    axes[1].set_title("Frozen encoder and trained head")
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)


def detail(frame, probs, threshold, prefix, out):
    y = frame[LABELS].to_numpy()
    pred, review, metrics = scores(y, probs, threshold)
    report = []
    errors = []
    for j, label in enumerate(LABELS):
        truth = y[:, j].astype(bool)
        guess = pred[:, j]
        report.append({"label": label, "support": int(truth.sum()), "predicted": int(guess.sum()),
                       "tp": int((truth & guess).sum()), "fp": int((~truth & guess).sum()),
                       "fn": int((truth & ~guess).sum()),
                       "precision": precision_score(truth, guess, zero_division=0),
                       "recall": recall_score(truth, guess, zero_division=0),
                       "f1": f1_score(truth, guess, zero_division=0)})
    for i in range(len(frame)):
        errors.append({"id": frame["Tweet Id"].iloc[i], "text": frame.Text.iloc[i],
                       "gold": "|".join(np.array(LABELS)[y[i].astype(bool)]),
                       "predicted": "|".join(np.array(LABELS)[pred[i]]),
                       "false_positive": "|".join(np.array(LABELS)[pred[i] & ~y[i].astype(bool)]),
                       "false_negative": "|".join(np.array(LABELS)[~pred[i] & y[i].astype(bool)]),
                       "needs_review": review[i], "exact": bool((y[i] == pred[i]).all()),
                       **dict(zip((f"p_{label}" for label in LABELS), probs[i]))})
    pd.DataFrame(report).to_csv(out / f"{prefix}_labels.csv", index=False)
    pd.DataFrame(errors).to_csv(out / f"{prefix}_predictions.csv", index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New results directory")
    parser.add_argument("--final", action="store_true", help="Run final held-out scoring after selection")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    environment = {"device": device, "mps_built": torch.backends.mps.is_built(),
                   "mps_available": torch.backends.mps.is_available(), "torch": torch.__version__,
                   "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn",
                                                        "transformers", "matplotlib")}}
    print(environment, flush=True)
    (out / "environment.json").write_text(json.dumps(environment, indent=2))
    (out / "config.json").write_text(json.dumps(CONFIG, indent=2))
    frames = {name: read(SPLITS / f"{name}.csv")
              for name in [*CONFIG["training"].values(), *CONFIG["holdouts"]]}
    audit(frames, out)
    train, val = frames[CONFIG["training"]["iteration2"]], frames["en_val"]
    y, vy = train[LABELS].to_numpy(), val[LABELS].to_numpy()
    predictions, histories, predictors, provenance, log = {}, {}, {}, {}, []
    started = perf_counter()
    for name in ("iteration2", "initial", "iteration1"):
        start = perf_counter()
        checkpoint = CHECKPOINTS / f"{name}_best_model.pt"
        encoder = Encoder(device, checkpoint)
        predictions[name] = encoder(val)
        del encoder
        gc.collect()
        histories[name] = history = read(CHECKPOINTS / f"{name}_training_history.csv")
        old = CHECKPOINTS / ("baseline_validation_predictions.csv" if name == "initial"
                             else f"{name}_validation_predictions.csv")
        delta = None
        if old.exists():
            saved = read(old).set_index("Tweet Id").loc[val["Tweet Id"]]
            assert (saved[LABELS].to_numpy() == vy).all()
            old_probs = saved[[f"Prob_{label}" for label in LABELS]].to_numpy()
            delta = float(np.abs(predictions[name] - old_probs).max())
            old_metrics = scores(vy, old_probs, 0.5)[2]
        provenance[name] = {
            "checkpoint_mtime": checkpoint.stat().st_mtime, "epochs": len(history),
            "best_epoch": int(history.loc[history.Val_Loss.idxmin(), "Epoch"]),
            "historical_max_probability_delta": delta,
            "historical_metrics_at_0_5": old_metrics if delta is not None else None,
            "checkpoint_newer_than_predictions": old.exists() and checkpoint.stat().st_mtime > old.stat().st_mtime,
        }
        # Keep the legacy baseline observable even if its historical provenance fails.
        if name != "initial" or (delta is not None and delta < 1e-3 and len(history) == 3):
            predictors[name] = checkpoint
        log.append({"model": name, "observation": "Existing fine-tuned checkpoint",
                    "hypothesis": "The existing model can recover recall with threshold selection",
                    "change": "Inference only", "expected": "Reproduce saved validation probabilities where available",
                    "seconds": perf_counter() - start,
                    "historical_max_probability_delta": delta})
        print(f"{name} evaluated", flush=True)
    (out / "checkpoint_provenance.json").write_text(json.dumps(provenance, indent=2))

    start = perf_counter()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    lr = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=SEED))
    lr.fit(vectorizer.fit_transform(train.Text), y)

    def lr_predict(frame):
        return lr.predict_proba(vectorizer.transform(frame.Text))

    predictors["tfidf_lr"] = lr_predict
    predictions["tfidf_lr"] = lr_predict(val)
    log.append({"model": "tfidf_lr", "observation": "Limited annotated training data",
                "hypothesis": "Character n-grams give a competitive low-cost baseline",
                "change": "TF-IDF character n-grams 3–5 + OvR logistic regression",
                "expected": "Fast fit and measurable validation recall after threshold tuning",
                "seconds": perf_counter() - start})

    start = perf_counter()
    features = feature_cache({"en_train_iteration2": train, "en_val": val}, device, out)
    log.append({"model": "feature_cache", "observation": "Encoder pass dominates frozen-head compute",
                "hypothesis": "Cached features eliminate repeated encoder work across heads",
                "change": "Masked mean pooling and immutable snapshot keyed cache",
                "expected": "One encoder pass per split", "seconds": perf_counter() - start})
    for weighted in (False, True):
        start = perf_counter()
        name = "frozen_weighted" if weighted else "frozen_bce"
        head, history, weights, _ = fit_head(features["en_train_iteration2"], y, features["en_val"], vy, weighted)
        histories[name] = pd.DataFrame(history, columns=["Epoch", "Train_Loss", "Val_Loss", "Time_Seconds"])
        predictors[name] = head
        predictions[name] = head(features["en_val"])
        log.append({"model": name, "observation": "Rare labels and expensive full fine-tuning",
                    "hypothesis": "Linear head can reuse embeddings; positive weighting may increase recall",
                    "change": "Frozen XLM-R mean embeddings with matched BCE heads",
                    "expected": "Lower wall time and higher rare-label recall with weighting",
                    "pos_weights": weights, "seconds": perf_counter() - start})

    rows = [{"model": name, **scores(vy, probs, threshold)[2]}
            for name, probs in predictions.items() for threshold in CONFIG["thresholds"]]
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "thresholds.csv", index=False)
    ranked = grid.assign(distance=(grid.threshold - 0.5).abs()).sort_values(
        ["micro_f1", "macro_f1", "distance", "model", "threshold"],
        ascending=[False, False, True, True, False])
    best = ranked.drop_duplicates("model")
    best.to_csv(out / "validation_best.csv", index=False)
    eligible = best[best.model.isin(predictors)]
    winner = eligible.iloc[0]
    multilingual = eligible[eligible.model.ne("tfidf_lr")].iloc[0]
    selected = {split: {"model": row.model, "threshold": float(row.threshold)}
                for split, row in [("en_test", winner), ("es_test", multilingual), ("pt_test", multilingual)]}
    (out / "selection.json").write_text(json.dumps(selected, indent=2))
    for entry in log:
        name = entry["model"]
        if name in predictions:
            row = best.loc[best.model.eq(name)].iloc[0]
            entry["actual_validation"] = scores(vy, predictions[name], row.threshold)[2]
            entry["at_0_5"] = scores(vy, predictions[name], 0.5)[2]
            detail(val, predictions[name], row.threshold, f"val_{name}", out)
    (out / "experiment_log.json").write_text(json.dumps(log, indent=2))
    for name, history in histories.items():
        history.to_csv(out / f"history_{name}.csv", index=False)
    curves(histories, out)
    print(best[["model", "threshold", "micro_f1", "macro_f1", "review_rate"]].to_string(index=False),
          flush=True)

    if args.final:
        test_rows = []
        for name in dict.fromkeys(row["model"] for row in selected.values()):
            start = perf_counter()
            splits = {split: frames[split] for split, row in selected.items() if row["model"] == name}
            predictor = predictors[name]
            cached = feature_cache(splits, device, out) if name.startswith("frozen") else None
            if isinstance(predictor, Path):
                predictor = Encoder(device, predictor)
            for split, frame in splits.items():
                threshold = selected[split]["threshold"]
                probs = predictor(cached[split] if cached is not None else frame)
                metrics = detail(frame, probs, threshold, split, out)
                test_rows.append({"split": split, "model": name, **metrics})
            del predictor
            log.append({"model": name, "observation": "English validation selection locked",
                        "hypothesis": "Selected operating point transfers to held-out data",
                        "change": "Apply unchanged thresholds",
                        "expected": "Measure language-specific errors and review burden",
                        "actual": [row for row in test_rows if row["model"] == name],
                        "seconds": perf_counter() - start})
        pd.DataFrame(test_rows).to_csv(out / "final_metrics.csv", index=False)
        (out / "experiment_log.json").write_text(json.dumps(log, indent=2))
        print(pd.DataFrame(test_rows).to_string(index=False), flush=True)
    (out / "elapsed_seconds.txt").write_text(f"{perf_counter() - started:.3f}\n")


if __name__ == "__main__":
    main()
