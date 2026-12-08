"""Frozen V3 final study: split before annotation, compare, freeze, then score."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from torch import nn
import torch
from transformers.utils import cached_file

from v3 import OUT as PRIOR, COLS, CODES, TOPICS, evaluate, logits, save_json
from run import CONFIG, Encoder, HERE, ROOT, MODEL, normalized, read, sha

OUT = HERE / "results/final_v3"
SEED = 363
RAW = ROOT.parent / "体育评论数据分析/Mavericks.csv"
FIELDS = ["Tweet Id", "Text", "language"]


def prepare():
    if (OUT / "split_ledger.csv").exists():
        raise FileExistsError("Data split is already frozen")
    db = read(PRIOR / "annotation_master.csv")
    base = db[db.V3_Role.isin(["V3_A_and_B_Historical_Train", "V3_B_Confirmed_Train"])]
    withheld = read(PRIOR / "diagnostic_excluded_136.csv")
    withheld = withheld.merge(db[FIELDS], on=["Tweet Id", "Text"], validate="one_to_one")
    assert len(withheld) == 136
    reserve = db[db.V3_Role.eq("Reserved_Unannotated")].sample(frac=1, random_state=SEED)
    reserve_groups = [part for _, part in reserve.groupby("language")]
    historical = db[db.language.isin(["es", "pt"]) & db.V3_Role.eq("Historical")
                    & db.V3_Relevance.eq("Relevant") & db.V3_Quality.eq("Draft")]
    seen_ids, seen_text = set(db["Tweet Id"]), set(db.Normalized_Text.dropna())
    for path in (ROOT / "data").glob("*.csv"):
        old = read(path)
        if "Tweet Id" in old:
            seen_ids.update(old["Tweet Id"].dropna())
        if "Text" in old:
            seen_text.update(old.Text.dropna().map(normalized))
    raw = pd.read_csv(RAW, usecols=FIELDS, dtype=str).dropna()
    raw = raw[raw.language.isin(["en", "es", "pt"]) & ~raw["Tweet Id"].isin(seen_ids)].copy()
    raw = raw.sample(frac=1, random_state=SEED)
    raw["normalized"] = raw.Text.map(normalized)
    raw = raw[raw.normalized.ne("") & ~raw.normalized.isin(seen_text)]
    raw = raw.drop_duplicates("Tweet Id").drop_duplicates("normalized")

    def part(frame, role):
        return frame[FIELDS].assign(role=role)

    natural = raw.groupby("language", sort=True).head(18)
    raw = raw.drop(index=natural.index)
    # Separate enriched validation and challenge pools; keep the natural test untouched.
    cue = {
        "en": r"\b(trade|sign|contract|draft pick|waived|retain|front office|logo|anthem|lawsuit|fine[ds]?|uniform|mascot)\b",
        "es": r"\b(traspaso|fichajes?|contrato|renueva|renovación|intercambio|uniforme|mascota|multa)\b",
        "pt": r"\b(troca|contrato|renova|renovação|assinou|treinador|temporada|jogo|uniforme|mascote|multa)\b",
    }
    challenge = pd.concat([raw[raw.language.eq(lang) & raw.Text.str.contains(pattern, case=False, regex=True)]
                           .head(8) for lang, pattern in cue.items()])
    raw = raw.drop(index=challenge.index)
    enr = raw[raw.language.eq("en")]
    enriched = enr[enr.Text.str.contains(cue["en"], case=False, regex=True)].head(22)
    enval = pd.concat([enriched, enr.drop(index=enriched.index).head(18)])
    work = pd.concat([
        part(withheld, "restore_en"), part(historical, "joint_historical"),
        *[part(g.iloc[10:], "joint_reserve") for g in reserve_groups],
        *[part(g.iloc[:10], "validation") for g in reserve_groups], part(enval, "validation"),
        part(natural, "natural_test"), part(challenge, "challenge_test"),
    ], ignore_index=True)
    work.insert(0, "Row", np.arange(1, len(work) + 1))
    assert work["Tweet Id"].is_unique
    assert work.Text.map(normalized).is_unique
    held = work[work.role.isin(["validation", "natural_test", "challenge_test"])]
    other = pd.concat([base[FIELDS], work[~work.index.isin(held.index)][FIELDS]], ignore_index=True)
    # Identify near leaks using unlabelled original text. Keep all rows in the ledger.
    combined = pd.concat([held[FIELDS], other], ignore_index=True)
    x = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(combined.Text.map(normalized))
    sim = (x[:len(held)] @ x.T).tocoo()
    roles = [*held.role, *["training"] * len(other)]
    flagged = set()
    links = []
    for i, j, v in zip(sim.row, sim.col, sim.data):
        if v < 0.85 or i == j or roles[i] == roles[j]:
            continue
        flagged.add(held.iloc[i]["Tweet Id"])
        links.append([combined.iloc[i]["Tweet Id"], combined.iloc[j]["Tweet Id"], float(v)])
    work["NearDuplicate_Exclude"] = work["Tweet Id"].isin(flagged)
    work.to_csv(OUT / "split_ledger.csv", index=False)
    save_json(OUT / "split_manifest.json", {
        "seed": SEED, "original_sha256": sha(RAW), "ledger_sha256": sha(OUT / "split_ledger.csv"),
        "base_master_sha256": sha(PRIOR / "annotation_master.csv"),
        "near_duplicate_cross_role_threshold": 0.85, "near_duplicate_links": links,
        "sampling": "Novel random natural test by language; separate enriched challenge and English validation; randomized reserve split before annotation",
        "counts": {f"{r}/{l}": int(n) for (r, l), n in work.groupby(["role", "language"]).size().items()}
    })
    print(work.groupby(["role", "language"]).size())


def datasets():
    manifest = json.loads((OUT / "split_manifest.json").read_text())
    assert sha(OUT / "split_ledger.csv") == manifest["ledger_sha256"]
    assert sha(PRIOR / "annotation_master.csv") == manifest["base_master_sha256"]
    ledger = read(OUT / "split_ledger.csv")
    manual = pd.read_csv(OUT / "readings.tsv", sep="\t", names=["Row", "Codes", "Reason", "English_Aid"])
    assert manual.Row.tolist() == ledger.Row.tolist()
    audited = ledger.merge(manual, on="Row", validate="one_to_one")
    assert audited.loc[audited.language.ne("en"), "English_Aid"].notna().all()
    assert audited.Codes.map(lambda x: x in ("X", "U") or set(x) <= set(CODES)).all()
    audited["Relevance"] = np.select([audited.Codes.eq("X"), audited.Codes.eq("U")],
                                    ["Exclude", "Unclear"], default="Relevant")
    audited["Annotation_Source"] = "AI-assisted semantic reading"
    audited["Annotation_Quality"] = np.where(audited.Codes.eq("U"), "Needs_Review", "Draft")
    for label, code in zip(COLS, CODES):
        audited[label] = audited.Codes.str.contains(code).astype("Int64").where(audited.Relevance.eq("Relevant"))
    audited.to_csv(OUT / "annotated_ledger.csv", index=False)
    tests = audited[audited.role.str.endswith("test")]
    blind = tests[["Row", *FIELDS, "role", "NearDuplicate_Exclude"]].copy()
    for field in ["Relevance", *COLS, "Reviewer_Notes"]:
        blind[field] = ""
    blind.to_csv(OUT / "blind_human_review.csv", index=False)
    base = read(PRIOR / "annotation_master.csv").rename(columns={
        "V3_Source": "Annotation_Source_V3", "V3_Quality": "Annotation_Quality_V3"})
    base = base[base.V3_Role.isin(["V3_A_and_B_Historical_Train", "V3_B_Confirmed_Train"])].copy()
    assert len(base) == 254
    base = base[FIELDS + COLS + ["Annotation_Source_V3", "Annotation_Quality_V3"]].rename(
        columns={"Annotation_Source_V3": "Annotation_Source", "Annotation_Quality_V3": "Annotation_Quality"})
    base = base.assign(role="baseline_en", Relevance="Relevant")
    eligible = audited[audited.Relevance.eq("Relevant") & ~audited.NearDuplicate_Exclude]
    en = pd.concat([base, eligible[eligible.role.eq("restore_en")]], ignore_index=True)
    joint = pd.concat([en, eligible[eligible.role.isin(["joint_reserve", "joint_historical"])]],
                      ignore_index=True)
    partitions = {"original_en": base, "expanded_en": en, "joint": joint}
    for role in ("validation", "natural_test", "challenge_test"):
        partitions[role] = eligible[eligible.role.eq(role)].copy().reset_index(drop=True)
    test_ids = set(pd.concat([partitions[key] for key in ("natural_test", "challenge_test")])["Tweet Id"])
    for name in ("expanded_en", "joint", "validation"):
        assert test_ids.isdisjoint(partitions[name]["Tweet Id"])
    assert joint["Tweet Id"].is_unique and joint.Text.map(normalized).is_unique
    pd.concat([joint.assign(Use="train"), *[partitions[key].assign(Use=key) for key in
              ("validation", "natural_test", "challenge_test")]], ignore_index=True).to_csv(
        OUT / "dataset.csv", index=False)
    summary = {name: {lang: {"n": len(group), "positives": group[COLS].sum().astype(int).to_dict()}
                      for lang, group in frame.groupby("language")} for name, frame in partitions.items()}
    save_json(OUT / "distribution.json", {
        "partitions": summary,
        "ledger_status": {f"{r}/{l}/{s}": int(n) for (r,l,s), n in
                          audited.groupby(["role", "language", "Relevance"]).size().items()},
        "near_duplicate_excluded": audited.loc[audited.NearDuplicate_Exclude, ["Row", "role"]].to_dict("records"),
        "readings_sha256": sha(OUT / "readings.tsv"), "dataset_sha256": sha(OUT / "dataset.csv")
    })
    print(json.dumps(summary, indent=2), flush=True)
    return partitions


def snapshot_path():
    meta = json.loads((PRIOR / "model.json").read_text())
    return Path(cached_file(MODEL, "config.json", revision=meta["encoder_revision"],
                            local_files_only=True)).parent


def embedding(frame, snapshot, encoder=None):
    records = list(zip(frame["Tweet Id"], frame.Text))
    key = hashlib.sha256(json.dumps([snapshot.name, torch.__version__, CONFIG["max_length"],
                                      records], ensure_ascii=False).encode()).hexdigest()[:20]
    path = HERE / "cache" / f"final-{key}.npy"
    if not path.exists():
        encoder = encoder or Encoder("cpu", snapshot=snapshot)
        tmp = OUT / f"{key}.npy"
        np.save(tmp, encoder(frame))
        tmp.replace(path)
    result = np.load(path, allow_pickle=False)
    assert result.shape == (len(frame), 768) and np.isfinite(result).all()
    return result


def target(frame):
    return frame[COLS].to_numpy(dtype=np.float32)


def macro_summary(frame, prob, threshold):
    return evaluate(frame, target(frame).astype(int), prob, threshold, TOPICS)[0]


def thresholds(frame, probs):
    ts = np.arange(0.15, 0.651, 0.05).round(2)
    grid = [{"threshold": float(t), **macro_summary(frame, probs, t)} for t in ts]
    chosen = max(grid, key=lambda row: (row["macro_f1"], row["micro_f1"],
                                        -abs(row["threshold"] - 0.45), row["threshold"]))
    # Fit individual decisions only where both sides have sufficient validation observations.
    y = target(frame).astype(int)
    base = chosen["threshold"]
    vector = np.full(len(TOPICS), base)
    changed = []
    for i, name in enumerate(TOPICS):
        if min(y[:, i].sum(), len(frame)-y[:, i].sum()) < 10:
            continue
        def rank(t):
            from sklearn.metrics import f1_score
            return (f1_score(y[:, i], probs[:, i] >= t, zero_division=0), -abs(t-base), t)
        vector[i] = max(ts, key=rank)
        if vector[i] != base:
            changed.append(name)
    alt = macro_summary(frame, probs, vector)
    use = bool(changed and alt["macro_f1"] >= chosen["macro_f1"] + 0.01)
    return {"global": chosen, "per_class_trial": {**alt, "thresholds": vector.tolist(),
                                                   "changed_supported_classes": changed},
            "active": vector.tolist() if use else [base] * len(TOPICS),
            "mode": "supported-class only" if use else "global",
            "selected": alt if use else {k:v for k,v in chosen.items() if k != "threshold"}}


def make_head(kind):
    if kind == "linear":
        return nn.Linear(768, len(TOPICS))
    return nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.25),
                         nn.Linear(128, len(TOPICS)))


def frozen_fit(kind, weighted, x, y, vx, vy, positive_weights=None):
    from sklearn.linear_model import LogisticRegression
    torch.manual_seed(SEED)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    x, vx = [(z-mean)/scale for z in (x,vx)]
    head = make_head(kind)
    start = perf_counter()
    if kind == "linear":
        ws, bs = [], []
        for j in range(y.shape[1]):
            lr = LogisticRegression(C=0.01, max_iter=400).fit(x, y[:, j])
            ws.append(lr.coef_[0])
            bs.append(lr.intercept_[0])
        with torch.no_grad():
            head.weight.copy_(torch.tensor(np.stack(ws)))
            head.bias.copy_(torch.tensor(bs))
        history = []
        weights = np.ones(y.shape[1])
    else:
        weights = np.minimum(4, (len(y)-y.sum(0))/np.maximum(1,y.sum(0))) if weighted else np.ones(y.shape[1])
        if positive_weights is not None:
            weights = np.asarray(positive_weights, dtype=np.float32)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float32))
        unweighted_loss = nn.BCEWithLogitsLoss()
        op = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
        x, vx, yy, vyy = map(torch.from_numpy, (x, vx, y, vy))
        best, stale, history = float("inf"), 0, []
        for epoch in range(1, 41):
            head.train()
            objective = 0.0
            for idx in torch.randperm(len(x)).split(32):
                op.zero_grad(set_to_none=True)
                loss = crit(head(x[idx]), yy[idx])
                loss.backward()
                op.step()
                objective += float(loss.detach()) * len(idx)
            head.eval()
            with torch.no_grad():
                val = float(unweighted_loss(head(vx), vyy))
            history.append({"epoch": epoch, "train_objective": objective / len(x), "val_bce": val})
            if val < best - 1e-4:
                best, stale = val, 0
                saved = {k:v.clone() for k,v in head.state_dict().items()}
            else:
                stale += 1
                if stale == 6:
                    break
        head.load_state_dict(saved)
    return {"kind": kind, "head": head.state_dict(), "mean": torch.from_numpy(mean),
            "scale": torch.from_numpy(scale)}, history, weights.tolist(), perf_counter()-start


def from_features(bundle, features):
    head = make_head(bundle["kind"])
    head.load_state_dict(bundle["head"])
    with torch.inference_mode():
        return head.eval()((torch.from_numpy(features)-bundle["mean"])/bundle["scale"]).sigmoid().numpy()


def encode_partial(frame, bundle, snapshot):
    backbone = Encoder("cpu", snapshot=snapshot)
    backbone.encoder.encoder.layer[-1].load_state_dict(bundle["last_block"])
    return from_features(bundle, backbone(frame))


def partial_fit(train, val, linear, snapshot):
    start = perf_counter()
    torch.manual_seed(SEED)
    backbone = Encoder("cpu", snapshot=snapshot)
    encoder, tok = backbone.encoder, backbone.tokenizer
    block = encoder.encoder.layer[-1]
    block.requires_grad_(True)
    head = make_head("linear")
    head.load_state_dict(linear["head"])
    mean, scale = linear["mean"], linear["scale"]
    original = next(block.parameters()).detach().clone()
    optimizer = torch.optim.AdamW([{"params": block.parameters(), "lr": 5e-6},
                                   {"params": head.parameters(), "lr": 1e-4}], weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best = [], float("inf")
    def batches(frame, order):
        for indices in order.split(8):
            sub = frame.iloc[indices.tolist()]
            t = tok(sub.Text.tolist(), truncation=True, padding=True,
                    max_length=CONFIG["max_length"], return_tensors="pt")
            yield t, torch.from_numpy(target(sub))
    def forward(tokens):
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return head((pooled - mean) / scale)
    for epoch in (1, 2):
        total = 0.0
        for tokens, y in batches(train, torch.randperm(len(train))):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(forward(tokens), y)
            loss.backward()
            nn.utils.clip_grad_norm_([*block.parameters(), *head.parameters()], 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        values = []
        with torch.no_grad():
            for tokens, y in batches(val, torch.arange(len(val))):
                values.append(float(loss_fn(forward(tokens), y)) * len(y))
        vl = sum(values) / len(val)
        history.append({"epoch": epoch, "train_objective": total/len(train), "val_bce": vl})
        if vl >= best - 1e-4:
            break
        best = vl
        result = {"kind": "linear", "mean": mean, "scale": scale,
                  "head": {k:v.clone() for k,v in head.state_dict().items()},
                  "last_block": {k:v.clone() for k,v in block.state_dict().items()}}
    assert (next(block.parameters()).detach()-original).norm() > 0
    return result, history, [1]*len(TOPICS), perf_counter()-start


def fit():
    from run import SPLITS, feature_cache
    if (OUT / "model_lock.json").exists():
        raise FileExistsError("Model configurations are already frozen")
    parts = datasets()
    torch.set_num_threads(CONFIG["cpu_threads"])
    snapshot = snapshot_path()
    train, val = parts["joint"], parts["validation"]
    english = train.language.eq("en").to_numpy()
    val_en = val.language.eq("en").to_numpy()
    historic_n = 224
    old = read(SPLITS / "en_train_iteration2.csv")
    idx = pd.Index(old["Tweet Id"]).get_indexer(train["Tweet Id"].iloc[:historic_n])
    assert (idx >= 0).all()
    old_cached = feature_cache({"en_train_iteration2": old}, "cpu", OUT)["en_train_iteration2"]
    encoder = Encoder("cpu", snapshot=snapshot)
    xv = embedding(val, snapshot, encoder)
    expanded_train = embedding(train.iloc[historic_n:], snapshot, encoder)
    x = np.vstack([old_cached[idx], expanded_train])
    del encoder
    y, vy = target(train), target(val)
    original = train.role.eq("baseline_en").to_numpy()
    pool = {}
    for name, kind, balanced, training, validation in [
        ("A-original-L2", "linear", False, original, val_en),
        ("A-expanded-L2", "linear", False, english, val_en),
        ("B-expanded-MLP", "mlp", False, english, val_en),
        ("C-expanded-weighted-MLP", "mlp", True, english, val_en),
        ("E-joint-L2", "linear", False, np.ones(len(train), dtype=bool), np.ones(len(val), dtype=bool)),
        ("E-joint-MLP", "mlp", False, np.ones(len(train), dtype=bool), np.ones(len(val), dtype=bool)),
        ("E-joint-weighted-MLP", "mlp", True, np.ones(len(train), dtype=bool), np.ones(len(val), dtype=bool))
    ]:
        pool[name] = (*frozen_fit(kind, balanced, x[training], y[training],
                                  xv[validation], vy[validation]), training, validation)
        print(name, "fit", flush=True)
    t, v = train.loc[english], val.loc[val_en]
    pool["D-expanded-partial"] = (*partial_fit(t, v, pool["A-expanded-L2"][0], snapshot), english, val_en)
    print("D-expanded-partial fit", flush=True)
    log = {}
    fitted = {}
    for name, (bundle, history, weights, runtime, training, validation) in pool.items():
        frame = val.loc[validation].reset_index(drop=True)
        if "last_block" in bundle:
            prediction = encode_partial(frame, bundle, snapshot)
        else:
            prediction = from_features(bundle, xv[validation])
        policy = thresholds(frame, prediction)
        train_distribution = train.loc[training].language.value_counts().to_dict()
        per_class = evaluate(frame, target(frame).astype(int), prediction, np.array(policy["active"]), TOPICS)[1]
        log[name] = {"time_seconds": runtime, "weights": weights, "training_by_language": train_distribution,
                     "threshold_policy": policy, "validation_per_class": per_class, "curve": history}
        fitted[name] = bundle
    def select(items):
        return max(items, key=lambda key: (log[key]["threshold_policy"]["selected"]["macro_f1"],
                                           log[key]["threshold_policy"]["selected"]["micro_f1"]))
    best_en = select(k for k in fitted if not k.startswith("E-"))
    best_joint = select(k for k in fitted if k.startswith("E-"))
    production = best_joint  # Select among multilingual candidates using multilingual validation.
    compare = list(dict.fromkeys([best_en, best_joint, "A-expanded-L2", "E-joint-L2"]))
    package = {"models": {name:fitted[name] for name in compare},
               "thresholds": {name:log[name]["threshold_policy"]["active"] for name in compare}}
    torch.save(package, OUT / "checkpoint.pt")
    save_json(OUT / "validation_and_training.json", log)
    lock = {"best_english": best_en, "best_joint": best_joint, "production": production,
            "evaluated_candidates": compare, "snapshot_revision": snapshot.name,
            "encoder": MODEL, "max_length": CONFIG["max_length"], "label_order": TOPICS,
            "checkpoint_sha256": sha(OUT / "checkpoint.pt"),
            "dataset_sha256": sha(OUT / "dataset.csv"), "ledger_sha256": sha(OUT / "annotated_ledger.csv"),
            "selection": "English candidates ranked on English validation; joint candidates ranked on multilingual validation pooled Macro-F1 then Micro-F1. Production chosen from joint candidates.",
            "auto_release": False}
    save_json(OUT / "model_lock.json", lock)
    print(lock, flush=True)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for name, data in log.items():
        h = pd.DataFrame(data["curve"])
        if h.empty:
            continue
        axes[0].plot(h.epoch,h.train_objective,label=name)
        axes[1].plot(h.epoch,h.val_bce,label=name)
    axes[0].set(title="Training objective (weighted for C)",xlabel="Epoch",ylabel="BCE")
    axes[1].set(title="Unweighted validation BCE",xlabel="Epoch",ylabel="BCE")
    axes[1].legend(fontsize=7)
    fig.savefig(OUT / "training_validation_curves.png",dpi=160)
    plt.close(fig)


def load_frozen():
    lock = json.loads((OUT / "model_lock.json").read_text())
    assert sha(OUT / "checkpoint.pt") == lock["checkpoint_sha256"]
    package = torch.load(OUT / "checkpoint.pt", map_location="cpu", weights_only=True)
    snapshot = snapshot_path()
    assert lock["snapshot_revision"] == snapshot.name and lock["label_order"] == list(TOPICS)
    torch.set_num_threads(CONFIG["cpu_threads"])
    return lock, package, snapshot


def score_frozen():
    lock, package, snapshot = load_frozen()
    assert sha(OUT / "dataset.csv") == lock["dataset_sha256"]
    assert sha(OUT / "annotated_ledger.csv") == lock["ledger_sha256"]
    all_data = read(OUT / "dataset.csv")
    tests = all_data[all_data.Use.str.endswith("test")].copy().reset_index(drop=True)
    val = all_data[all_data.Use.eq("validation")].copy().reset_index(drop=True)
    joined = pd.concat([val, tests], ignore_index=True)
    vectors = embedding(joined, snapshot)
    metrics, labels, errors, score_stats = [], [], [], []
    for name in lock["evaluated_candidates"]:
        model = package["models"][name]
        decision = np.array(package["thresholds"][name])
        p = encode_partial(joined, model, snapshot) if "last_block" in model else from_features(model,vectors)
        for (use, lang), frame in joined.groupby(["Use", "language"]):
            pair = {"model": name, "split": use, "language": lang}
            y = target(frame).astype(int)
            probs = p[frame.index]
            pred = probs >= decision
            m, per, err = evaluate(frame.reset_index(), y, probs, decision, TOPICS)
            m.update(any_label_coverage=float(pred.any(1).mean()),
                     reference="AI-assisted provisional")
            metrics.append({**pair, **m})
            errors.extend({**pair, **e} for e in err)
            for j, row in enumerate(per):
                labels.append({**pair, **row})
                yp, pr = y[:,j], probs[:,j]
                precision, recall, ts = precision_recall_curve(yp, pr) if yp.any() else ([],[],[])
                def quantiles(a):
                    return np.quantile(a,[0,.25,.5,.75,1]).tolist() if len(a) else None
                score_stats.append({**pair, "label": TOPICS[j],
                                    "threshold": float(decision[j]),
                                    "positive_probability_distribution": quantiles(pr[yp==1]),
                                    "negative_probability_distribution": quantiles(pr[yp==0]),
                                    "average_precision": float(average_precision_score(yp,pr)) if yp.any() else None,
                                    "brier": float(brier_score_loss(yp,pr)),
                                    "false_negative_rate": row["fn"]/int(yp.sum()) if yp.any() else None,
                                    "false_positive_rate": row["fp"]/int((1-yp).sum()) if (~yp.astype(bool)).any() else None,
                                    "predicted_positive_rate": float(pred[:,j].mean()),
                                    "pr_curve": {"precision": np.asarray(precision).tolist(), "recall": np.asarray(recall).tolist(),
                                                 "threshold": np.asarray(ts).tolist()}})
    pd.DataFrame(metrics).to_csv(OUT / "evaluation.csv",index=False)
    pd.DataFrame(labels).to_csv(OUT / "per_class_confusion.csv",index=False)
    pd.DataFrame(errors).to_csv(OUT / "errors.csv",index=False)
    save_json(OUT / "probability_audit.json",score_stats)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","fit","score"])
    args = parser.parse_args()
    {"prepare": prepare, "fit": fit, "score": score_frozen}[args.action]()
