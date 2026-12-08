"""V3 historical audit, controlled A/B comparison, and local prediction."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import precision_score, recall_score
import torch
from transformers.utils import cached_file

from run import CONFIG, Encoder, HERE, LABELS, MODEL, ROOT, SPLITS, feature_cache, normalized, read, sha
from five_label.iterate import bce, evaluate, fit_direct, logits, save_json

OUT = HERE / "results" / "v3"
HOLDOUTS = tuple(CONFIG["holdouts"])
TRAIN = "en_train_iteration2"
TOPICS = ("Player", "Team", "Transactions", "Game", "Fan_Discussion", "Other")
CODES = "PTRGFO"
COLS = [f"V3_{label}" for label in TOPICS]
REGULARIZATION = (0.001, 0.01, 0.1)
# Text evidence is used alongside old positives; missing evidence triggers abstention
# in categories whose definitions shifted. These are audit heuristics, not gold labels.
PATTERNS = {
    "game": r"\b(game|games|tonight|last night|overtime|quarter|halftime|tipoff|buzzer|final score|won today|lost today|vs\.?|q[1-4]|[1-4]q|partido|jogo|hoje|ontem)\b|\b\d{2,3}\s*[-–:]\s*\d{2,3}\b",
    "team": r"\b(season|overall|over the season|this year|regular season|franchise history|temporada|época|standings|playoff seed)\b",
    "tactic": r"\b(coach(?:ing)?|rotation|lineup|rotations|substitution|subbing|bench(?:ed|ing)?|starting five|defensive scheme|tactic|quinteto|rotación|rotação|treinador|entrenador)\b",
    "transaction": r"\b(trad(?:e|es|ed|ing)|sign(?:ed|ing)?|re-sign|draft(?:ed|ing)?|free agenc\w+|free agent|waiv\w+|contract|traspaso|fichaj\w+|contrata\w+|troca|renova\w+)\b",
    "fan": r"\b(let.?s go|go mavs|love (?:you|my|the)|proud|mffl|fan(?:s)?|ticket(?:s)?|arena|broadcast|watch(?:ed|ing)?|viewing|stream|bought|jersey|crowd|announcers|commentator|support|amo|vamos|torc\w+|ingresso\w*|canal|transmis\w+|transmiç\w+|assistir)\b",
    "player_eval": r"\b(scored|points per game|played well|played badly|carried|player of the|career high|mvp|all.star|rebounds|assists)\b",
    "spam": r"\b(giveaway|promo code|discount code|follow and retweet|click to win|earn crypto)\b",
}
RX = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in PATTERNS.items()}


def historical(row):
    text = re.sub(r"https?://\S+|@\w+", " ", html.unescape(row["Text"]))
    evidence = {name for name, rx in RX.items() if rx.search(text)}
    if row["Relevance"] in ("Exclude", "Unclear"):
        if row["Relevance"] == "Exclude" and {"game", "player_eval"} <= evidence and "spam" not in evidence:
            return None, "Needs_Review", "Basketball news/data cue in old Exclude; possible recovery held out"
        if row["Relevance"] == "Exclude":
            return "X", "Draft", "Legacy Exclude retained; specific reason not recorded in source"
        return None, "Needs_Review", "Legacy relevance unclear; no V3 topic assigned"
    if row["Cohort"] == "New_Human_50":
        return None, "Needs_Review", "New row outside human-confirmed V3 set"
    if row["Cohort"] == "Unverified" or row["Relevance"] != "Relevant":
        return None, "Needs_Review", "Unverified source or unresolved relevance"
    old = {label for label in LABELS if pd.notna(row[label]) and float(row[label]) == 1}
    if "spam" in evidence:
        return None, "Needs_Review", "Promotional cue conflicts with old Relevant"
    topics = set()
    notes = []
    if "Player" in old:
        topics.add("P")
    if "Coaching" in old:
        topics.add("T")
    if "Game" in old:
        if "team" in evidence and "game" not in evidence:
            topics.add("T")
            notes.append("Old Game with season/team cue mapped Team")
        elif "game" in evidence:
            topics.add("G")
        else:
            return None, "Needs_Review", "Old Game lacks explicit game/season disambiguation"
    if "Roster" in old:
        if "transaction" in evidence:
            topics.add("R")
        elif "tactic" in evidence:
            topics.add("T")
            notes.append("Old Roster with rotation/tactic cue mapped Team")
        else:
            return None, "Needs_Review", "Old Roster has no transaction/rotation evidence"
    if "Fan_Experience" in old or "Other" in old:
        if "fan" in evidence and "player_eval" not in evidence:
            topics.add("F")
            notes.append("Fan/support/experience cue in old Fan_Experience or Other")
        elif "Fan_Experience" in old and "Other" not in old and "player_eval" in evidence:
            topics.add("P")
            notes.append("Explicit player-performance cue in old Fan_Experience")
        else:
            return None, "Needs_Review", "Old Fan_Experience/Other boundary unresolved"
    return "".join(code for code in CODES if code in topics), "Draft", "; ".join(notes) or "Legacy topic with V3 scope check"


def set_annotation(db, ix, codes, source, quality, reason, role):
    if codes:
        relevance = "Exclude" if codes == "X" else "Relevant"
    else:
        relevance = "Unresolved"
    db.loc[ix, ["V3_Relevance", "V3_Source", "V3_Quality", "V3_Reason", "V3_Role"]] = [
        relevance, source, quality, reason, role]
    if codes and codes != "X":
        db.loc[ix, COLS] = [int(code in codes) for code in CODES]


def annotation_master(frames):
    base = HERE / "results/five_label"
    db = read(base / "annotation_master.csv").set_index("Tweet Id", verify_integrity=True)
    assert len(db) == 1070
    old_topics = [*LABELS, *(col for col in db if col.startswith("Five_"))]
    db[old_topics] = db[old_topics].astype("Int64")
    blind_path = HERE / "results/refinement/blind_annotation_120.csv"
    manifest = json.loads((blind_path.parent / "blind_sample_manifest.json").read_text())
    assert sha(blind_path) == manifest["sample_sha256"]
    blind = read(blind_path)
    queue = read(base / "review_queue.csv").set_index("Source_Row", verify_integrity=True)
    confirmed = pd.read_csv(OUT / "confirmed_33.csv")
    assert len(confirmed) == 33 and confirmed.Source_Row.is_unique
    for col in COLS:
        db[col] = pd.Series(pd.NA, index=db.index, dtype="Int64")
    for col in ("V3_Relevance", "V3_Source", "V3_Quality", "V3_Reason", "V3_Role", "Confirmed_V3_Labels"):
        db[col] = ""
    for ix, row in db.iterrows():
        if row.Cohort == "Reserved_70":
            db.loc[ix, "V3_Role"] = "Reserved_Unannotated"
            continue
        codes, quality, reason = historical(row)
        set_annotation(db, ix, codes, "AI-assisted historical audit", quality, reason, "Historical")
    for row in confirmed.itertuples(index=False):
        original = blind.iloc[row.Source_Row - 1]
        q = queue.loc[row.Source_Row]
        ix = original["Tweet Id"]
        assert (q["Tweet Id"], q.Text, q.language) == (ix, original.Text, "en")
        assert db.loc[ix, "Source_Row"] == row.Source_Row and db.loc[ix, "Text"] == original.Text
        assert db.loc[ix, "Cohort"] == "New_Human_50" and db.loc[ix, "Relevance"] == "Relevant"
        code = row.Confirmed_V3_Labels
        assert code == "X" or set(code.split("+")) <= set(CODES)
        db.loc[ix, "Confirmed_V3_Labels"] = code
        reason = ("Excluded in confirmed V3 review; specific rationale not supplied"
                  if code == "X" else "Confirmed V3 protocol reference case")
        set_annotation(db, ix, code, "AI-assisted, Human-confirmed", "Human-confirmed", reason,
                       "Protocol_Development")
    # Complete the historical Other audit on the base training cohort only.
    # The generic screen cannot supply positive examples for this residual class.
    reread_path = OUT / "historical_other_reread.json"
    reread = {int(k): v for k, v in json.loads(reread_path.read_text()).items()}
    train_rows = frames[TRAIN]
    assert set(reread) == set(train_rows.index[train_rows.Other.eq(1)] + 1)
    for pos, code in reread.items():
        row = train_rows.iloc[pos - 1]
        ix = row["Tweet Id"]
        assert db.loc[ix, "Text"] == row["Text"]
        db.loc[ix, COLS] = pd.NA
        reason = ("Training-only text reread of old Other; ambiguous meaning" if code == "U"
                  else "Training-only text reread of old Other; V3 topics from explicit meaning")
        set_annotation(db, ix, None if code == "U" else code, "AI-assisted training text reread",
                       "Needs_Review" if code == "U" else "Draft", reason, "Historical")
    scope = json.loads((OUT / "exploratory_reference_codes.json").read_text())
    for name in HOLDOUTS:
        frame = frames[name]
        codes = scope[name].split()
        assert len(codes) == len(frame), (name, len(codes), len(frame))
        for row, code in zip(frame.to_dict("records"), codes):
            ix = row["Tweet Id"]
            assert db.loc[ix, "V3_Role"] == "Historical"
            assert db.loc[ix, "Text"] == row["Text"]
            assert code in {"X", "U"} or set(code) <= set(CODES)
            db.loc[ix, COLS] = pd.NA
            reason = "Assistant semantic reread of frozen text before model fitting"
            if code == "X":
                reason = "Assistant excluded promotional or context-inadequate text"
            if code == "U":
                reason = "Context/meaning insufficient for exploratory reference"
            set_annotation(db, ix, None if code == "U" else code, "AI-assisted text reread",
                           "Needs_Review" if code == "U" else "Draft", reason, name)
    assert db.loc[db.V3_Relevance.ne("Relevant"), COLS].isna().all().all()
    assert db.loc[db.V3_Relevance.eq("Relevant"), COLS].sum(axis=1).gt(0).all()
    confirmed_rows = db[db.V3_Quality.eq("Human-confirmed")]
    assert confirmed_rows.V3_Relevance.value_counts().to_dict() == {"Relevant": 30, "Exclude": 3}
    assert db.Normalized_Text.dropna().ne("").all()
    assert db.Normalized_Text.dropna().is_unique
    db.to_csv(OUT / "annotation_master.csv")
    return db


def leakage_check(train, heldout):
    from sklearn.feature_extraction.text import TfidfVectorizer
    a, b = (frame.Text.map(normalized) for frame in (train, heldout))
    assert train["Tweet Id"].is_unique and a.is_unique
    assert not set(train["Tweet Id"]) & set(heldout["Tweet Id"])
    assert not set(a) & set(b)
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(pd.concat([a, b]))
    similarity = (matrix[:len(a)] @ matrix[len(a):].T).tocoo()
    return [{"train_id": train["Tweet Id"].iloc[i], "holdout_id": heldout["Tweet Id"].iloc[j],
             "similarity": float(value)} for i, j, value in
            zip(similarity.row, similarity.col, similarity.data) if value >= 0.85]


def label_summary(frame):
    y = frame[COLS].to_numpy(dtype=int)
    counts = y.sum(0)
    return {"n": len(y), "counts": dict(zip(TOPICS, counts.tolist())),
            "prevalence": dict(zip(TOPICS, (counts / len(y)).tolist())) if len(y) else {},
            "co_occurrence": pd.DataFrame(y.T @ y, columns=TOPICS, index=TOPICS).to_dict("index")}


def run():
    start = perf_counter()
    torch.set_num_threads(CONFIG["cpu_threads"])
    lock = json.loads((HERE / "frozen.sha256.json").read_text())
    assert all(sha(ROOT / path) == digest for path, digest in lock.items())
    frames = {name: read(SPLITS / f"{name}.csv") for name in (TRAIN, *HOLDOUTS)}
    db = annotation_master(frames)
    base = db.loc[frames[TRAIN]["Tweet Id"]]
    assert base.language.eq("en").all() and base.V3_Role.eq("Historical").all()
    confirmed = db.loc[db.V3_Quality.eq("Human-confirmed") & db.V3_Relevance.eq("Relevant")]
    assert len(confirmed) == 30 and confirmed.language.eq("en").all()
    eligible = base.V3_Relevance.eq("Relevant") & base.V3_Quality.eq("Draft")
    main = base[eligible.to_numpy()]
    heldout = pd.concat([frames[name] for name in HOLDOUTS], ignore_index=True)
    # Screen even unresolved/excluded holdout records, since they remain in the frozen sets.
    combined = pd.concat([main, confirmed]).reset_index()
    near = leakage_check(combined, heldout)
    flagged = {row["train_id"] for row in near}
    assert not flagged & set(confirmed.index), "Confirmed sample needs near-duplicate adjudication"
    main = main[~main.index.isin(flagged)]
    train = {"V3-A": main, "V3-B": pd.concat([main, confirmed])}
    with_stats = {name: frame.loc[frame.V3_Relevance.eq("Relevant")] for name, frame in
                  ((name, db.loc[frames[name]["Tweet Id"]]) for name in HOLDOUTS)}
    assert with_stats["en_val"].language.eq("en").all()
    db.loc[main.index, "V3_Role"] = "V3_A_and_B_Historical_Train"
    db.loc[confirmed.index, "V3_Role"] = "V3_B_Confirmed_Train"
    db.loc[list(flagged), "V3_Role"] = "Near_Duplicate_Training_Excluded"
    db.to_csv(OUT / "annotation_master.csv")
    pd.DataFrame(near, columns=["train_id", "holdout_id", "similarity"]).to_csv(
        OUT / "near_duplicates.csv", index=False)
    joint_candidates = db.loc[db.language.isin(["es", "pt"]) & db.V3_Role.eq("Historical")
                              & db.V3_Relevance.eq("Relevant") & db.V3_Quality.eq("Draft")]
    group_counts = db.groupby(["language", "V3_Quality", "V3_Relevance"], dropna=False).size()
    historical_holdout_ids = set(heldout["Tweet Id"])
    outside = db[(~db.index.isin(historical_holdout_ids)) & db.language.isin(["es", "pt"])
                 & db.Annotation_Source.eq("Human_Reviewed") & db.Relevance.eq("Relevant")]
    save_json(OUT / "data_audit.json", {
        "master_n": len(db), "duplicate_ids": 0, "duplicate_normalized_text": 0,
        "confirmed_n": 33, "confirmed_relevant": len(confirmed), "confirmed_excluded": 3,
        "historical_base_total": len(base), "historical_relevance": base.V3_Relevance.value_counts().to_dict(),
        "historical_base_not_used_reasons": base.loc[~base.index.isin(main.index)].V3_Reason.value_counts().to_dict(),
        "near_duplicate_training_ids_removed": sorted(flagged),
        "reserved_unannotated": db[db.V3_Role.eq("Reserved_Unannotated")].language.value_counts().to_dict(),
        "old_exclude_possible_recovery": int(db.V3_Reason.str.startswith("Basketball news/data cue").sum()),
        "counts_by_language_quality_relevance": [
            {"language": lang, "quality": q, "relevance": status, "count": int(n)}
            for (lang, q, status), n in group_counts.items()],
        "historical_v1_reviewed_outside_holdouts": outside.language.value_counts().to_dict(),
        "joint_v3_draft_candidates_outside_holdouts": joint_candidates.language.value_counts().to_dict(),
        "joint_human_confirmed_targets": {"es": 0, "pt": 0},
        "evaluation_retained": {name: len(frame) for name, frame in with_stats.items()},
        "frozen_sha256": lock, "v2_master_sha256": sha(HERE / "results/five_label/annotation_master.csv"),
        "confirmed_sha256": sha(OUT / "confirmed_33.csv"),
        "historical_other_reread_sha256": sha(OUT / "historical_other_reread.json"),
        "exploratory_reference_sha256": sha(OUT / "exploratory_reference_codes.json"),
    })
    save_json(OUT / "label_statistics.json", {
        "by_training_and_reference_split": {key: label_summary(frame)
                                           for key, frame in {**train, **with_stats}.items()},
        "by_language_and_quality_relevant": {
            f"{lang}/{quality}": label_summary(frame)
            for (lang, quality), frame in db[db.V3_Relevance.eq("Relevant")].groupby(["language", "V3_Quality"])
        }
    })

    snapshot = Path(cached_file(MODEL, "config.json", local_files_only=True)).parent
    features = feature_cache({key: frames[key] for key in (TRAIN, "en_val")}, "cpu", OUT)
    index = pd.Index(frames[TRAIN]["Tweet Id"])
    train_x = features[TRAIN][index.get_indexer(main.index)]
    val = with_stats["en_val"]
    val_idx = pd.Index(frames["en_val"]["Tweet Id"]).get_indexer(val.index)
    val_x = features["en_val"][val_idx]
    vy = val[COLS].to_numpy(dtype=int)
    key = hashlib.sha256(json.dumps({"revision": snapshot.name, "max_length": CONFIG["max_length"],
                                     "torch": torch.__version__,
                                     "records": list(zip(confirmed.index, confirmed.Text))},
                                    ensure_ascii=False).encode()).hexdigest()[:20]
    new_cache = HERE / "cache" / f"v3_confirmed-{key}.npy"
    if not new_cache.exists():
        temp = OUT / f"{key}.npy"
        np.save(temp, Encoder("cpu", snapshot=snapshot)(confirmed))
        temp.replace(new_cache)
    new_x = np.load(new_cache, allow_pickle=False)
    assert new_x.shape == (len(confirmed), train_x.shape[1]) and np.isfinite(new_x).all()

    def metric_row(name, split, probability, threshold, c):
        frame = with_stats[split].reset_index()
        truth = frame[COLS].to_numpy(dtype=int)
        m, by_label, errors = evaluate(frame, truth, probability, threshold, TOPICS)
        pred = probability >= threshold
        m.update(micro_precision=precision_score(truth, pred, average="micro", zero_division=0),
                 micro_recall=recall_score(truth, pred, average="micro", zero_division=0))
        identity = {"model": name, "split": split, "C": c, "threshold": threshold}
        return {**identity, **m}, [{**identity, **item} for item in by_label], [
            {**identity, **item} for item in errors]

    train_features = {"V3-A": train_x, "V3-B": np.vstack([train_x, new_x])}
    candidates, grid, choice = {}, [], {}
    for name, x in train_features.items():
        y = train[name][COLS].to_numpy(dtype=int)
        assert ((y.sum(axis=0) > 0) & (y.sum(axis=0) < len(y))).all(), name
        for c in REGULARIZATION:
            began = perf_counter()
            head, trace = fit_direct(x, y, val_x, vy, c=c)
            seconds = perf_counter() - began
            z = logits(val_x, head)
            candidates[(name, c)] = (head, trace, seconds)
            for threshold in CONFIG["thresholds"]:
                row, _, _ = metric_row(name, "en_val", expit(z), threshold, c)
                grid.append({**row, "validation_bce": bce(vy, z)})
        ranked = sorted((row for row in grid if row["model"] == name), key=lambda row: (
            -row["macro_f1"], -row["micro_f1"], row["validation_bce"],
            abs(np.log10(row["C"] / 0.01)), abs(row["threshold"] - 0.15), row["threshold"]))
        choice[name] = ranked[0]
    selected = max(choice, key=lambda name: (choice[name]["macro_f1"], choice[name]["micro_f1"],
                                            -choice[name]["validation_bce"], name == "V3-A"))
    save_json(OUT / "selection.json", {
        "candidate": selected, "individually_tuned": choice,
        "controlled_comparison": {"C": 0.01, "threshold": choice["V3-A"]["threshold"]},
        "rule": "English validation macro-F1, micro-F1, BCE, distance to C=0.01, distance to 0.15, lower threshold; prefer A on final exact tie",
        "checkpoint": "Converged fixed logistic objective",
        "reference": "AI-assisted text reread, separate from fitted predictions; exploratory only",
        "V3-C": "Not run: zero human-confirmed Spanish and Portuguese V3 labels and no unseen independent V3 evaluation set"
    })
    pd.DataFrame(grid).to_csv(OUT / "validation_grid.csv", index=False)
    winner, _, _ = candidates[(selected, choice[selected]["C"])]
    np.savez_compressed(OUT / "model.npz", **winner)
    save_json(OUT / "model.json", {
        "candidate": selected, "encoder": MODEL, "encoder_revision": snapshot.name, "labels": TOPICS,
        "threshold": choice[selected]["threshold"], "C": choice[selected]["C"],
        "max_length": CONFIG["max_length"], "train_rows": len(train[selected]),
        "pooling": "attention-mask mean", "auto_release": False
    })

    features.update(feature_cache({key: frames[key] for key in HOLDOUTS if key != "en_val"}, "cpu", OUT))
    split_features = {name: features[name][pd.Index(frames[name]["Tweet Id"]).get_indexer(frame.index)]
                      for name, frame in with_stats.items()}
    metrics, labels, errors, curves = [], [], [], []
    for name in train:
        fixed = (0.01, choice["V3-A"]["threshold"])
        tuned = (choice[name]["C"], choice[name]["threshold"])
        for c in sorted({fixed[0], tuned[0]}):
            _, trace, _ = candidates[name, c]
            curves.extend({"model": name, "C": c, **item} for item in trace)
        for rule, (c, threshold) in (("controlled", fixed), ("validation_tuned", tuned)):
            head, _, _ = candidates[name, c]
            for split, x in split_features.items():
                prob = expit(logits(x, head))
                row, per_label, err = metric_row(name, split, prob, threshold, c)
                metrics.append({"rule": rule, "original_n": len(frames[split]), **row})
                labels.extend({"rule": rule, **item} for item in per_label)
                errors.extend({"rule": rule, **item} for item in err)
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(labels).to_csv(OUT / "per_class_confusion.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT / "errors.csv", index=False)
    trace = pd.DataFrame(curves)
    trace.to_csv(OUT / "training_validation_curves.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, name in zip(axes, train):
        curve = trace[(trace.model == name) & (trace.C == choice[name]["C"])]
        ax.plot(curve.iteration, curve.train_bce, label="Training BCE")
        ax.plot(curve.iteration, curve.validation_bce, label="Validation BCE")
        ax.set(title=f"{name}, C={choice[name]['C']:g}", xlabel="L-BFGS iteration")
        ax.legend()
    axes[0].set_ylabel("Unweighted BCE")
    fig.savefig(OUT / "training_validation_curves.png", dpi=160)
    plt.close(fig)
    save_json(OUT / "experiment_log.json", {
        "V3-A": {"observation": "V2 merge had no reliable benefit; historical topic scope changed",
                 "modification": "Screen historical six-label rows against V3 definitions; frozen L2 head",
                 "expected_effect": "Provide English-only V3 reference without new examples",
                 "actual_result": [row for row in metrics if row["model"] == "V3-A"],
                 "limitations": "Training labels screened by text rules and remain draft; reduced historic cohort"},
        "V3-B": {"observation": "30 confirmed in-domain English cases available",
                 "modification": "Append exactly 30 cases to A; same embeddings and model family",
                 "expected_effect": "Test whether targeted confirmed examples help V3 decisions",
                 "actual_result": [row for row in metrics if row["model"] == "V3-B"],
                 "limitations": "Cases informed protocol; small AI-assisted validation/holdouts"},
        "V3-C": "Not fit: no V3-human-confirmed Spanish/Portuguese training labels and no independent V3 evaluation set",
        "fit_seconds": {f"{name}/C={c:g}": seconds for (name, c), (_, _, seconds) in candidates.items()},
        "wall_seconds": perf_counter() - start
    })
    print(pd.DataFrame(metrics).to_string(index=False))


def diagnose():
    """Reproduce saved V3-B decisions from its logits, without refitting."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    db = read(OUT / "annotation_master.csv").set_index("Tweet Id", verify_integrity=True)
    frames = {name: read(SPLITS / f"{name}.csv") for name in (TRAIN, *HOLDOUTS)}
    frozen = json.loads((HERE / "frozen.sha256.json").read_text())
    assert all(sha(ROOT / name) == digest for name, digest in frozen.items())
    meta = json.loads((OUT / "model.json").read_text())
    assert meta["candidate"] == "V3-B"
    with np.load(OUT / "model.npz", allow_pickle=False) as bundle:
        model = dict(bundle)
    train = db[db.V3_Role.isin(["V3_A_and_B_Historical_Train", "V3_B_Confirmed_Train"])]
    assert len(train) == meta["train_rows"] == 254
    reference = {split: db.loc[frames[split]["Tweet Id"]].query("V3_Relevance == 'Relevant'")
                 for split in HOLDOUTS}
    counts = []
    for split, subset in {"V3-B training": train, **reference}.items():
        for label, col in zip(TOPICS, COLS):
            positive = int(subset[col].sum())
            counts.append({"split": split, "label": label, "n": len(subset),
                           "positive": positive, "negative": len(subset) - positive})
    original = frames[TRAIN].set_index("Tweet Id")
    kept = db.loc[original.index, "V3_Role"].eq("V3_A_and_B_Historical_Train")
    excluded = db.loc[original.index[~kept], ["Text", "V3_Reason", "V3_Quality"]].join(
        original.loc[~kept, LABELS])
    assert len(excluded) == 136 and excluded.V3_Quality.eq("Needs_Review").all()
    reason_counts = excluded.groupby("V3_Reason").size().to_dict()
    losses = {label: {"original_positive": int(original[label].sum()),
                      "retained_old_positive": int(original.loc[kept, label].sum()),
                      "withheld_old_positive": int(excluded[label].sum())} for label in LABELS}
    by_reason = {reason: {label: int(group[label].sum()) for label in LABELS}
                 for reason, group in excluded.groupby("V3_Reason")}
    excluded.to_csv(OUT / "diagnostic_excluded_136.csv")

    torch.set_num_threads(CONFIG["cpu_threads"])
    split_frames = {name: frames[name] for name in HOLDOUTS}
    features = feature_cache(split_frames, "cpu", OUT)
    reports, details = [], []
    confusion = pd.read_csv(OUT / "per_class_confusion.csv")
    confusion = confusion[(confusion.model == "V3-B") & (confusion.rule == "validation_tuned")]
    focus = {("pt_test", "Team"), ("pt_test", "Game"), ("en_test", "Transactions")}
    for split, subset in reference.items():
        order = pd.Index(frames[split]["Tweet Id"]).get_indexer(subset.index)
        assert (order >= 0).all()
        all_logits = logits(features[split][order], model)
        for i, (label, col) in enumerate(zip(TOPICS, COLS)):
            y = subset[col].to_numpy(dtype=int)
            z = all_logits[:, i]
            prob = expit(z)
            pos, neg = prob[y == 1], prob[y == 0]
            pred = prob >= meta["threshold"]
            prior = confusion[(confusion.split == split) & (confusion.label == label)].iloc[0]
            assert int((pred & (y == 1)).sum()) == prior.tp
            assert int((pred & (y == 0)).sum()) == prior.fp
            def distribution(values):
                return dict(zip(["min", "q25", "median", "q75", "max"],
                                np.quantile(values, [0, .25, .5, .75, 1]).tolist())) if len(values) else None
            sensitivity = []
            for threshold in (0.45, 0.35, 0.15):
                above = prob >= threshold
                tp, fp = int((above & (y == 1)).sum()), int((above & (y == 0)).sum())
                sensitivity.append({"threshold": threshold, "tp": tp, "fp": fp,
                                    "fn": int(y.sum()) - tp,
                                    "precision": tp / (tp + fp) if tp + fp else None,
                                    "recall": tp / int(y.sum()) if y.sum() else None})
            reports.append({"split": split, "label": label,
                            "positive_prob": distribution(pos), "negative_prob": distribution(neg),
                            "positive_logit": distribution(z[y == 1]),
                            "negative_logit": distribution(z[y == 0]),
                            "roc_auc": float(roc_auc_score(y, prob)) if len(pos) and len(neg) else None,
                            "average_precision": float(average_precision_score(y, prob))
                            if len(pos) and len(neg) else None,
                            "sensitivity_descriptive_only": sensitivity})
            if (split, label) in focus:
                for j, (tid, row) in enumerate(subset.iterrows()):
                    details.append({"split": split, "label": label, "Tweet Id": tid, "Text": row.Text,
                                    "reference": y[j], "logit": z[j], "probability": prob[j],
                                    "prediction_at_0.45": int(pred[j]),
                                    "reference_status": row.V3_Source})
    pd.DataFrame(details).to_csv(OUT / "diagnostic_focus_scores.csv", index=False)
    save_json(OUT / "diagnostics.json", {
        "scope": "Previously viewed exploratory splits with AI-assisted references; no fitting",
        "fixed_threshold": meta["threshold"], "fixed_threshold_logit": float(np.log(.45 / .55)),
        "distribution": counts, "scores": reports,
        "withheld_136": {"reasons": reason_counts, "old_positive_by_label": losses,
                         "old_positive_by_reason": by_reason},
    })


def partial_fine_tune():
    """Run one matched-data experiment that updates the last two Transformer blocks."""
    from torch import nn
    from sklearn.metrics import precision_score, recall_score

    output = OUT / "partial_fine_tuning"
    output.mkdir(exist_ok=False)
    start = perf_counter()
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(CONFIG["cpu_threads"])
    db = read(OUT / "annotation_master.csv").set_index("Tweet Id", verify_integrity=True)
    frames = {name: read(SPLITS / f"{name}.csv") for name in HOLDOUTS}
    frozen = json.loads((HERE / "frozen.sha256.json").read_text())
    assert all(sha(ROOT / path) == digest for path, digest in frozen.items())
    train = db[db.V3_Role.isin(["V3_A_and_B_Historical_Train", "V3_B_Confirmed_Train"])]
    ref = {name: db.loc[frame["Tweet Id"]].query("V3_Relevance == 'Relevant'")
           for name, frame in frames.items()}
    val = ref["en_val"]
    assert len(train) == 254 and len(val) == 11
    assert train.language.eq("en").all() and val.language.eq("en").all()
    meta = json.loads((OUT / "model.json").read_text())
    snapshot = Path(cached_file(meta["encoder"], "config.json", revision=meta["encoder_revision"],
                                local_files_only=True)).parent
    bundle = Encoder("cpu", snapshot=snapshot)
    encoder, tokenizer = bundle.encoder, bundle.tokenizer
    blocks = encoder.encoder.layer[-2:]
    blocks.requires_grad_(True)
    # Keep encoder dropout disabled throughout, matching the frozen feature path.
    with np.load(OUT / "model.npz", allow_pickle=False) as head:
        mean = torch.from_numpy(head["mean"]).float()
        scale = torch.from_numpy(head["scale"]).float()
        classifier = nn.Linear(len(mean), len(TOPICS))
        with torch.no_grad():
            classifier.weight.copy_(torch.from_numpy(head["weight"]))
            classifier.bias.copy_(torch.from_numpy(head["bias"]))
    encoder_parameters = [param for param in encoder.parameters() if param.requires_grad]
    assert encoder_parameters and not encoder.embeddings.word_embeddings.weight.requires_grad
    first_weight_before = encoder_parameters[0].detach().clone()
    optimizer = torch.optim.AdamW([{"params": encoder_parameters, "lr": 1e-5},
                                   {"params": classifier.parameters(), "lr": 1e-4}], weight_decay=0.01)
    criterion = nn.BCEWithLogitsLoss()
    batch_size = CONFIG["batch_size"]

    def batches(frame, order):
        for start in range(0, len(frame), batch_size):
            sub = frame.iloc[order[start:start + batch_size]]
            tokens = tokenizer(sub.Text.tolist(), padding=True, truncation=True,
                               max_length=CONFIG["max_length"], return_tensors="pt")
            yield tokens, torch.tensor(sub[COLS].to_numpy(dtype=np.float32))

    def forward(tokens):
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return classifier((pooled - mean) / scale)

    @torch.no_grad()
    def score(frame):
        return torch.cat([forward(tokens) for tokens, _ in batches(frame, np.arange(len(frame)))]).numpy()

    truth = val[COLS].to_numpy(dtype=int)
    initial = score(val)
    cached = feature_cache({"en_val": frames["en_val"]}, "cpu", output)["en_val"]
    vpos = pd.Index(frames["en_val"]["Tweet Id"]).get_indexer(val.index)
    with np.load(OUT / "model.npz", allow_pickle=False) as head:
        expected = logits(cached[vpos], head)
    initial_max_delta = float(np.abs(initial - expected).max())
    assert initial_max_delta < 2e-4, initial_max_delta
    history = [{"epoch": 0, "val_bce": bce(truth, initial)}]
    best, wait = float("inf"), 0
    for epoch in range(1, 4):
        began = perf_counter()
        total = 0.0
        for tokens, y in batches(train, torch.randperm(len(train)).numpy()):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(forward(tokens), y)
            loss.backward()
            nn.utils.clip_grad_norm_([*encoder_parameters, *classifier.parameters()], 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        z = score(val)
        val_loss = bce(truth, z)
        row = {"epoch": epoch, "train_bce": total / len(train), "val_bce": val_loss,
               "seconds": perf_counter()-began}
        history.append(row)
        print(row, flush=True)
        if val_loss < best - 1e-4:
            best, wait = val_loss, 0
            best_epoch = epoch
            best_state = {"blocks": {k: v.clone() for k, v in blocks.state_dict().items()},
                          "head": {k: v.clone() for k, v in classifier.state_dict().items()},
                          "mean": mean, "scale": scale}
        else:
            wait += 1
            if wait >= 1:
                break
    blocks.load_state_dict(best_state["blocks"])
    classifier.load_state_dict(best_state["head"])
    change_norm = float(torch.linalg.vector_norm(encoder_parameters[0].detach()-first_weight_before))
    assert change_norm > 0
    prob = expit(score(val))
    rows = []
    for threshold in CONFIG["thresholds"]:
        stats, _, _ = evaluate(val.reset_index(), truth, prob, threshold, TOPICS)
        rows.append({"threshold": threshold, **stats})
    operating_point = max(rows, key=lambda row: (row["macro_f1"], row["micro_f1"],
                                                 -abs(row["threshold"] - 0.45), -row["threshold"]))
    threshold = operating_point["threshold"]
    torch.save(best_state, output / "checkpoint.pt")
    save_json(output / "training.json", {
        "history": history, "best_epoch": best_epoch, "threshold_search": rows,
        "selected_threshold": threshold, "fixed_comparison_threshold": 0.45,
        "num_trainable_encoder_parameters": sum(param.numel() for param in encoder_parameters),
        "encoder_weight_delta_norm": change_norm, "initial_logit_delta": initial_max_delta,
        "train_n": len(train), "validation_n": len(val), "encoder_lr": 1e-5, "head_lr": 1e-4,
        "weight_decay": 0.01, "batch_size": batch_size, "seconds": perf_counter()-start,
        "loss": "unweighted BCEWithLogitsLoss", "encoder_revision": snapshot.name,
        "checkpoint_rule": "minimum English validation BCE among trained epochs with 1-epoch patience",
        "threshold_rule": "English validation Macro-F1, then Micro-F1, then nearest 0.45",
        "per_class_thresholds": "Not fitted: English validation has 1 Transactions and 1 Other",
        "full_fine_tuning": "Not run: CPU only, 8 GB unified memory and about 32% memory free before training",
        "multilingual_joint": "Deferred: no verified target-language labels and independent evaluation",
        "observation": "Severe Team, Game and Transactions misses in frozen candidate",
        "modification": "Unfreeze last two blocks and train on identical English examples",
        "expected_effect": "Better positive/negative separation without more false positives",
        "limitations": "Small AI-assisted validation and exploratory references; terminal backbone and head jointly updated"
    })

    features = feature_cache(frames, "cpu", output)
    metrics, per_class = [], []
    for split, frame in ref.items():
        y = frame[COLS].to_numpy(dtype=int)
        idx = pd.Index(frames[split]["Tweet Id"]).get_indexer(frame.index)
        with np.load(OUT / "model.npz", allow_pickle=False) as head:
            baseline = expit(logits(features[split][idx], head))
        partial = expit(score(frame))
        for name, probs, rules in [
            ("Frozen-L2", baseline, [("matched", 0.45)]),
            ("Partial-last2", partial, [("matched", 0.45), ("val_selected", threshold)]),
        ]:
            for rule, t in rules:
                stat, labels, _ = evaluate(frame.reset_index(), y, probs, t, TOPICS)
                pred = probs >= t
                identity = {"model": name, "split": split, "rule": rule, "threshold": t}
                metrics.append({**identity, **stat,
                                "precision": precision_score(y, pred, average="micro", zero_division=0),
                                "recall": recall_score(y, pred, average="micro", zero_division=0)})
                for i, label in enumerate(labels):
                    pos, neg = probs[y[:, i] == 1, i], probs[y[:, i] == 0, i]
                    per_class.append({**identity, **label,
                                      "positive_median_prob": float(np.median(pos)) if len(pos) else None,
                                      "negative_median_prob": float(np.median(neg)) if len(neg) else None,
                                      "positive_max_prob": float(pos.max()) if len(pos) else None})
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(output / "per_class.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


def predict(texts, input_path):
    meta = json.loads((OUT / "model.json").read_text())
    assert meta["max_length"] == CONFIG["max_length"] and tuple(meta["labels"]) == TOPICS
    frame = read(input_path) if input_path else pd.DataFrame({"Text": texts})
    if "Text" not in frame or frame.empty or frame.Text.fillna("").str.strip().eq("").any():
        raise ValueError("Provide a nonempty Text column without blank rows")
    snapshot = Path(cached_file(meta["encoder"], "config.json", revision=meta["encoder_revision"],
                                local_files_only=True)).parent
    torch.set_num_threads(CONFIG["cpu_threads"])
    embeddings = Encoder("cpu", snapshot=snapshot)(frame)
    with np.load(OUT / "model.npz", allow_pickle=False) as model:
        probs = expit(logits(embeddings, model))
    decisions = probs >= meta["threshold"]
    for i, label in enumerate(TOPICS):
        frame[f"Probability_{label}"] = probs[:, i]
        frame[f"Predicted_{label}"] = decisions[:, i].astype(int)
    frame["Predicted_Labels"] = ["|".join(label for label, active in zip(TOPICS, row) if active)
                                 for row in decisions]
    frame["Needs_Review"] = True
    frame.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--text", action="append")
    modes.add_argument("--input", type=Path)
    modes.add_argument("--diagnose", action="store_true")
    modes.add_argument("--partial-fine-tune", action="store_true")
    args = parser.parse_args()
    if args.diagnose:
        diagnose()
    elif args.partial_fine_tune:
        partial_fine_tune()
    elif args.text or args.input:
        predict(args.text, args.input)
    else:
        run()
