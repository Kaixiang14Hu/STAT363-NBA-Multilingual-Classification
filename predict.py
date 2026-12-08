"""Score comments previously confirmed to be relevant."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from model import LABELS, Encoder, load_model, probabilities


def predict(frame, default_relevance="unknown"):
    frame = frame.copy()
    if "Text" not in frame or frame.empty or frame.Text.fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("Provide nonempty text in every row")
    status = frame.get("Relevance", pd.Series(default_relevance, index=frame.index))
    status = status.fillna("unknown").astype(str).str.strip().str.casefold().replace({"": "unknown"})
    if not status.isin(["relevant", "exclude", "unclear", "unknown"]).all():
        raise ValueError("Use Relevant, Exclude, Unclear or Unknown")
    use = status.eq("relevant")
    frame["Relevance_Status"] = status.str.capitalize()
    frame["Needs_Review"] = status.ne("exclude")
    frame["Predicted_Labels"] = ""
    frame["Review_Reason"] = np.where(status.eq("exclude"), "Excluded per supplied relevance",
                                      "Confirm relevance before topic scoring")
    for label in LABELS:
        frame[f"Probability_{label}"] = np.nan
        frame[f"Predicted_{label}"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    if use.any():
        model = load_model("V5")
        p = probabilities(model, Encoder().encode(frame.loc[use, "Text"].astype(str).tolist()))
        pred = p >= model["thresholds"]
        frame.loc[use, "Predicted_Labels"] = ["|".join(np.array(LABELS)[row]) for row in pred]
        frame.loc[use, "Review_Reason"] = np.where(pred.any(1), "Verify candidate labels",
                                                  "No theme reached its threshold")
        for j, label in enumerate(LABELS):
            frame.loc[use, f"Probability_{label}"] = p[:, j]
            frame.loc[use, f"Predicted_{label}"] = pred[:, j].astype(int)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", action="append")
    inputs.add_argument("--input", type=Path)
    parser.add_argument("--relevance", default="unknown", choices=["relevant", "exclude", "unclear", "unknown"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frame = (pd.DataFrame({"Text": args.text}) if args.text
             else pd.read_csv(args.input, dtype={"Tweet Id": str}))
    result = predict(frame, args.relevance)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            result.to_csv(handle, index=False)
    else:
        result.to_csv(sys.stdout, index=False)
