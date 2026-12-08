"""Replay the V1 character TF-IDF and one-vs-rest logistic regression baseline."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier

LABELS = ["Player", "Coaching", "Roster", "Game", "Fan_Experience", "Other"]


def run(train, val, test):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    model = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=363))
    model.fit(vectorizer.fit_transform(train.Text), train[LABELS])
    for name, frame in [("validation", val), ("English test", test)]:
        y = frame[LABELS].to_numpy()
        pred = model.predict_proba(vectorizer.transform(frame.Text)) >= .35
        print(f"{name} | n {len(y)} | macro {f1_score(y, pred, average='macro', zero_division=0):.6f}"
              f" | micro {f1_score(y, pred, average='micro', zero_division=0):.6f}")
        p, r, f1, n = precision_recall_fscore_support(y, pred, zero_division=0)
        print(pd.DataFrame(dict(label=LABELS, precision=p, recall=r, f1=f1, support=n)).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    run(*(pd.read_csv(args.data / f"baseline_{name}.csv") for name in ("train", "validation", "test")))
