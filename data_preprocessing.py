"""Restore approved split rows locally from the original Kaggle export."""
import argparse
import hashlib
from pathlib import Path
import re
import unicodedata

import pandas as pd

from model import ROOT, COLS


def key(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"https?://\S+|@\w+|^rt\b", " ", text)
    return " ".join(re.findall(r"\w+", text))


def prepare(raw_path, folder):
    raw = pd.read_csv(raw_path, dtype={"Tweet Id": str}, usecols=["Tweet Id", "Text", "language"])
    raw = raw.dropna(subset=["Tweet Id", "Text"])
    raw["row_key"] = raw["Tweet Id"].map(key)
    raw = raw[raw.language.isin(["en", "es", "pt"])].drop_duplicates(["row_key", "Text"])
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted((ROOT / "data").glob("*_manifest.csv")):
        split = pd.read_csv(path, dtype={"row_key": str, "text_sha256": str})
        assert split.row_key.is_unique
        part = raw[raw.row_key.isin(split.row_key)].copy()
        # Text signatures select the original text when a source ID occurs twice.
        part["text_sha256"] = part.Text.map(key)
        found = split.merge(part[["row_key", "text_sha256", "Text"]],
                            on=["row_key", "text_sha256"], how="left", validate="one_to_one")
        if found.Text.isna().any():
            part["Text"] = part.Text.str.strip()
            part["text_sha256"] = part.Text.map(key)
            fallback = split[found.Text.isna().to_numpy()].merge(
                part[["row_key", "text_sha256", "Text"]].drop_duplicates(),
                on=["row_key", "text_sha256"], how="left", validate="one_to_one")
            found.loc[found.Text.isna(), "Text"] = fallback.Text.to_numpy()
        if found.Text.isna().any():
            raise ValueError(f"{path.name}: {found.Text.isna().sum()} text rows did not match the source")
        rel = found.Relevance.eq("Relevant")
        columns = (["Player", "Coaching", "Roster", "Game", "Fan_Experience", "Other"]
                   if path.name.startswith("baseline_") else COLS)
        assert found.loc[rel, columns].isin([0, 1]).all().all()
        assert found.loc[rel, columns].sum(axis=1).gt(0).all()
        assert found.loc[~rel, columns].isna().all().all()
        found.to_csv(folder / path.name.replace("_manifest", ""), index=False)
        print(f"{path.stem}: {len(found)} rows")
    splits = [pd.read_csv(folder / f"{name}.csv") for name in ("train", "validation", "test", "human_test")]
    ids = [set(frame.row_key) for frame in splits]
    texts = [set(frame.Text.map(normalized)) for frame in splits]
    for groups in (ids, texts):
        assert all(a.isdisjoint(b) for i, a in enumerate(groups) for b in groups[i + 1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "local_data")
    args = parser.parse_args()
    prepare(args.raw, args.out)
