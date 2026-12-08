# Multilingual Sports Fan Feedback Classification Using Deep Learning

STAT 363 applied project. We study whether an English-trained or jointly trained classifier can identify several topics in Dallas Mavericks comments, including zero-shot transfer to Spanish and Portuguese. A comment can have more than one label. V5 is the final research checkpoint, with V3 and V4 retained for comparison.

## Data and labels

The original source is the [Dallas Mavericks Twitter Data for 2021–2022 Games](https://www.kaggle.com/datasets/alexhuggler/dallas-mavericks-twitter-data-for-20212022-games). Download the original CSV separately. Exact split manifests are retained locally pending redistribution permission. With authorized access to the manifests and source CSV, the same frozen splits can be restored. See [data/README.md](data/README.md) for restoration and sharing details.

| Topic | Scope |
|---|---|
| Player | Individual player performance, ability, behavior, honors, or comparison |
| Team | Team strength or season, coaching, tactics, rotations, or management |
| Transactions | Trades, signing, draft, extensions, or a player's move or retention |
| Game | A specific matchup, score, result, forecast, or event |
| Fan_Discussion | Support, reactions, viewing, tickets, or fan discussion |
| Other | Clearly related basketball content outside the five topics |

Relevance states are separate. Only records already marked Relevant receive topic scores. Predictions are suggestions for human review.

## Files

- `model.py` loads the pinned XLM-R encoder, mean-pools unpadded tokens, and loads the saved heads.
- `data_preprocessing.py` restores exact split text from a local CSV and checks split overlap.
- `baseline.py` replays the legacy character TF-IDF and logistic regression experiment in its original label space.
- `train.py` shows the V5-style frozen-encoder fit with capped positive BCE weights and validation early stopping.
- `evaluate.py` reports per-language and pooled precision, recall, F1, exact match, Hamming loss, and per-label confusion counts.
- `predict.py` handles individual or batch predictions.
- `models/` holds the original small checkpoint files and thresholds.
- `results/` contains recorded aggregate outcomes, and `experiments/` documents the historical paths.
- [`figures/`](figures/FIGURE_CAPTIONS.md) contains the five report figures and their captions.

## Set up

The verified environment used Python 3.12 on macOS with CPU PyTorch. Install the dependencies for your platform. XLM-R is downloaded from Hugging Face on the first online run, or read from the local cache when present. The encoder revision is pinned in `model.py`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data_preprocessing.py --raw /path/to/Mavericks.csv
```

## Evaluate the saved models

```sh
python evaluate.py --data local_data/test.csv --out outputs/v5_test --models V3-joint V4 V5
python evaluate.py --data local_data/human_test.csv --out outputs/human_test --models V3-English V3-joint V4 V5
python baseline.py --data local_data
```

The data preparation and evaluation commands require the seven authorized split manifests in `data/`. The first evaluation command uses AI-assisted V5 references: 113 scored natural and 218 scored challenge records. The second uses the historical human-verified reference: 66 scored of 78 candidates, with natural and challenge kept separate. V3-English is the same English-only model for English, Spanish, and Portuguese. V5's results on the human split are retrospective. Macro-F1 averages six labels equally. A class with zero positives gets F1 zero under the frozen rule, with an explicit flag that recall is not estimable.

## Fit a new head

```sh
python train.py --train local_data/train.csv --validation local_data/validation.csv --out outputs/refit
```

This illustrates the from-scratch training path for the head and writes a separate fit. It never overwrites the shipped checkpoint. It uses fresh embeddings, so ties, padding batch composition and library versions can affect training numerics. The original validation-only threshold selection and optimization variants are preserved in the historical code. This packaging pass verified the archived checkpoint, not a new fit or the full early fine-tuning runs.

## Predict

```sh
python predict.py --text "Dallas should re-sign Brunson." --relevance relevant
python predict.py --input comments.csv --output outputs/predictions.csv
```

CSV input has a `Text` column and optionally `Relevance` with Relevant, Exclude, Unclear, or Unknown. Missing status defaults to Unknown. Relevant rows get six scores, six decisions, and a review flag. Excluded and unresolved rows have blank topic scores. The tool has no validated automatic relevance filter or release rule.

## Main findings and limitations

V5 scored .597 Macro-F1 and .756 Micro-F1 on the new natural AI-reference test, and .680/.744 on the challenge test. The historical human-reference results were .456/.559 on natural and .619/.667 on challenge. The natural human result was lower than both historical comparison models by Macro-F1. The gain on targeted challenges does not establish a gain on the general stream. Team had only one validation positive in V5. Other and Transactions had only two and three positives in the new natural test. The scored natural subset is also subject to weak-label abstention.

## AI assistance

AI assisted with code organization, implementation, debugging, documentation, and parts of the annotation pipeline. AI-assisted and weak-template labels are tracked separately from the 78 user-confirmed annotations. The latter are the only human-verified test reference in this release. The repository retains failed experiments and uses the locked checkpoint for reproduction.
