# STAT 363 Figure Captions

All figures are 300 DPI PNGs with a white background and Times New Roman. Figures 4 and 5 use the historical human-confirmed reference. The separate V5 AI-assisted test references are not used in those figures.

## Figure 1 — Figure_1_V5_Model_Architecture.png

**Caption.** The frozen XLM-R encoder processes original-language comments. Masked mean pooling and feature standardization feed a 128-unit MLP that generates six sigmoid scores evaluated at locked thresholds.

**Source.** `STAT363_Final_Submission/model.py`, the V5 `model_lock.json`, and the existing `submission_materials/figures/v5_architecture.png`.

## Figure 2 — Figure_2_V1_Training_Validation_Loss.png

**Caption.** Training and validation binary cross-entropy for V1 full fine-tuning on 110, 194, and 360 English comments. The archived 110-comment run contains only one recorded epoch.

**Source.** The three training-history CSVs in `checkpoints/`, checked against `analysis363/results/final/history_*.csv`.

## Figure 3 — Figure_3_V5_Training_Validation_Loss.png

**Caption.** Weighted training BCE and unweighted validation BCE for the selected V5 MLP. The minimum validation loss occurred at epoch 13. Validation used 103 comments with AI-assisted reference labels.

**Source.** The `expanded` run in `analysis363/results/v5/training_log.json`, identified by `model_lock.json`.

## Figure 4 — Figure_4_Historical_Human_Confirmed_Comparison.png

**Caption.** Macro-F1 and Micro-F1 for frozen V3 joint, V4, and V5 models on historical human-confirmed comments, shown by language and pooled. The natural and challenge sets contain 42 and 24 relevant comments, respectively. This is a retrospective comparison.

**Source.** `analysis363/results/v5/capability_audit/historical_human_metrics.csv`, recomputed from the saved predictions and frozen human references.

## Figure 5 — Figure_5_V5_Human_Confirmed_Confusion_Matrices.png

**Caption.** One-vs-rest confusion matrices for the six V5 topics, pooled across languages and shown separately for the historical human-confirmed natural (n = 42) and challenge (n = 24) sets. Rows represent reference labels and columns represent model decisions.

**Source.** `analysis363/results/v5/capability_audit/historical_human_predictions.csv` and `analysis363/results/final_v3/human_verified_test.csv`. All matrix counts match `historical_human_per_class.csv`.

## Verified report statement

On the same 42 relevant comments in the historical human-confirmed natural set, the number of comments with more predicted labels than reference labels fell from **23/42 (54.8%)** for V4 to **7/42 (16.7%)** for V5. This counts comments with excess label cardinality.
