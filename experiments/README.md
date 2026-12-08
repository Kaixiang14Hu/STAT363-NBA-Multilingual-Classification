# Experiment record

The main entry points are in the root directory. The Python files here are read-only source snapshots from the research workspace. Their original relative data paths and dependencies are retained for provenance. They do not run as standalone scripts in this folder.

| Stage | What actually ran |
|---|---|
| V1 | English XLM-R fine-tuning on 110, 194 and 360 rows; iterative uncertainty/hybrid annotation; TF-IDF and one-vs-rest LR; frozen BCE and weighted BCE |
| V1 refinement | Frozen L2 heads with several regularization strengths and weights; threshold and review-risk analysis |
| V2 | Five-label mapping versus a newly trained five-label L2 head on the same English data |
| V3 | Six-theme redesign, 224 versus 254 English rows, frozen L2 and last-two-layer tuning, then frozen English and joint MLP comparisons |
| V4 | Targeted data, unweighted and capped BCE MLP, hard negatives, rare-class branches, and supported-class threshold comparison |
| V5 | 330 more candidate comments retained for training; hard-negative ratio and capped weights compared on new validation; locked test scored once |

The original 110-row checkpoint no longer reproduces its old validation probabilities. The archived result is preserved as historical. V3 partial tuning worsened validation BCE and did not fix the highlighted misses; the V4 separate rare-class heads did not beat the simpler model. These results remain in the aggregate tables. V6, focal loss in the final V5 comparison, and validated automatic relevance filtering were not performed.
