## Main code, in order

1. `data_preprocessing.py` prepares the comments and labels for the model.
2. `baseline.py` runs the TF-IDF and logistic regression baseline.
3. `model.py` defines the XLM-R feature extraction and classification model.
4. `train.py` trains the classifier and records its validation performance.
5. `evaluate.py` scores the saved models and reports results by class and language.
6. `predict.py` uses the saved model to predict labels for new comments.
7. `requirements.txt` lists the Python packages used by the project.

V5 is the final model. `experiments/` contains the V1–V5 scripts. Saved models, scores, and report figures are in `models/`, `results/`, and `figures/`. See `data/README.md` for data access. AI tools assisted with coding and annotation.
