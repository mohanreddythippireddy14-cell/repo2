# Novartis progression ranking

Reproducible CPU entries for the [Novartis competition](https://www.kaggle.com/competitions/novartis-breastcancer). These are research experiments for the competition. They have no clinical validation.

## Reproduction

After accepting the [competition rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules), create a private Kaggle Python script, attach only this competition, disable internet and accelerators, and paste one of the standalone scripts below. Each script checks the training hash and patient split, runs five folds, fits on the development patients and generates submission.csv, diagnostics.json and model.json. The boosted script also saves three tree files. Keep all data and generated outputs private.

| Script | Comparison | Registry C | Public score |
| --- | --- | ---: | ---: |
| [baseline.py](baseline.py) | Ridge Cox on baseline categories | 0.6110 | 0.64 |
| [history_cox.py](history_cox.py) | Added visit summaries | 0.6087 | Skipped |
| [clinical_cox.py](clinical_cox.py) | Compact disease and prior treatment history | 0.6275 | 0.67 |
| [boost.py](boost.py) | Three shallow Cox tree models on the same compact features | 0.6296 | 0.67 |

Run `python score_check.py` locally for synthetic pair-counting checks. Kaggle used NumPy 2.1.3 and SciPy 1.16.3. The tree implementation uses CatBoost 1.2.10.

## How to read the results

The development metric is the mean of five within-registry concordances. The [official score](https://www.kaggle.com/competitions/novartis-breastcancer/overview/evaluation) equally weights registry and trial concordance. Training provides no trial outcomes. We kept 172 patients out of fitting and development and reused fixed folds for the other 974. Names, identifiers and follow-up outcomes never enter the feature matrix. The six example patients only test output format.

The visit block hurt four folds. Compact history helped four. Boosting improved three by a small margin, with a mean paired change of +0.0021 and a fold standard deviation of 0.0072. These overlapping training folds do not establish statistical significance. Public scores are rounded and can change on private evaluation.
