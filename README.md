# Data-Driven Design of Phase-Inversion Conductive Polymer Membranes

Python analysis code for the literature-trained prediction models, Bayesian membrane design and experimental evaluation reported in manuscript v4.

## Code

| Script | Analysis |
|---|---|
| `src/prepare_data.py` | Curated data and model-input preparation |
| `src/train_models.py` | ANN, SVR, XGBoost and RF training and validation |
| `src/model_interpretation.py` | Permutation SHAP and feature-group ablation |
| `src/bayesian_design.py` | DOI-grouped ANN/GP models, MC-EHVI and random benchmark |
| `src/experimental_calibration.py` | Four-membrane calibration and eight-membrane evaluation |

## Running the manuscript analysis

Use Python 3.12 and install the dependencies in `requirements.txt`. XGBoost may require the OpenMP runtime on macOS. The curated data, fitted models, recorded predictions and source provenance are available upon request. Place the supplied `data/`, `models/` and `results/` directories in the repository root.

```bash
python -m pip install -r requirements.txt
python src/prepare_data.py
python src/train_models.py PWP --evaluate
python src/train_models.py Rejection --evaluate
python src/train_models.py Conductivity --evaluate
python src/model_interpretation.py shap
python src/model_interpretation.py ablation
python src/bayesian_design.py
python src/bayesian_design.py --random
python src/experimental_calibration.py
```

These commands evaluate the saved models and verify the recorded numerical results underlying the manuscript. The expected validation R² values are 0.855, 0.896 and 0.914 for PWP, rejection and conductivity, respectively. The corresponding calibrated eight-membrane R² values are 0.809, 0.859 and 0.133. The manuscript SHAP attributions and ablation predictions are retained to reproduce the reported values; the SHAP workflow checks additivity using the fitted models. Omit `--evaluate` to repeat model fitting, use `--recompute` for permutation SHAP, or `--refit` for ablation or Bayesian model fitting. Fresh numerical runs can vary with runtime and random state. The experimental input files distinguish the historical values used for calibration from the reported measurement means.

## Data version

The manuscript commands use the original 124 PWP, 159 rejection and 44 conductivity observations. Subsequent source auditing identified measurement, solute and sample-state errors and one PWP measurement reused across two publications. The accompanying source-correction ledger records these issues; `prepare_data.py --corrected` generates a separate corrected dataset (118, 143 and 44 observations). Reanalysis of the corrected dataset materially changes some predictions, including retrospective eight-membrane rejection R² (0.859 to −0.131). The corrected conductivity sensitivity also depends on the number of XGBoost trees: R² is −0.020 with the original 500 trees and 0.386 after repeating model selection. Accordingly, the manuscript results refer to the original data and fitted models. Corrected analyses and the original prospective formulation selections remain distinct.
