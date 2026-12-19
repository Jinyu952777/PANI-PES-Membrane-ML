# Data-Driven Design of Phase-Inversion Conductive Polymer Membranes

Analysis code accompanying the manuscript on literature-trained machine learning and multi-objective design of conductive polymer membranes.

## Code

| Script | Analysis |
|---|---|
| `src/prepare_data.py` | Curated data, source identities, feature alignment and data corrections |
| `src/train_models.py` | ANN, SVR, XGBoost and RF training and validation |
| `src/model_interpretation.py` | Permutation SHAP and feature-group ablation |
| `src/bayesian_design.py` | DOI-grouped ANN/GP modeling, sequential MC-EHVI and constrained random sampling |
| `src/experimental_calibration.py` | Four-membrane residual calibration and eight-membrane evaluation |

## Environment

Python 3.12 and the versions in `requirements.txt` were used for analysis. XGBoost may require the OpenMP runtime on macOS.

```bash
python -m pip install -r requirements.txt
```

## Data and use

The curated data, fitted models, numerical references and source-correction ledger are available upon request. Place the supplied `data/`, `models/` and `results/` directories in the repository root. Each script provides command-line options with `--help`. For example:

```bash
python src/prepare_data.py
python src/train_models.py PWP --workers 2
python src/model_interpretation.py shap
python src/model_interpretation.py ablation
python src/bayesian_design.py
python src/bayesian_design.py --random
python src/experimental_calibration.py
```

Use `--prepare` with `train_models.py` to evaluate the saved manuscript models. New fits and stochastic explanations can vary with the numerical environment. The manuscript analysis and subsequent source corrections are kept separately. The source corrections include explicit crude-oil identification, verified measurement and sample-state corrections, and deduplication of a PWP measurement reported in two publications (PWF-103 and PWF-105). The corrected evaluation preserves the original split assignments for all retained observations. Run `prepare_data.py --corrected` to apply the verified source ledger, and pass the output directory with `--corrected-inputs` to `train_models.py`. The corrected dataset contains 118 PWP, 143 rejection and 44 conductivity observations. Corrected validation R² values are 0.811, 0.900 and 0.914, respectively. In a retrospective sensitivity analysis retaining the original calibration forms and 12 experimental formulations, the eight-membrane rejection R² changed from 0.859 to −0.131. The original prospective selections and experimental observations are preserved; the corrected results require separate interpretation.
