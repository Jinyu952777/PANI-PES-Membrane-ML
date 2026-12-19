# Data-Driven Design of Phase-Inversion Conductive Polymer Membranes

Python code accompanying the manuscript. The workflow covers data preparation, model training, prediction, SHAP interpretation, Bayesian design and experimental model calibration.

## Models and datasets

| Target | Training | Validation | Final model |
|---|---:|---:|---|
| Pure-water permeability (PWP) | 99 | 25 | ANN |
| Solute rejection | 127 | 32 | ANN |
| Electrical conductivity | 35 | 9 | XGBoost |

The training workflow compares ANN, SVR, XGBoost and random forest. The PWP and conductivity models operate on the log10 scale. Rejection is expressed in percent.

The data, input specifications and fitted model files are available upon request, as stated in the manuscript. To run the code, place the supplied `data/`, `models/` and `results/` directories in the repository root, preserving their structure. The accompanying data provenance documents identify the source records and limitations of the curated measurements. Saved models and numerical outputs provide the reference for reproducing the reported results. Fresh stochastic fits can vary with the numerical environment.

## Setup

Python 3.12 was used. On macOS, XGBoost may require the OpenMP runtime.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Run the analysis

Run commands from the repository root. Outputs are written under `runs/`.

**Data preparation**

```bash
python src/replay_raw_features.py
python src/replay_target_features.py
python src/prepare_data.py
```

**Model training and validation**

```bash
python src/train_models.py PWP --workers 2
python src/train_models.py Rejection --workers 2
python src/train_models.py Conductivity --workers 2
python src/predict_evaluate.py
```

The prediction script evaluates the saved final models using their original validation observations and reports predictive R², RMSE, range-normalized RMSE, slope and MAE. Use the training script with `--prepare` to verify inputs and saved predictions without refitting.

**Model interpretation and Bayesian design**

```bash
python src/reproduce_shap.py
python src/reproduce_ablation.py
python src/reproduce_bo.py
python src/reproduce_random_benchmark.py
```

The ablation command evaluates the original validation predictions. Use `--refit` to repeat the feature-removal fits with the original model settings.

**Experimental evaluation**

```bash
python src/evaluate_calibration_selection.py
python src/reproduce_calibration.py
```

The calibration-selection command reproduces the four-membrane candidate comparisons and the measured-property Spearman correlation matrix. The final step reproduces the calibration predictions for all 12 experimental membranes and the performance statistics for the eight evaluation membranes. The four calibration membranes are M03, M07, M08 and M11 in the manuscript numbering.
