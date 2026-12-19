# Data-Driven Design of Phase-Inversion Conductive Polymer Membranes

Data and Python code accompanying the manuscript, including the literature database, machine learning models, SHAP analysis, Bayesian design and experimental evaluation of PANI–DBSA/PES membranes.

## Data

The manuscript dataset comprises 396 curated membrane records from 77 publications. The three performance-specific datasets cover 225 distinct membrane entries.

| Performance | Total observations | Training | Validation | Original features | Encoded features | Model |
|---|---:|---:|---:|---:|---:|---|
| Pure-water permeability (PWP) | 124 | 99 | 25 | 33 | 77 | ANN |
| Solute rejection | 159 | 127 | 32 | 41 | 113 | ANN |
| Electrical conductivity | 44 | 35 | 9 | 14 | 52 | XGBoost |

The modeling targets are log10(PWP in L m⁻² h⁻¹ bar⁻¹), rejection (%), and log10(conductivity in S m⁻¹). Publication DOI and sample identifiers link each observation to its source. The submission workbook contains the curated master dataset, target datasets and a data dictionary.

| Directory | Contents |
|---|---|
| [data/literature](data/literature/) | Curated database, bibliography, source provenance and feature-engineering tables |
| [data/model_inputs](data/model_inputs/) | Model input tables, training/validation assignments, feature definitions |
| [models](models/) | Trained ANN and XGBoost models, full-data ANN priors and residual Gaussian processes |
| [data/bo](data/bo/) | Candidate formulation input template |
| [data/experiment](data/experiment/) | Twelve formulations, experimental means and standard deviations, calibrated predictions |
| [results](results/) | Model predictions, SHAP values, BO results and experimental evaluation |
| [src](src/) | Data preprocessing, training, interpretation, optimization and calibration code |
| [provenance](provenance/) | Source-file manifest and reproducibility notes |

## Installation

Python 3.12 and the dependencies in `requirements.txt` were used for the verified replay on macOS. XGBoost on macOS may require the OpenMP runtime. The historical BO dependency versions are listed in `requirements-bo.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Reproducing the analysis

Run the following commands from the repository root. The scripts write their outputs to new directories under `runs/`.

### 1. Preprocessing and feature engineering

```bash
python src/replay_raw_features.py
python src/replay_target_features.py
python src/prepare_data.py
```

The scripts reconstruct the selected feature matrices from the curated workbook and archived feature-engineering inputs. They also verify the model data, observation identifiers and fixed training/validation splits.

### 2. Model training

```bash
python src/train_models.py PWP --workers 2
python src/train_models.py Rejection --workers 2
python src/train_models.py Conductivity --workers 2
```

Each workflow uses the original algorithms, training folds, hyperparameter grids and seeds. The supplied trained models reproduce the reported validation predictions. Use `--prepare` for a prediction-only verification.

### 3. SHAP analysis

```bash
python src/reproduce_shap.py
python -m pip install -r figures/Figure_3/requirements.txt
python figures/Figure_3/Figure_3_Vector.py
```

The analysis uses permutation SHAP with representative training-set background records. The archived SHAP values and plotted coordinates reproduce the manuscript figure. Arial Regular is required for the supplied figure script.

### 4. Bayesian design

```bash
python src/reproduce_bo.py
python src/reproduce_random_benchmark.py
```

The design space contains 3,024 combinations of PANI content, PES content and casting gap. The two objectives are PWP and MgSO₄ rejection. The script reproduces the 12 prospective selections using the frozen ANN priors, residual Gaussian processes and constrained sequential MC-EHVI.

The random-benchmark script reproduces the 40,000 constrained random selection sequences and their cumulative hypervolume values (Figure S6). The original nested DOI-grouped cross-fitting and GP fitting workflow can be rerun with `--refit`.

### 5. Experimental evaluation

```bash
python src/reproduce_calibration.py
```

Four membranes (M03, M07, M08 and M11 in the manuscript) were used for calibration. The remaining eight were used for evaluation. The script uses the saved literature-model inputs and fitted residual coefficients to reproduce the experimental predictions and evaluation metrics. Both original and manuscript membrane IDs are provided in the experimental data files.

## Reproducibility

The repository identifies the dataset version used in the manuscript and supplies the archived fitted models and attribution values. These files are the reference for reproducing the reported numerical results. See [technical notes](provenance/REPRODUCIBILITY.md) and [source provenance](provenance/DATA_NOTES.md) for the scope of the checks.

```bash
python src/check_integrity.py
```

Please cite the manuscript and the original source publications when using the dataset.
