#!/usr/bin/env python3
"""Fit and serialize the locked 25-ANN PWP ensemble on the 99-row development set."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "outputs/pwf_ann25_fixed_test_80_20_trial_2026-09-08"
SOURCE = ROOT / "hybrid model_UF/scripts/run_pwf_random_primary_four_models.py"
ANN_SCRIPT = ROOT / "hybrid model_UF/scripts/run_pwf_ann25_fixed_test_trial.py"
SEEDS = [20260901, 20260902, 20260903]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    source = load_module(SOURCE, "pwf_source_lock_8020")
    ann = load_module(ANN_SCRIPT, "pwf_ann_lock_8020")
    df, cat, num = source.load_data_and_features()
    features = cat + num
    x = df[features]
    y = df["log10_PWF"].to_numpy(float)
    split = pd.read_csv(BASE / "locked_split_assignments.csv")
    dev_idx = np.flatnonzero(split["Split"].eq("Development").to_numpy())
    test_idx = np.flatnonzero(split["Split"].eq("Fixed_Test").to_numpy())
    if len(dev_idx) != 99 or len(test_idx) != 25 or not np.allclose(split.log10_PWF, y):
        raise AssertionError("Locked 99/25 split contract failed")

    arch = pd.read_csv(BASE / "ann25_oof_metrics_and_weights.csv")
    members = []
    for row in arch.itertuples(index=False):
        for seed in SEEDS:
            model = ann.ann_pipeline(cat, num, int(row.Depth), int(row.Width), seed)
            model.fit(x.iloc[dev_idx], y[dev_idx])
            members.append({
                "architecture": row.Architecture,
                "depth": int(row.Depth), "width": int(row.Width), "seed": seed,
                "architecture_weight": float(row.Weight_All25), "weight": float(row.Weight_All25),
                "pipeline": model,
            })
        print(f"locked {row.Architecture}", flush=True)

    locked = {
        "model_name": "PWP_ANN25_weighted_locked_80_20",
        "target": "log10_PWF", "raw_target_unit": "LMH bar^-1",
        "feature_names": features, "categorical_features": cat, "numeric_features": num,
        "development_row_indices": dev_idx.tolist(), "fixed_test_row_indices": test_idx.tolist(),
        "architecture_order": arch.Architecture.tolist(),
        "architecture_weights": arch.Weight_All25.astype(float).tolist(),
        "seeds": SEEDS, "members": members,
    }
    path = BASE / "models/PWP_ANN25_weighted_locked_80_20.joblib"
    joblib.dump(locked, path, compress=3)

    # Reproduce the saved fixed-Test prediction before accepting the artifact.
    member_weights = np.asarray([m["weight"] for m in members], float) / len(SEEDS)
    pred = sum(w * m["pipeline"].predict(x.iloc[test_idx]) for w, m in zip(member_weights, members))
    ref = (pd.read_csv(BASE / "fixed_test_predictions.csv")
           .query("Model == 'ANN25_Weighted'").set_index("Row_Index")
           .loc[test_idx, "Pred_log10_PWF"].to_numpy(float))
    error = float(np.max(np.abs(pred - ref)))
    audit = {
        "locked_model_path": str(path),
        "members": len(members), "development_n": len(dev_idx), "fixed_test_n": len(test_idx),
        "comparison_to_unserialized_trial_max_abs_log10_difference": error,
        "note": ("The original trial did not serialize ANN members. Final figures and SHAP use "
                 "this locked artifact and its own reproducible predictions."),
    }
    (BASE / "models/PWP_ANN25_lock_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8")
    if error > 0.05:
        raise AssertionError(f"Unexpectedly large difference from preliminary trial: {error}")
    print(f"saved {path}\nmax_abs_difference_from_preliminary_trial={error:.3e}")


if __name__ == "__main__":
    main()
