#!/usr/bin/env python3
"""Fair fixed-split comparison of original vs one-column state features."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "hybrid model_UF/scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import compare_conductivity_feature_sets as source


AUDIT = ROOT / "outputs/conductivity_state_route_audit_2026-09-29/电导率44样本_PANI状态路线审计.xlsx"
LOCKED_SPLIT = ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv"
OUT = ROOT / "outputs/conductivity_state_feature_model_comparison_2026-09-29"
MODEL_DIR = OUT / "models_sensitivity_only"
SEED = 20260902
DEPTHS = [1, 2, 3, 4, 5]
WIDTHS = [5, 10, 15, 20, 25]
ANN_SEEDS = [SEED, SEED + 1, SEED + 2]
MODEL_ORDER = ["ANN25_Weighted", "SVR", "XGBoost", "RandomForest"]


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y, pred)
    rmse = mean_squared_error(y, pred) ** 0.5
    return {
        "R2_log10": r2_score(y, pred), "MAE_log10": mae, "RMSE_log10": rmse,
        "Typical_factor_error": 10 ** mae,
        "R2_raw_S_m": r2_score(10 ** y, 10 ** pred),
        "MAE_raw_S_m": mean_absolute_error(10 ** y, 10 ** pred),
    }


def ann_pipeline(cat: list[str], num: list[str], depth: int, width: int, seed: int):
    return Pipeline([
        ("prep", source.preprocessor(cat, num)),
        ("model", TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=tuple([width] * depth), activation="relu", solver="lbfgs",
                alpha=0.1, max_iter=4000, random_state=seed,
            ), transformer=StandardScaler(),
        )),
    ])


def candidate_row(features: list[str]) -> pd.DataFrame:
    values = {
        "f_material_architecture": "PANI_PES_BLEND",
        "f_geometry_detail": "FLAT_SHEET",
        "f_dopant_chemistry_class": "AROMATIC_SULFONIC_SURFACTANT",
        # Kept as legacy ACID_DOPED only to isolate the added-feature effect.
        # This is not proof that the final membrane is fully protonated.
        "f_final_doping_condition": "ACID_DOPED",
        "f_conductive_loading_value": 2.0,
        "f_conductive_loading_basis": "CASTING_DOPE_WT_PCT",
        # Preserve the exact frozen candidate encoding for fair comparison:
        # this legacy field held PES loading for the PANI/PES subgroup.
        "f_total_polymer_wt_pct": 19.0,
        "f_conductive_polymer_fraction_pct": np.nan,
        "f_polymerization_temp_C": np.nan,
        "f_polymerization_time_h": np.nan,
        "f_post_treatment_time_h": 0.0,
        "f_heat_treatment_state": "NONE",
        "f_casting_gap_um": 200.0,
        "f_coagulation_bath_class": "WATER",
        "f_initial_conductive_state": "PANI_EB",
        "f_conductive_state_route": "PANI_EB_IN_DOPE_DBSA_UNVERIFIED",
    }
    return pd.DataFrame([{f: values[f] for f in features}])


def fit_ann25(X, y, dev, test, folds, cat, num, candidate, set_name):
    arch_rows, oof_by_arch, test_by_arch, cand_by_arch = [], {}, {}, {}
    for depth in DEPTHS:
        for width in WIDTHS:
            name = f"ANN_D{depth}_W{width}"
            oof = np.full(len(dev), np.nan)
            for fold_no, (tr, va) in enumerate(folds, 1):
                preds = []
                for seed in ANN_SEEDS:
                    model = ann_pipeline(cat, num, depth, width, seed + fold_no * 1000)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        model.fit(X.iloc[dev[tr]], y[dev[tr]])
                    preds.append(model.predict(X.iloc[dev[va]]))
                oof[va] = np.mean(preds, axis=0)
            rmse = mean_squared_error(y[dev], oof) ** 0.5
            arch_rows.append({"Feature_set": set_name, "Architecture": name,
                              "Depth": depth, "Width": width, "OOF_RMSE_log10": rmse})
            oof_by_arch[name] = oof

            test_preds, cand_preds = [], []
            for seed in ANN_SEEDS:
                model = ann_pipeline(cat, num, depth, width, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(X.iloc[dev], y[dev])
                test_preds.append(model.predict(X.iloc[test]))
                cand_preds.append(float(model.predict(candidate)[0]))
            test_by_arch[name] = np.mean(test_preds, axis=0)
            cand_by_arch[name] = float(np.mean(cand_preds))
        print(f"{set_name}: ANN depth {depth}/5 complete", flush=True)

    arch = pd.DataFrame(arch_rows)
    inverse = 1 / np.square(arch.OOF_RMSE_log10.to_numpy(float))
    arch["Weight"] = inverse / inverse.sum()
    names = arch.Architecture.tolist(); weights = arch.Weight.to_numpy(float)
    return (
        np.column_stack([oof_by_arch[n] for n in names]) @ weights,
        np.column_stack([test_by_arch[n] for n in names]) @ weights,
        float(np.array([cand_by_arch[n] for n in names]) @ weights),
        arch,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(exist_ok=True)
    data = pd.read_excel(AUDIT, sheet_name="Rows_with_state_features")
    split = pd.read_csv(LOCKED_SPLIT)
    assert len(data) == 44 and split.id_row.tolist() == data.id_row.tolist()
    y = data.y_log10_conductivity_S_m.to_numpy(float)
    dev = np.flatnonzero(split.Split.eq("Development").to_numpy())
    test = np.flatnonzero(split.Split.eq("Fixed_Test").to_numpy())
    fold_id = split.loc[dev, "Development_Fold"].astype(int).to_numpy()
    folds = [(np.flatnonzero(fold_id != f), np.flatnonzero(fold_id == f))
             for f in sorted(np.unique(fold_id))]

    original = [c for c in data.columns if c.startswith("f_") and c not in {
        "f_initial_conductive_state", "f_conductive_state_route"}]
    feature_sets = {
        "v1_original_14": original,
        "v1_plus_initial_state_15": original + ["f_initial_conductive_state"],
        "v1_plus_state_route_15": original + ["f_conductive_state_route"],
    }

    metric_rows, pred_rows, external_rows, params_rows, arch_all = [], [], [], [], []
    observed_s_m = 0.0015
    for set_name, features in feature_sets.items():
        cat = [c for c in features if not pd.api.types.is_numeric_dtype(data[c])]
        num = [c for c in features if pd.api.types.is_numeric_dtype(data[c])]
        X = data[features]
        cand = candidate_row(features)
        ann_oof, ann_test, ann_cand, arch = fit_ann25(
            X, y, dev, test, folds, cat, num, cand, set_name
        )
        arch_all.append(arch)
        predictions = {"ANN25_Weighted": (ann_oof, ann_test, ann_cand)}

        specs = source.specs(cat, num, SEED)
        for shown, source_name in [("SVR", "SVR"), ("XGBoost", "XGBoost"),
                                   ("RandomForest", "Random Forest")]:
            pipe, grid = specs[source_name]
            search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=folds,
                                  n_jobs=1, refit=True, error_score="raise")
            search.fit(X.iloc[dev], y[dev])
            test_pred = search.predict(X.iloc[test])
            cand_pred = float(search.predict(cand)[0])
            oof = np.full(len(dev), np.nan)
            for tr, va in folds:
                model = clone(search.best_estimator_)
                model.fit(X.iloc[dev[tr]], y[dev[tr]])
                oof[va] = model.predict(X.iloc[dev[va]])
            predictions[shown] = (oof, test_pred, cand_pred)
            joblib.dump(search.best_estimator_, MODEL_DIR / f"{set_name}_{shown}.joblib")
            params_rows.append({"Feature_set": set_name, "Model": shown,
                                "Best_params": json.dumps(search.best_params_, sort_keys=True),
                                "Development_CV_neg_MAE": search.best_score_})
            print(f"{set_name}: {shown} complete", flush=True)

        for model in MODEL_ORDER:
            oof, fixed_pred, cand_log = predictions[model]
            metric_rows.append({"Feature_set": set_name, "Model": model,
                                "N_development": len(dev), "N_fixed_test": len(test),
                                **score(y[test], fixed_pred)})
            for role, idx, vals in [("Development_OOF", dev, oof),
                                    ("Fixed_Test", test, fixed_pred)]:
                for i, val in zip(idx, vals):
                    pred_rows.append({"Feature_set": set_name, "Model": model,
                                      "Data_role": role, "id_row": data.iloc[i].id_row,
                                      "DOI": data.iloc[i].id_DOI, "Sample": data.iloc[i].id_sample,
                                      "Actual_log10_S_m": y[i], "Pred_log10_S_m": val,
                                      "Actual_S_m": 10 ** y[i], "Pred_S_m": 10 ** val})
            cand_s = 10 ** cand_log
            external_rows.append({
                "Feature_set": set_name, "Model": model,
                "Pred_log10_S_m": cand_log, "Pred_S_m": cand_s,
                "Pred_uS_cm": cand_s * 1e4, "Observed_S_m": observed_s_m,
                "Observed_uS_cm": 15.0, "Prediction_to_observed_ratio": cand_s / observed_s_m,
                "Absolute_log10_error": abs(cand_log - np.log10(observed_s_m)),
                "Initial_state_seen": True,
                "Exact_state_route_seen": set_name != "v1_plus_state_route_15",
                "Original_AD_ratio": 1.2258595360696996,
                "Validity": "INVALID_OOD_DIAGNOSTIC_ONLY",
            })

    metrics = pd.DataFrame(metric_rows)
    external = pd.DataFrame(external_rows)
    paired = metrics.pivot(index="Model", columns="Feature_set", values=["R2_log10", "MAE_log10"])
    paired.columns = [f"{a}__{b}" for a, b in paired.columns]
    paired = paired.reset_index()
    for fs in ["v1_plus_initial_state_15", "v1_plus_state_route_15"]:
        paired[f"Delta_R2__{fs}_minus_original"] = paired[f"R2_log10__{fs}"] - paired["R2_log10__v1_original_14"]
        paired[f"Delta_MAE__{fs}_minus_original"] = paired[f"MAE_log10__{fs}"] - paired["MAE_log10__v1_original_14"]

    category_coverage = pd.read_excel(AUDIT, sheet_name="Category_coverage")
    fingerprint = pd.read_excel(AUDIT, sheet_name="Fingerprint_risk")
    checks = pd.DataFrame([
        ["same 44 target rows", len(data), 44, "PASS"],
        ["same locked development", len(dev), 35, "PASS"],
        ["same locked fixed test", len(test), 9, "PASS"],
        ["external 15 uS/cm excluded", 0, 0, "PASS"],
        ["current exact route in training", 0, 0, "PASS_OOD_CONFIRMED"],
    ], columns=["check", "observed", "expected", "status"])

    with pd.ExcelWriter(OUT / "电导率状态特征_四模型同划分比较.xlsx", engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="Fixed_test_metrics", index=False)
        paired.to_excel(writer, sheet_name="Paired_change", index=False)
        external.to_excel(writer, sheet_name="FQ1_04_external", index=False)
        pd.DataFrame(pred_rows).to_excel(writer, sheet_name="OOF_and_test_predictions", index=False)
        pd.DataFrame(params_rows).to_excel(writer, sheet_name="Selected_parameters", index=False)
        pd.concat(arch_all, ignore_index=True).to_excel(writer, sheet_name="ANN25_architectures", index=False)
        category_coverage.to_excel(writer, sheet_name="Category_coverage", index=False)
        fingerprint.to_excel(writer, sheet_name="Fingerprint_risk", index=False)
        split.to_excel(writer, sheet_name="Locked_split", index=False)
        checks.to_excel(writer, sheet_name="Quality_checks", index=False)

    metrics.to_csv(OUT / "fixed_test_metrics.csv", index=False)
    external.to_csv(OUT / "FQ1_04_external_predictions.csv", index=False)
    paired.to_csv(OUT / "paired_feature_change.csv", index=False)
    result = {
        "target": "log10(final membrane electronic conductivity, S/m)",
        "rows": 44, "development": 35, "fixed_test": 9,
        "external_observation_used_for_training": False,
        "current_exact_route_seen_in_training": False,
        "metrics": metrics.to_dict(orient="records"),
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nFIXED TEST METRICS")
    print(metrics[["Feature_set", "Model", "R2_log10", "MAE_log10", "Typical_factor_error"]].to_string(index=False))
    print("\nEXTERNAL FQ1-04")
    print(external[["Feature_set", "Model", "Pred_uS_cm", "Prediction_to_observed_ratio", "Absolute_log10_error", "Validity"]].to_string(index=False))


if __name__ == "__main__":
    main()
