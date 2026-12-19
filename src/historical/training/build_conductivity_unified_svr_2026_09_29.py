#!/usr/bin/env python3
"""One unified SVR for literature records and the prospective PANI-DBSA/PES batch.

The 15 uS/cm prospective observation is never used for fitting, feature selection,
hyperparameter tuning, or model selection.  It is shown only after the model is
frozen as an external check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hybrid model_UF/scripts"))
sys.path.insert(0, str(ROOT / "outputs/modelA_conductivity_pilot_2026-08-11/python_packages"))
sys.path.insert(0, str(ROOT / "outputs/pwf_full_database_model_2026-08-18/python_packages"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

AUDIT = ROOT / "outputs/conductivity_state_route_audit_2026-09-29/电导率44样本_PANI状态路线审计.xlsx"
SPLIT = ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv"
FORMULATIONS = ROOT / "outputs/pani_dbsa_pes_nested_doi_cf_qehvi_round1_frozen_2026-09-11/FROZEN_formal_round1_12_formulations.csv"
OUT = ROOT / "outputs/conductivity_unified_svr_v2_2026-09-29"
SEED = 20260929


def svr_spec(cat: list[str], num: list[str]):
    prep = ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), num),
    ], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", SVR(kernel="rbf"))]), {
        "model__C": [0.5, 2.0, 10.0],
        "model__epsilon": [0.05, 0.15],
        "model__gamma": ["scale", 0.1],
    }


def add_grade_descriptor(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    # Chemistry/process descriptor, determined from the starting PANI product.
    # It is not derived from conductivity values.
    out["f_pani_starting_grade"] = np.where(
        out["f_initial_conductive_state"].eq("PANI_PRE_DOPED_ES_COMPOSITE"),
        "PRECONDUCTIVE_COMPOSITE_GRADE",
        "STANDARD_OR_OTHER",
    )
    return out


def subtil_row(columns: list[str]) -> dict:
    row = {c: np.nan for c in columns}
    row.update({
        "id_row": 45,
        "id_paper": "Subtil 2020",
        "id_DOI": "10.1016/j.cej.2020.124612",
        "id_sample": "PES-PANI(DBSA)",
        "y_conductivity_S_m": 4.5e-4,
        "y_log10_conductivity_S_m": np.log10(4.5e-4),
        "f_material_architecture": "PANI_PES_BLEND",
        "f_geometry_detail": "FLAT_SHEET",
        "f_dopant_chemistry_class": "AROMATIC_SULFONIC_SURFACTANT",
        "f_final_doping_condition": "ACID_DOPED",
        "f_conductive_loading_value": 2.0,
        "f_conductive_loading_basis": "CASTING_DOPE_WT_PCT",
        "f_total_polymer_wt_pct": 18.0,
        "f_conductive_polymer_fraction_pct": np.nan,
        "f_polymerization_temp_C": np.nan,
        "f_polymerization_time_h": np.nan,
        "f_post_treatment_time_h": 0.0,
        "f_heat_treatment_state": "NONE",
        "f_casting_gap_um": np.nan,
        "f_coagulation_bath_class": "WATER",
        "f_initial_conductive_state": "PANI_AS_SYNTHESIZED_DOPED",
        "f_conductive_state_route": "PANI_DBSA_PREPARED_THEN_PES_BLEND",
        "f_pani_starting_grade": "STANDARD_OR_OTHER",
    })
    return row


def candidate_frame(formulations: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for _, f in formulations.iterrows():
        values = {
            "f_material_architecture": "PANI_PES_BLEND",
            "f_geometry_detail": "FLAT_SHEET",
            "f_dopant_chemistry_class": "AROMATIC_SULFONIC_SURFACTANT",
            "f_final_doping_condition": "ACID_DOPED",
            "f_conductive_loading_value": f.PANI_wt_pct,
            "f_conductive_loading_basis": "CASTING_DOPE_WT_PCT",
            "f_total_polymer_wt_pct": f.PES_wt_pct,
            "f_conductive_polymer_fraction_pct": np.nan,
            "f_polymerization_temp_C": np.nan,
            "f_polymerization_time_h": np.nan,
            "f_post_treatment_time_h": 0.0,
            "f_heat_treatment_state": "NONE",
            "f_casting_gap_um": f.Gap_um,
            "f_coagulation_bath_class": "WATER",
            "f_initial_conductive_state": "PANI_EB",
            "f_pani_starting_grade": "STANDARD_OR_OTHER",
        }
        rows.append({c: values[c] for c in features})
    return pd.DataFrame(rows)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y, p)
    return {
        "R2_log10": r2_score(y, p),
        "MAE_log10": mae,
        "RMSE_log10": mean_squared_error(y, p) ** 0.5,
        "Typical_factor_error": 10 ** mae,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data44 = add_grade_descriptor(pd.read_excel(AUDIT, sheet_name="Rows_with_state_features"))
    split = pd.read_csv(SPLIT)
    assert len(data44) == 44 and split.id_row.tolist() == data44.id_row.tolist()
    data = pd.concat([data44, pd.DataFrame([subtil_row(data44.columns.tolist())])], ignore_index=True)

    original = [c for c in data44.columns if c.startswith("f_") and c not in {
        "f_initial_conductive_state", "f_conductive_state_route", "f_pani_starting_grade"
    }]
    # Casting gap is deliberately excluded. Conductivity is an intensive property;
    # in the literature data gap behaved mainly as a study/family fingerprint and
    # produced an implausible 26-fold spread among otherwise similar candidates.
    features = [c for c in original if c != "f_casting_gap_um"] + [
        "f_initial_conductive_state", "f_pani_starting_grade"
    ]
    cat = [c for c in features if not pd.api.types.is_numeric_dtype(data[c])]
    num = [c for c in features if pd.api.types.is_numeric_dtype(data[c])]
    y = data.y_log10_conductivity_S_m.to_numpy(float)
    dev = np.flatnonzero(split.Split.eq("Development").to_numpy())
    test = np.flatnonzero(split.Split.eq("Fixed_Test").to_numpy())
    analog = 44
    train = np.r_[dev, analog]
    fold_id = split.loc[dev, "Development_Fold"].astype(int).to_numpy()

    # The independent literature analog is available to every training fold,
    # but never enters a validation fold.
    folds = []
    for fold in sorted(np.unique(fold_id)):
        tr_global = np.r_[dev[fold_id != fold], analog]
        va_global = dev[fold_id == fold]
        tr_local = np.array([np.flatnonzero(train == i)[0] for i in tr_global])
        va_local = np.array([np.flatnonzero(train == i)[0] for i in va_global])
        folds.append((tr_local, va_local))

    pipe, grid = svr_spec(cat, num)
    search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=folds,
                          n_jobs=1, refit=True, error_score="raise")
    search.fit(data.loc[train, features], y[train])
    model = search.best_estimator_

    oof = np.full(len(dev), np.nan)
    for tr, va in folds:
        fitted = clone(model).fit(data.loc[train[tr], features], y[train[tr]])
        oof[va] = fitted.predict(data.loc[train[va], features])
    test_pred = model.predict(data.loc[test, features])

    formulations = pd.read_csv(FORMULATIONS)
    candidates = candidate_frame(formulations, features)
    candidate_log = model.predict(candidates)
    test_metric = metrics(y[test], test_pred)
    factor = test_metric["Typical_factor_error"]

    pred = formulations[["Design_ID", "Selection_step", "PANI_wt_pct", "PES_wt_pct", "Gap_um"]].copy()
    pred.insert(0, "Experimental_ID", [f"M-{i:02d}" for i in range(1, 13)])
    pred["Pred_log10_S_m"] = candidate_log
    pred["Pred_uS_cm"] = 10 ** candidate_log * 1e4
    pred["Indicative_lower_uS_cm"] = pred.Pred_uS_cm / factor
    pred["Indicative_upper_uS_cm"] = pred.Pred_uS_cm * factor
    pred["Used_for_training"] = False
    pred.to_csv(OUT / "FQ1_12_unified_SVR_predictions.csv", index=False)

    rows = []
    for role, idx, vals in [("Development OOF", dev, oof), ("Fixed test", test, test_pred)]:
        for i, val in zip(idx, vals):
            rows.append({"Role": role, "id_row": data.iloc[i].id_row,
                         "DOI": data.iloc[i].id_DOI, "Sample": data.iloc[i].id_sample,
                         "Measured_log10_S_m": y[i], "Predicted_log10_S_m": val})
    pd.DataFrame(rows).to_csv(OUT / "literature_OOF_and_fixed_test_predictions.csv", index=False)
    joblib.dump(model, OUT / "unified_conductivity_SVR.joblib")

    # Publication-style two-panel diagnostic.
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "savefig.bbox": "tight", "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.34})
    ax = axes[0]
    ax.scatter(y[dev], oof, s=19, color="#B8C4CC", alpha=0.72, edgecolors="none",
               label="Development OOF (n=35)")
    ax.scatter(y[test], test_pred, s=28, color="#2A788E", alpha=0.95,
               edgecolors="white", linewidths=0.35, label="Fixed test (n=9)")
    lo = min(y[:44].min(), np.r_[oof, test_pred].min()) - 0.15
    hi = max(y[:44].max(), np.r_[oof, test_pred].max()) + 0.15
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#555555")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=r"Measured log$_{10}$ conductivity (S m$^{-1}$)",
           ylabel=r"Predicted log$_{10}$ conductivity (S m$^{-1}$)")
    ax.text(0.04, 0.96, f"Fixed-test $R^2$ = {test_metric['R2_log10']:.3f}\n"
            f"Factor error = {factor:.2f}×", transform=ax.transAxes, va="top")
    ax.legend(loc="lower right", frameon=False)
    ax.text(-0.14, 1.04, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")

    ax = axes[1]
    xpos = np.arange(len(pred))
    ax.plot(xpos, pred.Pred_uS_cm, color="#AAB6BE", lw=0.9, zorder=1)
    points = ax.scatter(xpos, pred.Pred_uS_cm, c=pred.PANI_wt_pct, cmap="viridis",
                        s=34, edgecolors="white", linewidths=0.45, zorder=3)
    # Prospective observation is displayed only after prediction was frozen.
    m04 = pred.loc[pred.Experimental_ID.eq("M-04")].iloc[0]
    m04_x = int(pred.index[pred.Experimental_ID.eq("M-04")][0])
    ax.scatter([m04_x], [15.0], marker="*", s=90, color="#D55E00",
               edgecolors="black", linewidths=0.45, zorder=6, label="M-04 observed (held out)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(pred.Experimental_ID, rotation=45, ha="right")
    ax.set_ylim(0, max(20, pred.Pred_uS_cm.max() * 1.18))
    ax.set_xlabel("Prospective formulation")
    ax.set_ylabel(r"Conductivity ($\mu$S cm$^{-1}$)")
    ax.legend(frameon=False, loc="lower right")
    cbar = fig.colorbar(points, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label("PANI loading (wt%)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax.text(-0.14, 1.04, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")
    for a in axes:
        a.spines["top"].set_visible(True); a.spines["right"].set_visible(True)
        a.tick_params(direction="out", width=0.8, length=3)
    fig.savefig(OUT / "unified_conductivity_model_and_prospective_check.png", dpi=600)
    fig.savefig(OUT / "unified_conductivity_model_and_prospective_check.pdf")
    plt.close(fig)

    specification = {
        "model": "one unified RBF-SVR",
        "target": "log10(final membrane conductivity, S/m)",
        "literature_rows_total": 45,
        "original_rows": 44,
        "independent_analog_added_to_training": "Subtil 2020 PES-PANI(DBSA), 4.5 +/- 0.3 uS/cm",
        "development_original": 35,
        "fixed_test_original": 9,
        "prospective_15_uS_cm_used_anywhere_in_modeling": False,
        "features": features,
        "feature_policy": "casting gap excluded after physics-based leakage audit; external 15 uS/cm was not used",
        "best_parameters": search.best_params_,
        "development_OOF_MAE_log10": float(mean_absolute_error(y[dev], oof)),
        "fixed_test": test_metric,
        "M04_prediction_uS_cm": float(m04.Pred_uS_cm),
        "M04_observed_uS_cm_external_only": 15.0,
        "M04_factor_error": float(max(15 / m04.Pred_uS_cm, m04.Pred_uS_cm / 15)),
    }
    (OUT / "model_specification.json").write_text(json.dumps(specification, indent=2), encoding="utf-8")
    with pd.ExcelWriter(OUT / "统一电导率SVR_数据预测与审计.xlsx", engine="openpyxl") as writer:
        data[features + ["id_row", "id_DOI", "id_sample", "y_log10_conductivity_S_m"]].to_excel(
            writer, sheet_name="Model_data_45", index=False)
        pd.DataFrame(rows).to_excel(writer, sheet_name="OOF_and_fixed_test", index=False)
        pred.to_excel(writer, sheet_name="FQ1_predictions", index=False)
        pd.DataFrame([specification["fixed_test"]]).to_excel(writer, sheet_name="Metrics", index=False)

    print(json.dumps(specification, indent=2))
    print(pred[["Experimental_ID", "PANI_wt_pct", "PES_wt_pct", "Gap_um", "Pred_uS_cm"]].to_string(index=False))


if __name__ == "__main__":
    main()
