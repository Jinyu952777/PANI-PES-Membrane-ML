from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/pwf_full_database_model_2026-08-18"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
MODELS = OUT / "models"
SOURCE = ROOT / "outputs/modelA_feature_engineering_v10_2026-08-13/模型A_定量特征_v10.xlsx"
RANDOM_STATE = 20260818

PRESSURE_BAR = {
    "10.1007/s13201-011-0021-2": 6.0,
    "10.1016/j.jece.2022.108926": 1.0,
    "10.1016/j.memsci.2008.04.019": 2.8,
    "10.1016/j.memsci.2011.04.008": 3.0,
    "10.1016/j.memsci.2014.06.054": 2.0,
    "10.1016/j.memsci.2019.117712": 2.0,
    "10.1155/2017/3257043": 2.0,
    "10.5004/dwt.2018.21946": 2.0,
}

# Mukherjee 2015 SI reported hydraulic permeability in 10^-15 m3 m^-2 Pa^-1 s^-1.
# Multiplication by 3.6e-3 converts those listed values to LMH/bar.
MUKHERJEE_PWP = {21.0: 2.88, 29.0: 3.78, 35.0: 4.50, 38.0: 5.76, 78.0: 10.44}

CATEGORICAL_FEATURES = [
    "x_material_family",
    "x_matrix_family",
    "x_material_source",
    "x_membrane_geometry",
    "x_task_family",
    "x_network_route",
]

BINARY_FEATURES = [
    "x_support_present", "x_patterned", "x_post_doped", "x_dedoping_step",
    "x_final_dedoped_state", "x_dopant_solution_neutral", "x_multilayer_sandwich",
    "x_phase_inversion_support_post_polymerized", "x_linked_substrate_stage",
    "x_linked_final_TFC_stage", "x_interfacial_polymerization", "x_crosslinked",
    "x_oxidant_APS", "x_oxidant_FeCl3", "x_solvent_NMP", "x_solvent_DMAC",
    "x_solvent_DMF", "x_solvent_THF", "x_solvent_4MP", "x_dopant_HCl",
    "x_dopant_DBSA", "x_dopant_PAMPSA", "x_dopant_SDBS", "x_dopant_PSSA",
    "x_dopant_PSS", "x_dopant_SDS", "x_dopant_DNNSA", "x_dopant_metanilic_acid",
    "x_dopant_H2SO4", "x_dopant_sulfosalicylic_acid", "x_dopant_ASA",
    "x_dopant_maleic_acid", "x_dopant_phthalic_acid", "x_dopant_camphorsulfonic_acid",
    "x_dopant_PMVEA", "x_additive_LiCl", "x_additive_PVP", "x_additive_PEG",
    "x_additive_maleic_acid", "x_self_doped", "x_coag_water", "x_coag_acid",
    "x_coag_water_IPA", "x_coag_ethanol_water",
]

NUMERIC_CANDIDATES = [
    "x_base_content_raw", "x_conductive_amount_raw", "x_total_polymer_wt_pct",
    "x_conductive_total_dope_wt_pct", "x_conductive_polymer_fraction_pct",
    "x_conductive_to_matrix_mass_pct", "x_premix_total_dope_wt_pct",
    "x_separate_conductive_layer_dope_wt_pct", "x_polymerization_temp_C",
    "x_polymerization_time_h", "x_dope_mix_temp_C", "x_dope_mix_time_h",
    "x_nips_gap_um", "x_air_exposure_s", "x_coag_temp_C", "x_coag_time_h",
    "x_post_treatment_time_h", "x_post_dopant_concentration_M", "x_monomer_volume_mL",
    "x_oxidant_mass_g", "x_oxidant_mol", "x_monomer_to_oxidant_molar_ratio",
    "x_coag_bath_pH", "x_state_pH", "x_heat_treatment_temp_C",
    "x_heat_treatment_time_h", "x_post_dopant_concentration_g_L",
    "x_post_dopant_concentration_wt_pct", "x_monomer_solution_vol_pct",
    "x_oxidant_concentration_M", "x_coag_HCl_concentration_M", "x_relative_humidity_pct",
    "x_drying_temp_C", "x_pani_retained_pct", "x_pani_leached_pct",
    "x_support_activation_temp_C", "x_support_activation_time_h",
    "x_interfacial_MPD_wt_pct", "x_interfacial_TMC_wt_pct", "x_drying_time_h",
    "x_hollow_fiber_air_gap_mm", "x_pani_solution_volume_per_area_mL_cm2",
    "x_pyrrole_solution_wt_pct", "x_electrochemical_treatment_voltage_V",
    "x_electrochemical_treatment_time_min", "x_test_pressure_bar",
]


def ensure_dirs() -> None:
    for p in (TABLES, FIGURES, MODELS):
        p.mkdir(parents=True, exist_ok=True)


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str]]:
    df = pd.read_excel(SOURCE, sheet_name="Model_Features")
    mask = df["y_PWP_LMH_bar"].notna() | df["y_PWF_LMH"].notna()
    audit = df.loc[mask].copy()
    audit["Candidate_Row"] = np.arange(1, len(audit) + 1)
    audit["Unified_PWF_LMH_bar"] = pd.to_numeric(audit["y_PWP_LMH_bar"], errors="coerce")
    audit["Test_Pressure_bar"] = np.nan
    audit["Inclusion_Status"] = "Excluded"
    audit["Value_Source"] = ""
    audit["Exclusion_Reason"] = ""

    reported = audit["Unified_PWF_LMH_bar"].notna() & (audit["Unified_PWF_LMH_bar"] > 0)
    audit.loc[reported, "Inclusion_Status"] = "Included"
    audit.loc[reported, "Value_Source"] = "Reported_or_preconverted_PWP"

    flux = pd.to_numeric(audit["y_PWF_LMH"], errors="coerce")
    for doi, pressure in PRESSURE_BAR.items():
        m = audit["id_DOI"].eq(doi) & audit["Unified_PWF_LMH_bar"].isna() & flux.notna() & (flux > 0)
        audit.loc[m, "Unified_PWF_LMH_bar"] = flux[m] / pressure
        audit.loc[m, "Test_Pressure_bar"] = pressure
        audit.loc[m, "Inclusion_Status"] = "Included"
        audit.loc[m, "Value_Source"] = "Pure_water_flux_divided_by_confirmed_pressure"

    muk = audit["id_DOI"].eq("10.1039/C5EW00163C") & audit["Unified_PWF_LMH_bar"].isna()
    for idx in audit.index[muk]:
        f = float(flux.loc[idx]) if pd.notna(flux.loc[idx]) else np.nan
        if f in MUKHERJEE_PWP:
            audit.loc[idx, "Unified_PWF_LMH_bar"] = MUKHERJEE_PWP[f]
            audit.loc[idx, "Inclusion_Status"] = "Included"
            audit.loc[idx, "Value_Source"] = "SI_hydraulic_permeability_unit_conversion"

    bad = ~np.isfinite(audit["Unified_PWF_LMH_bar"]) | (audit["Unified_PWF_LMH_bar"] <= 0)
    gravity = audit["id_DOI"].eq("10.1016/j.cscee.2023.100265") & bad
    audit.loc[gravity, "Exclusion_Reason"] = "Gravity_flux_without_pressure_normalization"
    other = bad & audit["Exclusion_Reason"].eq("")
    audit.loc[other, "Exclusion_Reason"] = "Pressure_or_permeability_definition_not_confirmed"
    audit.loc[bad, "Inclusion_Status"] = "Excluded"

    model = audit.loc[audit["Inclusion_Status"].eq("Included")].copy()
    model["PWF_LMH_bar"] = model["Unified_PWF_LMH_bar"].astype(float)
    model["log10_PWF"] = np.log10(model["PWF_LMH_bar"])
    model["x_test_pressure_bar"] = model["Test_Pressure_bar"]
    model["Research_Family"] = model["q_related_family_group"].fillna(model["id_DOI"]).astype(str)
    model.loc[model["Research_Family"].str.strip().eq(""), "Research_Family"] = model["id_DOI"]

    missing_required = [c for c in CATEGORICAL_FEATURES + BINARY_FEATURES if c not in model.columns]
    if missing_required:
        raise KeyError(f"Missing declared features: {missing_required}")

    active_binary = []
    for c in BINARY_FEATURES:
        x = pd.to_numeric(model[c], errors="coerce")
        if x.nunique(dropna=True) > 1:
            model[c] = x
            active_binary.append(c)

    active_numeric = []
    min_count = max(6, math.ceil(len(model) * 0.05))
    for c in NUMERIC_CANDIDATES:
        if c not in model.columns:
            continue
        x = pd.to_numeric(model[c], errors="coerce")
        if x.notna().sum() >= min_count and x.nunique(dropna=True) > 1:
            model[c] = x
            active_numeric.append(c)

    model = model.sort_values(["Research_Family", "id_DOI", "id_sample"]).reset_index(drop=True)
    model["Model_Row_ID"] = [f"PWF-{i:03d}" for i in range(1, len(model) + 1)]

    audit_export = audit[[
        "Candidate_Row", "id_paper", "id_DOI", "id_sample", "id_sample_role",
        "x_task_family", "x_material_family", "x_matrix_family", "y_PWP_LMH_bar",
        "y_PWF_LMH", "Test_Pressure_bar", "Unified_PWF_LMH_bar", "Inclusion_Status",
        "Value_Source", "Exclusion_Reason", "q_evidence_grade", "q_raw_quality_notes"
    ]].copy()
    return model, audit_export, CATEGORICAL_FEATURES, active_binary, active_numeric


def make_preprocessor(cat: list[str], num: list[str]) -> ColumnTransformer:
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("categorical", cat_pipe, cat), ("numeric", num_pipe, num)])


def model_specs(preprocessor):
    return {
        "SVR": (
            Pipeline([("prep", preprocessor), ("model", SVR(kernel="rbf"))]),
            {"model__C": [1.0, 10.0], "model__epsilon": [0.05, 0.15], "model__gamma": ["scale"]},
        ),
        "XGBoost": (
            Pipeline([("prep", preprocessor), ("model", XGBRegressor(
                objective="reg:squarederror", n_estimators=250, subsample=0.85,
                colsample_bytree=0.85, reg_lambda=5.0, random_state=RANDOM_STATE,
                n_jobs=1, verbosity=0,
            ))]),
            {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.08]},
        ),
        "RandomForest": (
            Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(
                n_estimators=350, random_state=RANDOM_STATE, n_jobs=1,
            ))]),
            {"model__min_samples_leaf": [1, 3], "model__max_features": [0.5, 1.0]},
        ),
        "NeuralNetwork": (
            Pipeline([("prep", preprocessor), ("model", MLPRegressor(
                solver="lbfgs", max_iter=3000, random_state=RANDOM_STATE,
            ))]),
            {"model__hidden_layer_sizes": [(16,), (32, 16)], "model__alpha": [0.01, 0.1]},
        ),
    }


def safe_spearman(y, p) -> float:
    result = spearmanr(y, p)
    return float(result.statistic) if np.isfinite(result.statistic) else np.nan


def metric_row(name: str, y_log: np.ndarray, p_log: np.ndarray) -> dict:
    y_raw, p_raw = np.power(10.0, y_log), np.power(10.0, p_log)
    return {
        "Model": name,
        "N": len(y_log),
        "Log_R2": r2_score(y_log, p_log),
        "Log_MAE": mean_absolute_error(y_log, p_log),
        "Log_RMSE": mean_squared_error(y_log, p_log) ** 0.5,
        "Typical_Fold_Error": 10 ** mean_absolute_error(y_log, p_log),
        "Raw_R2": r2_score(y_raw, p_raw),
        "Raw_MAE_LMH_bar": mean_absolute_error(y_raw, p_raw),
        "Raw_RMSE_LMH_bar": mean_squared_error(y_raw, p_raw) ** 0.5,
        "Spearman_Rho": safe_spearman(y_log, p_log),
    }


def run_nested_group_cv(model: pd.DataFrame, features: list[str], cat: list[str], num: list[str]):
    X = model[features].copy()
    y = model["log10_PWF"].to_numpy(float)
    groups = model["Research_Family"].astype(str).to_numpy()
    logo = LeaveOneGroupOut()
    predictions = {"MedianBaseline": np.full(len(model), np.nan)}
    best_params = {k: [] for k in ("SVR", "XGBoost", "RandomForest", "NeuralNetwork")}
    fold_records = []

    for model_name in best_params:
        predictions[model_name] = np.full(len(model), np.nan)

    for fold_no, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), 1):
        train_groups = groups[train_idx]
        test_group = str(groups[test_idx][0])
        if set(train_groups).intersection(set(groups[test_idx])):
            raise AssertionError("Group leakage detected")
        predictions["MedianBaseline"][test_idx] = np.median(y[train_idx])
        n_inner = min(3, len(np.unique(train_groups)))
        inner = GroupKFold(n_splits=n_inner)
        specs = model_specs(make_preprocessor(cat, num))
        for model_name, (pipe, grid) in specs.items():
            search = GridSearchCV(
                pipe, grid, scoring="neg_mean_absolute_error", cv=inner,
                n_jobs=1, refit=True, error_score="raise",
            )
            search.fit(X.iloc[train_idx], y[train_idx], groups=train_groups)
            pred = search.predict(X.iloc[test_idx])
            predictions[model_name][test_idx] = pred
            best_params[model_name].append({
                "Outer_Fold": fold_no, "Test_Family": test_group,
                "Best_Params": json.dumps(search.best_params_, ensure_ascii=False, sort_keys=True),
                "Inner_Log_MAE": -float(search.best_score_),
            })
        for name, pred_all in predictions.items():
            p = pred_all[test_idx]
            fold_records.append({
                "Outer_Fold": fold_no, "Test_Family": test_group, "Model": name,
                "N_Test": len(test_idx), "Fold_Log_MAE": mean_absolute_error(y[test_idx], p),
                "Fold_Raw_MAE_LMH_bar": mean_absolute_error(10 ** y[test_idx], 10 ** p),
                "Fold_Log_R2": r2_score(y[test_idx], p) if len(test_idx) >= 2 else np.nan,
            })

    for name, p in predictions.items():
        if np.isnan(p).any():
            raise AssertionError(f"Incomplete OOF predictions for {name}")
    metrics = pd.DataFrame([metric_row(name, y, p) for name, p in predictions.items()])
    metrics = metrics.sort_values("Log_MAE").reset_index(drop=True)
    fold_df = pd.DataFrame(fold_records)
    param_df = pd.concat([pd.DataFrame(v).assign(Model=k) for k, v in best_params.items()], ignore_index=True)

    pred_df = model[["Model_Row_ID", "id_paper", "id_DOI", "id_sample", "Research_Family"]].copy()
    pred_df["Actual_log10_PWF"] = y
    pred_df["Actual_PWF_LMH_bar"] = 10 ** y
    for name, p in predictions.items():
        pred_df[f"Pred_{name}_log10_PWF"] = p
        pred_df[f"Pred_{name}_PWF_LMH_bar"] = 10 ** p
        pred_df[f"Abs_Error_{name}_log10"] = np.abs(y - p)
    return metrics, fold_df, param_df, pred_df


def fit_final_models(model, features, cat, num):
    X = model[features]
    y = model["log10_PWF"].to_numpy(float)
    groups = model["Research_Family"].astype(str).to_numpy()
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    fitted = {}
    final_rows = []
    for name, (pipe, grid) in model_specs(make_preprocessor(cat, num)).items():
        search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1, refit=True)
        search.fit(X, y, groups=groups)
        fitted[name] = search.best_estimator_
        joblib.dump(search.best_estimator_, MODELS / f"{name}_full_data_pipeline.joblib")
        final_rows.append({"Model": name, "Best_Params": json.dumps(search.best_params_, sort_keys=True),
                           "Grouped_CV_Log_MAE": -float(search.best_score_)})
    return pd.DataFrame(final_rows)


def create_plots(metrics: pd.DataFrame, pred_df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    models = ["SVR", "XGBoost", "RandomForest", "NeuralNetwork"]
    y = pred_df["Actual_log10_PWF"].to_numpy()
    for name in models:
        p = pred_df[f"Pred_{name}_log10_PWF"].to_numpy()
        lims = [min(y.min(), p.min()) - 0.15, max(y.max(), p.max()) + 0.15]
        row = metrics.loc[metrics.Model.eq(name)].iloc[0]
        fig, ax = plt.subplots(figsize=(6.2, 5.3))
        ax.scatter(y, p, s=37, alpha=0.78, color="#1f77b4", edgecolor="white", linewidth=0.5)
        ax.plot(lims, lims, "--", color="#555555", linewidth=1.3)
        ax.set(xlim=lims, ylim=lims, xlabel="Observed log10(PWF / LMH bar$^{-1}$)",
               ylabel="OOF predicted log10(PWF / LMH bar$^{-1}$)", title=f"{name}: family-level out-of-fold prediction")
        ax.text(0.04, 0.96, f"R² = {row.Log_R2:.3f}\nMAE = {row.Log_MAE:.3f} log\nTypical error = {row.Typical_Fold_Error:.2f}×",
                transform=ax.transAxes, va="top", bbox={"boxstyle": "round", "fc": "white", "ec": "#bbbbbb"})
        fig.tight_layout()
        fig.savefig(FIGURES / f"{name}_observed_vs_predicted.png", dpi=300)
        fig.savefig(FIGURES / f"{name}_observed_vs_predicted.pdf")
        plt.close(fig)

    comp = metrics.loc[metrics.Model.isin(models)].copy().sort_values("Log_MAE")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    colors = ["#2b6cb0", "#38a169", "#dd6b20", "#805ad5"]
    axes[0].bar(comp.Model, comp.Log_R2, color=colors)
    axes[0].axhline(0, color="#555555", linewidth=0.8)
    axes[0].set(ylabel="OOF R² on log10(PWF)", title="Higher is better")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(comp.Model, comp.Typical_Fold_Error, color=colors)
    axes[1].set(ylabel="Typical multiplicative error (×)", title="Lower is better")
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle("Four-model comparison under research-family holdout")
    fig.tight_layout()
    fig.savefig(FIGURES / "four_model_comparison.png", dpi=300)
    fig.savefig(FIGURES / "four_model_comparison.pdf")
    plt.close(fig)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    display = df.copy()
    for c in display.select_dtypes(include=["number"]).columns:
        display[c] = display[c].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    header = "| " + " | ".join(map(str, display.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in display.astype(str).to_numpy()]
    return "\n".join([header, separator, *rows])


def main() -> None:
    ensure_dirs()
    model, audit, cat, binary, numeric = build_dataset()
    features = cat + binary + numeric
    forbidden = [c for c in features if c.startswith("mfp_") or "morgan" in c.lower() or c.startswith("y_") or c.startswith("id_")]
    if forbidden:
        raise AssertionError(f"Forbidden inputs: {forbidden}")
    if model["Research_Family"].nunique() < 10:
        raise AssertionError("Too few independent research families")
    if model.duplicated(["id_DOI", "id_sample"]).any():
        raise AssertionError("Duplicate DOI + sample rows")

    metrics, folds, params, predictions = run_nested_group_cv(model, features, cat, binary + numeric)
    final_params = fit_final_models(model, features, cat, binary + numeric)
    create_plots(metrics, predictions)

    audit.to_csv(TABLES / "sample_audit.csv", index=False)
    model_export_cols = ["Model_Row_ID", "id_paper", "id_DOI", "id_sample", "Research_Family",
                         "PWF_LMH_bar", "log10_PWF", "Value_Source"] + features
    model[model_export_cols].to_csv(TABLES / "model_input.csv", index=False)
    metrics.to_csv(TABLES / "model_comparison.csv", index=False)
    folds.to_csv(TABLES / "fold_metrics.csv", index=False)
    params.to_csv(TABLES / "outer_best_parameters.csv", index=False)
    predictions.to_csv(TABLES / "oof_predictions.csv", index=False)
    final_params.to_csv(TABLES / "final_model_parameters.csv", index=False)

    coverage_rows = []
    for c in features:
        coverage_rows.append({
            "Feature": c,
            "Feature_Type": "categorical" if c in cat else ("binary" if c in binary else "numeric"),
            "Nonmissing_N": int(model[c].notna().sum()),
            "Coverage_pct": 100 * float(model[c].notna().mean()),
            "Unique_N": int(model[c].nunique(dropna=True)),
            "Meaning": "Pre-fabrication material, recipe, route, process, or test-condition input",
        })
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(TABLES / "feature_dictionary.csv", index=False)

    best_ml = metrics.loc[metrics.Model.ne("MedianBaseline")].sort_values("Log_MAE").iloc[0]
    baseline = metrics.loc[metrics.Model.eq("MedianBaseline")].iloc[0]
    meta = {
        "source": str(SOURCE),
        "candidate_rows": int(len(audit)),
        "candidate_doi": int(audit.id_DOI.nunique()),
        "included_rows": int(len(model)),
        "included_doi": int(model.id_DOI.nunique()),
        "research_families": int(model.Research_Family.nunique()),
        "raw_input_features": int(len(features)),
        "categorical_features": len(cat), "binary_features": len(binary), "numeric_features": len(numeric),
        "target": "log10(PWF_LMH_bar)",
        "validation": "Nested leave-one-research-family-out; inner grouped CV",
        "best_model_by_log_mae": str(best_ml.Model),
        "best_log_r2": float(best_ml.Log_R2), "best_log_mae": float(best_ml.Log_MAE),
        "best_typical_error_x": float(best_ml.Typical_Fold_Error),
        "median_baseline_log_r2": float(baseline.Log_R2),
        "median_baseline_log_mae": float(baseline.Log_MAE),
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    report = "# 全数据库 PWF 四模型结果\n\n"
    report += f"- 候选数据：{meta['candidate_rows']} 条，{meta['candidate_doi']} 篇 DOI。\n"
    report += f"- 严格训练集：{meta['included_rows']} 条，{meta['included_doi']} 篇 DOI，{meta['research_families']} 个研究系列。\n"
    report += f"- 输入：{meta['raw_input_features']} 个原始特征；不含 Morgan 指纹，不含实测形貌与其他性能输出。\n"
    report += "- 目标：直接预测 log10(PWF)，再还原成 PWF；不使用 anchor。\n"
    report += "- 验证：外层整组留出一个研究系列；内层只在训练系列中调参。\n\n"
    report += "## 主要结果\n\n"
    report += dataframe_to_markdown(metrics) + "\n\n"
    report += f"当前按 log-MAE 排名最好的学习模型是 **{best_ml.Model}**：Log R²={best_ml.Log_R2:.3f}，Log MAE={best_ml.Log_MAE:.3f}，典型误差约 {best_ml.Typical_Fold_Error:.2f} 倍。\n\n"
    report += "这是真正的跨论文系列 blind prediction，不靠目标体系的实测 anchor。若 R² 仍不高，说明全库跨论文差异还没有被现有配方和工艺字段充分解释，不能只靠换复杂模型解决。\n"
    (OUT / "全数据库PWF四模型结果说明.md").write_text(report, encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
