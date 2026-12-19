from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/pwf_gao_adapted_2026-08-28"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
BASE_SCRIPT = ROOT / "outputs/pwf_full_database_model_2026-08-18/run_full_pwf_models.py"
ROUTE_SCRIPT = ROOT / "outputs/pwf_route_diagnostic_2026-08-28/run_route_diagnostic.py"
SEED = 20260828


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def apply_guillen_composition_correction(df: pd.DataFrame) -> pd.DataFrame:
    """Correct a confirmed semantic shift in the working analysis copy only."""
    out = df.copy()
    mask = out["id_DOI"].astype(str).str.upper().eq("10.1039/B925269J".upper())
    for idx in out.index[mask]:
        sample = str(out.at[idx, "id_sample"])
        ratio = sample.split(" PANI:PSf")[0]
        pani_part, psf_part = [float(v) for v in ratio.split(":")]
        total = pani_part + psf_part
        pani_wt = 18.0 * pani_part / total
        psf_wt = 18.0 * psf_part / total
        out.at[idx, "x_total_polymer_wt_pct"] = 18.0
        out.at[idx, "x_conductive_total_dope_wt_pct"] = pani_wt
        out.at[idx, "x_conductive_polymer_fraction_pct"] = 100.0 * pani_part / total
        if "x_conductive_to_matrix_mass_pct" in out.columns:
            out.at[idx, "x_conductive_to_matrix_mass_pct"] = 100.0 * pani_wt / psf_wt if psf_wt else np.nan
    return out


def get_dataset():
    base = load_module(BASE_SCRIPT, "pwf_base_gao")
    route = load_module(ROUTE_SCRIPT, "pwf_route_gao")
    model, _, cat, binary, numeric = base.build_dataset()
    model, unit_corrections = route.correct_confirmed_unit_errors(model)
    model = apply_guillen_composition_correction(model)
    return model, base, cat, binary, numeric, unit_corrections


CONTEXT = [
    "x_material_family", "x_matrix_family", "x_material_source",
    "x_membrane_geometry", "x_task_family", "x_network_route",
]

GAO_ADAPTED_BINARY = [
    "x_support_present", "x_post_doped", "x_dedoping_step",
    "x_oxidant_APS", "x_solvent_NMP", "x_solvent_DMF", "x_solvent_4MP",
    "x_dopant_HCl", "x_dopant_DBSA", "x_additive_PEG", "x_coag_water",
]

GAO_ADAPTED_NUMERIC = [
    # Unified composition bases only. Ambiguous raw amounts are intentionally excluded.
    "x_total_polymer_wt_pct", "x_conductive_total_dope_wt_pct",
    "x_conductive_polymer_fraction_pct",
    # Fabrication and post-treatment blocks shared across multiple research families.
    "x_polymerization_temp_C", "x_polymerization_time_h",
    "x_dope_mix_temp_C", "x_dope_mix_time_h", "x_nips_gap_um",
    "x_air_exposure_s", "x_coag_temp_C", "x_coag_time_h",
    "x_post_treatment_time_h", "x_post_dopant_concentration_M",
]


def build_feature_sets(base, model, cat, binary, numeric):
    historical = cat + binary + numeric
    adapted_numeric = [c for c in GAO_ADAPTED_NUMERIC if c in model.columns]
    adapted_binary = [c for c in GAO_ADAPTED_BINARY if c in model.columns]
    return {
        "Context_only": dict(cat=CONTEXT, num=[]),
        "Gao_adapted": dict(cat=CONTEXT, num=adapted_binary + adapted_numeric),
        "Historical_54": dict(cat=cat, num=binary + numeric),
    }


def preprocess(cat, num, native_missing: bool):
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    if native_missing:
        num_pipe = "passthrough"
    else:
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
    return ColumnTransformer([
        ("cat", cat_pipe, cat),
        ("num", num_pipe, num),
    ], verbose_feature_names_out=False)


def make_models(cat, num):
    standard = preprocess(cat, num, native_missing=False)
    native = preprocess(cat, num, native_missing=True)
    return {
        "SVR": Pipeline([
            ("prep", standard),
            ("model", SVR(C=10.0, epsilon=0.10, gamma="scale")),
        ]),
        "XGBoost": Pipeline([
            ("prep", native),
            ("model", XGBRegressor(
                objective="reg:squarederror", n_estimators=250, max_depth=2,
                learning_rate=0.04, min_child_weight=4, subsample=0.85,
                colsample_bytree=0.85, reg_lambda=8.0, reg_alpha=0.1,
                random_state=SEED, n_jobs=1, verbosity=0,
            )),
        ]),
        "RandomForest": Pipeline([
            ("prep", standard),
            ("model", RandomForestRegressor(
                n_estimators=250, min_samples_leaf=3, max_features=0.7,
                random_state=SEED, n_jobs=1,
            )),
        ]),
        "NeuralNetwork": Pipeline([
            ("prep", standard),
            ("model", MLPRegressor(
                hidden_layer_sizes=(16,), alpha=0.1, solver="lbfgs",
                max_iter=2500, random_state=SEED,
            )),
        ]),
    }


def metrics(y, pred):
    raw_y, raw_p = np.power(10.0, y), np.power(10.0, pred)
    mae = mean_absolute_error(y, pred)
    return {
        "Log_R2": r2_score(y, pred),
        "Log_MAE": mae,
        "Log_RMSE": mean_squared_error(y, pred) ** 0.5,
        "Typical_Error_x": 10 ** mae,
        "Raw_R2": r2_score(raw_y, raw_p),
        "Raw_MAE_LMH_bar": mean_absolute_error(raw_y, raw_p),
    }


def family_logo(model, feature_sets):
    y = model["log10_PWF"].to_numpy(float)
    groups = model["Research_Family"].astype(str).to_numpy()
    rows, prediction_frames = [], []
    for block, spec in feature_sets.items():
        features = spec["cat"] + spec["num"]
        X = model[features]
        preds = {name: np.full(len(model), np.nan) for name in make_models(spec["cat"], spec["num"])}
        baseline = np.full(len(model), np.nan)
        for train, test in LeaveOneGroupOut().split(X, y, groups):
            if set(groups[train]).intersection(groups[test]):
                raise AssertionError("Research-family leakage")
            baseline[test] = np.median(y[train])
            for name, pipeline in make_models(spec["cat"], spec["num"]).items():
                pipeline.fit(X.iloc[train], y[train])
                preds[name][test] = pipeline.predict(X.iloc[test])
        for name, pred in {"MedianBaseline": baseline, **preds}.items():
            if np.isnan(pred).any():
                raise AssertionError((block, name, "incomplete predictions"))
            rows.append({"Validation": "Research_family_LOFO", "Feature_Block": block,
                         "Model": name, "N": len(y), **metrics(y, pred)})
            p = model[["Model_Row_ID", "id_DOI", "id_sample", "Research_Family"]].copy()
            p.insert(0, "Validation", "Research_family_LOFO")
            p.insert(1, "Feature_Block", block)
            p.insert(2, "Model", name)
            p["Actual_log10_PWF"] = y
            p["Pred_log10_PWF"] = pred
            p["Actual_PWF_LMH_bar"] = 10 ** y
            p["Pred_PWF_LMH_bar"] = 10 ** pred
            prediction_frames.append(p)
    return pd.DataFrame(rows), pd.concat(prediction_frames, ignore_index=True)


def random_interpolation(model, feature_sets, repeats=10):
    y = model["log10_PWF"].to_numpy(float)
    rows = []
    for repeat in range(repeats):
        train, test = train_test_split(np.arange(len(model)), test_size=0.20,
                                       random_state=SEED + repeat)
        for block, spec in feature_sets.items():
            X = model[spec["cat"] + spec["num"]]
            base_pred = np.repeat(np.median(y[train]), len(test))
            rows.append({"Repeat": repeat + 1, "Validation": "Random_80_20",
                         "Feature_Block": block, "Model": "MedianBaseline",
                         "N_Test": len(test), **metrics(y[test], base_pred)})
            for name, pipeline in make_models(spec["cat"], spec["num"]).items():
                pipeline.fit(X.iloc[train], y[train])
                pred = pipeline.predict(X.iloc[test])
                rows.append({"Repeat": repeat + 1, "Validation": "Random_80_20",
                             "Feature_Block": block, "Model": name,
                             "N_Test": len(test), **metrics(y[test], pred)})
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["Validation", "Feature_Block", "Model"], as_index=False).agg(
        Repeats=("Repeat", "size"),
        Median_Log_R2=("Log_R2", "median"),
        Q25_Log_R2=("Log_R2", lambda x: x.quantile(.25)),
        Q75_Log_R2=("Log_R2", lambda x: x.quantile(.75)),
        Median_Log_MAE=("Log_MAE", "median"),
        Median_Typical_Error_x=("Typical_Error_x", "median"),
        Median_Raw_R2=("Raw_R2", "median"),
    )
    return raw, summary


def coverage_audit(model, feature_sets):
    rows = []
    for block, spec in feature_sets.items():
        for kind, columns in (("categorical", spec["cat"]), ("numeric_or_binary", spec["num"])):
            for c in columns:
                x = model[c]
                if kind == "numeric_or_binary" and set(pd.to_numeric(x, errors="coerce").dropna().unique()).issubset({0, 1}):
                    positive = pd.to_numeric(x, errors="coerce").eq(1)
                    positive_families = model.loc[positive, "Research_Family"].nunique()
                else:
                    positive_families = np.nan
                rows.append({
                    "Feature_Block": block, "Feature": c, "Type": kind,
                    "Nonmissing_N": int(x.notna().sum()),
                    "Coverage_pct": 100 * float(x.notna().mean()),
                    "Research_families_with_value": int(model.loc[x.notna(), "Research_Family"].nunique()),
                    "Unique_N": int(x.nunique(dropna=True)),
                    "Positive_research_families_if_binary": positive_families,
                })
    return pd.DataFrame(rows)


def plots(logo_metrics, random_summary):
    learned_logo = logo_metrics[logo_metrics.Model.ne("MedianBaseline")].copy()
    learned_random = random_summary[random_summary.Model.ne("MedianBaseline")].copy()
    blocks = ["Context_only", "Gao_adapted", "Historical_54"]
    models = ["SVR", "XGBoost", "RandomForest", "NeuralNetwork"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = .18
    x = np.arange(len(blocks))
    for i, name in enumerate(models):
        g = learned_logo[learned_logo.Model.eq(name)].set_index("Feature_Block").reindex(blocks)
        axes[0].bar(x + (i - 1.5) * width, g["Log_R2"], width, label=name)
        axes[1].bar(x + (i - 1.5) * width, g["Typical_Error_x"], width, label=name)
    axes[0].axhline(0, color="#555", lw=.8)
    axes[0].set_ylabel("Research-family LOFO log R²")
    axes[1].set_ylabel("Typical multiplicative error (×)")
    for ax in axes:
        ax.set_xticks(x, blocks, rotation=18)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"feature_block_family_logo_comparison.{ext}", dpi=300)
    plt.close(fig)

    merged = learned_logo[["Feature_Block", "Model", "Log_R2"]].merge(
        learned_random[["Feature_Block", "Model", "Median_Log_R2"]],
        on=["Feature_Block", "Model"], how="inner")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for block, marker in zip(blocks, ["o", "s", "^"]):
        g = merged[merged.Feature_Block.eq(block)]
        ax.scatter(g["Median_Log_R2"], g["Log_R2"], s=70, marker=marker, label=block)
        for _, r in g.iterrows():
            ax.annotate(r["Model"], (r["Median_Log_R2"], r["Log_R2"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=7)
    ax.axhline(0, color="#777", lw=.8)
    ax.axvline(0, color="#777", lw=.8)
    ax.set_xlabel("Median R²: random 80/20 interpolation")
    ax.set_ylabel("R²: research-family LOFO extrapolation")
    ax.set_title("The same model can look strong under random splitting but fail on new families")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"random_vs_family_validation.{ext}", dpi=300)
    plt.close(fig)


def markdown_table(df, columns):
    d = df[columns].copy()
    for c in d.select_dtypes(include="number"):
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in d.to_numpy()]
    return "\n".join(lines)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    model, base, cat, binary, numeric, unit_corrections = get_dataset()
    feature_sets = build_feature_sets(base, model, cat, binary, numeric)

    forbidden = {"x_base_content_raw", "x_conductive_amount_raw", "x_test_pressure_bar"}
    if forbidden.intersection(feature_sets["Gao_adapted"]["cat"] + feature_sets["Gao_adapted"]["num"]):
        raise AssertionError("Gao-adapted block contains ambiguous or incompletely backfilled fields")

    logo, predictions = family_logo(model, feature_sets)
    random_raw, random_summary = random_interpolation(model, feature_sets, repeats=10)
    coverage = coverage_audit(model, feature_sets)
    plots(logo, random_summary)

    logo.to_csv(TABLES / "family_logo_feature_block_metrics.csv", index=False)
    predictions.to_csv(TABLES / "family_logo_predictions.csv", index=False)
    random_raw.to_csv(TABLES / "random_80_20_repeat_metrics.csv", index=False)
    random_summary.to_csv(TABLES / "random_80_20_summary.csv", index=False)
    coverage.to_csv(TABLES / "feature_block_coverage.csv", index=False)
    unit_corrections.to_csv(TABLES / "confirmed_unit_corrections_used.csv", index=False)

    card = """# best_skill card\n\n- best_skill: prediction diagnostic with explicit feature blocks and two validation targets\n- train_signal: 124 PWF samples but only 25 independent research families; old model used 54 mixed-coverage inputs\n- selection_split: Gao-adapted feature block on corrected PWF data\n- heldout_gate: research-family LOFO must not deteriorate while random 80/20 interpolation is reported separately\n- accepted_patterns: unit correction, unified composition bases, grouped validation, native XGBoost missing values\n- rejected_patterns: Morgan for current PWF, ambiguous raw composition values, selectively backfilled pressure, outcome-derived morphology\n- patch_scope: diagnostic benchmark only; no formal workbook overwrite\n- reject_if: family leakage, target leakage, incomplete OOF predictions, or use of unharmonized pressure feature\n"""
    (OUT / "best_skill.md").write_text(card, encoding="utf-8")

    logo_display = logo[logo.Model.ne("MedianBaseline")].sort_values(["Feature_Block", "Log_MAE"])
    rand_display = random_summary[random_summary.Model.ne("MedianBaseline")].sort_values(
        ["Feature_Block", "Median_Log_MAE"])
    report = "# 适配本项目的Gao式PWF诊断\n\n"
    report += "## 当前定位\n\n"
    report += "本轮不是照搬Gao，也不是最终模型。它只检查三个问题：特征块是否有帮助、随机拆分会把成绩抬高多少、严格跨研究系列预测是否改善。正式模型A未修改。\n\n"
    report += "## 数据和修正\n\n"
    report += f"- {len(model)}个PWF样品，{model.id_DOI.nunique()}个DOI，{model.Research_Family.nunique()}个研究系列。\n"
    report += "- 使用已确认的Kurada五条单位修正。\n"
    report += "- 在分析副本中修正Guillen 2010总聚合物/PANI/PSf配方列；不覆盖正式表。\n"
    report += "- Gao-adapted块不使用Morgan、不使用配方基准混杂的raw amount，也暂不使用尚未全库回填的pressure。\n\n"
    report += "## 三个特征块\n\n"
    report += "- Context_only：材料、基体、来源、膜形态、任务和网络路线。\n"
    report += "- Gao_adapted：Context加统一配方、常见化学类别、相转化和后处理条件。\n"
    report += "- Historical_54：旧模型全部54个特征，作为历史对照。\n\n"
    report += "## Research-family LOFO\n\n"
    report += markdown_table(logo_display, ["Feature_Block", "Model", "Log_R2", "Log_MAE", "Typical_Error_x", "Raw_R2"]) + "\n\n"
    report += "## 随机80/20插值（10次中位数）\n\n"
    report += markdown_table(rand_display, ["Feature_Block", "Model", "Median_Log_R2", "Median_Log_MAE", "Median_Typical_Error_x", "Median_Raw_R2"]) + "\n\n"
    report += "## 解释规则\n\n"
    report += "随机拆分高、系列留出低，表示模型可以在见过的论文体系内插值，但不能可靠预测新研究体系。只有两种验证都改善，且系列留出稳定优于基线，才考虑后续优化。\n"
    (OUT / "适配本项目的Gao式PWF诊断报告.md").write_text(report, encoding="utf-8")
    print(logo_display[["Feature_Block", "Model", "Log_R2", "Log_MAE", "Typical_Error_x"]].to_string(index=False))
    print("\nRANDOM")
    print(rand_display[["Feature_Block", "Model", "Median_Log_R2", "Median_Log_MAE", "Median_Typical_Error_x"]].to_string(index=False))


if __name__ == "__main__":
    main()
