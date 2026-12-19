from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/pwf_route_diagnostic_2026-08-28"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
BASE_SCRIPT = ROOT / "outputs/pwf_full_database_model_2026-08-18/run_full_pwf_models.py"
SEED = 20260828


def load_base_module():
    spec = importlib.util.spec_from_file_location("pwf_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def correct_confirmed_unit_errors(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply only conversions explicitly supported by the source papers.

    m/(Pa s) -> LMH/bar uses factor 3.6e11. The old entries for the two
    Kurada papers were smaller by 1000, consistent with using 3.6e8.
    """
    out = df.copy()
    corrections = []
    evidence = {
        "10.1016/j.polymer.2018.08.032": (
            "Paper text: permeability increases from 3e-12 to 1.86e-10 m/(Pa s); "
            "correct values are 1.08 and 66.96 LMH/bar."
        ),
        "10.1016/j.seppur.2019.115736": (
            "Paper text: 5.5e-11, 1.2e-10 and 3.2e-11 m/(Pa s); "
            "correct values are 19.8, 43.2 and 11.52 LMH/bar."
        ),
    }
    for doi, note in evidence.items():
        mask = out["id_DOI"].eq(doi)
        for idx in out.index[mask]:
            old = float(out.at[idx, "PWF_LMH_bar"])
            new = old * 1000.0
            out.at[idx, "PWF_LMH_bar"] = new
            out.at[idx, "log10_PWF"] = math.log10(new)
            corrections.append({
                "id_DOI": doi,
                "id_sample": out.at[idx, "id_sample"],
                "Old_PWF_LMH_bar": old,
                "Corrected_PWF_LMH_bar": new,
                "Correction_Factor": 1000.0,
                "Evidence": note,
            })
    return out, pd.DataFrame(corrections)


def make_subsets(df: pd.DataFrame) -> dict[str, pd.Series]:
    water_flat = df["x_task_family"].eq("UF_NF_WATER") & df["x_membrane_geometry"].eq("FLAT_SHEET")
    blend_control = df["x_network_route"].isin(["BLENDED_COMPOSITE", "CONTROL_NONE"])
    return {
        "Full_corrected": pd.Series(True, index=df.index),
        "Water_flat": water_flat,
        "Water_flat_blend_control": water_flat & blend_control,
        "Water_flat_blend_only": water_flat & df["x_network_route"].eq("BLENDED_COMPOSITE"),
        "Water_flat_matrix_based": water_flat & blend_control & ~df["x_matrix_family"].isin(["PANI", "S_PANI"]),
    }


def active_features(base, df: pd.DataFrame):
    cat = [c for c in base.CATEGORICAL_FEATURES if df[c].nunique(dropna=True) > 1]
    binary = []
    for c in base.BINARY_FEATURES:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").nunique(dropna=True) > 1:
            binary.append(c)
    numeric = []
    min_count = max(6, math.ceil(len(df) * 0.05))
    for c in base.NUMERIC_CANDIDATES:
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().sum() >= min_count and x.nunique(dropna=True) > 1:
            numeric.append(c)
    return cat, binary, numeric


def family_error_table(pred: pd.DataFrame, model: pd.DataFrame, subset: str) -> pd.DataFrame:
    cols = ["Model_Row_ID", "x_task_family", "x_network_route", "x_material_family",
            "x_matrix_family", "x_membrane_geometry", "Value_Source"]
    d = pred.merge(model[cols], on="Model_Row_ID", how="left", validate="one_to_one")
    rows = []
    for fam, g in d.groupby("Research_Family", dropna=False):
        rows.append({
            "Subset": subset,
            "Research_Family": fam,
            "N": len(g),
            "DOI_N": g["id_DOI"].nunique(),
            "Median_Actual_PWF": g["Actual_PWF_LMH_bar"].median(),
            "Min_Actual_PWF": g["Actual_PWF_LMH_bar"].min(),
            "Max_Actual_PWF": g["Actual_PWF_LMH_bar"].max(),
            "XGB_Log_MAE": g["Abs_Error_XGBoost_log10"].mean(),
            "RF_Log_MAE": g["Abs_Error_RandomForest_log10"].mean(),
            "SVR_Log_MAE": g["Abs_Error_SVR_log10"].mean(),
            "NN_Log_MAE": g["Abs_Error_NeuralNetwork_log10"].mean(),
            "Task": " | ".join(sorted(g["x_task_family"].dropna().astype(str).unique())),
            "Route": " | ".join(sorted(g["x_network_route"].dropna().astype(str).unique())),
            "Material": " | ".join(sorted(g["x_material_family"].dropna().astype(str).unique())),
            "Matrix": " | ".join(sorted(g["x_matrix_family"].dropna().astype(str).unique())),
            "Geometry": " | ".join(sorted(g["x_membrane_geometry"].dropna().astype(str).unique())),
            "Value_Source": " | ".join(sorted(g["Value_Source"].dropna().astype(str).unique())),
        })
    return pd.DataFrame(rows).sort_values("XGB_Log_MAE", ascending=False)


def save_figures(metrics: pd.DataFrame, family_errors: pd.DataFrame, df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    learned = metrics[metrics["Model"].ne("MedianBaseline")].copy()
    order = ["Full_corrected", "Water_flat", "Water_flat_blend_control",
             "Water_flat_blend_only", "Water_flat_matrix_based"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for model_name, g in learned.groupby("Model"):
        g = g.set_index("Subset").reindex(order)
        axes[0].plot(range(len(order)), g["Log_R2"], marker="o", label=model_name)
        axes[1].plot(range(len(order)), g["Typical_Fold_Error"], marker="o", label=model_name)
    for ax in axes:
        ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
        ax.grid(axis="y", alpha=.2)
    axes[0].axhline(0, color="#666", lw=.8)
    axes[0].set_ylabel("Family-holdout R2 on log10(PWF)")
    axes[1].set_ylabel("Typical multiplicative error (x)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("R2 across predeclared subsets")
    axes[1].set_title("Prediction error across predeclared subsets")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"subset_model_comparison.{ext}", dpi=300)
    plt.close(fig)

    top = family_errors[family_errors["Subset"].eq("Full_corrected")].head(15).sort_values("XGB_Log_MAE")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.barh(top["Research_Family"].astype(str), top["XGB_Log_MAE"], color="#2b6cb0")
    ax.set_xlabel("XGBoost mean absolute error on log10(PWF)")
    ax.set_title("Largest held-out research-family errors after confirmed unit correction")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"family_error_rank.{ext}", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    route_order = df.groupby("x_network_route")["log10_PWF"].median().sort_values().index
    data = [df.loc[df["x_network_route"].eq(r), "log10_PWF"].to_numpy() for r in route_order]
    ax.boxplot(data, tick_labels=route_order, showfliers=True)
    ax.set_ylabel("log10(PWF / LMH bar-1)")
    ax.set_title("PWF distribution differs strongly by conductive-network route")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"pwf_distribution_by_route.{ext}", dpi=300)
    plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    base = load_base_module()
    model, audit, _, _, _ = base.build_dataset()
    model, corrections = correct_confirmed_unit_errors(model)
    subsets = make_subsets(model)

    subset_rows, metric_frames, fold_frames, pred_frames, family_frames, feature_rows = [], [], [], [], [], []
    for subset_name, mask in subsets.items():
        d = model.loc[mask].copy().reset_index(drop=True)
        if d["Research_Family"].nunique() < 10:
            raise AssertionError(f"{subset_name}: fewer than 10 research families")
        cat, binary, numeric = active_features(base, d)
        features = cat + binary + numeric
        print(f"RUN {subset_name}: N={len(d)}, DOI={d.id_DOI.nunique()}, families={d.Research_Family.nunique()}, features={len(features)}", flush=True)
        metrics, folds, params, pred = base.run_nested_group_cv(d, features, cat, binary + numeric)
        metrics.insert(0, "Subset", subset_name)
        folds.insert(0, "Subset", subset_name)
        params.insert(0, "Subset", subset_name)
        pred.insert(0, "Subset", subset_name)
        metric_frames.append(metrics)
        fold_frames.append(folds)
        pred_frames.append(pred)
        family_frames.append(family_error_table(pred.drop(columns="Subset"), d, subset_name))
        subset_rows.append({
            "Subset": subset_name, "N": len(d), "DOI_N": d.id_DOI.nunique(),
            "Research_Family_N": d.Research_Family.nunique(), "Feature_N": len(features),
            "PWF_Min": d.PWF_LMH_bar.min(), "PWF_Median": d.PWF_LMH_bar.median(),
            "PWF_Max": d.PWF_LMH_bar.max(),
            "Definition": {
                "Full_corrected": "All strict samples after confirmed Kurada unit correction",
                "Water_flat": "UF/NF water-pressure task and flat-sheet geometry",
                "Water_flat_blend_control": "Water_flat plus blended-composite or matched control route",
                "Water_flat_blend_only": "Water_flat and blended-composite route only",
                "Water_flat_matrix_based": "Water_flat blend/control with a separate nonconductive matrix polymer",
            }[subset_name],
        })
        for f in features:
            feature_rows.append({
                "Subset": subset_name, "Feature": f,
                "Coverage_pct": 100 * d[f].notna().mean(), "Unique_N": d[f].nunique(dropna=True),
                "Type": "categorical" if f in cat else ("binary" if f in binary else "numeric"),
            })

    metrics = pd.concat(metric_frames, ignore_index=True)
    folds = pd.concat(fold_frames, ignore_index=True)
    predictions = pd.concat(pred_frames, ignore_index=True)
    family_errors = pd.concat(family_frames, ignore_index=True)
    subset_summary = pd.DataFrame(subset_rows)
    feature_coverage = pd.DataFrame(feature_rows)

    corrections.to_csv(TABLES / "confirmed_unit_corrections.csv", index=False)
    subset_summary.to_csv(TABLES / "subset_summary.csv", index=False)
    metrics.to_csv(TABLES / "subset_model_comparison.csv", index=False)
    folds.to_csv(TABLES / "subset_fold_metrics.csv", index=False)
    predictions.to_csv(TABLES / "subset_oof_predictions.csv", index=False)
    family_errors.to_csv(TABLES / "family_error_audit.csv", index=False)
    feature_coverage.to_csv(TABLES / "feature_coverage_by_subset.csv", index=False)

    full_pred = predictions[predictions["Subset"].eq("Full_corrected")]
    sample_audit = full_pred[["Model_Row_ID", "id_paper", "id_DOI", "id_sample", "Research_Family",
                              "Actual_PWF_LMH_bar", "Actual_log10_PWF",
                              "Pred_XGBoost_PWF_LMH_bar", "Abs_Error_XGBoost_log10"]].copy()
    sample_audit.to_csv(TABLES / "corrected_sample_audit.csv", index=False)

    save_figures(metrics, family_errors, model)

    best = metrics[metrics.Model.ne("MedianBaseline")].sort_values("Log_MAE").iloc[0]
    full_best = metrics[(metrics.Subset.eq("Full_corrected")) & metrics.Model.ne("MedianBaseline")].sort_values("Log_MAE").iloc[0]
    digest = hashlib.sha256(pd.util.hash_pandas_object(model, index=True).values.tobytes()).hexdigest()
    result = {
        "python": sys.version,
        "seed": SEED,
        "dataset_sha256": digest,
        "unit_corrections_n": len(corrections),
        "subsets_n": len(subsets),
        "validation": "nested leave-one-research-family-out",
        "best_overall_subset": best.Subset,
        "best_overall_model": best.Model,
        "best_log_r2": float(best.Log_R2),
        "best_log_mae": float(best.Log_MAE),
        "best_typical_error_x": float(best.Typical_Fold_Error),
        "full_corrected_best_model": full_best.Model,
        "full_corrected_log_r2": float(full_best.Log_R2),
        "full_corrected_log_mae": float(full_best.Log_MAE),
    }
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# PWF 路线分层诊断结果

## 这次解决了什么

- 修正了 {len(corrections)} 个有正文证据支持的单位换算错误，涉及两篇 Kurada 论文。
- 没有因为残差大而删除任何论文。
- 在同一套整研究系列留出验证下，比较了 5 个预先定义的数据范围。
- 模型仍是直接预测 log10(PWF)，不使用 anchor，也不使用 Morgan 指纹。

## 最好结果

- 最好的范围：`{best.Subset}`。
- 最好的模型：`{best.Model}`。
- family-holdout Log R2：{best.Log_R2:.3f}。
- Log MAE：{best.Log_MAE:.3f}，典型误差约 {best.Typical_Fold_Error:.2f} 倍。
- 全部修正数据中最好的模型：`{full_best.Model}`，Log R2={full_best.Log_R2:.3f}，典型误差约 {full_best.Typical_Fold_Error:.2f} 倍。

## 解释原则

若缩小到可比路线后结果明显改善，说明主要问题是把不同成膜结构和测试任务混在一起。若仍未改善，说明当前配方和工艺字段还不足以解释跨论文差异，应优先补齐压力、膜厚度、支撑层类型、孔结构和测试协议，而不是继续堆复杂模型。
"""
    (OUT / "PWF路线分层诊断说明.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
