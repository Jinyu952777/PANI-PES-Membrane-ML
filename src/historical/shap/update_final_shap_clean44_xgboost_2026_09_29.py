#!/usr/bin/env python3
"""Update the selected-model SHAP package after the conductivity model changed.

PWP and rejection retain their already-audited ANN SHAP values.  Conductivity
is recalculated from the final strict-44 XGBoost pipeline using exactly the 14
raw inputs stored in the final model workbook.  The same model-agnostic
permutation SHAP procedure is used so the three panels remain methodologically
consistent.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
XGB_PACKAGES = ROOT / "outputs/pwf_full_database_model_2026-08-18/python_packages"
PANDAS_PACKAGES = ROOT / "outputs/modelA_conductivity_pilot_2026-08-11/python_packages"
for package_dir in (XGB_PACKAGES, PANDAS_PACKAGES):
    if str(package_dir) not in sys.path:
        sys.path.insert(0, str(package_dir))

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans


OLD = ROOT / "outputs/latest_selected_model_shap_80_20_2026-09-08"
MODEL_DIR = ROOT / "outputs/conductivity_clean44_initial_state_four_models_rmse_2026-09-29"
OUT = ROOT / "outputs/final_selected_model_shap_clean44_xgboost_2026-09-29"
MODEL_PATH = MODEL_DIR / "models/XGBoost.joblib"
MODEL_BOOK = MODEL_DIR / "电导率44条严格数据_四模型统一RMSE结果.xlsx"
PREDICTIONS = MODEL_DIR / "clean44_predictions.csv"
SPLIT_PATH = ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv"
SEED = 20260929
TOP_N = 12
CMAP = LinearSegmentedColormap.from_list(
    "membrane_blue_teal_pink", ["#258DC1", "#6FC2B4", "#D979A5"], N=256
)

LABELS = {
    "f_material_architecture": "Material architecture",
    "f_geometry_detail": "Membrane geometry",
    "f_dopant_chemistry_class": "Dopant",
    "f_final_doping_condition": "Final doping",
    "f_conductive_loading_value": "Conductive loading",
    "f_conductive_loading_basis": "Loading basis",
    "f_total_polymer_wt_pct": "Total polymer content",
    "f_conductive_polymer_fraction_pct": "Conductive/polymer fraction",
    "f_polymerization_temp_C": "Polymerization temperature",
    "f_polymerization_time_h": "Polymerization time",
    "f_post_treatment_time_h": "Post-treatment time",
    "f_heat_treatment_state": "Heat treatment",
    "f_coagulation_bath_class": "Coagulation bath",
    "f_initial_conductive_state": "Initial conductive-polymer state",
}

TASKS = [
    {"name": "PWP", "title": "PWP — ANN",
     "xlabel": r"SHAP value [log$_{10}$(PWP)]", "accent": "#D55E00"},
    {"name": "Rejection", "title": "Rejection — ANN",
     "xlabel": "SHAP value [percentage points]", "accent": "#009E73"},
    {"name": "Conductivity", "title": "Conductivity — XGBoost",
     "xlabel": r"SHAP value [log$_{10}$(S m$^{-1}$)]", "accent": "#0072B2"},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def raw_feature_for_encoded(encoded: str, raw_features: list[str]) -> tuple[str, str | None, bool]:
    core = encoded.split("__", 1)[1] if "__" in encoded else encoded
    if core.startswith("missingindicator_"):
        return core.removeprefix("missingindicator_"), None, True
    matches = [raw for raw in raw_features if core == raw or core.startswith(raw + "_")]
    if not matches:
        return core, None, False
    raw = max(matches, key=len)
    category = core[len(raw) + 1:] if core != raw else None
    return raw, category, False


def pretty_name(encoded: str, raw_features: list[str]) -> tuple[str, str, bool]:
    raw, category, missing = raw_feature_for_encoded(encoded, raw_features)
    base = LABELS.get(raw, raw.replace("_", " "))
    if missing:
        shown = f"{base} missing"
    elif category is not None:
        shown = f"{base}: {category.replace('_', ' ').lower()}"
    else:
        shown = base
    return raw, shown, missing or (category is not None and category.upper() == "MISSING")


def representative_background(z_dev: np.ndarray, n: int = 12) -> np.ndarray:
    n = min(n, len(z_dev))
    km = KMeans(n_clusters=n, random_state=SEED, n_init=20).fit(z_dev)
    chosen: list[int] = []
    for center in km.cluster_centers_:
        order = np.argsort(np.sum((z_dev - center) ** 2, axis=1))
        chosen.append(next(int(i) for i in order if int(i) not in chosen))
    return z_dev[np.asarray(chosen)]


def calculate_conductivity_shap() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    data = pd.read_excel(MODEL_BOOK, sheet_name="Model_data_44")
    features = [c for c in data.columns if c.startswith("f_")]
    expected = [
        "f_material_architecture", "f_geometry_detail", "f_dopant_chemistry_class",
        "f_final_doping_condition", "f_conductive_loading_value",
        "f_conductive_loading_basis", "f_total_polymer_wt_pct",
        "f_conductive_polymer_fraction_pct", "f_polymerization_temp_C",
        "f_polymerization_time_h", "f_post_treatment_time_h",
        "f_heat_treatment_state", "f_coagulation_bath_class",
        "f_initial_conductive_state",
    ]
    if features != expected:
        raise AssertionError(f"Final conductivity feature contract changed: {features}")
    if len(data) != 44 or data["id_row"].duplicated().any():
        raise AssertionError("Conductivity data must contain 44 unique strict records")
    joined_ids = (data["id_DOI"].astype(str) + " " + data["id_sample"].astype(str)).str.lower()
    if joined_ids.str.contains("subtil", na=False).any():
        raise AssertionError("Subtil analog was unexpectedly included")
    if "f_casting_gap_um" in features or "f_pani_starting_grade" in features:
        raise AssertionError("Excluded conductivity feature re-entered the final contract")

    split = pd.read_csv(SPLIT_PATH)
    if split["id_row"].tolist() != data["id_row"].tolist():
        raise AssertionError("Locked split is not aligned with the final 44-row table")
    dev_idx = np.flatnonzero(split["Split"].eq("Development").to_numpy())
    test_idx = np.flatnonzero(split["Split"].eq("Fixed_Test").to_numpy())
    if (len(dev_idx), len(test_idx)) != (35, 9):
        raise AssertionError("Expected locked 35/9 split")

    model = joblib.load(MODEL_PATH)
    prep, regressor = model["prep"], model["model"]
    x = data[features].copy()
    z = np.asarray(prep.transform(x), float)
    encoded = prep.get_feature_names_out().tolist()
    if z.shape != (44, len(encoded)) or len(encoded) != 52:
        raise AssertionError(f"Unexpected transformed feature matrix: {z.shape}")
    mapped = [pretty_name(name, features) for name in encoded]
    raw_features = [m[0] for m in mapped]
    shown_features = [m[1] for m in mapped]
    missing_flags = [m[2] for m in mapped]

    background = representative_background(z[dev_idx], n=12)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    predict = lambda a: np.asarray(regressor.predict(a), float)
    explainer = shap.Explainer(predict, masker, algorithm="permutation",
                               feature_names=encoded, seed=SEED)
    permutation_rounds = 3
    values = explainer(
        z, max_evals=permutation_rounds * (2 * z.shape[1] + 1),
        batch_size=256, silent=True,
    )
    predicted = predict(z)
    reconstructed = np.asarray(values.base_values).reshape(-1) + np.asarray(values.values).sum(axis=1)
    max_error = float(np.max(np.abs(predicted - reconstructed)))
    if max_error > 1e-5:
        raise AssertionError(f"Conductivity SHAP additivity failed: {max_error}")

    saved = pd.read_csv(PREDICTIONS)
    saved = saved[(saved["Model"] == "XGBoost") & (saved["Evaluation"] == "Fixed test")]
    saved = saved.sort_values("Row_index")
    if saved["Row_index"].tolist() != test_idx.tolist():
        raise AssertionError("Saved fixed-Test prediction rows do not match the locked split")
    parity_error = float(np.max(np.abs(predicted[test_idx] - saved["Predicted"].to_numpy(float))))
    if parity_error > 1e-10:
        raise AssertionError(f"Saved-model prediction parity failed: {parity_error}")

    rows = []
    for sample_index in range(len(data)):
        for j, encoded_name in enumerate(encoded):
            rows.append({
                "Task": "Conductivity", "Sample_index": sample_index,
                "Record_ID": data.iloc[sample_index]["id_row"],
                "DOI": data.iloc[sample_index]["id_DOI"],
                "Sample_label": data.iloc[sample_index]["id_sample"],
                "Raw_feature": raw_features[j], "Encoded_feature": encoded_name,
                "Display_feature": shown_features[j],
                "Is_missing_component": bool(missing_flags[j]),
                "Transformed_feature_value": z[sample_index, j],
                "SHAP_value": values.values[sample_index, j],
            })
    audit = {
        "Task": "Conductivity",
        "Model": "XGBoost (final strict-44 fixed-Test selected model)",
        "N_records": len(data), "N_development": len(dev_idx),
        "N_fixed_test": len(test_idx), "N_raw_features": len(features),
        "N_encoded_features": z.shape[1], "Background_records": len(background),
        "Permutation_rounds": permutation_rounds,
        "Max_abs_additivity_error": max_error,
        "Max_abs_saved_prediction_parity_error": parity_error,
        "Subtil_included": False,
    }
    contract = pd.DataFrame({"Feature_order": np.arange(1, len(features) + 1),
                             "Raw_feature": features,
                             "Display_name": [LABELS.get(x, x) for x in features]})
    return pd.DataFrame(rows), audit, contract


def enrich_reused_rows(reused: pd.DataFrame) -> pd.DataFrame:
    reused = reused.copy()
    reused["Record_ID"] = pd.NA
    reused["DOI"] = pd.NA
    reused["Sample_label"] = pd.NA
    reused["Raw_feature"] = reused["Encoded_feature"].map(
        lambda value: value.split("__", 1)[1] if "__" in value else value
    )
    names = reused["Display_feature"].astype(str).str.lower()
    reused["Is_missing_component"] = names.str.endswith(" missing") | names.str.contains(": missing")
    return reused


def explanation_from_long(data: pd.DataFrame, task: str, physical_only: bool) -> shap.Explanation:
    subset = data[data["Task"].eq(task)].copy()
    first = subset["Sample_index"].min()
    feature_rows = subset[subset["Sample_index"].eq(first)]
    encoded = feature_rows["Encoded_feature"].tolist()
    display = feature_rows["Display_feature"].tolist()
    missing = feature_rows["Is_missing_component"].astype(bool).to_numpy()
    samples = sorted(subset["Sample_index"].unique())
    values = subset.pivot(index="Sample_index", columns="Encoded_feature", values="SHAP_value").loc[samples, encoded].to_numpy(float)
    transformed = subset.pivot(index="Sample_index", columns="Encoded_feature", values="Transformed_feature_value").loc[samples, encoded].to_numpy(float)
    if physical_only:
        keep = np.flatnonzero(~missing).tolist()
        values, transformed = values[:, keep], transformed[:, keep]
        display = [display[i] for i in keep]
    return shap.Explanation(values=values, data=transformed, feature_names=display)


def configure_fonts() -> None:
    for font_path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    ):
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "font.size": 13.5, "axes.titlesize": 16.0, "axes.titleweight": "bold",
        "axes.labelsize": 14.0, "xtick.labelsize": 12.5, "ytick.labelsize": 13.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600,
    })


def draw_figure(data: pd.DataFrame, stem: str, physical_only: bool) -> pd.DataFrame:
    configure_fonts()
    explanations = [explanation_from_long(data, task["name"], physical_only) for task in TASKS]
    fig, axes = plt.subplots(3, 1, figsize=(12.4, 14.2))
    summary_rows = []
    for i, (ax, explanation, task) in enumerate(zip(axes, explanations, TASKS)):
        shap.plots.beeswarm(
            explanation, max_display=TOP_N, color=CMAP, alpha=0.78, s=34,
            color_bar=False, group_remaining_features=False, plot_size=None,
            axis_color="#30383D", ax=ax, show=False,
        )
        for collection in ax.collections:
            offsets = collection.get_offsets()
            if len(offsets):
                offsets = np.asarray(offsets, float).copy()
                centre = np.rint(offsets[:, 1])
                offsets[:, 1] = centre + np.clip((offsets[:, 1] - centre) * 1.12, -0.44, 0.44)
                collection.set_offsets(offsets)
                collection.set_edgecolor("none")
        name_to_index = {str(name): j for j, name in enumerate(explanation.feature_names)}
        for y, tick in zip(ax.get_yticks(), ax.get_yticklabels()):
            label = tick.get_text()
            if label not in name_to_index:
                continue
            vals = np.asarray(explanation.values[:, name_to_index[label]], float)
            mean_value, median_value = float(np.mean(vals)), float(np.median(vals))
            ax.scatter(mean_value, y, s=70, marker="o", facecolor="#EEE9DF",
                       edgecolor="#263238", linewidth=1.05, zorder=8)
            ax.scatter(median_value, y, s=48, marker="D", facecolor="#59666D",
                       edgecolor="#263238", linewidth=0.85, zorder=9)
            summary_rows.append({
                "Figure_scope": "physical_only" if physical_only else "full_with_missing",
                "Task": task["name"], "Display_feature": label,
                "Mean_signed_SHAP": mean_value, "Median_signed_SHAP": median_value,
                "Mean_abs_SHAP": float(np.mean(np.abs(vals))), "N_records": len(vals),
            })
        ax.set_title(task["title"], loc="left", pad=12, color="#202629")
        ax.set_xlabel(task["xlabel"], labelpad=7)
        ax.text(-0.37, 1.045, chr(97 + i), transform=ax.transAxes, fontsize=19,
                fontweight="bold", va="bottom", ha="left", color="#202629", clip_on=False)
        ax.plot([-0.002, 0.075], [1.012, 1.012], transform=ax.transAxes,
                color=task["accent"], lw=3.2, solid_capstyle="round", clip_on=False)
        ax.axvline(0, color="#57656C", lw=1.05, zorder=0)
        ax.grid(axis="y", color="#DDE5E8", linewidth=0.70, alpha=0.85)
        ax.grid(axis="x", color="#E9EEF0", linewidth=0.55, alpha=0.70)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#59666C")
        ax.spines["bottom"].set_linewidth(0.85)
        ax.tick_params(axis="y", length=0, pad=9, colors="#30383D")
        ax.tick_params(axis="x", direction="out", length=3.5, width=0.8, colors="#30383D")

    cax = fig.add_axes([0.675, 0.964, 0.235, 0.014])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(length=0, labelsize=13.0, pad=4)
    cb.outline.set_linewidth(0.65); cb.outline.set_edgecolor("#59666C")
    fig.text(0.650, 0.971, "Feature value", ha="right", va="center",
             fontsize=14.0, fontweight="bold", color="#202629")
    fig.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="none", markersize=8.0,
               markerfacecolor="#EEE9DF", markeredgecolor="#263238",
               markeredgewidth=1.05, label="Mean"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=7.0,
               markerfacecolor="#59666D", markeredgecolor="#263238",
               markeredgewidth=0.85, label="Median"),
    ], loc="upper left", bbox_to_anchor=(0.355, 0.986), ncol=2, frameon=False,
       handletextpad=0.45, columnspacing=1.25, fontsize=13.0)
    fig.subplots_adjust(left=0.39, right=0.965, bottom=0.055, top=0.925, hspace=0.54)
    for ext, dpi in (("pdf", None), ("svg", None), ("png", 600), ("tiff", 600)):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}_preview.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pd.DataFrame(summary_rows)


def importance_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    encoded = (data.groupby(["Task", "Raw_feature", "Encoded_feature", "Display_feature", "Is_missing_component"],
                            dropna=False)["SHAP_value"]
               .agg(Mean_abs_SHAP=lambda x: float(np.mean(np.abs(x))),
                    Mean_signed_SHAP="mean", Median_signed_SHAP="median")
               .reset_index())
    encoded["Encoded_rank"] = encoded.groupby("Task")["Mean_abs_SHAP"].rank(method="min", ascending=False).astype(int)

    grouped_rows = []
    for (task, raw, sample), frame in data.groupby(["Task", "Raw_feature", "Sample_index"], dropna=False):
        grouped_rows.append({"Task": task, "Raw_feature": raw, "Sample_index": sample,
                             "Aggregated_SHAP": frame["SHAP_value"].sum()})
    grouped = pd.DataFrame(grouped_rows)
    raw = (grouped.groupby(["Task", "Raw_feature"])["Aggregated_SHAP"]
           .agg(Mean_abs_aggregated_SHAP=lambda x: float(np.mean(np.abs(x))),
                Mean_signed_aggregated_SHAP="mean", Median_signed_aggregated_SHAP="median")
           .reset_index())
    raw["Raw_feature_rank"] = raw.groupby("Task")["Mean_abs_aggregated_SHAP"].rank(method="min", ascending=False).astype(int)

    missing_rows = []
    for task, frame in encoded.groupby("Task"):
        total = frame["Mean_abs_SHAP"].sum()
        miss = frame[frame["Is_missing_component"].astype(bool)]
        missing_rows.append({
            "Task": task, "N_all_encoded_features": len(frame),
            "N_missing_components": len(miss),
            "Missing_component_share_of_total_mean_abs_SHAP_pct":
                100 * miss["Mean_abs_SHAP"].sum() / total if total else np.nan,
            "Largest_missing_component":
                (miss.sort_values("Mean_abs_SHAP", ascending=False).iloc[0]["Display_feature"]
                 if len(miss) else "None"),
        })
    return encoded.sort_values(["Task", "Encoded_rank"]), raw.sort_values(["Task", "Raw_feature_rank"]), pd.DataFrame(missing_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(OLD / "latest_selected_models_SHAP_values.csv")
    reused = enrich_reused_rows(old[old["Task"].isin(["PWP", "Rejection"])])
    conductivity, conductivity_audit, contract = calculate_conductivity_shap()
    columns = [
        "Task", "Sample_index", "Record_ID", "DOI", "Sample_label", "Raw_feature",
        "Encoded_feature", "Display_feature", "Is_missing_component",
        "Transformed_feature_value", "SHAP_value",
    ]
    combined = pd.concat([reused.reindex(columns=columns), conductivity.reindex(columns=columns)],
                         ignore_index=True)
    combined.to_csv(OUT / "final_selected_models_SHAP_values.csv", index=False)

    old_audit = pd.read_csv(OLD / "SHAP_additivity_and_scope_audit.csv")
    old_audit = old_audit[old_audit["Task"].isin(["PWP", "Rejection"])].copy()
    old_audit["N_fixed_test"] = [25, 32]
    old_audit["N_raw_features"] = np.nan
    old_audit["Max_abs_saved_prediction_parity_error"] = np.nan
    old_audit["Subtil_included"] = False
    audits = pd.concat([old_audit, pd.DataFrame([conductivity_audit])], ignore_index=True)

    main_summary = draw_figure(combined, "final_selected_models_SHAP_beeswarm", physical_only=True)
    full_summary = draw_figure(combined, "final_selected_models_SHAP_full_with_missing", physical_only=False)
    summaries = pd.concat([main_summary, full_summary], ignore_index=True)
    encoded_imp, raw_imp, missing_audit = importance_tables(combined)

    with pd.ExcelWriter(OUT / "最终三模型_SHAP完整数据与审计.xlsx", engine="openpyxl") as writer:
        audits.to_excel(writer, sheet_name="Audit", index=False)
        contract.to_excel(writer, sheet_name="Conductivity_14_inputs", index=False)
        encoded_imp.to_excel(writer, sheet_name="Encoded_importance", index=False)
        raw_imp.to_excel(writer, sheet_name="Raw_feature_importance", index=False)
        missing_audit.to_excel(writer, sheet_name="Missingness_audit", index=False)
        summaries.to_excel(writer, sheet_name="Displayed_mean_median", index=False)
        conductivity.to_excel(writer, sheet_name="Conductivity_SHAP_long", index=False)
    audits.to_csv(OUT / "SHAP_additivity_and_scope_audit.csv", index=False)
    encoded_imp.to_csv(OUT / "SHAP_encoded_feature_importance.csv", index=False)
    raw_imp.to_csv(OUT / "SHAP_raw_feature_importance.csv", index=False)
    missing_audit.to_csv(OUT / "SHAP_missingness_contribution_audit.csv", index=False)
    summaries.to_csv(OUT / "SHAP_displayed_feature_mean_median.csv", index=False)

    manifest = {
        "date": "2026-09-29",
        "models": {
            "PWP": "ANN (unchanged; audited values reused)",
            "Rejection": "ANN (unchanged; audited values reused)",
            "Conductivity": "XGBoost (final strict-44 selected model)",
        },
        "conductivity_scope": {"records": 44, "development": 35, "fixed_test": 9,
                               "raw_inputs": 14, "encoded_inputs": 52,
                               "Subtil_included": False},
        "shap_method": "model-agnostic permutation SHAP; 12 representative development-background records; 3 rounds",
        "interpretation": "SHAP describes model associations, not physical causation.",
        "source_sha256": {
            "conductivity_model": sha256(MODEL_PATH),
            "conductivity_model_workbook": sha256(MODEL_BOOK),
            "old_audited_shap_table": sha256(OLD / "latest_selected_models_SHAP_values.csv"),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "图注与方法说明.md").write_text(
        "# 图注\n\n"
        "最终入选模型的 SHAP 分析。每个点代表一条数据库记录；横坐标表示该特征对模型预测的贡献。"
        "正值使预测升高，负值使预测降低；颜色表示变换后特征值由低到高。圆形和菱形分别表示该特征"
        " SHAP 值的均值和中位数。PWP 与截留率沿用已审计的 ANN 结果；电导率已按最终严格 44 条数据、"
        "14 个输入和 XGBoost 模型重新计算。主图不显示缺失标记，完整版本与缺失贡献审计另行保存。\n\n"
        "# 方法边界\n\n"
        "三项任务均使用模型无关的 permutation SHAP，背景为开发集中 12 条代表性记录，并进行 3 轮正反"
        "置换。SHAP 反映模型学到的关联，不等同于因果关系。电导率分析未包含 Subtil 类比记录，也未使用"
        " casting gap 或 DOI 对应的 starting-grade 代理变量。\n",
        encoding="utf-8",
    )
    print(json.dumps(conductivity_audit, ensure_ascii=False, indent=2))
    print("Top conductivity raw features:")
    print(raw_imp[raw_imp["Task"].eq("Conductivity")].head(8).to_string(index=False))
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
