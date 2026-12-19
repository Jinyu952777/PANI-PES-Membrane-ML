from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
LOCAL_SKLEARN = PROJECT / "outputs/modelA_conductivity_pilot_2026-08-11/python_packages"
sys.path.insert(0, str(LOCAL_SKLEARN))

from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


V10 = PROJECT / "outputs/modelA_feature_engineering_v10_2026-08-13/模型A_定量特征_v10.xlsx"
AUDIT = PROJECT / "outputs/modelA_chemical_space_audit_2026-08-13/模型A_A1_全部44条路线感知复核.xlsx"

OUT_DATA = ROOT / "模型A_定量特征_v11_路线感知.xlsx"
OUT_RESULTS = ROOT / "A1_三口径模型比较.xlsx"
OUT_JSON = ROOT / "A1_三口径模型比较.json"
OUT_REPORT = ROOT / "A1_三口径模型比较报告.md"


def normalize_doi(value: object) -> str:
    return str(value).strip().lower()


def add_quality_fields(features: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    audit = audit.copy()
    audit["_doi"] = audit["DOI"].map(normalize_doi)
    out["_doi"] = out["id_DOI"].map(normalize_doi)

    keep = [
        "row_id", "_doi", "sample", "route_class", "material_source",
        "evidence_grade", "measurement_state_method", "final_A1_status",
        "recommended_use", "key_risk_or_constraint", "fields_needing_repair",
        "raw_quality_notes",
    ]
    joined = out.merge(
        audit[keep],
        left_on=["id_row", "_doi", "id_sample"],
        right_on=["row_id", "_doi", "sample"],
        how="left",
        validate="one_to_one",
    )
    joined.drop(columns=["row_id", "sample", "_doi"], inplace=True)

    rename = {
        "route_class": "q_A1_route_contract",
        "material_source": "q_A1_material_source_audit",
        "evidence_grade": "q_A1_evidence_grade",
        "measurement_state_method": "q_A1_value_origin",
        "final_A1_status": "q_A1_status",
        "recommended_use": "q_A1_recommended_use",
        "key_risk_or_constraint": "q_A1_risk_or_constraint",
        "fields_needing_repair": "q_A1_fields_needing_repair",
        "raw_quality_notes": "q_A1_raw_quality_notes",
    }
    joined.rename(columns=rename, inplace=True)

    joined["q_A1_in_primary20"] = joined["q_A1_recommended_use"].eq("PRIMARY_A1").astype("Int64")
    joined["q_A1_in_primary_plus_figure27"] = (
        joined["q_A1_recommended_use"].eq("PRIMARY_A1")
        | joined["q_A1_status"].eq("SENSITIVITY_FIGURE")
    ).astype("Int64")
    joined["q_A1_in_all44"] = joined["q_A1_status"].notna().astype("Int64")
    joined["q_A1_commercial_proxy"] = joined["q_A1_status"].eq("SENSITIVITY_COMMERCIAL").astype("Int64")
    joined["q_A1_auxiliary_task"] = joined["q_A1_status"].eq("SENSITIVITY_AUXILIARY_TASK").astype("Int64")
    joined["q_A1_figure_estimated"] = joined["q_A1_status"].eq("SENSITIVITY_FIGURE").astype("Int64")

    joined["q_A1_loading_basis"] = pd.NA
    joined.loc[joined["q_A1_status"].notna(), "q_A1_loading_basis"] = "DOPE_OR_POLYMER_FRACTION"
    joined.loc[
        joined["q_A1_status"].eq("SENSITIVITY_FINAL_COMPOSITE_BASIS"),
        "q_A1_loading_basis",
    ] = "FINAL_COMPOSITE_FRACTION"
    joined.loc[
        joined["q_A1_status"].eq("CORE_EXACT_AFTER_FEATURE_REPAIR"),
        "q_A1_loading_basis",
    ] = "MONOMER_VOLUME_PER_MATRIX_MASS"

    # Feasibility is a separate label from conductivity-data usability.
    # 0 means explicitly reported as brittle, cracked, aggregated, overly dense,
    # unstable, or outside the separation-optimization task. NA means not judged.
    joined["q_A1_feasible_for_separation_optimization"] = pd.Series(pd.NA, index=joined.index, dtype="Int64")
    separation_candidate = joined["q_A1_recommended_use"].eq("PRIMARY_A1") | joined["q_A1_status"].isin([
        "SENSITIVITY_FIGURE", "SENSITIVITY_COMMERCIAL",
    ])
    joined.loc[separation_candidate, "q_A1_feasible_for_separation_optimization"] = 1
    sample = joined["id_sample"].astype(str)
    paper = joined["id_paper"].astype(str)
    infeasible = (
        sample.str.contains("PANI-DBSA", regex=False)
        | sample.str.contains("PANI-SDBS-HCl", regex=False)
        | ((paper == "Xu 2018") & sample.str.contains("T15|T25", regex=True))
        | ((paper == "Ibrahim 2025") & sample.str.contains("PN2", regex=False))
        | ((paper == "Shen 2018") & sample.eq("PANI | undoped"))
        | joined["q_A1_auxiliary_task"].eq(1)
    )
    joined.loc[infeasible, "q_A1_feasible_for_separation_optimization"] = 0

    # Route-specific quantitative fields. These values are directly stated or
    # transparently derived from Lu 2025 SI: PVDF 3.0 g, DMAC 30 mL, SDBS 60 mg,
    # pyrrole 1.0 mL, PVP/PVDF=1:20, APS:pyrrole=1:1.
    numeric_new = [
        "x_matrix_mass_g", "x_solvent_volume_mL", "x_pvp_mass_g_derived",
        "x_sdbs_mass_g", "x_pyrrole_volume_mL", "x_pyrrole_mL_per_g_matrix",
        "x_pvp_to_matrix_mass_pct", "x_oxidant_to_monomer_molar_ratio",
    ]
    for column in numeric_new:
        joined[column] = np.nan
    joined["q_route_specific_feature_provenance"] = pd.NA
    joined["q_route_specific_feature_derived"] = pd.Series(pd.NA, index=joined.index, dtype="Int64")

    lu = (
        joined["id_DOI"].map(normalize_doi).eq("10.1016/j.memsci.2024.123598")
        & joined["id_sample"].eq("PPy-PVDF/PVP/SDBS | original 0 V")
    )
    assert int(lu.sum()) == 1
    values = {
        "x_matrix_mass_g": 3.0,
        "x_solvent_volume_mL": 30.0,
        "x_pvp_mass_g_derived": 0.15,
        "x_sdbs_mass_g": 0.06,
        "x_pyrrole_volume_mL": 1.0,
        "x_pyrrole_mL_per_g_matrix": 1.0 / 3.0,
        "x_pvp_to_matrix_mass_pct": 5.0,
        "x_oxidant_to_monomer_molar_ratio": 1.0,
    }
    for column, value in values.items():
        joined.loc[lu, column] = value
    joined.loc[lu, "q_route_specific_feature_provenance"] = (
        "Lu 2025 SI Table S1 and preparation section; PVP mass and normalized ratios derived from stated values"
    )
    joined.loc[lu, "q_route_specific_feature_derived"] = 1

    assert int(joined["q_A1_in_primary20"].sum()) == 20
    assert int(joined["q_A1_in_primary_plus_figure27"].sum()) == 27
    assert int(joined["q_A1_in_all44"].sum()) == 44
    return joined


def model_features(v10_columns: list[str], data: pd.DataFrame) -> list[str]:
    # Keep the v10 model space unchanged for a fair quality-tier comparison.
    # Lu-only route-specific columns are documented in v11, but excluded until
    # multiple papers share the same route definition.
    candidates = [c for c in v10_columns if c.startswith(("x_", "mfp_"))]
    return [c for c in candidates if pd.api.types.is_numeric_dtype(data[c]) and data[c].notna().any()]


def evaluate_tier(data: pd.DataFrame, tier: str, mask: pd.Series, v10_columns: list[str]):
    d = data.loc[mask & data["y_conductivity_S_m"].notna()].copy()
    features = model_features(v10_columns, d)
    X = d[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = np.log10(d["y_conductivity_S_m"].astype(float).to_numpy())
    doi = d["id_DOI"].astype(str).to_numpy()
    family = d["q_related_family_group"].fillna(d["id_DOI"]).astype(str).to_numpy()
    material = d["x_material_family"].astype(str).to_numpy()

    protocols = [("leave_one_DOI_out", doi)]
    if len(set(family)) >= 2:
        protocols.append(("leave_one_family_out", family))

    predictions = []
    for protocol, groups in protocols:
        splitter = LeaveOneGroupOut()
        for train, test in splitter.split(X, y, groups):
            held = str(groups[test][0])
            methods = {
                "Median": None,
                "Ridge-10": Pipeline([
                    ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                    ("variance", VarianceThreshold()),
                    ("scale", StandardScaler()),
                    ("model", Ridge(alpha=10)),
                ]),
            }
            train_materials = set(material[train])
            for model_name, model in methods.items():
                if model is None:
                    estimate = np.repeat(np.median(y[train]), len(test))
                else:
                    model.fit(X[train], y[train])
                    estimate = model.predict(X[test])
                for local_i, prediction in zip(test, estimate):
                    predictions.append({
                        "tier": tier,
                        "protocol": protocol,
                        "model": model_name,
                        "held_out_group": held,
                        "id_row": int(d.iloc[local_i]["id_row"]),
                        "doi": doi[local_i],
                        "paper": d.iloc[local_i]["id_paper"],
                        "sample": d.iloc[local_i]["id_sample"],
                        "material_family": material[local_i],
                        "material_family_seen_in_training": int(material[local_i] in train_materials),
                        "actual_log10": float(y[local_i]),
                        "predicted_log10": float(prediction),
                        "abs_error_log10": float(abs(y[local_i] - prediction)),
                    })

    p = pd.DataFrame(predictions)
    folds = p.groupby(["tier", "protocol", "model", "held_out_group"], as_index=False).agg(
        n=("sample", "size"),
        fold_mae_log10=("abs_error_log10", "mean"),
        unseen_material_rows=("material_family_seen_in_training", lambda s: int((s == 0).sum())),
    )
    metrics = []
    for (protocol, model_name), g in p.groupby(["protocol", "model"], sort=False):
        corresponding = folds[(folds["protocol"] == protocol) & (folds["model"] == model_name)]
        mae = float(g["abs_error_log10"].mean())
        metrics.append({
            "tier": tier,
            "protocol": protocol,
            "model": model_name,
            "samples": len(d),
            "dois": d["id_DOI"].nunique(),
            "families": pd.Series(family).nunique(),
            "material_families": d["x_material_family"].nunique(),
            "features_available": len(features),
            "macro_group_mae_log10": float(corresponding["fold_mae_log10"].mean()),
            "sample_mae_log10": mae,
            "typical_error_factor": float(10 ** mae),
            "sample_r2": float(r2_score(g["actual_log10"], g["predicted_log10"])),
            "unseen_material_test_rows": int((g["material_family_seen_in_training"] == 0).sum()),
        })
    return pd.DataFrame(metrics), folds, p, features


def style_workbook(path: Path) -> None:
    wb = load_workbook(path)
    navy = PatternFill("solid", fgColor="1F4E78")
    white = Font(color="FFFFFF", bold=True)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = navy
            cell.font = white
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for idx, column_cells in enumerate(ws.columns, 1):
            values = [str(c.value) if c.value is not None else "" for c in list(column_cells)[:200]]
            width = min(max(max((len(v) for v in values), default=8) + 2, 10), 45)
            ws.column_dimensions[get_column_letter(idx)].width = width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=False)
    wb.save(path)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    v10 = pd.read_excel(V10, sheet_name="Model_Features")
    audit = pd.read_excel(AUDIT, sheet_name="A1_All44_Route_Audit")
    v11 = add_quality_fields(v10, audit)

    tier_masks = {
        "Primary20": v11["q_A1_in_primary20"].eq(1),
        "PrimaryPlusFigure27": v11["q_A1_in_primary_plus_figure27"].eq(1),
        "All44Sensitivity": v11["q_A1_in_all44"].eq(1),
    }
    all_metrics, all_folds, all_predictions = [], [], []
    feature_lists = {}
    for tier, mask in tier_masks.items():
        metrics, folds, predictions, features = evaluate_tier(v11, tier, mask, list(v10.columns))
        all_metrics.append(metrics)
        all_folds.append(folds)
        all_predictions.append(predictions)
        feature_lists[tier] = features

    metrics = pd.concat(all_metrics, ignore_index=True)
    folds = pd.concat(all_folds, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    inventory = pd.DataFrame([
        {
            "tier": tier,
            "rows": int(mask.sum()),
            "dois": int(v11.loc[mask, "id_DOI"].nunique()),
            "PANI_rows": int((v11.loc[mask, "x_material_family"] == "PANI").sum()),
            "PPy_rows": int((v11.loc[mask, "x_material_family"] == "PPY").sum()),
            "model_features": len(feature_lists[tier]),
        }
        for tier, mask in tier_masks.items()
    ])

    with pd.ExcelWriter(OUT_DATA, engine="openpyxl") as writer:
        v11.to_excel(writer, sheet_name="Model_Features", index=False)
    style_workbook(OUT_DATA)

    with pd.ExcelWriter(OUT_RESULTS, engine="openpyxl") as writer:
        inventory.to_excel(writer, sheet_name="Tier_Inventory", index=False)
        metrics.to_excel(writer, sheet_name="Metrics", index=False)
        folds.to_excel(writer, sheet_name="Fold_Metrics", index=False)
        predictions.to_excel(writer, sheet_name="Predictions", index=False)
        pd.DataFrame([
            {"tier": tier, "feature": feature}
            for tier, features in feature_lists.items()
            for feature in features
        ]).to_excel(writer, sheet_name="Feature_Lists", index=False)
    style_workbook(OUT_RESULTS)

    payload = {
        "method": {
            "target": "log10(final membrane electronic conductivity, S/m)",
            "validation": "leave-one-DOI-out and leave-one-related-family-out",
            "models": ["training median", "Ridge(alpha=10)"],
            "feature_policy": "v10 numeric x_ and mfp_ columns only; Lu-only v11 route fields documented but excluded from regression",
            "warning": "Primary20 contains only one PPy row; its DOI holdout is true unseen-material extrapolation",
        },
        "inventory": inventory.to_dict("records"),
        "metrics": metrics.to_dict("records"),
        "folds": folds.to_dict("records"),
        "predictions": predictions.to_dict("records"),
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ridge = metrics[(metrics["protocol"] == "leave_one_DOI_out") & (metrics["model"] == "Ridge-10")]
    median = metrics[(metrics["protocol"] == "leave_one_DOI_out") & (metrics["model"] == "Median")]
    lines = [
        "# 模型A v11：路线感知质量分层与三口径基线",
        "",
        "## 结论",
        "",
    ]
    for tier in tier_masks:
        r = ridge[ridge["tier"] == tier].iloc[0]
        m = median[median["tier"] == tier].iloc[0]
        lines.append(
            f"- **{tier}**：{int(r.samples)} 条、{int(r.dois)} 篇 DOI；Ridge 留一 DOI MAE={r.sample_mae_log10:.3f} log10，"
            f"约为 {r.typical_error_factor:.2f} 倍误差，R²={r.sample_r2:.3f}。训练中位数基线约为 {m.typical_error_factor:.2f} 倍。"
        )
    lines += [
        "",
        "## Lu 2025 的修复",
        "",
        "已补入 PVDF 质量 3.0 g、DMAC 30 mL、PVP 0.15 g（由 1:20 推算）、SDBS 0.06 g、吡咯 1.0 mL、"
        "吡咯/基体 0.333 mL/g、PVP/基体 5 wt%、APS/吡咯摩尔比 1.0。没有把溶剂体积强行换算成虚假的总固含量。",
        "",
        "这些路线专用列暂不进入本轮回归，因为当前只有 Lu 2025 一条记录具有同一套定义。否则模型可能把‘只有这一行有值’误当成材料规律。",
        "",
        "## 如何解释三口径",
        "",
        "- Primary20：最严格的主模型训练集。",
        "- PrimaryPlusFigure27：加入 7 条图中估值，用于检查扩大样本后是否更稳定。",
        "- All44Sensitivity：纳入商业材料、执行器任务和不同载量基准，只用于敏感性分析，不作为最终优化器。",
        "",
        "## 关键限制",
        "",
        "Primary20 只有 6 篇 DOI，且 PPy 只有 1 条。留出 Lu 2025 时，训练集完全没有 PPy，因此该折是跨材料外推，不能当作可靠的 PPy 预测能力。",
        "严格集误差大的原因也不只在 Lu：Rohani 2019 的电导率为 48.3–448.4 S/m，而若整篇留出，模型主要从其他论文的低电导数据外推；Shen 2018 的未掺杂样品又低至 6.5×10^-5 S/m。",
        "这说明当前模型同时受样本少、论文间测试/批次差异和化学空间不平衡影响。全部44条误差较小，不代表它更适合优化，因为其中含辅助任务和不同载量定义。",
        "本轮比较的目的不是宣布模型已经成熟，而是判断数据质量分层是否改变结果，并明确下一批文献应补什么。",
        "",
        "## 下一步数据目标",
        "",
        "下一批不再只追求论文数量。应优先寻找：同一单体至少2个独立DOI、每篇至少3个连续配方点、最终膜干态/湿态电子电导率、明确测试方法，以及相同样品的孔隙率/通量/截留率。",
        "在这些数据补齐前，Primary20只能作为数据缺口诊断集；All44只能作为宽口径敏感性基线，均不进入贝叶斯优化。",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(inventory.to_string(index=False))
    print("\nDOI-out metrics")
    print(metrics[metrics["protocol"] == "leave_one_DOI_out"].to_string(index=False))
    print(f"\nWrote: {OUT_DATA}\nWrote: {OUT_RESULTS}\nWrote: {OUT_REPORT}")


if __name__ == "__main__":
    main()
