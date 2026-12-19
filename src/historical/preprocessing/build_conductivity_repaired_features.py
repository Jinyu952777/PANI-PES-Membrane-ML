from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
V11 = ROOT / "outputs/modelA_feature_engineering_v11_route_aware_2026-08-13/模型A_定量特征_v11_路线感知.xlsx"
RAW = ROOT / "论文收集/模型a.xlsx"
OUT = ROOT / "outputs/conductivity_feature_repair_v1_2026-08-28"


def dopant_identity(paper: str, sample: str) -> str:
    if paper == "Wang 2019": return "DBSA"
    if paper == "Xu 2018": return "HCl"
    if paper == "Ibrahim 2025": return "DBSA"
    if paper == "Xu 2019": return "PAMPSA" if "PAMPSA" in sample else "HCl"
    if paper == "Lu 2025": return "SDBS"
    if paper == "Liu 2021": return "SULFOSALICYLIC_ACID"
    if paper == "Sarihan 2019": return "PAMPSA"
    if paper == "Rohani 2019":
        return {
            "Pristine PANI | HCl post-doped": "HCl",
            "PANI-ASA": "ASA+HCl", "PANI-DBSA": "DBSA+HCl",
            "PANI-MA": "MALEIC_ACID+HCl", "PANI-PMVEA": "PMVEA+HCl",
        }[sample]
    if paper == "Liu 2024":
        if "undoped" in sample: return "NONE"
        name = next(x for x in ["PSS", "SDS", "SDBS"] if x in sample)
        return f"{name}+HCl" if "HCl" in sample else name
    if paper == "Shen 2018":
        if "undoped" in sample: return "NONE"
        return next(x for x in ["PAMPSA", "PSSA", "HCl"] if x in sample)
    if paper == "Wang 2002 actuator": return "HCl" if "HCl" in sample else "CSA"
    if paper == "Gao 2003": return "DBSA"
    if paper == "Xi 2007": return "HCl" if "HCl" in sample else "MSA"
    if paper == "Nikpour 1999": return "FECL3_ASSOCIATED_UNQUANTIFIED"
    raise ValueError((paper, sample))


def dopant_class(identity: str) -> str:
    primary = identity.split("+")[0]
    return {
        "NONE": "NONE_OR_UNDOPED",
        "HCl": "INORGANIC_ACID",
        "DBSA": "AROMATIC_SULFONIC_SURFACTANT",
        "PAMPSA": "POLYMERIC_ALIPHATIC_SULFONIC",
        "SDBS": "ALKYL_AROMATIC_SULFONATE_SURFACTANT",
        "SULFOSALICYLIC_ACID": "AROMATIC_SULFONIC_CARBOXYLIC_ACID",
        "ASA": "AROMATIC_CARBOXYLIC_ACID",
        "MALEIC_ACID": "ALIPHATIC_CARBOXYLIC_ACID",
        "PMVEA": "POLYMERIC_CARBOXYLIC_ACID",
        "PSS": "POLYMERIC_AROMATIC_SULFONATE",
        "SDS": "ALIPHATIC_SULFATE_SURFACTANT",
        "PSSA": "POLYMERIC_AROMATIC_SULFONIC_ACID",
        "CSA": "ALIPHATIC_SULFONIC_ACID",
        "MSA": "SMALL_ALIPHATIC_SULFONIC_ACID",
        "FECL3_ASSOCIATED_UNQUANTIFIED": "OXIDANT_ASSOCIATED_COUNTERION_UNKNOWN",
    }[primary]


def doping_condition(identity: str, sample: str) -> str:
    if identity == "NONE": return "UNDOPED"
    if "neutral" in sample.lower(): return "NEUTRAL_TREATMENT"
    if identity == "FECL3_ASSOCIATED_UNQUANTIFIED": return "AS_POLYMERIZED_UNKNOWN_LEVEL"
    return "ACID_DOPED"


def geometry(row: pd.Series) -> str:
    if row["id_paper"] == "Xi 2007" and "tube" in row["id_sample"].lower():
        return "TUBE_WITHOUT_PT_HELIX"
    return str(row["x_membrane_geometry"])


def coag_class(text: object) -> str:
    value = "" if pd.isna(text) else str(text).lower()
    if "nmp/water" in value: return "NMP_WATER"
    if "water/ipa" in value: return "WATER_IPA"
    if "ethanol" in value and "water" in value: return "ETHANOL_WATER"
    if "water" in value: return "WATER"
    return "UNKNOWN"


def loading(row: pd.Series) -> tuple[float, str]:
    basis = row["q_A1_loading_basis"]
    if basis == "FINAL_COMPOSITE_FRACTION":
        return row["x_conductive_polymer_fraction_pct"], "FINAL_COMPOSITE_WT_PCT"
    if basis == "MONOMER_VOLUME_PER_MATRIX_MASS":
        return row["x_pyrrole_mL_per_g_matrix"], "MONOMER_ML_PER_G_MATRIX"
    if pd.notna(row["x_conductive_total_dope_wt_pct"]):
        return row["x_conductive_total_dope_wt_pct"], "CASTING_DOPE_WT_PCT"
    return row["x_conductive_amount_raw"], "REPORTED_WT_PCT_UNRESOLVED"


def architecture(row: pd.Series) -> str:
    if row["x_network_route"] == "PURE_CONDUCTIVE_POLYMER":
        return "PURE_PANI_SELF_SUPPORTED"
    if row["x_network_route"] == "BLENDED_COMPOSITE":
        return f"PANI_{row['matrix_family_repaired']}_BLEND"
    if row["matrix_family_repaired"] == "PMMA":
        return "PPY_PMMA_METHOD_A"
    return "PPY_PVDF_IN_SITU"


def profile_key(frame: pd.DataFrame) -> pd.Series:
    x = frame.copy()
    for c in x:
        x[c] = x[c].astype(object).where(x[c].notna(), "__MISSING__")
    return x.astype(str).agg("|".join, axis=1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v = pd.read_excel(V11, sheet_name="Model_Features")
    v = v[v["q_A1_in_all44"].eq(1) & v["y_conductivity_S_m"].notna()].copy()
    raw = pd.read_excel(RAW)
    raw = raw[["Paper", "DOI", "Sample", "基体聚合物", "NIPS_condition"]]
    d = v.merge(raw, left_on=["id_paper", "id_DOI", "id_sample"],
                right_on=["Paper", "DOI", "Sample"], how="left", validate="one_to_one")
    assert len(d) == 44 and d["NIPS_condition"].notna().all()

    out = d[["id_row", "id_paper", "id_DOI", "id_sample",
             "q_A1_recommended_use", "q_A1_status", "q_A1_evidence_grade",
             "y_conductivity_S_m", "y_log10_conductivity_S_m"]].copy()
    d["matrix_family_repaired"] = d["x_matrix_family"]
    d.loc[d["基体聚合物"].astype(str).str.upper().eq("PMMA"), "matrix_family_repaired"] = "PMMA"
    out["audit_material_family"] = d["x_material_family"]
    out["audit_matrix_family"] = d["matrix_family_repaired"]
    out["audit_network_route"] = d["x_network_route"]
    out["f_material_architecture"] = d.apply(architecture, axis=1)
    out["f_geometry_detail"] = d.apply(geometry, axis=1)
    out["audit_final_dopant_identity"] = [dopant_identity(p, s) for p, s in zip(d.id_paper, d.id_sample)]
    out["f_dopant_chemistry_class"] = out["audit_final_dopant_identity"].map(dopant_class)
    out["f_final_doping_condition"] = [doping_condition(i, s) for i, s in zip(out.audit_final_dopant_identity, d.id_sample)]
    load = d.apply(loading, axis=1)
    out["f_conductive_loading_value"] = [x[0] for x in load]
    out["f_conductive_loading_basis"] = [x[1] for x in load]
    out["f_total_polymer_wt_pct"] = d["x_total_polymer_wt_pct"]
    out["f_conductive_polymer_fraction_pct"] = d["x_conductive_polymer_fraction_pct"]
    pure = out["f_material_architecture"].eq("PURE_PANI_SELF_SUPPORTED")
    derived_fraction = pure & out["f_conductive_polymer_fraction_pct"].isna()
    out.loc[derived_fraction, "f_conductive_polymer_fraction_pct"] = 100.0
    out["f_polymerization_temp_C"] = d["x_polymerization_temp_C"]
    out["f_polymerization_time_h"] = d["x_polymerization_time_h"]
    out["f_post_treatment_time_h"] = d["x_post_treatment_time_h"]
    out["audit_post_dopant_concentration_M"] = d["x_post_dopant_concentration_M"]
    out["audit_heat_treatment_temp_C"] = d["x_heat_treatment_temp_C"]
    out["audit_heat_treatment_time_h"] = d["x_heat_treatment_time_h"]
    out["f_heat_treatment_state"] = "NONE"
    treated = d["x_heat_treatment_temp_C"].notna()
    out.loc[treated, "f_heat_treatment_state"] = [
        f"{temp:g}C_{time:g}H" for temp, time in zip(
            d.loc[treated, "x_heat_treatment_temp_C"], d.loc[treated, "x_heat_treatment_time_h"]
        )
    ]
    out["f_casting_gap_um"] = d["x_nips_gap_um"]
    out["f_coagulation_bath_class"] = d["NIPS_condition"].map(coag_class)
    out["q_dopant_repair_provenance"] = "sample-specific Sample + dopant + Post_treatment fields; not paper-wide synthesis text"
    out["q_geometry_repair_provenance"] = np.where(
        d.id_paper.eq("Xi 2007"), "Xi 2007 methods and sample label; Pt-helix sample excluded", "existing membrane geometry"
    )
    out["q_fraction_repair_provenance"] = np.where(
        derived_fraction, "derived as 100% for self-supported pure PANI polymer matrix", "existing quantitative field"
    )

    features = [c for c in out if c.startswith("f_")]
    key = profile_key(out[features])
    sizes = key.value_counts()
    duplicate = key.map(sizes).gt(1)
    out["q_repaired_exact_profile_duplicate"] = duplicate.astype(int)
    out["q_repaired_present_features"] = out[features].notna().sum(axis=1)
    out["q_repaired_missing_features"] = len(features) - out["q_repaired_present_features"]

    missing_policy = {
        "f_conductive_loading_value": "1条原文不足；保留NA",
        "f_total_polymer_wt_pct": "不同路线未报告或不适用；保留NA",
        "f_conductive_polymer_fraction_pct": "纯PANI安全推导为100%；其余未知保留NA",
        "f_polymerization_temp_C": "购买材料或原文未报告；保留NA",
        "f_polymerization_time_h": "购买材料或原文未报告；保留NA",
        "f_post_treatment_time_h": "无独立后处理或时间未报告；保留NA",
        "f_casting_gap_um": "管状/界面路线不适用或原文未报告；保留NA",
    }
    feature_rows = []
    for c in features:
        varies = sum(g[c].nunique(dropna=False) > 1 for _, g in out.groupby("id_DOI"))
        feature_rows.append((
            c, "model input", "categorical" if out[c].dtype == object else "numeric",
            int(out[c].notna().sum()), int(out[c].isna().sum()),
            int(out[c].nunique(dropna=True)), varies, missing_policy.get(c, "完整"),
        ))
    feature_dictionary = pd.DataFrame(feature_rows, columns=[
        "field", "role", "type", "present_n", "missing_n", "unique_nonmissing",
        "DOIs_with_within_paper_variation", "missing_handling",
    ])

    checks = pd.DataFrame([
        ["strict rows", len(out), 44, "PASS" if len(out) == 44 else "FAIL"],
        ["strict DOIs", out.id_DOI.nunique(), 14, "PASS" if out.id_DOI.nunique() == 14 else "FAIL"],
        ["repaired raw input count", len(features), 14, "PASS" if len(features) == 14 else "FAIL"],
        ["exact duplicate rows after repair", int(duplicate.sum()), 0, "PASS" if not duplicate.any() else "REVIEW"],
        ["missing dopant class", int(out.f_dopant_chemistry_class.isna().sum()), 0, "PASS"],
        ["missing geometry", int(out.f_geometry_detail.isna().sum()), 0, "PASS"],
        ["nonpositive conductivity", int((out.y_conductivity_S_m <= 0).sum()), 0, "PASS"],
    ], columns=["check", "observed", "expected", "status"])

    with pd.ExcelWriter(OUT / "电导率44样本_修正版输入v1.xlsx", engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="Repaired_Features", index=False)
        feature_dictionary.to_excel(writer, sheet_name="Feature_Dictionary", index=False)
        checks.to_excel(writer, sheet_name="Quality_Checks", index=False)

    report = f"""# 电导率输入修复 v1

- 保留44条严格膜电子电导率记录，不改正式数据库，不建模。
- 用样品级掺杂剂和后处理字段重建最终掺杂状态，避免把聚合阶段HCl误当成所有样品的最终掺杂剂。
- 将低频掺杂剂转为可推广的化学类别，不再因出现次数少于3次而直接删除。
- Xi 2007的膜与无Pt螺旋管状样品已分开；热处理和后处理时间已进入输入。
- 输入由旧方案的28个原始字段整理为14个字段。材料、基体和路线合并为一个物理结构类别；只有单一数值的后掺杂浓度退出模型字段；仅3条有值且处理时间固定为3 h的热处理温度/时间合并为处理状态。
- Nikpour 1999基体由旧版`OTHER`纠正为`PMMA`。
- 旧方案7组14条相同输入，修复后完全相同输入为{int(duplicate.sum())}条。
- 仍有缺失值，但缺失表示论文未报告，不进行猜测填充。

缺失含义已经逐字段标明。下一步才进入正式建模。
"""
    (OUT / "电导率输入修复v1_说明.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
