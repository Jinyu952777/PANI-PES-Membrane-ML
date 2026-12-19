from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW_PATH = ROOT / "论文收集/模型a.xlsx"
FEATURE_PATH = ROOT / "outputs/modelA_feature_engineering_v10_2026-08-13/模型A_定量特征_v10.xlsx"
OUT = ROOT / "outputs/rejection_aqueous_audit_2026-08-28"


SOLUTE_NAME = {
    "BSA": "BSA",
    "PEG": "PEG",
    "Congo red": "Congo Red",
    "NaCl": "NaCl",
    "dextran": "Dextran",
    "Reactive": "Reactive Red 120",
    "Pb2+": "Pb2+",
    "MgSO4": "MgSO4",
    "Na2SO4": "Na2SO4",
    "HA": "Humic acid",
    "Rose": "Rose Bengal",
    "tartaric-acid": "Tartaric acid",
    "MCDI": "MCDI salt removal",
    "PEI-complexed": "PEI-complexed metal",
    "gravity": "Gravity oil separation",
}

SOLUTE_DESCRIPTOR = {
    "BSA": ("protein", "amphoteric_protein", 66500.0),
    "PEG": ("neutral_polymer", "neutral", np.nan),
    "Congo Red": ("anionic_dye", "anionic", 696.66),
    "NaCl": ("monovalent_salt", "cation_anion_pair", 58.44),
    "Dextran": ("neutral_polymer", "neutral", 70000.0),
    "Reactive Red 120": ("anionic_dye", "anionic", 1469.98),
    "Pb2+": ("heavy_metal_ion", "cationic", 207.2),
    "MgSO4": ("multivalent_salt", "cation_anion_pair", 120.37),
    "Na2SO4": ("multivalent_salt", "cation_anion_pair", 142.04),
    "Humic acid": ("natural_organic_matter", "anionic_polydisperse", np.nan),
    "Rose Bengal": ("anionic_dye", "anionic", 1017.64),
    "Tartaric acid": ("small_organic_acid", "anionic_pH_dependent", 150.09),
    "MCDI salt removal": ("electrosorption_task", "mixed_ions", np.nan),
    "PEI-complexed metal": ("complexed_metal", "complex", np.nan),
    "Gravity oil separation": ("oil_mixture", "nonionic_mixture", np.nan),
}


def peg_mw(raw_text: str) -> float:
    match = re.search(r"PEG\s*([0-9]{3,6})", raw_text, flags=re.I)
    return float(match.group(1)) if match else np.nan


def exclusion_reason(row: pd.Series) -> str:
    if not 0 <= float(row["y_rejection_pct"]) <= 100:
        return "EXCLUDE_INVALID_PERCENT_RANGE"
    if row["q_rejection_operator"] == "greater_than":
        return "EXCLUDE_CENSORED_LOWER_BOUND"
    if row["x_task_family"] == "OSN":
        return "EXCLUDE_ORGANIC_SOLVENT_NANOFILTRATION"
    if row["x_task_family"] == "AEM":
        return "EXCLUDE_ELECTRODRIVEN_AEM_MCDI"
    if row["solute_name"] == "Gravity oil separation":
        return "EXCLUDE_GRAVITY_OIL_SEPARATION"
    if row["solute_name"] == "PEI-complexed metal":
        return "EXCLUDE_COMPLEXED_METAL_AMBIGUOUS"
    if not row["solute_name"]:
        return "EXCLUDE_UNKNOWN_SOLUTE"
    return "INCLUDE_AQUEOUS_REJECTION"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel(RAW_PATH, sheet_name="Model_A_Data")
    features = pd.read_excel(FEATURE_PATH, sheet_name="Model_Features")
    records = features[features["y_rejection_pct"].notna()].copy()

    raw_lookup = raw.reset_index().rename(columns={"index": "raw_zero_index"})
    raw_lookup["id_row"] = raw_lookup["raw_zero_index"] + 1
    records = records.merge(
        raw_lookup[["id_row", "DOI", "Sample", "Representative_rejection", "Quality_notes"]],
        on="id_row", how="left", validate="one_to_one",
    )
    if not records["id_DOI"].astype(str).eq(records["DOI"].astype(str)).all():
        raise AssertionError("DOI alignment failed")
    if not records["id_sample"].astype(str).eq(records["Sample"].astype(str)).all():
        raise AssertionError("Sample alignment failed")

    records["solute_name"] = records["y_rejection_solute"].map(SOLUTE_NAME).fillna("")
    records["solute_family"] = records["solute_name"].map(
        lambda x: SOLUTE_DESCRIPTOR.get(x, ("unknown", "unknown", np.nan))[0]
    )
    records["solute_charge_class"] = records["solute_name"].map(
        lambda x: SOLUTE_DESCRIPTOR.get(x, ("unknown", "unknown", np.nan))[1]
    )
    records["solute_MW_Da"] = records["solute_name"].map(
        lambda x: SOLUTE_DESCRIPTOR.get(x, ("unknown", "unknown", np.nan))[2]
    )
    is_peg = records["solute_name"].eq("PEG")
    records.loc[is_peg, "solute_MW_Da"] = records.loc[is_peg, "Representative_rejection"].map(
        lambda x: peg_mw(str(x))
    )
    records["solute_log10_MW_Da"] = np.log10(records["solute_MW_Da"])
    records["label_is_approximate"] = records["q_rejection_operator"].eq("approximately").astype(int)
    records["screening_decision"] = records.apply(exclusion_reason, axis=1)
    records["include_model"] = records["screening_decision"].eq("INCLUDE_AQUEOUS_REJECTION").astype(int)

    strict = records[records["include_model"].eq(1)].copy()
    if len(strict) != 138 or strict["id_DOI"].nunique() != 31:
        raise AssertionError((len(strict), strict["id_DOI"].nunique()))
    if strict["y_rejection_pct"].isna().any() or strict["solute_name"].eq("").any():
        raise AssertionError("Missing target or solute in strict dataset")

    decision_summary = records.groupby("screening_decision", as_index=False).agg(
        N=("id_row", "size"), DOI_N=("id_DOI", "nunique")
    ).sort_values("N", ascending=False)
    solute_summary = strict.groupby(
        ["solute_name", "solute_family", "solute_charge_class"], as_index=False
    ).agg(
        N=("id_row", "size"), DOI_N=("id_DOI", "nunique"),
        Rejection_min_pct=("y_rejection_pct", "min"),
        Rejection_median_pct=("y_rejection_pct", "median"),
        Rejection_max_pct=("y_rejection_pct", "max"),
        MW_nonmissing_N=("solute_MW_Da", "count"),
    ).sort_values("N", ascending=False)
    task_summary = strict.groupby("x_task_family", as_index=False).agg(
        N=("id_row", "size"), DOI_N=("id_DOI", "nunique")
    ).sort_values("N", ascending=False)

    records.to_csv(OUT / "rejection_198_screening_audit.csv", index=False)
    strict.to_csv(OUT / "aqueous_rejection_strict_138.csv", index=False)
    decision_summary.to_csv(OUT / "screening_decision_summary.csv", index=False)
    solute_summary.to_csv(OUT / "solute_summary.csv", index=False)
    task_summary.to_csv(OUT / "task_summary.csv", index=False)
    with pd.ExcelWriter(OUT / "水相截留率数据审计.xlsx", engine="openpyxl") as writer:
        strict.to_excel(writer, sheet_name="严格模型数据138", index=False)
        records.to_excel(writer, sheet_name="全部198条审计", index=False)
        decision_summary.to_excel(writer, sheet_name="纳入排除汇总", index=False)
        solute_summary.to_excel(writer, sheet_name="溶质覆盖", index=False)
        task_summary.to_excel(writer, sheet_name="任务覆盖", index=False)

    report = f"""# 水相截留率数据审计

## 数据粒度

- 原始粒度：一行对应一个膜状态及其代表性截留率。
- 非空截留率：{len(records)}条，{records.id_DOI.nunique()}个DOI。
- 严格水相模型集：{len(strict)}条，{strict.id_DOI.nunique()}个DOI。

## 纳入规则

- 保留水相压力驱动膜测试中的盐、染料、蛋白质、聚合物和天然有机物截留。
- FO论文中的4条BSA记录实际对应自制相转化支撑膜在2 bar下的BSA截留，保留并继续标记原始任务。
- 近似图读值保留，但只作标签质量说明，不作为输入特征。

## 排除规则

- OSN、AEM、电渗析和MCDI不与水相压力驱动截留混合。
- 重力油水分离不是压力驱动截留。
- PEI络合重金属记录的溶质状态不够明确。
- `>96%`等右删失/下限值不能当作精确96%回归标签。

## 已知限制

- 当前主表只保留每个膜的代表性溶质，部分论文的第二种溶质尚未展开成长表。
- 测试压力、进料浓度和pH没有形成全库高覆盖独立列，本版不能把少数已知值选择性加入模型。
- BSA和聚合物分子量采用名义值；腐殖酸为多分散混合物，分子量留空。
"""
    (OUT / "水相截留率数据审计说明.md").write_text(report, encoding="utf-8")
    print(decision_summary.to_string(index=False))
    print("\nSTRICT SOLUTES")
    print(solute_summary.to_string(index=False))


if __name__ == "__main__":
    main()
