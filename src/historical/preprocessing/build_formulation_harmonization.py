from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/pwf_formulation_harmonization_2026-08-28"
MODEL_INPUT = ROOT / "outputs/pwf_full_database_model_2026-08-18/tables/model_input.csv"
V10 = ROOT / "outputs/modelA_feature_engineering_v10_2026-08-13/模型A_定量特征_v10.xlsx"


def number(value):
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else np.nan


def harmonize(row: pd.Series) -> pd.Series:
    basis = str(row.get("amount_basis") or "UNKNOWN")
    route = str(row.get("x_network_route") or "")
    material = str(row.get("x_material_family") or "")
    matrix = str(row.get("x_matrix_family") or "")
    base = number(row.get("base_amount_value"))
    conductive = number(row.get("conductive_amount_value"))
    total_polymer = number(row.get("total_polymer_wt_pct"))
    conductive_dope = number(row.get("conductive_total_dope_wt_pct"))
    conductive_fraction = number(row.get("conductive_polymer_fraction_pct"))
    conductive_to_matrix = number(row.get("conductive_to_matrix_mass_pct"))
    premix_dope = number(row.get("premix_total_dope_wt_pct"))
    steps = []

    # Preserve reported or previously evidence-backed canonical values first.
    if pd.notna(total_polymer) or pd.notna(conductive_dope) or pd.notna(conductive_fraction):
        steps.append("EXISTING_CANONICAL")

    if basis == "NONE":
        conductive_dope = 0.0
        conductive_fraction = 0.0
        if pd.isna(total_polymer) and pd.notna(base):
            total_polymer = base
        steps.append("CONTROL_ZERO")

    elif basis == "TOTAL_DOPE":
        if pd.isna(conductive_dope) and pd.notna(conductive):
            conductive_dope = conductive
            steps.append("CONDUCTIVE_FROM_TOTAL_DOPE")
        if pd.isna(total_polymer) and pd.notna(base):
            pure = route == "PURE_CONDUCTIVE_POLYMER" or (material and material == matrix)
            total_polymer = max(base, conductive) if pure and pd.notna(conductive) else base + (conductive if pd.notna(conductive) else 0.0)
            steps.append("TOTAL_POLYMER_FROM_REPORTED_COMPONENTS")

    elif basis in {"POLYMER_FRACTION", "FINAL_COMPOSITE"}:
        if pd.isna(conductive_fraction) and pd.notna(conductive):
            conductive_fraction = conductive
            steps.append("FRACTION_FROM_REPORTED_VALUE")

    elif basis == "RELATIVE_MATRIX":
        if pd.isna(conductive_to_matrix) and pd.notna(conductive):
            conductive_to_matrix = conductive
            steps.append("RATIO_FROM_REPORTED_VALUE")
        if pd.notna(base) and pd.notna(conductive_to_matrix):
            if pd.isna(conductive_dope):
                conductive_dope = base * conductive_to_matrix / 100.0
            if pd.isna(total_polymer):
                total_polymer = base + conductive_dope
            steps.append("DERIVED_FROM_MATRIX_RATIO")

    elif basis == "PREMIX":
        if pd.isna(premix_dope) and pd.notna(conductive):
            premix_dope = conductive
            steps.append("PREMIX_ONLY_NOT_NET_CONDUCTOR")

    # Algebraic completion is allowed only after two compatible canonical values exist.
    if pd.notna(total_polymer) and total_polymer > 0 and pd.notna(conductive_dope) and pd.isna(conductive_fraction):
        conductive_fraction = 100.0 * conductive_dope / total_polymer
        steps.append("FRACTION_DERIVED")
    if pd.notna(total_polymer) and total_polymer > 0 and pd.notna(conductive_fraction) and pd.isna(conductive_dope):
        conductive_dope = total_polymer * conductive_fraction / 100.0
        steps.append("DOPE_DERIVED")
    matrix_dope = total_polymer - conductive_dope if pd.notna(total_polymer) and pd.notna(conductive_dope) else np.nan
    if pd.isna(conductive_to_matrix) and pd.notna(matrix_dope) and matrix_dope > 0 and pd.notna(conductive_dope):
        conductive_to_matrix = 100.0 * conductive_dope / matrix_dope

    conflict = int(number(row.get("basis_conflict")) == 1 or basis == "CONFLICT")
    comparable = basis in {"NONE", "TOTAL_DOPE", "POLYMER_FRACTION", "FINAL_COMPOSITE", "RELATIVE_MATRIX"}
    complete = pd.notna(total_polymer) and pd.notna(conductive_dope) and pd.notna(conductive_fraction)
    usable = int(comparable and not conflict and complete)
    if conflict:
        status = "CONFLICT_REVIEW_REQUIRED"
    elif usable:
        status = "CANONICAL_COMPLETE"
    elif basis == "PREMIX":
        status = "PREMIX_NOT_NET_CONDUCTOR"
    elif basis.startswith("MONOMER_") or basis == "SEPARATE_LAYER_DOPE_WT_PCT":
        status = "ROUTE_SPECIFIC_NOT_COMPARABLE"
    else:
        status = "INCOMPLETE_OR_UNKNOWN"

    return pd.Series({
        "amount_canonical_total_polymer_wt_pct": total_polymer,
        "amount_canonical_conductive_total_dope_wt_pct": conductive_dope,
        "amount_canonical_conductive_polymer_fraction_pct": conductive_fraction,
        "amount_canonical_conductive_to_matrix_mass_pct": conductive_to_matrix,
        "amount_canonical_matrix_total_dope_wt_pct": matrix_dope,
        "amount_premix_total_dope_wt_pct": premix_dope,
        "conversion_status": status,
        "conversion_steps": ";".join(dict.fromkeys(steps)) if steps else "NONE",
        "usable_for_common_formulation_model": usable,
    })


def apply_fulltext_decisions(out: pd.DataFrame) -> pd.DataFrame:
    """Apply only formulation decisions directly supported by local full text/tables."""
    out = out.copy()
    out["review_confidence"] = "NOT_REVIEWED_OR_UNRESOLVED"
    out["review_decision"] = "KEEP_EXISTING"

    def set_rows(doi, *, basis=None, total=None, cond=None, fraction=None, evidence, confidence="HIGH"):
        mask = out["DOI"].astype(str).str.lower().eq(doi.lower())
        if basis is not None:
            out.loc[mask, "amount_basis"] = basis
        if total is not None:
            out.loc[mask, "total_polymer_wt_pct"] = total
        if cond is not None:
            out.loc[mask, "conductive_total_dope_wt_pct"] = cond
        if fraction is not None:
            out.loc[mask, "conductive_polymer_fraction_pct"] = fraction
        out.loc[mask, "basis_conflict"] = 0
        out.loc[mask, "amount_basis_evidence"] = evidence
        out.loc[mask, "review_confidence"] = confidence
        out.loc[mask, "review_decision"] = "RESOLVED_FROM_FULLTEXT"

    # Table 1 gives the complete final casting compositions. Other paper conflicts concern
    # spinning conditions and tensile values, not the formulation basis.
    set_rows(
        "10.1002/jctb.5675",
        evidence="Full text Table 1: PSf 18 wt%; PPy 0/0.25/0.5/1 wt% of final casting solution; DMF adjusted to 100%.",
    )
    # Pure S-PANI is the only membrane-forming polymer at 20 wt% of total casting dope.
    set_rows(
        "10.1002/app.50756", basis="TOTAL_DOPE", total=20.0, cond=20.0, fraction=100.0,
        evidence="Full text Methods: solution contained 20 wt% S-PANI and was cast directly by NIPS.",
    )
    # Methods/Table 1 explicitly select 23 wt% w/w; abstract says w/v. Keep the conflict note,
    # but use the detailed experimental section for the analysis copy.
    set_rows(
        "10.1016/j.memsci.2019.117712", basis="TOTAL_DOPE", total=23.0, cond=23.0, fraction=100.0,
        evidence="Methods and Table 1: optimized pure S-PANI dope is 23 wt% w/w; prioritized over abstract wording 23% w/v.",
        confidence="MEDIUM",
    )
    # The flagged conflict is PPy molar volume, not membrane composition.
    set_rows(
        "10.1016/j.seppur.2019.115736", basis="TOTAL_DOPE", total=19.0, cond=1.0,
        fraction=100.0 / 19.0,
        evidence="Full text Methods: PSf 18 wt% in DMF plus 1 wt% PPy in casting solution; molar-volume conflict is unrelated.",
    )
    # Both papers state 1 wt% PANI in DMF, followed by PAN addition to 12 wt%.
    for doi in ("10.1155/2017/3257043", "10.5004/dwt.2018.21946"):
        mask = out["DOI"].astype(str).str.lower().eq(doi.lower()) & out["Sample"].isin(["membrane A", "membrane B", "membrane C"])
        out.loc[mask, "amount_basis"] = "TOTAL_DOPE"
        out.loc[mask, "total_polymer_wt_pct"] = 13.0
        out.loc[mask, "conductive_total_dope_wt_pct"] = 1.0
        out.loc[mask, "conductive_polymer_fraction_pct"] = 100.0 / 13.0
        out.loc[mask, "basis_conflict"] = 0
        out.loc[mask, "amount_basis_evidence"] = "Methods: 1 wt% PANI solution in DMF; PAN added to 12 wt%; total polymer 13 wt%."
        out.loc[mask, "review_confidence"] = "HIGH"
        out.loc[mask, "review_decision"] = "RESOLVED_FROM_FULLTEXT"
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = pd.read_csv(MODEL_INPUT)
    # Confirmed Guillen 2010 composition correction, analysis copy only.
    mask = model["id_DOI"].astype(str).str.upper().eq("10.1039/B925269J")
    for idx in model.index[mask]:
        ratio = str(model.at[idx, "id_sample"]).split(" PANI:PSf")[0]
        pani, psf = [float(value) for value in ratio.split(":")]
        total = pani + psf
        model.at[idx, "x_total_polymer_wt_pct"] = 18.0
        model.at[idx, "x_conductive_total_dope_wt_pct"] = 18.0 * pani / total
        model.at[idx, "x_conductive_polymer_fraction_pct"] = 100.0 * pani / total
    v10 = pd.read_excel(V10, sheet_name="Model_Features")
    keep = [
        "id_DOI", "id_sample", "q_amount_basis_class", "q_basis_conflict",
        "q_raw_amount_basis", "x_conductive_to_matrix_mass_pct",
        "x_premix_total_dope_wt_pct",
    ]
    meta = v10[keep].copy()
    meta["_doi"] = meta["id_DOI"].astype(str).str.strip().str.lower()
    meta["_sample"] = meta["id_sample"].astype(str).str.strip()
    assert not meta.duplicated(["_doi", "_sample"]).any()

    data = model.copy()
    data["_doi"] = data["id_DOI"].astype(str).str.strip().str.lower()
    data["_sample"] = data["id_sample"].astype(str).str.strip()
    data = data.merge(meta.drop(columns=["id_DOI", "id_sample"]), on=["_doi", "_sample"], how="left", validate="one_to_one")
    assert len(data) == 124
    assert data["q_amount_basis_class"].notna().sum() == 124

    out = pd.DataFrame({
        "Model_Row_ID": data["Model_Row_ID"],
        "DOI": data["id_DOI"],
        "Sample": data["id_sample"],
        "Research_Family": data["Research_Family"],
        "Material": data["x_material_family"],
        "Matrix": data["x_matrix_family"],
        "Network_Route": data["x_network_route"],
        "base_amount_value": data["x_base_content_raw"],
        "conductive_amount_value": data["x_conductive_amount_raw"],
        "amount_basis": data["q_amount_basis_class"],
        "amount_basis_evidence": data["q_raw_amount_basis"],
        "basis_conflict": data["q_basis_conflict"],
        "total_polymer_wt_pct": data["x_total_polymer_wt_pct"],
        "conductive_total_dope_wt_pct": data["x_conductive_total_dope_wt_pct"],
        "conductive_polymer_fraction_pct": data["x_conductive_polymer_fraction_pct"],
        "conductive_to_matrix_mass_pct": data["x_conductive_to_matrix_mass_pct"],
        "premix_total_dope_wt_pct": data["x_premix_total_dope_wt_pct"],
    })
    out = apply_fulltext_decisions(out)
    harmonized = out.apply(harmonize, axis=1)
    out = pd.concat([out, harmonized], axis=1)

    # Plausibility gates; failures remain visible instead of being silently clipped.
    out["canonical_plausibility_flag"] = "OK"
    bad = (
        (out["amount_canonical_total_polymer_wt_pct"] < 0)
        | (out["amount_canonical_total_polymer_wt_pct"] > 100)
        | (out["amount_canonical_conductive_total_dope_wt_pct"] < 0)
        | (out["amount_canonical_conductive_total_dope_wt_pct"] > 100)
        | (out["amount_canonical_conductive_polymer_fraction_pct"] < 0)
        | (out["amount_canonical_conductive_polymer_fraction_pct"] > 100)
    )
    out.loc[bad.fillna(False), "canonical_plausibility_flag"] = "REVIEW"
    out.loc[out["canonical_plausibility_flag"].eq("REVIEW"), "usable_for_common_formulation_model"] = 0

    out.to_csv(OUT / "PWF_124_formulation_harmonized.csv", index=False)
    with pd.ExcelWriter(OUT / "PWF_124_formulation_harmonized.xlsx", engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="Formulation_124", index=False)
        ws = writer.book["Formulation_124"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

    summary = pd.DataFrame({
        "N": [len(out)],
        "DOI_N": [out["DOI"].nunique()],
        "Family_N": [out["Research_Family"].nunique()],
        "Canonical_complete_N": [out["conversion_status"].eq("CANONICAL_COMPLETE").sum()],
        "Usable_common_model_N": [out["usable_for_common_formulation_model"].sum()],
        "Conflict_N": [out["conversion_status"].eq("CONFLICT_REVIEW_REQUIRED").sum()],
        "Plausibility_review_N": [out["canonical_plausibility_flag"].eq("REVIEW").sum()],
    })
    summary.to_csv(OUT / "harmonization_summary.csv", index=False)
    unresolved = out[out["conversion_status"].ne("CANONICAL_COMPLETE")].copy()
    unresolved.to_csv(OUT / "remaining_formulation_review_queue.csv", index=False)

    decisions = out[out["review_decision"].eq("RESOLVED_FROM_FULLTEXT")][
        ["DOI", "Sample", "amount_basis", "amount_basis_evidence", "review_confidence", "review_decision"]
    ].copy()
    decisions.to_csv(OUT / "fulltext_formulation_decisions.csv", index=False)

    flow = f"""# 配方统一数据流\n\n| 阶段 | 数量 | 说明 |\n| --- | ---: | --- |\n| PWF分析样品 | {len(out)} | 原始记录不删除 |\n| 首轮可统一 | 92 | 由现有明确基准直接形成 |\n| 全文复核新增 | {out['review_decision'].eq('RESOLVED_FROM_FULLTEXT').sum()} | 方法和配方表优先 |\n| 最终共同配方集 | {out['usable_for_common_formulation_model'].sum()} | 可进入共同配方特征块 |\n| 保留但未强行统一 | {len(unresolved)} | 路线专用、信息不足或真实冲突 |\n"""
    (OUT / "harmonization_flow.md").write_text(flow, encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nBASIS\n", out["amount_basis"].value_counts(dropna=False).to_string())
    print("\nSTATUS\n", out["conversion_status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
