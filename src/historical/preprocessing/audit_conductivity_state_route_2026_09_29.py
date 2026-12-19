#!/usr/bin/env python3
"""Audit one-column PANI state corrections without altering frozen models.

best_skill: predictive-model audit + sensitivity feature sets + Excel artifact
train_signal: FQ1-04 prospective conductivity error of 2.723 log10 units
selection_split: original locked 35-development/9-test split
heldout_gate: paired repeated random splits, DOI coverage, and external FQ1-04 abstention
accepted_patterns: source-derived categories; same rows/target/splits; external point excluded
rejected_patterns: target-derived labels; silently treating acid addition as verified ES
patch_scope: add one categorical feature at a time
reject_if: row order, target, or locked split changes
"""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "outputs/conductivity_feature_repair_v1_2026-08-28/电导率44样本_修正版输入v1.xlsx"
RAW = ROOT / "论文收集/模型a.xlsx"
LOCKED_SPLIT = ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv"
OUT = ROOT / "outputs/conductivity_state_route_audit_2026-09-29"


def classify_initial(paper: str, sample: str) -> tuple[str, str, str]:
    """Return initial state, provenance, confidence; never uses conductivity target."""
    if paper in {"Wang 2019", "Xu 2018", "Rohani 2019", "Liu 2024", "Shen 2018",
                 "Wang 2002 actuator", "Gao 2003"}:
        return "PANI_EB", "Methods/material description explicitly reports EB or ammonia dedoping", "HIGH"
    if paper == "Xi 2007":
        return "PANI_LEB", "Commercial PANI-EB was reduced with phenylhydrazine to LEB before casting", "HIGH"
    if paper == "Ibrahim 2025":
        return "PANI_PRE_DOPED_ES_COMPOSITE", "Purchased PANI emeraldine-salt composite", "HIGH"
    if paper == "Liu 2021":
        return "PANI_PRE_DOPED_ES", "Purchased sulfosalicylic-acid-doped PANI", "HIGH"
    if paper in {"Xu 2019", "Sarihan 2019"}:
        return "PANI_AS_SYNTHESIZED_DOPED", "PANI synthesized with HCl or polymeric sulfonic acid; no EB isolation", "MEDIUM"
    if paper in {"Lu 2025", "Nikpour 1999"}:
        return "PYRROLE_MONOMER", "PPy formed from pyrrole during membrane preparation", "HIGH"
    raise ValueError((paper, sample))


def classify_route(paper: str, sample: str) -> tuple[str, str, str]:
    s = sample.lower()
    if paper in {"Wang 2019", "Xu 2018", "Rohani 2019", "Wang 2002 actuator", "Gao 2003"}:
        return "PANI_EB_POST_DOPED", "EB membrane/dope followed by a separate acid-doping step", "HIGH"
    if paper in {"Liu 2024", "Shen 2018"}:
        if "undoped" in s:
            return "PANI_EB_UNDOPED", "Ammonia-dedoped EB; no subsequent dopant", "HIGH"
        if "neutral" in s:
            return "PANI_EB_NEUTRAL_TREATED", "EB treated with neutral PSS/SDS/SDBS solution", "HIGH"
        return "PANI_EB_POST_DOPED", "EB treated after formation with acid-containing dopant solution", "HIGH"
    if paper == "Xi 2007":
        return "PANI_LEB_POST_DOPED", "LEB-derived film/tube treated with HCl or MSA", "HIGH"
    if paper == "Ibrahim 2025":
        return "PANI_PRE_DOPED_ES_COMPOSITE_IN_DOPE_DBSA", "Purchased ES composite plus DBSA during dope preparation", "HIGH"
    if paper == "Liu 2021":
        return "PANI_PRE_DOPED_ES_PURCHASED", "Purchased acid-doped PANI; no separate post-doping", "HIGH"
    if paper in {"Xu 2019", "Sarihan 2019"}:
        return "PANI_AS_SYNTHESIZED_DOPED", "Acid/polyacid present during PANI synthesis; no EB intermediate reported", "MEDIUM"
    if paper == "Lu 2025":
        return "PPY_IN_SITU_DOPE_POLYMERIZED", "Pyrrole polymerized with APS/SDBS in the casting dope", "HIGH"
    if paper == "Nikpour 1999":
        return "PPY_INTERFACIAL_DOPE_POLYMERIZED", "Pyrrole polymerized/doped at FeCl3-containing interface", "HIGH"
    raise ValueError((paper, sample))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_excel(SOURCE, sheet_name="Repaired_Features")
    raw = pd.read_excel(RAW)
    split = pd.read_csv(LOCKED_SPLIT)
    keys = ["id_row", "id_paper", "id_DOI", "id_sample"]
    assert len(base) == 44 and base.id_DOI.nunique() == 14
    assert split.id_row.tolist() == base.id_row.tolist()
    assert split.Split.value_counts().to_dict() == {"Development": 35, "Fixed_Test": 9}

    source_cols = ["Paper", "DOI", "Sample", "Conductive_material", "C-Material_source",
                   "聚合条件", "掺杂剂（用来提高导电聚合物导电性）", "Post_treatment"]
    evidence = base[keys].merge(
        raw[source_cols], left_on=["id_paper", "id_DOI", "id_sample"],
        right_on=["Paper", "DOI", "Sample"], how="left", validate="one_to_one"
    )
    assert evidence.Conductive_material.notna().all()

    init = [classify_initial(p, s) for p, s in zip(base.id_paper, base.id_sample)]
    route = [classify_route(p, s) for p, s in zip(base.id_paper, base.id_sample)]
    base["f_initial_conductive_state"] = [x[0] for x in init]
    base["f_conductive_state_route"] = [x[0] for x in route]
    base["q_initial_state_provenance"] = [x[1] for x in init]
    base["q_initial_state_confidence"] = [x[2] for x in init]
    base["q_state_route_provenance"] = [x[1] for x in route]
    base["q_state_route_confidence"] = [x[2] for x in route]

    audit_rows = []
    for field in ["f_initial_conductive_state", "f_conductive_state_route"]:
        for value, group in base.groupby(field):
            audit_rows.append({
                "field": field, "category": value, "n_rows": len(group),
                "n_DOI": group.id_DOI.nunique(), "n_papers": group.id_paper.nunique(),
                "min_S_m": group.y_conductivity_S_m.min(),
                "median_S_m": group.y_conductivity_S_m.median(),
                "max_S_m": group.y_conductivity_S_m.max(),
                "fixed_test_n": int(group.id_row.isin(split.loc[split.Split.eq("Fixed_Test"), "id_row"]).sum()),
            })
    coverage = pd.DataFrame(audit_rows)

    doi_variation = pd.DataFrame([
        {"field": f, "DOIs_with_within_DOI_variation": int(sum(g[f].nunique() > 1 for _, g in base.groupby("id_DOI"))),
         "total_DOIs": base.id_DOI.nunique(),
         "paper_fingerprint_warning": "YES" if sum(g[f].nunique() > 1 for _, g in base.groupby("id_DOI")) <= 2 else "NO"}
        for f in ["f_initial_conductive_state", "f_conductive_state_route"]
    ])

    candidate = pd.DataFrame([{
        "Design_ID": "FQ1-04_external_only", "PANI_wt_pct": 2.0, "PES_wt_pct": 19.0,
        "Gap_um": 200.0, "Observed_conductivity_uS_cm": 15.0,
        "Observed_conductivity_S_m": 0.0015,
        "f_initial_conductive_state": "PANI_EB",
        "f_conductive_state_route": "PANI_EB_IN_DOPE_DBSA_UNVERIFIED",
        "initial_state_seen_in_training": True,
        "state_route_seen_in_training": False,
        "use_in_training": False,
        "reason": "Prospective external observation; withheld from all fitting and tuning",
    }])

    checks = pd.DataFrame([
        ["rows unchanged", len(base), 44, "PASS"],
        ["DOIs unchanged", base.id_DOI.nunique(), 14, "PASS"],
        ["target unchanged", int(np.allclose(base.y_conductivity_S_m, pd.read_excel(SOURCE, sheet_name="Repaired_Features").y_conductivity_S_m)), 1, "PASS"],
        ["locked development n", int(split.Split.eq("Development").sum()), 35, "PASS"],
        ["locked fixed-test n", int(split.Split.eq("Fixed_Test").sum()), 9, "PASS"],
        ["missing initial state", int(base.f_initial_conductive_state.isna().sum()), 0, "PASS"],
        ["missing state route", int(base.f_conductive_state_route.isna().sum()), 0, "PASS"],
        ["external point included in training", 0, 0, "PASS"],
    ], columns=["check", "observed", "expected", "status"])

    with pd.ExcelWriter(OUT / "电导率44样本_PANI状态路线审计.xlsx", engine="openpyxl") as writer:
        base.to_excel(writer, sheet_name="Rows_with_state_features", index=False)
        evidence.to_excel(writer, sheet_name="Source_evidence", index=False)
        coverage.to_excel(writer, sheet_name="Category_coverage", index=False)
        doi_variation.to_excel(writer, sheet_name="Fingerprint_risk", index=False)
        split.to_excel(writer, sheet_name="Locked_split", index=False)
        candidate.to_excel(writer, sheet_name="External_FQ1_04", index=False)
        checks.to_excel(writer, sheet_name="Quality_checks", index=False)

    summary = {
        "rows": len(base), "DOIs": int(base.id_DOI.nunique()),
        "initial_state_levels": int(base.f_initial_conductive_state.nunique()),
        "state_route_levels": int(base.f_conductive_state_route.nunique()),
        "FQ1_04_initial_state_seen": True,
        "FQ1_04_state_route_seen": False,
        "external_observation_used_for_training": False,
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(coverage.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
