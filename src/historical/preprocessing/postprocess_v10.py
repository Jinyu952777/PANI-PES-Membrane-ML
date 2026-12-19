import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
base = json.loads((ROOT / "model_features_v10_base.json").read_text())
v9 = json.loads((ROOT.parent / "modelA_feature_engineering_v9_2026-08-13/model_features_v9.json").read_text())
rows = base["rows"]


def key(row):
    return str(row["id_DOI"]).lower(), str(row["id_sample"])


# Selection split: only the seven newly added rows are newly feature-engineered.
# Held-out gate: every v9 row must remain byte-equivalent as a JSON record.
old = {key(r): r for r in v9["rows"]}
for i, record in enumerate(rows):
    if key(record) in old:
        rows[i] = dict(old[key(record)])

new_dois = {
    "10.1016/s0379-6779(98)01486-6",
    "10.1002/pen.23707",
}
new_rows = [r for r in rows if str(r["id_DOI"]).lower() in new_dois]
assert len(new_rows) == 7


def set_task(record, task):
    for field in list(record):
        if field.startswith("x_task_") and field != "x_task_family":
            record[field] = 0
    record["x_task_family"] = task
    record["q_task_class"] = task
    record[f"x_task_{task}"] = 1


def set_route(record, route):
    for field in list(record):
        if field.startswith("x_route_"):
            record[field] = 0
    record["x_network_route"] = route
    record["q_network_route"] = route
    record[f"x_route_{route}"] = 1


for record in new_rows:
    doi = str(record["id_DOI"]).lower()
    if doi == "10.1016/s0379-6779(98)01486-6":
        set_task(record, "GENERAL_MEMBRANE")
        set_route(record, "IN_SITU_IN_DOPE")
        record["q_related_family_group"] = "Nikpour_PPy_PMMA"
        record["x_material_source"] = "IN_SITU_DOPE"
        for source in ["SYNTHESIZED", "PURCHASED", "IN_SITU_DOPE", "PREMIX", "POST_POLYMERIZED", "REFERENCED", "NONE", "UNKNOWN"]:
            record[f"x_source_{source}"] = int(source == "IN_SITU_DOPE")
        amount = float(record["x_conductive_amount_raw"])
        record["x_conductive_polymer_fraction_pct"] = amount
        record["x_conductive_total_dope_wt_pct"] = None
        record["x_conductive_to_matrix_mass_pct"] = None
        record["q_amount_basis_class"] = "FINAL_COMPOSITE"
        record["y_network_success"] = 1
    elif doi == "10.1002/pen.23707":
        set_task(record, "UF_NF_WATER")
        set_route(record, "POST_POLYMERIZED_ON_NIPS")
        record["q_related_family_group"] = "Batrinescu_Psf_conductive_polymer"
        record["x_material_source"] = "POST_POLYMERIZED"
        for source in ["SYNTHESIZED", "PURCHASED", "IN_SITU_DOPE", "PREMIX", "POST_POLYMERIZED", "REFERENCED", "NONE", "UNKNOWN"]:
            record[f"x_source_{source}"] = int(source == "POST_POLYMERIZED")
        record["x_total_polymer_wt_pct"] = 10.0
        record["x_conductive_to_matrix_mass_pct"] = 100.0
        record["x_conductive_total_dope_wt_pct"] = None
        record["x_conductive_polymer_fraction_pct"] = None
        record["q_amount_basis_class"] = "RELATIVE_MATRIX"
        record.update({
            "x_polymerization_temp_C": 25.0,
            "x_polymerization_time_h": 2.0,
            "x_nips_gap_um": 200.0,
            "x_coag_temp_C": 25.0,
            "x_oxidant_concentration_M": 0.1,
            "x_post_dopant_concentration_M": 0.1,
        })
        # The article makes a qualitative electro-conductive claim but does not
        # measure the membrane body quantitatively.
        record["y_network_success"] = None


# Header order: preserve v9 exactly and append only genuinely new fields.
headers = list(v9["headers"])
for record in rows:
    for field in record:
        if field not in headers:
            headers.append(field)
for record in rows:
    for field in headers:
        record.setdefault(field, None)
    for target in ["conductivity_S_m", "porosity_pct", "WCA_deg", "PWP_LMH_bar", "PWF_LMH", "rejection_pct", "FRR_pct"]:
        record[f"has_y_{target}"] = int(record.get(f"y_{target}") not in (None, ""))

# Full data contract.
assert len(rows) == 396
assert len({str(r["id_DOI"]).lower() for r in rows}) == 77
assert len({key(r) for r in rows}) == 396
assert not any(str(r["id_DOI"]).lower() == "10.3390/membranes16060194" for r in rows)
for old_key, old_record in old.items():
    current = next(r for r in rows if key(r) == old_key)
    for field, value in old_record.items():
        assert current.get(field) == value, (old_key, field, current.get(field), value)

strict = [r for r in rows if r.get("y_conductivity_S_m") not in (None, "")]
assert len(strict) == 44
assert len({str(r["id_DOI"]).lower() for r in strict}) == 14
assert len({r.get("q_related_family_group") or r["id_DOI"] for r in strict}) == 13
nikpour = [r for r in strict if str(r["id_DOI"]).lower() == "10.1016/s0379-6779(98)01486-6"]
assert [r["y_conductivity_S_m"] for r in nikpour] == [42.0, 41.0, 73.0, 227.0, 231.0]
assert all(r.get("q_morgan_valid") == 1 for r in rows)

base["headers"] = headers
base["rows"] = rows
base["metadata"].update({
    "version": "v10",
    "rows": 396,
    "papers": 77,
    "parent_version": "v9",
    "change_scope": "add Nikpour 1999 five rows and Batrinescu 2014 two rows; preserve all v9 records",
})
(ROOT / "model_features_v10.json").write_text(json.dumps(base, ensure_ascii=False, indent=2))

coverage = {
    "rows": len(rows),
    "papers": len({r["id_DOI"] for r in rows}),
    "columns": len(headers),
    "strict_electronic_rows": len(strict),
    "strict_electronic_dois": len({r["id_DOI"] for r in strict}),
    "strict_electronic_families": len({r.get("q_related_family_group") or r["id_DOI"] for r in strict}),
    "target_counts": {},
    "target_dois": {},
    "task_counts": dict(Counter(r.get("q_task_class") for r in rows)),
}
for field in [h for h in headers if h.startswith("y_")]:
    valid = [r for r in rows if r.get(field) not in (None, "")]
    coverage["target_counts"][field] = len(valid)
    coverage["target_dois"][field] = len({r["id_DOI"] for r in valid})
(ROOT / "coverage_summary_v10.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2))
print(json.dumps(coverage, ensure_ascii=False, indent=2))
