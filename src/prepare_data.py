#!/usr/bin/env python3
"""Rebuild the released modeling matrices and validate lineage from the curated data.

Extraction and scientific harmonization decisions are preserved in the source
workbook, intermediate tables and historical feature-engineering scripts.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
from train_models import new_output_dir, audit_frozen_inference, frozen_predictions, load_historical

TARGETS = {
    "PWP": ("Model_Row_ID","log10_PWF",124,99,25,33,77),
    "Rejection": ("id_row","y_rejection_pct",159,127,32,41,113),
    "Conductivity": ("id_row","y_log10_conductivity_S_m",44,35,9,14,52),
}


def keys(df,doi,sample):
    return list(zip(df[doi].astype(str).str.strip().str.lower(),df[sample].astype(str).str.strip()))


def normalized_sid(values):
    return values.astype(str).str.replace(r"^([0-9]+)\.0$",r"\1",regex=True)


def compare(a,b):
    assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),
                       check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)


# A source label is matched only at explicit word or abbreviation boundaries.
# PEG may carry a molecular-weight suffix; CR never matches the beginning of "crude".
SOLUTE_PATTERNS = (
    (r"\bcrude[\s-]+oil\b", "Crude oil"),
    (r"\bdextran\b", "dextran"),
    (r"\bbsa\b|\bbovine serum albumin\b", "BSA"),
    (r"\bnacl\b|\bsodium chloride\b", "NaCl"),
    (r"\bcongo[\s-]+red\b|\bcr\b", "Congo red"),
    (r"\bpeg(?=\b|[0-9])|\bpolyethylene glycol\b", "PEG"),
)


def identify_solute(text):
    if pd.isna(text) or not str(text).strip():
        return None
    for pattern, label in SOLUTE_PATTERNS:
        if re.search(pattern, str(text), re.I):
            return label
    return str(text).split()[0].replace(":", "")


def corrected_inputs(master, matrices, out):
    """Apply the author-verified literature corrections while preserving the fixed split."""
    corrections = ROOT / "data/corrections"
    ledger = pd.read_csv(corrections / "Correction_Ledger.csv", dtype={"observation_id": str})
    overrides = pd.read_csv(corrections / "Model_Feature_Changes.csv", dtype={"observation_id": str})
    master = master.copy()
    master["reviewed_solute"] = master.Representative_rejection.map(identify_solute)
    oil = master.loc[master.reviewed_solute.eq("Crude oil")]
    assert len(oil) == 6 and identify_solute("CR: 95%") == "Congo red"
    oil_keys = set(keys(oil, "DOI", "Sample"))
    archived = pd.DataFrame(json.loads((ROOT / "data/literature/model_features_v10_frozen.json").read_text())["rows"])
    previous = dict(zip(keys(archived, "id_DOI", "id_sample"), archived.y_rejection_solute.fillna("")))
    current = dict(zip(keys(master, "DOI", "Sample"), master.reviewed_solute.fillna("")))
    assert set(previous) == set(current)
    changes = {key for key in current if current[key] != previous[key]}
    assert changes == oil_keys
    assert all(previous[key] == "Congo red" and current[key] == "Crude oil" for key in changes)
    result = {}
    audit = []
    for target, matrix in matrices.items():
        selected = ledger.loc[ledger.target.eq(target)]
        changed = matrix.set_index("observation_id", drop=False).copy()
        excluded = set()
        assert selected.observation_id.is_unique
        for record in selected.itertuples(index=False):
            obs = record.observation_id
            assert obs in changed.index
            assert changed.at[obs, "id_DOI"].lower() == record.doi.lower()
            response = float(changed.at[obs, "response_model_scale"])
            old = response if target == "Rejection" else 10 ** response
            np.testing.assert_allclose(old, record.old_value, rtol=1e-8, atol=1e-10)
            if record.action in ("quarantine", "deduplicate"):
                excluded.add(obs)
            elif record.action == "replace":
                value = float(record.new_value)
                changed.at[obs, "response_model_scale"] = value if target == "Rejection" else np.log10(value)
                if target == "Conductivity":
                    changed.at[obs, "id_sample"] = record.corrected_state_label
            elif record.action == "canonical_keep":
                np.testing.assert_allclose(old, record.new_value)
            else:
                raise ValueError(record.action)
        for record in overrides.loc[overrides.target.eq(target)].itertuples(index=False):
            np.testing.assert_allclose(changed.at[record.observation_id, record.feature_name], float(record.old_value))
            changed.at[record.observation_id, record.feature_name] = record.new_value
        retained = changed.loc[~changed.index.isin(excluded)].reset_index(drop=True)
        original = matrix.set_index("observation_id").loc[retained.observation_id]
        assert original.Split.tolist() == retained.Split.tolist()
        np.testing.assert_array_equal(original.Development_Fold.fillna(-1), retained.Development_Fold.fillna(-1))
        if target == "PWP":
            assert retained.observation_id.eq("PWF-103").sum() == 1 and not retained.observation_id.eq("PWF-105").any()
            assert retained.loc[retained.observation_id.eq("PWF-103"), "Split"].item() == "Fixed_Test"
        if target == "Rejection":
            was_oil = matrix.loc[[k in oil_keys for k in keys(matrix, "id_DOI", "id_sample")]]
            assert len(was_oil) == 5 and set(was_oil.observation_id) <= excluded
            assert not set(keys(retained, "id_DOI", "id_sample")) & oil_keys
            assert retained.groupby(["id_DOI", "id_sample"]).Split.nunique().max() == 1
        retained.to_csv(out / f"{target}.csv", index=False)
        counts = retained.Split.value_counts()
        audit.append({"target": target, "observations": len(retained), "training": int(counts["Development"]),
                      "validation": int(counts["Fixed_Test"]), "exclusions": len(excluded)})
        result[target] = retained
    pd.DataFrame(audit).to_csv(out / "dataset_counts.csv", index=False)
    print(pd.DataFrame(audit).to_string(index=False))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"runs/preprocessing")
    p.add_argument("--corrected", action="store_true", help="Apply the verified source corrections after reproducing the manuscript inputs")
    a=p.parse_args()
    a.out = new_output_dir(a.out)
    lit=ROOT/"data/literature"
    book=lit/"Conductive_Membrane_Database_SUBMISSION.xlsx"
    raw=pd.read_excel(lit/"模型a.xlsx",sheet_name="Model_A_Data")
    master=pd.read_excel(book,sheet_name="Master_Database")
    assert len(raw)==len(master)==396
    assert raw.DOI.str.lower().nunique()==master.DOI.str.lower().nunique()==77
    assert len(set(keys(master,"DOI","Sample")))==396
    compare(raw.drop(columns="Conductivity_S_m"),master.drop(columns="Conductivity_S_m"))
    conversion=raw.Electrical_value*raw.Electrical_unit.map({"S/cm":100,"S/m":1,"mS/m":.001})
    np.testing.assert_allclose(conversion,master.Conductivity_S_m,rtol=1e-12,atol=1e-12,equal_nan=True)
    bibliography=pd.read_csv(lit/"Table_S1_bibliography.csv")
    doi_col=next(c for c in bibliography if c.lower()=="doi")
    assert bibliography[doi_col].str.strip().str.lower().nunique()==77
    assert set(bibliography[doi_col].str.strip().str.lower())==set(master.DOI.str.strip().str.lower())
    membership={}
    statistics=[]
    matrices = {}
    for target,(idc,yc,n,nd,nt,nfeat,nenc) in TARGETS.items():
        original=pd.read_excel(book,sheet_name=f"{target}_Model_Data")
        original=original.rename(columns={idc:"observation_id",yc:"response_model_scale"})
        original.observation_id=normalized_sid(original.observation_id)
        frozen,features,cat,num,*rest=load_historical(target)
        frozen_model=rest[3]
        # The workbook contains the finalized selected features; learned
        # preprocessing is fitted in the model-training code, never here.
        frame=original[frozen.columns].copy()
        compare(frame,frozen)
        assert len(frame)==n and frame.Split.value_counts().to_dict()=={"Development":nd,"Fixed_Test":nt}
        assert len(features)==nfeat
        evidence=frozen_predictions(target,frozen)
        error,encoded,_=audit_frozen_inference(target,frozen,features,evidence,frozen_model)
        assert len(encoded)==nenc
        # Apply source corrections to the original serialized model inputs to retain numerical precision.
        matrices[target] = frozen.copy()
        if not a.corrected:
            frozen.to_csv(a.out/f"{target}.csv",index=False)
        membership[target]=set(keys(frame,"id_DOI","id_sample"))
        statistics.append({"target":target,"n":n,"development":nd,"fixed_test":nt,"raw_features":nfeat,"encoded_features":nenc,"max_frozen_prediction_error":error})
    mkeys=set(keys(master,"DOI","Sample"))
    assert all(m<=mkeys for m in membership.values())
    union=set.union(*membership.values())
    assert len(union)==225 and len(mkeys-union)==171
    combos=Counter(tuple(key in membership[t] for t in TARGETS) for key in union)
    assert [combos[x] for x in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]]==[47,62,36,72,4,3,1]
    assert len(membership["Rejection"])==138
    result={"master_records":len(master),"publications":77,"modeling_membranes":len(union),"excluded":len(mkeys-union),"targets":statistics}
    (a.out/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    if a.corrected:
        corrected_inputs(raw, matrices, a.out)


if __name__=="__main__":
    main()
