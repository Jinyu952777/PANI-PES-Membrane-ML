#!/usr/bin/env python3
"""Rebuild the released modeling matrices and validate lineage from the curated data.

Extraction and scientific harmonization decisions are preserved in the source
workbook, intermediate tables and historical feature-engineering scripts.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
from train_models import audit_frozen_inference, frozen_predictions, load_historical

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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"runs/preprocessing")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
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
        error,encoded=audit_frozen_inference(target,frozen,features,evidence,frozen_model)
        assert len(encoded)==nenc
        frame.to_csv(a.out/f"{target}.csv",index=False)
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


if __name__=="__main__":
    main()
