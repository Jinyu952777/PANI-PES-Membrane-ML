#!/usr/bin/env python3
"""Replay the historical target-specific feature-building code in a scratch tree."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
LIT=ROOT/"data/literature"
PREP=ROOT/"src/historical/preprocessing"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/target_features")
    args=parser.parse_args()
    scratch=args.out.resolve()
    scratch.mkdir(parents=True,exist_ok=False)

    def copy(src,rel):
        path=scratch/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,path)
        return path

    def script(src,rel):
        dst=scratch/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        s=src.read_text().replace('Path(__file__).resolve().parents[3]',f"Path({str(scratch)!r})")
        dst.write_text(s)
        return dst

    def read_csv(path):
        return pd.read_csv(path,float_precision="round_trip")

    copy(LIT/"模型a.xlsx","论文收集/模型a.xlsx")
    copy(LIT/"模型A_定量特征_v10.xlsx","outputs/modelA_feature_engineering_v10_2026-08-13/模型A_定量特征_v10.xlsx")
    copy(LIT/"模型A_定量特征_v11_路线感知.xlsx","outputs/modelA_feature_engineering_v11_route_aware_2026-08-13/模型A_定量特征_v11_路线感知.xlsx")
    copy(LIT/"PWF_124_formulation_harmonized.csv","outputs/pwf_formulation_harmonization_2026-08-28/PWF_124_formulation_harmonized.csv")
    copy(ROOT/"results/literature/Conductivity_locked_split_assignments.csv","outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv")
    for sub,name in [
        ("pwf_full_database_model_2026-08-18","run_full_pwf_models.py"),
        ("pwf_route_diagnostic_2026-08-28","run_route_diagnostic.py"),
        ("pwf_gao_adapted_2026-08-28","run_gao_adapted_benchmark.py"),
        ("pwf_formulation_harmonization_2026-08-28","run_practical_feature_model.py")]:
        script(PREP/name,f"outputs/{sub}/{name}")
    # Validate the archived formulation harmonization against the upstream
    # hydraulic feature table and original rules.
    base_script=scratch/"outputs/pwf_full_database_model_2026-08-18/run_full_pwf_models.py"
    spec=importlib.util.spec_from_file_location("base_hydraulic",base_script)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    model,_,cat,binary,num=base.build_dataset()
    table_dir=scratch/"outputs/pwf_full_database_model_2026-08-18/tables"
    table_dir.mkdir()
    model[["Model_Row_ID","id_paper","id_DOI","id_sample","Research_Family","PWF_LMH_bar","log10_PWF","Value_Source"]+cat+binary+num].to_csv(table_dir/"model_input.csv",index=False)
    harmonize=script(PREP/"build_formulation_harmonization.py","scripts/harmonize.py")
    subprocess.run([sys.executable,"-B",str(harmonize)],cwd=scratch,check=True)
    # The v11 route-audit checkpoint provides source-derived quality flags.
    v11_file=script(PREP/"build_v11_route_aware.py","outputs/modelA_feature_engineering_v11_route_aware_2026-08-13/build_v11_route_aware.py")
    vspec=importlib.util.spec_from_file_location("v11_route",v11_file)
    v11=importlib.util.module_from_spec(vspec);vspec.loader.exec_module(v11)
    regenerated=v11.add_quality_fields(pd.read_excel(LIT/"模型A_定量特征_v10.xlsx",sheet_name="Model_Features"),
                pd.read_excel(LIT/"模型A_A1_全部44条路线感知复核.xlsx",sheet_name="A1_All44_Route_Audit"))
    saved=pd.read_excel(LIT/"模型A_定量特征_v11_路线感知.xlsx",sheet_name="Model_Features")
    pd.testing.assert_frame_equal(regenerated[saved.columns],saved,check_dtype=False,rtol=1e-10,atol=1e-12)
    print("PASS v11 route-aware features")
    pwp=script(ROOT/"src/historical/training/run_pwf_random_primary_four_models.py","scripts/pwp.py")
    spec=importlib.util.spec_from_file_location("pwp_release",pwp)
    loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    p,cat,num=loader.load_data_and_features()
    def compare_target(frame,target,idcol,ycol):
        ref=read_csv(ROOT/"data/model_inputs"/f"{target}.csv")
        assert frame[idcol].astype(str).str.replace(r"^([0-9]+)\.0$",r"\1",regex=True).tolist()==ref.observation_id.astype(str).tolist()
        for col in ("id_DOI","id_sample"):
            assert frame[col].astype(str).tolist()==ref[col].astype(str).tolist()
        np.testing.assert_allclose(frame[ycol],ref.response_model_scale,rtol=1e-10,atol=1e-12)
        for col in ref.columns[6:]:
            if pd.api.types.is_numeric_dtype(ref[col]):
                np.testing.assert_allclose(frame[col],ref[col],rtol=1e-10,atol=1e-12,equal_nan=True)
            else:
                assert frame[col].fillna("__NA__").astype(str).tolist()==ref[col].fillna("__NA__").astype(str).tolist(), (target,col)
        print(f"PASS {target}: {len(frame)} rows and {len(ref.columns)-6} raw features match")

    compare_target(p,"PWP","Model_Row_ID","log10_PWF")
    # Re-run both strict aqueous screening and secondary-solute expansion.
    rej1=script(PREP/"build_aqueous_rejection_dataset.py","scripts/rejection_strict.py")
    rej2=script(PREP/"expand_aqueous_rejection_multisolute.py","scripts/rejection_expand.py")
    for path in [rej1,rej2]:
        subprocess.run([sys.executable,"-B",str(path)],cwd=scratch,check=True)
    r=read_csv(scratch/"outputs/rejection_multisolute_expansion_2026-08-28/aqueous_rejection_multisolute_159.csv")
    r["x_log10_feed_concentration_mg_L"]=np.where(r.x_feed_concentration_mg_L.gt(0),np.log10(r.x_feed_concentration_mg_L),np.nan)
    compare_target(r,"Rejection","id_row","y_rejection_pct")
    # Re-run repair and initial conductive-state route classification.
    c1=script(PREP/"build_conductivity_repaired_features.py","scripts/cond_repair.py")
    c2=script(PREP/"audit_conductivity_state_route_2026_09_29.py","scripts/cond_state.py")
    for path in [c1,c2]:
        subprocess.run([sys.executable,"-B",str(path)],cwd=scratch,check=True)
    c=pd.read_excel(scratch/"outputs/conductivity_state_route_audit_2026-09-29/电导率44样本_PANI状态路线审计.xlsx",sheet_name="Rows_with_state_features")
    compare_target(c,"Conductivity","id_row","y_log10_conductivity_S_m")


if __name__=="__main__":
    main()
