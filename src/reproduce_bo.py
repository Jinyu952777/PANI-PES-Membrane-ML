#!/usr/bin/env python3
"""Replay the prospective two-target BO selection with its locked models.

--refit rebuilds the nested DOI cross-fit, priors and GPs in the current
environment. Those results are written separately from the historical selection.
"""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/historical/bo"))
sys.path.insert(0, str(ROOT / "src/historical/training"))
import build_round1_batch_bayesian_design as builder
import build_round1_true_bayesian_qehvi as base
import build_round1_nested_doi_cf_qehvi as nested
import run_pwf_ann25_fixed_test_trial as pwp_training
import run_rejection_ann25_fixed_test as rejection_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs/bo")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    evidence = ROOT / "results/bo"
    models = ROOT / "models/bo"
    tables = {}
    features = {}
    for task in ("PWP", "Rejection"):
        df = pd.read_csv(ROOT/"data/model_inputs"/f"{task}.csv",float_precision="round_trip")
        config = json.loads((ROOT/"data/model_inputs"/f"{task}_features.json").read_text())
        features[task] = config["categorical_features"] + config["numeric_features"]
        tables[task] = df
    builder.INPUT_TEMPLATE = ROOT / "data/bo/candidate_template.json"
    design, px, rx, _ = builder.make_candidates(features["PWP"], features["Rejection"], [])
    archived = pd.read_csv(evidence/"FROZEN_all_3024_candidate_posteriors.csv.gz")
    assert design.Candidate_ID.tolist() == archived.Candidate_ID.tolist()
    assert np.array_equal(design.iloc[:,1:].to_numpy(), archived[design.columns[1:]].to_numpy())
    result = {}
    for task, candidate, clip in [("PWP", px, None), ("Rejection", rx, (0.,100.))]:
        df = tables[task]
        X, y = df[features[task]], df.response_model_scale.to_numpy(float)
        center, scale = y.mean(), y.std(ddof=1)
        if args.refit:
            config = json.loads((ROOT/"data/model_inputs"/f"{task}_features.json").read_text())
            if task == "PWP":
                factory = lambda d,w,s: pwp_training.ann_pipeline(config["categorical_features"], config["numeric_features"],d,w,s)
            else:
                factory = rejection_training.ann_pipeline
            cf, cf_table, outer_weights, audit = nested.nested_doi_crossfit(task, df, X, y, factory, clip)
            prior, bundle, weights = nested.fit_full_prior(task, df, X, y, candidate, factory, clip)
            prep = bundle["members"][0]["pipeline"]["prep"]
            xtrain, xcand, representation = base.build_representation(prep, X, candidate, task)
            resid = (y - cf)/scale
            gp, gp_meta = base.fit_residual_gp(xtrain, resid)
            for frame, suffix in [(cf_table,"crossfit"),(outer_weights,"outer_weights"),(audit,"DOI_audit"),(weights,"full_weights")]:
                frame.to_csv(args.out/f"{task}_{suffix}.csv",index=False)
        else:
            bundle = joblib.load(models/f"{task}_full_25ANN_prior_frozen.joblib")
            payload = joblib.load(models/f"{task}_nested_CF_residual_GP_frozen.joblib")
            np.testing.assert_allclose([center,scale],[payload["target_center"],payload["target_scale"]],rtol=1e-12)
            prior = base.weighted_prior(bundle,candidate,clip)
            prep = bundle["members"][0]["pipeline"]["prep"]
            rep = payload["representation"]
            def transform(frame):
                latent = rep["svd"].transform(prep.transform(frame))
                return rep["scaler"].transform(np.column_stack([latent,base.physical_features(frame,task)]))
            xtrain = payload["x_train"]
            np.testing.assert_allclose(transform(X),xtrain,rtol=1e-8,atol=1e-8)
            xcand = transform(candidate)
            resid = payload["nested_crossfitted_residual_standardized"]
            cf = pd.read_csv(evidence/f"{task}_nested_DOI_crossfitted_residuals.csv")
            np.testing.assert_allclose((y-cf.Cross_fitted_prediction)/scale,resid,rtol=1e-10,atol=1e-10)
            assert (cf.Outer_fold.groupby(cf.id_DOI).nunique()==1).all()
            gp = payload["gp"]
        delta, sd = gp.predict(xcand,return_std=True)
        result[task] = (gp,xtrain,resid,xcand,(prior-center)/scale,center,scale,prior,delta,sd)
        suffix = "log10_PWP" if task=="PWP" else "rejection_pct"
        if not args.refit:
            np.testing.assert_allclose(prior,archived[f"ANN_prior_mean_{suffix}"],atol=2e-8,rtol=2e-8)
            corrected = prior+scale*delta
            if task=="Rejection":
                corrected = np.clip(corrected,0,100)
            np.testing.assert_allclose(corrected,archived[f"Posterior_mean_{suffix}"],atol=2e-7,rtol=2e-8)
    p,r = result["PWP"],result["Rejection"]
    paired = tables["PWP"][["id_DOI","id_sample","response_model_scale"]].merge(
        tables["Rejection"].loc[tables["Rejection"].solute_name.eq("MgSO4"),["id_DOI","id_sample","response_model_scale"]],
        on=["id_DOI","id_sample"],suffixes=("_p","_r")).drop_duplicates(["id_DOI","id_sample"])
    observed = np.column_stack([(paired.response_model_scale_p-p[5])/p[6],(paired.response_model_scale_r-r[5])/r[6]])
    archived_pairs = pd.read_csv(evidence/"observed_paired_Pareto_baseline.csv")
    np.testing.assert_allclose(observed,archived_pairs[["PWP_z","Rejection_z"]],rtol=1e-10,atol=1e-10)
    span = np.ptp(observed,axis=0)
    ref = tuple(np.min(observed,axis=0)-0.10*np.where(span>0,span,1.0))
    selected,trace,acq = nested.greedy_batch_qehvi(design,p[0],r[0],p[1],r[1],p[2],r[2],p[3],r[3],p[4],r[4],observed,ref,base)
    frozen_trace = pd.read_csv(evidence/"FROZEN_greedy_qEHVI_selection_trajectory.csv")
    same = trace.Candidate_ID.tolist()==frozen_trace.Candidate_ID.tolist()
    if not args.refit:
        assert same, (trace.Candidate_ID.tolist(),frozen_trace.Candidate_ID.tolist())
        np.testing.assert_allclose(acq,archived.Initial_single_point_MC_EHVI,rtol=1e-7,atol=1e-8)
        num = trace.select_dtypes(include="number").columns
        np.testing.assert_allclose(trace[num],frozen_trace[num],rtol=1e-7,atol=1e-8,equal_nan=True)
    trace.to_csv(args.out/"selection.csv",index=False)
    design.iloc[selected].to_csv(args.out/"selected_formulations.csv",index=False)
    print(json.dumps({"candidates":len(design),"selected":len(selected),"matches_historical_selection":same,"refit":args.refit,"reference_point":ref},indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
