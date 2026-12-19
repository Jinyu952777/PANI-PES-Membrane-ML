#!/usr/bin/env python3
"""Reproduce the final three calibration formulas and eight-membrane evaluation."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/historical/bo"))
from build_round1_true_bayesian_qehvi import weighted_prior


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/calibration")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    df=pd.read_csv(ROOT/"data/experiment/Final_Calibration_Predictions_12.csv",float_precision="round_trip")
    measurements=pd.read_csv(ROOT/"data/experiment/experimental_measurements.csv",float_precision="round_trip")
    ref=pd.read_csv(ROOT/"results/calibration/Final_Calibration_Metrics_8.csv",float_precision="round_trip")
    pwp=json.loads((ROOT/"results/calibration/PWP_local_model_formula.json").read_text())["frozen_parameters_exact_as_declared"]
    lock=json.loads((ROOT/"results/calibration/Selection_Lock.json").read_text())
    cal=df.role.eq("calibration")
    test=df.role.eq("evaluation")
    assert df.loc[cal,"membrane_id"].tolist()==lock["calibration_ids"]
    assert cal.sum()==4 and test.sum()==8
    p=(df.PANI_wt_pct-.25)/1.75
    g=(df.Gap_um-50)/150
    np.testing.assert_allclose(p,df.p_star,atol=1e-12)
    np.testing.assert_allclose(g,df.g_star,atol=1e-12)
    rows=[]
    for task,prefix,model_name,clip in [
        ("PWP","PWP_ANN_input__","PWP_full_25ANN_prior_frozen.joblib",None),
        ("MgSO4_rejection","MgSO4_ANN_input__","Rejection_full_25ANN_prior_frozen.joblib",(0,100)),
        ("conductivity","conductivity_XGB_input__","Conductivity_XGBoost_strict44.joblib",None),
    ]:
        x=df[[c for c in df if c.startswith(prefix)]].copy()
        x.columns=[c.removeprefix(prefix) for c in x]
        if task=="conductivity":
            model=joblib.load(ROOT/"models/literature"/model_name)
            baseline=np.asarray(model.predict(x[list(model.feature_names_in_)]),dtype=float)
            y_original=10**(baseline+4)
        else:
            model=joblib.load(ROOT/"models/bo"/model_name)
            baseline=weighted_prior(model,x,clip)
            y_original=10**baseline if task=="PWP" else baseline
        np.testing.assert_allclose(y_original,df[f"{task}_original"],rtol=1e-10,atol=1e-10)
        if task=="PWP":
            correction=pwp["intercept"]+pwp["PANI_coefficient"]*p+pwp["Gap_coefficient"]*g
            y_final=y_original*10**correction
        elif task=="MgSO4_rejection":
            s=lock["targets"]["MgSO4"]["selected"]
            y_final=np.clip(y_original+s["intercept"],0,100)
            r=df.loc[cal,f"{task}_experiment_used_in_fit"].to_numpy()-y_original[cal]
            weights=np.asarray(s["fit_weights"])
            np.testing.assert_allclose(weights@r,s["intercept"],atol=1e-10)
        else:
            s=lock["targets"]["Conductivity"]["selected"]
            correction=s["intercept"]+s["c"]*p
            y_final=y_original*10**correction
            xfit=p[cal].to_numpy()
            r=np.log10(df.loc[cal,f"{task}_experiment_used_in_fit"].to_numpy()/y_original[cal])
            X=np.column_stack([np.ones(4),xfit])
            fit=np.linalg.solve(X.T@X/4+np.diag([0,np.var(xfit)]),X.T@r/4)
            np.testing.assert_allclose(fit,[s["intercept"],s["c"]],atol=1e-10)
        np.testing.assert_allclose(y_final,df[f"{task}_final"],rtol=1e-10,atol=1e-9)
        lab=measurements.loc[measurements.target.eq(task)].set_index("old_membrane_id").loc[df.membrane_id]
        np.testing.assert_allclose(lab.measured_mean,df[f"{task}_measured_mean"])
        np.testing.assert_allclose(lab.measured_SD,df[f"{task}_measured_SD"])
        y=df.loc[test,f"{task}_measured_mean"].to_numpy(float)
        for name,pred in [("literature_original",y_original[test]),("final_calibrated",np.asarray(y_final)[test])]:
            e=pred-y
            rmse=np.sqrt(np.mean(e**2))
            metric={"predictive_r2":1-np.mean(e**2)/np.var(y),"RMSE":rmse,"NRMSE_range_pct":100*rmse/np.ptp(y),
                    "slope_pred_on_measured":np.polyfit(y,pred,1)[0],"MAE":np.mean(abs(e)),
                    "mean_prediction_bias":e.mean(),"Pearson_r":pearsonr(y,pred).statistic,"Spearman_rho":spearmanr(y,pred).statistic}
            old=ref.loc[ref.target.eq(task)&ref.comparison.eq(name)].iloc[0]
            for key,val in metric.items():
                np.testing.assert_allclose(val,old[key],rtol=1e-9,atol=1e-9)
            rows.append({"target":task,"comparison":name,**metric})
        df[f"{task}_verified_original"]=y_original
        df[f"{task}_verified_final"]=y_final
    df.to_csv(args.out/"verified_predictions_12.csv",index=False)
    pd.DataFrame(rows).to_csv(args.out/"verified_metrics_8.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("PASS all 36 original predictions, 36 calibrated predictions and 48 metric entries")


if __name__=="__main__":
    main()
