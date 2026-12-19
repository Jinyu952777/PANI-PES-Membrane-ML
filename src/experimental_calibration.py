#!/usr/bin/env python3
"""Four-membrane residual calibration and evaluation on the fixed eight membranes."""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from train_models import ROOT, new_output_dir
from bayesian_design import weighted_prior


CAL = ["M04", "M05", "M06", "M10"]  # Original experimental identifiers.
LOWER, UPPER = .60, 1.40
SLOPE_FLOOR = .50
RIDGE = 1.0
FIXED_SOURCE_WEIGHT = .70

def physical(z, target):
    return np.asarray(z) if target == "MgSO4" else 10 ** (np.asarray(z) + 4)

def calibration_candidates(target):
    primary = "g_star" if target == "MgSO4" else "p_star"
    return [
        ("identity", 0, 1.0, None, False),
        ("mean_offset", 1, 1.0, None, False),
        ("weighted_offset", 1, 1.0, None, True),
        ("ridge_affine", 2, None, None, False),
        ("ridge_PANI_residual", 2, 1.0, "p_star", False),
        ("ridge_gap_residual", 2, 1.0, "g_star", False),
        ("fixed_0p70_plus_primary", 2, FIXED_SOURCE_WEIGHT, primary, False),
        ("joint_ridge_primary", 3, None, primary, False),
    ]

def fit_candidate(spec, z, y, sd, design):
    name, param_count, b_fixed, feature, weighted = spec
    record = {"name": name, "parameter_count": param_count, "feature": feature, "anchor": 1.0,
              "ridge": RIDGE, "feature_scale_due_to_retention": 1.0}
    if not param_count:
        return dict(record, intercept=0.0, b=1.0, c=0.0, fit_weights=[1/len(z)]*len(z))
    if weighted:
        v = sd ** 2
        weights = 1 / (v + np.median(v))
        weights /= weights.sum()
    else:
        weights = np.ones(len(z)) / len(z)
    z_mean, y_mean = weights @ z, weights @ y
    x = np.zeros(len(z)) if feature is None else design[feature].to_numpy(float)
    x_mean = weights @ x
    zc, yc, xc = z-z_mean, y-y_mean, x-x_mean
    vz, vx = weights @ zc**2, weights @ xc**2
    cov = float(weights @ (zc*xc))
    if b_fixed is None:
        if feature is None:
            b = ((weights @ (zc*yc)) / vz + RIDGE) / (1 + RIDGE)
        else:
            gram = np.array([[(1+RIDGE)*vz, cov], [cov, (1+RIDGE)*vx]])
            rhs = np.array([weights @ (zc*yc) + RIDGE*vz, weights @ (xc*yc)])
            b, _ = np.linalg.solve(gram, rhs)
        b = float(np.clip(b, LOWER, UPPER))
    else:
        b = b_fixed
    c = 0.0
    if feature is not None:
        c = float((weights @ (xc*(yc-b*zc))) / ((1+RIDGE)*vx))
        amp = abs(c)*math.sqrt(vx)
        projection = c*cov/vz
        ratio = min(1.0, b*math.sqrt(vz)/amp if amp else 1.0,
                    (b-SLOPE_FLOOR)/-projection if projection < 0 else 1.0)
        c *= ratio
        record["feature_scale_due_to_retention"] = ratio
    return dict(record, intercept=float(y_mean-b*z_mean-c*x_mean), b=float(b),
                c=float(c), fit_weights=weights.tolist())

def predict(model, z, design, target):
    y = model["intercept"] + model["b"]*z
    if model["feature"] is not None:
        y = y + model["c"]*design[model["feature"]].to_numpy(float)
    if target == "MgSO4":
        valid = np.isfinite(y) & (y > 0) & (y < 100)
        return np.clip(y, 0, 100), valid
    w = physical(y, target)
    return y, np.isfinite(w) & (w > 0)

def four_fit(target, design, z, measured, sd):
    y = measured if target == "MgSO4" else np.log10(measured*1e-4)
    native_sd = sd if target == "MgSO4" else sd/(measured*math.log(10))
    cfgs, folds = [], []
    for spec in calibration_candidates(target):
        label, count, _, _, _ = spec
        full = fit_candidate(spec, z, y, native_sd, design)
        _, valid_full = predict(full, z, design, target)
        valid_model = bool(valid_full.all())
        preds = []
        for idx in range(len(y)):
            mask = np.arange(len(y)) != idx
            model = fit_candidate(spec, z[mask], y[mask], native_sd[mask], design.iloc[mask])
            _, train_ok = predict(model, z[mask], design.iloc[mask], target)
            pred, ok = predict(model, z[[idx]], design.iloc[[idx]], target)
            valid_model &= bool(ok[0] and train_ok.all())
            preds.append(float(pred[0]))
            folds.append({"target": target, "candidate": label, "left_out": CAL[idx],
                          "fit_ids": "|".join(design.index[mask]), "measured": y[idx], "baseline": z[idx],
                          "prediction": pred[0], "error_pred_minus_measured": pred[0]-y[idx],
                          "passed_range_check": bool(ok[0] and train_ok.all()),
                          "fold_parameters": json.dumps(model, ensure_ascii=False)})
        err = np.array(preds)-y
        squares = err**2
        cfgs.append({"target": target, "candidate": label, "parameter_count": count,
                     "shape_model": label not in ("identity", "mean_offset", "weighted_offset"),
                     "range_valid": valid_model, "mse": float(squares.mean()), "rmse": float(np.sqrt(squares.mean())),
                     "centered_rmse": float(np.sqrt(np.mean((err-err.mean())**2))),
                     "mse_se": float(squares.std(ddof=1)/2), "signed_bias": float(err.mean()),
                     "prediction_sd": float(np.std(preds, ddof=1)),
                     "model": full})
    best_level = min((row for row in cfgs if not row["shape_model"] and row["range_valid"]),
                     key=lambda row: row["mse"])
    for row in cfgs:
        row["eligible"] = row["range_valid"] and (
            not row["shape_model"] or (row["mse"] < best_level["mse"] and
                                        row["centered_rmse"] < best_level["centered_rmse"]))
    best = min((row for row in cfgs if row["eligible"]), key=lambda row: row["mse"])
    threshold = best["mse"] + best["mse_se"]
    for row in cfgs:
        row["inside_one_se"] = row["eligible"] and row["mse"] <= threshold
    picked = min((row for row in cfgs if row["inside_one_se"]), key=lambda row: (row["parameter_count"], row["mse"]))
    for row in cfgs:
        row["selected"] = row is picked
    out = {"selected": picked["model"], "best_level": best_level["model"], "lowest_eligible_loo": best["candidate"],
           "loo_mse_threshold": threshold, "baseline_calibration_mean": float(z.mean())}
    comparison = pd.DataFrame({"target": target, "membrane_id": CAL, "measured_physical": measured,
                               "sd_physical": sd, "measured_native": y, "baseline_native": z,
                               "baseline_physical": physical(z, target), "residual_measured_minus_model": y-z,
                               "selected_in_sample_native": predict(out["selected"], z, design, target)[0]})
    trace = {"native_scale": "percent" if target == "MgSO4" else "log10(S/m)",
             "average_residual_measured_minus_model": float(np.mean(y-z)),
             "baseline_sd": float(np.std(z, ddof=1)), "measured_sd": float(np.std(y, ddof=1)),
             "baseline_range": float(np.ptp(z)), "measured_range": float(np.ptp(y)),
             "baseline_on_measured_slope": float(np.cov(y, z, ddof=1)[0,1] / np.var(y, ddof=1)),
             "baseline_and_observed_pearson_r": float(np.corrcoef(y,z)[0,1]),
             "residual_pearson_r": {key: float(np.corrcoef(y-z,design[key])[0,1])
                                    for key in ("p_star", "s_star", "g_star")},
             "paired_high_minus_low_PANI": [{"comparison": f"{CAL[j]} minus {CAL[i]}",
                                             "baseline_difference": float(z[j]-z[i]),
                                             "measured_difference": float(y[j]-y[i])}
                                            for i,j in [(1,0),(2,3)]]}
    return out, cfgs, folds, comparison.join(design.reset_index(drop=True)), trace


def pwp_comparison(data):
    y = np.log10(data.PWP_experiment_used_in_fit.to_numpy()) - np.log10(data.PWP_original.to_numpy())
    cases = [("A", []), ("B", ["p_star"]), ("C", ["s_star"]), ("D", ["g_star"]),
             ("E", ["p_star", "g_star"]), ("F", ["p_star", "s_star"])]
    results = []
    for label, terms in cases:
        X = np.column_stack([np.ones(len(data)), data[terms].to_numpy()])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        loo = []
        for i in range(len(data)):
            fit = np.arange(len(data)) != i
            fold_beta = np.linalg.lstsq(X[fit], y[fit], rcond=None)[0]
            loo.append(X[i] @ fold_beta)
        results.append({"candidate": label, "terms": "+".join(terms) or "constant", "coefficients": json.dumps(beta.tolist()),
                        "rmse": np.sqrt(np.mean((np.asarray(loo) - y)**2))})
    table = pd.DataFrame(results)
    table["selected"] = table.rmse.eq(table.rmse.min())
    return table


def select_calibration_models(out):
    out.mkdir(parents=True, exist_ok=False)
    full = pd.read_csv(ROOT / "data/experiment/Final_Calibration_Predictions_12.csv", float_precision="round_trip")
    four = full.loc[full.role.eq("calibration")].set_index("membrane_id").loc[CAL]
    assert len(four) == 4
    pwp = pwp_comparison(four)
    pwp.to_csv(out / "pwp_candidate_scores.csv", index=False)
    assert pwp.loc[pwp.selected, "candidate"].tolist() == ["E"]
    source = ROOT / "results/calibration"
    recorded_pwp = pd.read_csv(source / "PWP_candidate_models_A_F.csv")
    assert pwp.candidate.tolist() == recorded_pwp.model.tolist()
    np.testing.assert_allclose(pwp.rmse, recorded_pwp.LOOCV_RMSE_log10, atol=1e-10, rtol=1e-10)
    for computed, recorded in zip(pwp.coefficients, recorded_pwp.full_fit_coefficients):
        np.testing.assert_allclose(json.loads(computed), json.loads(recorded), atol=1e-10, rtol=1e-10)
    lock = json.loads((source / "Selection_Lock.json").read_text())
    archived = pd.read_csv(source / "Four_Point_LOOCV_Folds.csv")
    observations = pd.read_csv(source / "Four_Calibration_Membranes.csv", float_precision="round_trip")
    scores, details = [], []
    for target in ("MgSO4", "Conductivity"):
        record = observations.loc[observations.target.eq(target)].set_index("membrane_id").loc[CAL]
        prefix = "MgSO4_rejection" if target == "MgSO4" else "conductivity"
        baseline = four[prefix + "_original"].to_numpy()
        z = baseline if target == "MgSO4" else np.log10(baseline * 1e-4)
        np.testing.assert_allclose(z, record.baseline_native, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(four[prefix + "_experiment_used_in_fit"], record.measured_physical)
        result, cases, folds, _, _ = four_fit(target, four[["p_star", "s_star", "g_star"]], z,
                                             record.measured_physical.to_numpy(), record.sd_physical.to_numpy())
        selected = result["selected"]
        expected = lock["targets"][target]["selected"]
        assert selected["name"] == expected["name"]
        for key in ("intercept", "b", "c", "fit_weights"):
            np.testing.assert_allclose(selected[key], expected[key], atol=1e-10, rtol=1e-10)
        scores.extend(cases)
        details.extend(folds)
    detail = pd.DataFrame(details)
    checked = detail.merge(archived, on=["target", "candidate", "left_out"], validate="one_to_one", suffixes=("", "_archived"))
    assert len(checked) == len(detail) == len(archived)
    np.testing.assert_allclose(checked.prediction, checked.prediction_archived, atol=1e-10, rtol=1e-10)
    detail.to_csv(out / "loo_predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "candidate_scores.csv", index=False)
    # The six-variable Spearman matrix uses all 12 measured membrane means.
    variables = ["PANI_wt_pct", "PES_wt_pct", "Gap_um", "PWP_measured_mean", "MgSO4_rejection_measured_mean", "conductivity_measured_mean"]
    full[variables].corr(method="spearman").to_csv(out / "spearman_matrix.csv")
    print(pwp.to_string(index=False))
    print(pd.DataFrame(scores).loc[:, ["target", "candidate", "rmse", "selected"]].to_string(index=False))
    print("Verified all 64 recorded rejection and conductivity leave-one-out predictions.")


def evaluate_calibration(out):
    out.mkdir(parents=True, exist_ok=False)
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
    df.to_csv(out/"verified_predictions_12.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"verified_metrics_8.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("PASS all 36 original predictions, 36 calibrated predictions and 48 metric entries")




def corrected_sensitivity(out, bo_models, training_models):
    """Evaluate source-corrected predictors using the original calibration forms and membrane split."""
    out.mkdir(parents=True, exist_ok=False)
    df = pd.read_csv(ROOT / "data/experiment/Final_Calibration_Predictions_12.csv", float_precision="round_trip")
    cal = df.role.eq("calibration").to_numpy()
    evaluation = df.role.eq("evaluation").to_numpy()
    assert cal.sum() == 4 and evaluation.sum() == 8
    design = df[["p_star", "s_star", "g_star"]]
    details = df[["membrane_id", "role", "PANI_wt_pct", "PES_wt_pct", "Gap_um"]].copy()
    rows, coefficients = [], []
    for task, prefix in [("PWP", "PWP_ANN_input__"), ("MgSO4_rejection", "MgSO4_ANN_input__"),
                         ("conductivity", "conductivity_XGB_input__")]:
        inputs = df[[c for c in df if c.startswith(prefix)]].copy()
        inputs.columns = [c.removeprefix(prefix) for c in inputs]
        if task == "conductivity":
            model = joblib.load(training_models / "Conductivity/models/XGBoost.joblib")
            native = model.predict(inputs[list(model.feature_names_in_)])
            baseline = 10 ** (native + 4)
        else:
            model_task = "PWP" if task == "PWP" else "Rejection"
            model = joblib.load(bo_models / f"{model_task}_prior.joblib")
            native = weighted_prior(model, inputs, (0, 100) if task != "PWP" else None)
            baseline = 10 ** native if task == "PWP" else native
        observed_fit = df.loc[cal, task + "_experiment_used_in_fit"].to_numpy()
        sd = df.loc[cal, task + "_measured_SD"].to_numpy()
        if task == "PWP":
            X = np.column_stack([np.ones(len(df)), design.p_star, design.g_star])
            beta = np.linalg.lstsq(X[cal], np.log10(observed_fit) - native[cal], rcond=None)[0]
            final = baseline * 10 ** (X @ beta)
            coefficients.append({"target": task, "coefficients": beta.tolist()})
        else:
            name = "MgSO4" if task == "MgSO4_rejection" else "Conductivity"
            wanted = "weighted_offset" if name == "MgSO4" else "ridge_PANI_residual"
            spec = next(s for s in calibration_candidates(name) if s[0] == wanted)
            y_fit = observed_fit if name == "MgSO4" else np.log10(observed_fit * 1e-4)
            sd_native = sd if name == "MgSO4" else sd / (observed_fit * np.log(10))
            model = fit_candidate(spec, native[cal], y_fit, sd_native, design.loc[cal])
            corrected, valid = predict(model, native, design, name)
            assert np.all(valid)
            final = physical(corrected, name)
            coefficients.append({"target": task, "coefficients": model})
        measured = df[task + "_measured_mean"].to_numpy()
        details[task + "_measured"] = measured
        details[task + "_baseline"] = baseline
        details[task + "_calibrated"] = final
        for label, values in [("baseline", baseline), ("calibrated", final)]:
            y, pred = measured[evaluation], values[evaluation]
            error = pred - y
            rmse = np.sqrt(np.mean(error ** 2))
            rows.append({"target": task, "comparison": label, "R2": 1 - np.mean(error ** 2) / np.var(y),
                         "RMSE": rmse, "NRMSE_range_pct": 100 * rmse / np.ptp(y),
                         "Slope": np.polyfit(y, pred, 1)[0], "Pearson_r": pearsonr(y, pred).statistic,
                         "Spearman_rho": spearmanr(y, pred).statistic})
    details.to_csv(out / "predictions_12.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "metrics_8.csv", index=False)
    (out / "coefficients.json").write_text(json.dumps(coefficients, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/calibration")
    parser.add_argument("--corrected-bo", type=Path)
    parser.add_argument("--corrected-training", type=Path)
    args = parser.parse_args()
    if (args.corrected_bo is None) != (args.corrected_training is None):
        parser.error("Corrected sensitivity needs both corrected BO and training models")
    args.out = new_output_dir(args.out)
    if args.corrected_bo is not None:
        corrected_sensitivity(args.out / "corrected_sensitivity", args.corrected_bo, args.corrected_training)
        return
    select_calibration_models(args.out / "selection")
    evaluate_calibration(args.out / "evaluation")


if __name__ == "__main__":
    main()
