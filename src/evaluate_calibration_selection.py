#!/usr/bin/env python3
"""Reproduce the four-membrane residual-model comparison in SI Methods 4.4."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/calibration_selection")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    full = pd.read_csv(ROOT / "data/experiment/Final_Calibration_Predictions_12.csv", float_precision="round_trip")
    four = full.loc[full.role.eq("calibration")].set_index("membrane_id").loc[CAL]
    assert len(four) == 4
    pwp = pwp_comparison(four)
    pwp.to_csv(args.out / "pwp_candidate_scores.csv", index=False)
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
    detail.to_csv(args.out / "loo_predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(args.out / "candidate_scores.csv", index=False)
    # The six-variable Spearman matrix uses all 12 measured membrane means.
    variables = ["PANI_wt_pct", "PES_wt_pct", "Gap_um", "PWP_measured_mean", "MgSO4_rejection_measured_mean", "conductivity_measured_mean"]
    full[variables].corr(method="spearman").to_csv(args.out / "spearman_matrix.csv")
    print(pwp.to_string(index=False))
    print(pd.DataFrame(scores).loc[:, ["target", "candidate", "rmse", "selected"]].to_string(index=False))
    print("Verified all 64 recorded rejection and conductivity leave-one-out predictions.")


if __name__ == "__main__":
    main()
