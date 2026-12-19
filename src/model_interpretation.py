#!/usr/bin/env python3
"""Permutation SHAP and fixed-split feature-group ablation."""
import argparse
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from train_models import ROOT, new_output_dir, FINAL_NAMES, frozen_predictions, load_historical, metrics

SEED = 20260906
CONDUCTIVITY_SEED = 20260929


def assert_same_preprocessing(reference, members, x: pd.DataFrame) -> None:
    ref_names = reference.get_feature_names_out().tolist()
    ref_values = reference.transform(x.iloc[:8])
    for member in (members[1], members[len(members) // 2], members[-1]):
        prep = member["pipeline"]["prep"]
        if prep.get_feature_names_out().tolist() != ref_names:
            raise AssertionError("ANN members do not share encoded feature names")
        if not np.allclose(prep.transform(x.iloc[:8]), ref_values, atol=1e-12, rtol=1e-12):
            raise AssertionError("ANN members do not share preprocessing")

MODEL_FILES = {"PWP":"PWP_ANN25_weighted_locked_80_20.joblib",
               "Rejection":"Rejection_ANN25_weighted_locked.joblib",
               "Conductivity":"Conductivity_XGBoost_strict44.joblib"}


def run_shap(task, out, corrected_inputs=None, model_dir=None, recompute=False):
    folder = corrected_inputs or ROOT / "data/model_inputs"
    df = pd.read_csv(folder / f"{task}.csv")
    cfg = json.loads((ROOT/"data/model_inputs"/f"{task}_features.json").read_text())
    features = cfg["categorical_features"]+cfg["numeric_features"]
    x = df[features]
    model = joblib.load(ROOT / "models/literature" / MODEL_FILES[task] if model_dir is None else model_dir / task / "models" / (FINAL_NAMES[task]+".joblib"))
    dev = np.flatnonzero(df.Split.eq("Development"))
    if task=="Conductivity":
        prep = model["prep"]
        predict = lambda a: np.asarray(model["model"].predict(a),float)
    else:
        prep=model["members"][0]["pipeline"]["prep"]
        assert_same_preprocessing(prep,model["members"],x)
        weights=np.array([m["weight"] for m in model["members"]],float)
        weights /= weights.sum()
        assert np.isclose(weights.sum(),1)
        estimators=[m["pipeline"]["model"] for m in model["members"]]
        predict=lambda a: sum(w*np.asarray(m.predict(a),float) for w,m in zip(weights,estimators))
    z=np.asarray(prep.transform(x),float)
    encoded=list(prep.get_feature_names_out())
    archived = None
    if corrected_inputs is None:
        archived = pd.read_csv(ROOT / "results/shap/final_selected_models_SHAP_values.csv")
        archived = archived[archived.Task.eq(task)]
        assert len(archived) == len(x) * len(encoded)
        z0 = archived.pivot(index="Sample_index", columns="Encoded_feature", values="Transformed_feature_value").loc[:, encoded].to_numpy()
        np.testing.assert_allclose(z, z0, rtol=1e-10, atol=1e-10)
    # Check the saved explanations against the actual fitted model before
    # reproducing manuscript feature rankings and point values.
    pred = predict(z)
    historic_error = attribution_difference = None
    if archived is not None:
        historic_phi = archived.pivot(index="Sample_index", columns="Encoded_feature", values="SHAP_value").loc[:, encoded].to_numpy()
        historical_base = pred - historic_phi.sum(axis=1)
        np.testing.assert_allclose(historical_base, historical_base[0], rtol=1e-6, atol=1e-5)
        historic_error = float(np.max(np.abs(historical_base-historical_base[0])))
        if not recompute:
            archived.to_csv(out / f"{task}_SHAP_manuscript.csv", index=False)
            importance = np.abs(historic_phi).mean(axis=0)
            pd.DataFrame({"Encoded_feature": encoded, "Mean_abs_SHAP": importance}).sort_values(
                "Mean_abs_SHAP", ascending=False).to_csv(out / f"{task}_feature_importance.csv", index=False)
            print(json.dumps({"task": task, "source": "verified archived permutation SHAP", "rows": len(df),
                              "encoded_features": len(encoded), "attributions": len(archived),
                              "max_additivity_error": historic_error}, indent=2), flush=True)
            return
    # Fresh permutation estimates may vary with the random state and runtime.
    seed = CONDUCTIVITY_SEED if task == "Conductivity" else SEED
    km=KMeans(n_clusters=12,random_state=seed,n_init=20).fit(z[dev])
    chosen=[]
    for center in km.cluster_centers_:
        order=np.argsort(np.sum((z[dev]-center)**2,axis=1))
        chosen.append(next(int(i) for i in order if int(i) not in chosen))
    background=z[dev][chosen]
    masker=shap.maskers.Independent(background,max_samples=len(background))
    explain=shap.Explainer(predict,masker,algorithm="permutation",feature_names=encoded,seed=seed)
    values=explain(z,max_evals=3*(2*z.shape[1]+1),batch_size=256,silent=True)
    pred=predict(z)
    b=np.asarray(values.base_values).reshape(-1)
    reconstructed=b+np.asarray(values.values).sum(axis=1)
    np.testing.assert_allclose(reconstructed,pred,rtol=1e-6,atol=1e-5)
    if archived is not None:
        attribution_difference = float(np.max(np.abs(historic_phi-values.values)))
    rows=pd.DataFrame({"Task":task,"Sample_index":np.repeat(np.arange(len(z)),len(encoded)),
                       "Encoded_feature":np.tile(encoded,len(z)),
                       "Transformed_feature_value":z.ravel(),"SHAP_value":values.values.ravel()})
    rows.to_csv(out/f"{task}_SHAP_recomputed.csv",index=False)
    print(json.dumps({"task":task,"rows":len(df),"encoded_features":len(encoded),
                      "attributions":len(rows),"max_additivity_error":float(np.max(np.abs(pred-reconstructed))),
                      "max_archived_additivity_error":historic_error,
                      "max_attribution_difference_vs_archived":attribution_difference},indent=2),flush=True)



PWP_GROUPS = {
    "Formulation": [
        "x_material_family", "x_matrix_family", "x_material_source",
        "x_task_family", "x_network_route", "amount_basis",
        "x_oxidant_APS", "x_solvent_NMP", "x_solvent_DMF", "x_solvent_4MP",
        "x_dopant_HCl", "x_dopant_DBSA", "x_additive_PEG",
        "base_amount_value", "conductive_amount_value",
        "amount_canonical_total_polymer_wt_pct",
        "amount_canonical_conductive_total_dope_wt_pct",
        "amount_canonical_conductive_polymer_fraction_pct",
    ],
    "Fabrication": [
        "x_membrane_geometry", "x_support_present", "x_post_doped",
        "x_dedoping_step", "x_coag_water", "x_polymerization_temp_C",
        "x_polymerization_time_h", "x_dope_mix_temp_C", "x_dope_mix_time_h",
        "x_nips_gap_um", "x_air_exposure_s", "x_coag_temp_C", "x_coag_time_h",
        "x_post_treatment_time_h", "x_post_dopant_concentration_M",
    ],
    "Testing_conditions": [],
}

REJECTION_GROUPS = {
    "Formulation": [
        "x_material_family", "x_matrix_family", "x_material_source",
        "x_task_family", "x_network_route", "q_amount_basis_class",
        "x_oxidant_APS", "x_solvent_NMP", "x_solvent_DMF", "x_solvent_4MP",
        "x_dopant_HCl", "x_dopant_DBSA", "x_additive_PEG",
        "x_base_content_raw", "x_conductive_amount_raw", "x_total_polymer_wt_pct",
        "x_conductive_total_dope_wt_pct", "x_conductive_polymer_fraction_pct",
    ],
    "Fabrication": [
        "x_membrane_geometry", "x_support_present", "x_post_doped",
        "x_dedoping_step", "x_coag_water", "x_polymerization_temp_C",
        "x_polymerization_time_h", "x_dope_mix_temp_C", "x_dope_mix_time_h",
        "x_nips_gap_um", "x_air_exposure_s", "x_coag_temp_C", "x_coag_time_h",
        "x_post_treatment_time_h", "x_post_dopant_concentration_M",
    ],
    "Testing_conditions": [
        "solute_name", "solute_family", "solute_charge_class", "solute_log10_MW_Da",
        "x_rejection_pressure_bar", "x_log10_feed_concentration_mg_L",
        "x_feed_pH", "x_test_temperature_C",
    ],
}

CONDUCTIVITY_GROUPS = {
    "Formulation": [
        "f_material_architecture", "f_dopant_chemistry_class",
        "f_conductive_loading_value", "f_conductive_loading_basis",
        "f_total_polymer_wt_pct", "f_conductive_polymer_fraction_pct",
        "f_initial_conductive_state",
    ],
    "Fabrication": [
        "f_geometry_detail", "f_final_doping_condition", "f_polymerization_temp_C",
        "f_polymerization_time_h", "f_post_treatment_time_h",
        "f_heat_treatment_state", "f_coagulation_bath_class",
    ],
    "Testing_conditions": [],
}

GROUPS = {"PWP": PWP_GROUPS, "Rejection": REJECTION_GROUPS, "Conductivity": CONDUCTIVITY_GROUPS}


def fit_subset(template, cats, nums, X, y):
    model = clone(template)
    prep = model.named_steps["prep"]
    prep.set_params(transformers=[("cat", prep.transformers[0][1], cats),
                                  ("num", prep.transformers[1][1], nums)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, y)
    return model


def run_ablation(target, corrected_inputs=None, model_dir=None):
    data, features, cat, num, _, _, _, path, unit, _, _ = load_historical(target)
    if corrected_inputs is not None:
        data = pd.read_csv(corrected_inputs / f"{target}.csv", dtype={"observation_id": str}, float_precision="round_trip")
        path = model_dir / target / "models" / (FINAL_NAMES[target] + ".joblib")
    groups = GROUPS[target]
    listed = [f for names in groups.values() for f in names]
    assert len(listed) == len(set(listed)) and set(listed) == set(features)
    fitted = joblib.load(path)
    train = data.Split.eq("Development")
    validation = data.Split.eq("Fixed_Test")
    y = data.response_model_scale.to_numpy()
    variants = [("Full", [])] + [("Without_" + name, values) for name, values in groups.items() if values]
    rows, predictions = [], []
    for label, removed in variants:
        cats = [name for name in cat if name not in removed]
        nums = [name for name in num if name not in removed]
        names = cats + nums
        X_train = data.loc[train, names]
        X_validation = data.loc[validation, names]
        if target == "Conductivity":
            model = fit_subset(fitted, cats, nums, X_train, y[train])
            pred = model.predict(X_validation)
        else:
            # Keep the original architecture weights and member initializations.
            pred = np.zeros(validation.sum(), dtype=float)
            for member in fitted["members"]:
                model = fit_subset(member["pipeline"], cats, nums, X_train, y[train])
                pred += member["weight"] * model.predict(X_validation)
            pred /= sum(member["weight"] for member in fitted["members"])
            if target == "Rejection":
                pred = np.clip(pred, 0, 100)
        rows.append({"target": target, "variant": label, "scale": unit, **metrics(y[validation], pred)})
        predictions.append(pd.DataFrame({"target": target, "variant": label,
                                         "observation_id": data.loc[validation, "observation_id"],
                                         "observed": y[validation], "predicted": pred}))
    table = pd.DataFrame(rows)
    table["RMSE_change_vs_full_pct"] = 100 * (table.RMSE / table.loc[table.variant.eq("Full"), "RMSE"].iloc[0] - 1)
    return table, pd.concat(predictions, ignore_index=True)


def replay_archived(target):
    """Evaluate the original per-observation ablation predictions."""
    data, _, _, _, _, _, _, _, unit, _, _ = load_historical(target)
    archived = pd.read_csv(ROOT / "results/ablation/fixed_test_predictions_all_variants.csv",
                           float_precision="round_trip")
    archived = archived.loc[archived.Target.eq(target)].copy()
    variants = ["Full"] + ["Without_" + name for name, values in GROUPS[target].items() if values]
    assert set(archived.Model_variant) == set(variants)
    validation = data.index[data.Split.eq("Fixed_Test")].to_numpy()
    rows, predictions = [], []
    for label in variants:
        group = archived.loc[archived.Model_variant.eq(label)].sort_values("Row_index")
        np.testing.assert_array_equal(group.Row_index, validation)
        observed = data.iloc[validation].response_model_scale.to_numpy()
        np.testing.assert_allclose(group.Observed, observed, atol=1e-10, rtol=1e-10)
        pred = group.Predicted.to_numpy()
        ids = data.iloc[validation].observation_id.to_numpy()
        if label == "Full":
            reference = frozen_predictions(target, data)
            ref = reference.loc[reference.algorithm.eq(FINAL_NAMES[target]) & reference.role.eq("Fixed_Test")].set_index("observation_id")
            np.testing.assert_allclose(pred, ref.loc[ids, "predicted"], atol=1e-8, rtol=1e-10)
        rows.append({"target": target, "variant": label, "scale": unit, **metrics(observed, pred)})
        predictions.append(pd.DataFrame({"target": target, "variant": label,
                                         "observation_id": ids, "observed": observed, "predicted": pred}))
    table = pd.DataFrame(rows)
    table["RMSE_change_vs_full_pct"] = 100 * (table.RMSE / table.loc[table.variant.eq("Full"), "RMSE"].iloc[0] - 1)
    return table, pd.concat(predictions, ignore_index=True)





def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("shap", "ablation"))
    parser.add_argument("--target", choices=[*MODEL_FILES, "all"], default="all")
    parser.add_argument("--refit", action="store_true", help="Fit reduced-feature models instead of evaluating the recorded ablation predictions")
    parser.add_argument("--recompute", action="store_true", help="Repeat permutation SHAP rather than validate the manuscript attributions")
    parser.add_argument("--corrected-inputs", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Corrected training output root")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.corrected_inputs is None) != (args.model_dir is None):
        parser.error("Needs both corrected inputs and model directory")
    if args.corrected_inputs is not None and args.method == "ablation" and not args.refit:
        parser.error("Corrected ablation requires --refit")
    args.out = args.out or ROOT / "runs" / args.method
    args.out = new_output_dir(args.out)
    targets = list(MODEL_FILES) if args.target == "all" else [args.target]
    with threadpool_limits(limits=1):
        if args.method == "shap":
            for target in targets:
                run_shap(target, args.out, args.corrected_inputs, args.model_dir, recompute=args.recompute)
        else:
            results = [run_ablation(t, args.corrected_inputs, args.model_dir) if args.refit else replay_archived(t) for t in targets]
            table = pd.concat([r[0] for r in results], ignore_index=True)
            table.to_csv(args.out / "ablation_metrics.csv", index=False)
            pd.concat([r[1] for r in results], ignore_index=True).to_csv(args.out / "ablation_predictions.csv", index=False)
            print(table.to_string(index=False))


if __name__ == "__main__":
    main()
