#!/usr/bin/env python3
"""Reproduce the fixed-validation feature-group ablation in SI Figure S3."""
import argparse
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from train_models import ROOT, FINAL_NAMES, frozen_predictions, load_historical, metrics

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


def run(target):
    data, features, cat, num, _, _, _, path, unit, _, _ = load_historical(target)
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
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ablation")
    parser.add_argument("--refit", action="store_true", help="Refit each reduced-feature model using the original configuration")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        results = [(run if args.refit else replay_archived)(target) for target in GROUPS]
    table = pd.concat([row[0] for row in results], ignore_index=True)
    table.to_csv(args.out / "ablation_metrics.csv", index=False)
    pd.concat([row[1] for row in results], ignore_index=True).to_csv(args.out / "ablation_predictions.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
