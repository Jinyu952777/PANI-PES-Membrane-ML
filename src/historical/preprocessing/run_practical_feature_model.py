from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/pwf_formulation_harmonization_2026-08-28"
GAO_SCRIPT = ROOT / "outputs/pwf_gao_adapted_2026-08-28/run_gao_adapted_benchmark.py"
HARMONIZED = OUT / "PWF_124_formulation_harmonized.csv"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main():
    gao = load_module(GAO_SCRIPT, "gao_practical_model")
    model, base, cat, binary, numeric, _ = gao.get_dataset()
    amounts = pd.read_csv(HARMONIZED)
    amount_cols = [
        "Model_Row_ID", "amount_basis", "base_amount_value", "conductive_amount_value",
        "amount_canonical_total_polymer_wt_pct",
        "amount_canonical_conductive_total_dope_wt_pct",
        "amount_canonical_conductive_polymer_fraction_pct",
    ]
    model = model.merge(amounts[amount_cols], on="Model_Row_ID", how="left", validate="one_to_one")
    assert len(model) == 124 and model["amount_basis"].notna().all()

    old_sets = gao.build_feature_sets(base, model, cat, binary, numeric)
    process = [c for c in gao.GAO_ADAPTED_BINARY + gao.GAO_ADAPTED_NUMERIC if c in model.columns]
    # Replace the old three composition columns with the explicit value+basis+canonical triplet.
    old_composition = {
        "x_total_polymer_wt_pct", "x_conductive_total_dope_wt_pct",
        "x_conductive_polymer_fraction_pct",
    }
    process = [c for c in process if c not in old_composition]
    triplet_num = [
        "base_amount_value", "conductive_amount_value",
        "amount_canonical_total_polymer_wt_pct",
        "amount_canonical_conductive_total_dope_wt_pct",
        "amount_canonical_conductive_polymer_fraction_pct",
    ]
    feature_sets = {
        "Gao_adapted": old_sets["Gao_adapted"],
        "Practical_triplet": {
            "cat": gao.CONTEXT + ["amount_basis"],
            "num": process + triplet_num,
        },
        "Historical_54": old_sets["Historical_54"],
    }
    logo, predictions = gao.family_logo(model, feature_sets)
    random_raw, random_summary = gao.random_interpolation(model, feature_sets, repeats=10)
    logo.to_csv(OUT / "practical_family_logo_metrics.csv", index=False)
    predictions.to_csv(OUT / "practical_family_logo_predictions.csv", index=False)
    random_raw.to_csv(OUT / "practical_random_repeat_metrics.csv", index=False)
    random_summary.to_csv(OUT / "practical_random_summary.csv", index=False)
    print("LOFO")
    print(logo[logo.Model.ne("MedianBaseline")][["Feature_Block", "Model", "Log_R2", "Log_MAE", "Typical_Error_x", "Raw_R2"]].to_string(index=False))
    print("\nRANDOM")
    print(random_summary[random_summary.Model.ne("MedianBaseline")][["Feature_Block", "Model", "Median_Log_R2", "Median_Log_MAE", "Median_Typical_Error_x", "Median_Raw_R2"]].to_string(index=False))


if __name__ == "__main__":
    main()
