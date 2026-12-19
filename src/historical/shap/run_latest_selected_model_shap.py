#!/usr/bin/env python3
"""Publication SHAP beeswarms for the latest selected PWP/rejection/conductivity models."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import textwrap
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "hybrid model_UF/scripts"
OUT = Path(os.environ.get(
    "LATEST_SHAP_OUT",
    ROOT / "outputs/latest_selected_model_shap_2026-09-06",
))
PWF_BASE = Path(os.environ.get(
    "LATEST_SHAP_PWF_BASE",
    ROOT / "outputs/pwf_ann25_fixed_test_trial_2026-09-01",
))
PWF_MODEL_PATH = Path(os.environ.get(
    "LATEST_SHAP_PWF_MODEL",
    PWF_BASE / "models/SVR_fixed_test_candidate.joblib",
))
PWF_KIND = os.environ.get("LATEST_SHAP_PWF_KIND", "pipeline")
PWF_TITLE = os.environ.get("LATEST_SHAP_PWF_TITLE", "PWP — SVR")
REUSE_NON_PWF_TABLE = os.environ.get("LATEST_SHAP_REUSE_NON_PWF_TABLE", "")
SEED = 20260906
TOP_N = 12
CMAP = LinearSegmentedColormap.from_list(
    "paper_blue_teal_pink", ["#2B8CC4", "#70C6B8", "#D77FA8"]
)

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


LABELS = {
    "x_support_present": "Support present", "x_nips_gap_um": "Casting gap",
    "x_oxidant_APS": "APS oxidant", "x_solvent_NMP": "NMP solvent",
    "base_amount_value": "Base-polymer amount", "x_solvent_4MP": "4MP solvent",
    "amount_canonical_total_polymer_wt_pct": "Total polymer content",
    "amount_canonical_conductive_total_dope_wt_pct": "Conductive fraction in dope",
    "amount_canonical_conductive_polymer_fraction_pct": "Conductive/polymer fraction",
    "conductive_amount_value": "Conductive-material amount",
    "x_additive_PEG": "PEG additive", "x_post_treatment_time_h": "Post-treatment time",
    "x_dope_mix_time_h": "Dope mixing time", "x_dedoping_step": "Dedoping step",
    "x_solvent_DMF": "DMF solvent", "x_post_doped": "Post-doped",
    "x_polymerization_time_h": "Polymerization time", "x_air_exposure_s": "Air exposure time",
    "x_polymerization_temp_C": "Polymerization temperature", "x_dopant_HCl": "HCl dopant",
    "x_dopant_DBSA": "DBSA dopant", "x_base_content_raw": "Base-polymer content",
    "x_log10_feed_concentration_mg_L": "Feed concentration",
    "solute_log10_MW_Da": "Solute molecular weight",
    "x_conductive_total_dope_wt_pct": "Conductive fraction in dope",
    "x_conductive_polymer_fraction_pct": "Conductive/polymer fraction",
    "x_total_polymer_wt_pct": "Total polymer content",
    "x_material_source": "Material source", "x_conductive_amount_raw": "Conductive-material amount",
    "x_rejection_pressure_bar": "Test pressure", "x_feed_pH": "Feed pH",
    "x_test_temperature_C": "Test temperature", "solute_charge_class": "Solute charge",
    "solute_family": "Solute family", "solute_name": "Solute",
    "x_network_route": "Network route", "x_matrix_family": "Matrix family",
    "x_material_family": "Conductive material", "x_membrane_geometry": "Membrane geometry",
    "x_task_family": "Membrane task", "amount_basis": "Loading basis",
    "q_amount_basis_class": "Loading basis", "x_coag_temp_C": "Coagulation temperature",
    "x_coag_time_h": "Coagulation time", "x_coag_water": "Water coagulation bath",
    "x_dope_mix_temp_C": "Dope mixing temperature",
    "x_post_dopant_concentration_M": "Post-dopant concentration",
    "f_casting_gap_um": "Casting gap", "f_total_polymer_wt_pct": "Total polymer content",
    "f_polymerization_time_h": "Polymerization time",
    "f_post_treatment_time_h": "Post-treatment time",
    "f_polymerization_temp_C": "Polymerization temperature",
    "f_dopant_chemistry_class": "Dopant", "f_conductive_loading_value": "Conductive loading",
    "f_final_doping_condition": "Final doping",
    "f_conductive_polymer_fraction_pct": "Conductive/polymer fraction",
    "f_conductive_loading_basis": "Loading basis", "f_heat_treatment_state": "Heat treatment",
    "f_material_architecture": "Material architecture", "f_geometry_detail": "Membrane geometry",
    "f_coagulation_bath_class": "Coagulation bath",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def raw_feature_for_encoded(encoded: str, raw_features: list[str]) -> tuple[str, str | None, bool]:
    """Return raw feature, one-hot category, and missing-indicator flag."""
    core = encoded.split("__", 1)[1] if "__" in encoded else encoded
    if core.startswith("missingindicator_"):
        return core.removeprefix("missingindicator_"), None, True
    matches = [raw for raw in raw_features if core == raw or core.startswith(raw + "_")]
    if not matches:
        return core, None, False
    raw = max(matches, key=len)
    category = core[len(raw) + 1:] if core != raw else None
    return raw, category, False


def pretty_names(encoded_names: list[str], raw_features: list[str]) -> list[str]:
    names = []
    for encoded in encoded_names:
        raw, category, missing = raw_feature_for_encoded(encoded, raw_features)
        base = LABELS.get(raw, raw.replace("_", " "))
        if missing:
            names.append(f"{base} missing")
        elif category is not None:
            names.append(f"{base}: {category.replace('_', ' ').lower()}")
        else:
            names.append(base)
    return names


def representative_background(z_dev: np.ndarray, n: int = 12) -> np.ndarray:
    """Choose actual development rows nearest K-means centers; avoid synthetic one-hot centroids."""
    n = min(n, len(z_dev))
    km = KMeans(n_clusters=n, random_state=SEED, n_init=20).fit(z_dev)
    chosen = []
    for center in km.cluster_centers_:
        order = np.argsort(np.sum((z_dev - center) ** 2, axis=1))
        chosen.append(next(int(i) for i in order if int(i) not in chosen))
    return z_dev[np.asarray(chosen)]


def assert_same_preprocessing(reference, members, x: pd.DataFrame) -> None:
    ref_names = reference.get_feature_names_out().tolist()
    ref_values = reference.transform(x.iloc[:8])
    for member in (members[1], members[len(members) // 2], members[-1]):
        prep = member["pipeline"]["prep"]
        if prep.get_feature_names_out().tolist() != ref_names:
            raise AssertionError("ANN members do not share encoded feature names")
        if not np.allclose(prep.transform(x.iloc[:8]), ref_values, atol=1e-12, rtol=1e-12):
            raise AssertionError("ANN members do not share preprocessing")


def explain_task(task: dict) -> tuple[shap.Explanation, pd.DataFrame, dict]:
    df, features, model, dev_idx = task["df"], task["features"], task["model"], task["dev_idx"]
    x = df[features].copy()

    if task["kind"] == "pipeline":
        prep = model["prep"]
        z = np.asarray(prep.transform(x), float)
        predict = lambda a: np.asarray(model["model"].predict(a), float)
    else:
        members = model["members"]
        prep = members[0]["pipeline"]["prep"]
        assert_same_preprocessing(prep, members, x)
        z = np.asarray(prep.transform(x), float)
        # Every architecture has three initializations. Architecture weights are repeated
        # across those three members, so division by three reproduces the locked ensemble.
        member_weights = np.asarray([m["weight"] for m in members], float) / 3.0
        if not np.isclose(member_weights.sum(), 1.0):
            raise AssertionError("ANN ensemble weights do not sum to one")
        predictors = [m["pipeline"]["model"] for m in members]

        def predict(a):
            return sum(w * np.asarray(p.predict(a), float) for w, p in zip(member_weights, predictors))

    encoded = prep.get_feature_names_out().tolist()
    if z.shape[1] != len(encoded):
        raise AssertionError("encoded feature count mismatch")
    background = representative_background(z[np.asarray(dev_idx)], n=12)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(predict, masker, algorithm="permutation", feature_names=encoded)
    # Three forward/reverse permutation rounds reduce order noise without changing the data.
    max_evals = 3 * (2 * z.shape[1] + 1)
    values = explainer(z, max_evals=max_evals, batch_size=256, silent=True)
    values.feature_names = pretty_names(encoded, features)

    predicted = predict(z)
    reconstructed = np.asarray(values.base_values).reshape(-1) + np.asarray(values.values).sum(axis=1)
    max_error = float(np.max(np.abs(predicted - reconstructed)))
    if max_error > 1e-5:
        raise AssertionError(f"SHAP additivity failed for {task['name']}: {max_error}")

    rows = []
    for sample_index in range(len(df)):
        for feature_index, (enc, shown) in enumerate(zip(encoded, values.feature_names)):
            rows.append({
                "Task": task["name"], "Sample_index": sample_index,
                "Encoded_feature": enc, "Display_feature": shown,
                "Transformed_feature_value": z[sample_index, feature_index],
                "SHAP_value": values.values[sample_index, feature_index],
            })
    audit = {
        "Task": task["name"], "Model": task["model_name"], "N_records": len(df),
        "N_development": len(dev_idx), "N_encoded_features": z.shape[1],
        "Background_records": len(background), "Permutation_rounds": 3,
        "Max_abs_additivity_error": max_error,
    }
    return values, pd.DataFrame(rows), audit


def load_tasks() -> list[dict]:
    pwf_source = load_module(SCRIPT_DIR / "run_pwf_random_primary_four_models.py", "latest_pwf_source")
    pwf_df, pwf_cat, pwf_num = pwf_source.load_data_and_features()
    pwf_split = pd.read_csv(PWF_BASE / "locked_split_assignments.csv")
    pwf_model = joblib.load(PWF_MODEL_PATH)

    import run_aqueous_rejection_four_models as rejection_source
    rejection_df = rejection_source.load_dataset()
    rejection_split = pd.read_csv(ROOT / "outputs/rejection_ann25_fixed_test_2026-09-02/locked_split_assignments.csv")
    rejection_model = joblib.load(ROOT / "outputs/rejection_ann25_fixed_test_2026-09-02/models/Rejection_ANN25_weighted_locked.joblib")

    import compare_conductivity_feature_sets as conductivity_source
    conductivity_sets, _ = conductivity_source.load_sets()
    conductivity_df = conductivity_sets["v1_detailed"].copy()
    conductivity_features, _, _ = conductivity_source.feature_lists(conductivity_df)
    conductivity_split = pd.read_csv(ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv")
    conductivity_model = joblib.load(ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/models/Conductivity_SVR_locked.joblib")

    return [
        {
            "name": "PWP",
            "model_name": ("25-ANN weighted ensemble (locked 80/20 fixed-test model)"
                           if PWF_KIND == "ensemble" else "SVR (locked fixed-test model)"),
            "kind": PWF_KIND, "title": PWF_TITLE,
            "df": pwf_df, "features": pwf_cat + pwf_num, "model": pwf_model,
            "dev_idx": np.flatnonzero(pwf_split["Split"].eq("Development").to_numpy()),
            "xlabel": r"SHAP value [log$_{10}$(PWP)]",
        },
        {
            "name": "Rejection", "model_name": "25-ANN weighted ensemble (locked fixed-test model)",
            "kind": "ensemble", "title": "Rejection — 25-ANN ensemble", "df": rejection_df,
            "features": rejection_source.CATEGORICAL + rejection_source.NUMERIC,
            "model": rejection_model,
            "dev_idx": np.flatnonzero(rejection_split["Split"].eq("Development").to_numpy()),
            "xlabel": "SHAP value [percentage points]",
        },
        {
            "name": "Conductivity", "model_name": "SVR (locked fixed-test model)",
            "kind": "pipeline", "title": "Conductivity — SVR",
            "df": conductivity_df, "features": conductivity_features, "model": conductivity_model,
            "dev_idx": np.flatnonzero(conductivity_split["Split"].eq("Development").to_numpy()),
            "xlabel": r"SHAP value [log$_{10}$(S m$^{-1}$)]",
        },
    ]


def make_figure(explanations: list[shap.Explanation], tasks: list[dict]) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.dpi": 600,
    })
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 7.5))
    titles = [task.get("title", task["name"]) for task in tasks]
    for i, (ax, explanation, task, title) in enumerate(zip(axes, explanations, tasks, titles)):
        # The fitted model and the complete SHAP calculation retain missingness
        # indicators.  The main mechanistic figure excludes only their display;
        # the complete version is kept separately for transparency.
        keep = np.asarray([
            not (str(name).strip().lower().endswith(" missing")
                 or ": missing" in str(name).strip().lower())
            for name in explanation.feature_names
        ])
        explanation_for_plot = explanation[:, np.flatnonzero(keep).tolist()]
        shap.plots.beeswarm(
            explanation_for_plot, max_display=TOP_N, color=CMAP, alpha=0.76, s=20,
            color_bar=False, group_remaining_features=False, plot_size=None,
            axis_color="#333333", ax=ax, show=False,
        )
        ax.set_title(title, pad=11)
        ax.set_xlabel(task["xlabel"])
        # Keep the original one-line labels; panel (c) is shifted instead.
        ax.set_yticklabels([t.get_text() for t in ax.get_yticklabels()])
        # Make dense regions readable: retain circular markers, add a very
        # thin white separator, and slightly expand only the visual y-jitter.
        for collection in ax.collections:
            offsets = collection.get_offsets()
            if len(offsets):
                offsets = np.asarray(offsets, float).copy()
                center = np.rint(offsets[:, 1])
                offsets[:, 1] = center + np.clip((offsets[:, 1] - center) * 1.18, -0.46, 0.46)
                collection.set_offsets(offsets)
        ax.text(-0.25, 1.025, chr(97 + i), transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="bottom")
        ax.axvline(0, color="#66737B", lw=0.8, zorder=0)
        ax.grid(axis="y", color="#DCE4E8", linestyle="-", linewidth=0.55, alpha=0.7)
        ax.set_axisbelow(True)
        for side in ("left", "right", "bottom", "top"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#50616A")
            ax.spines[side].set_linewidth(0.75)
        ax.tick_params(direction="out", length=3, width=0.75)
    fig.subplots_adjust(left=0.11, right=0.94, bottom=0.11, top=0.92, wspace=1.14)
    # Move only the third panel slightly right; do not alter its size or styling.
    third = axes[2].get_position()
    axes[2].set_position([third.x0 + 0.012, third.y0, third.width, third.height])
    cax = fig.add_axes([0.958, 0.25, 0.010, 0.50])
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature value", rotation=90, labelpad=8,
                 fontsize=11, fontweight="bold")
    cb.ax.tick_params(length=0, labelsize=10.5, pad=3)
    for ext, dpi in (("pdf", None), ("svg", None), ("png", 600), ("tiff", 600)):
        fig.savefig(OUT / f"latest_selected_models_SHAP_beeswarm.{ext}", dpi=dpi,
                    bbox_inches="tight", facecolor="white")
    # A screen-sized copy avoids the apparent blurring caused when the app
    # downsamples the 10,000-pixel publication PNG for preview.
    fig.savefig(OUT / "latest_selected_models_SHAP_beeswarm_preview.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    explanations, tables, audits = [], [], []
    reused = pd.read_csv(REUSE_NON_PWF_TABLE) if REUSE_NON_PWF_TABLE else None
    reused_audit_path = (Path(REUSE_NON_PWF_TABLE).parent / "SHAP_additivity_and_scope_audit.csv"
                         if REUSE_NON_PWF_TABLE else None)
    reused_audit = pd.read_csv(reused_audit_path) if reused_audit_path and reused_audit_path.exists() else None
    for task in tasks:
        if reused is not None and task["name"] != "PWP":
            subset = reused.loc[reused["Task"].eq(task["name"])].copy()
            first = subset["Sample_index"].min()
            feature_rows = subset.loc[subset["Sample_index"].eq(first)]
            encoded = feature_rows["Encoded_feature"].tolist()
            display = feature_rows["Display_feature"].tolist()
            samples = sorted(subset["Sample_index"].unique())
            values = (subset.pivot(index="Sample_index", columns="Encoded_feature", values="SHAP_value")
                      .loc[samples, encoded].to_numpy(float))
            transformed = (subset.pivot(index="Sample_index", columns="Encoded_feature",
                                        values="Transformed_feature_value")
                           .loc[samples, encoded].to_numpy(float))
            explanations.append(shap.Explanation(values=values, data=transformed,
                                                 feature_names=display))
            tables.append(subset)
            if reused_audit is not None:
                audits.append(reused_audit.loc[reused_audit["Task"].eq(task["name"])].iloc[0].to_dict())
            print(f"Reused audited SHAP values for {task['name']}", flush=True)
            continue
        print(f"Explaining {task['name']} ({task['model_name']})...", flush=True)
        explanation, table, audit = explain_task(task)
        explanations.append(explanation); tables.append(table); audits.append(audit)
        print(json.dumps(audit, ensure_ascii=False), flush=True)
    make_figure(explanations, tasks)
    pd.concat(tables, ignore_index=True).to_csv(OUT / "latest_selected_models_SHAP_values.csv", index=False)
    pd.DataFrame(audits).to_csv(OUT / "SHAP_additivity_and_scope_audit.csv", index=False)
    manifest = {
        "date": "2026-09-08", "one_point_per_database_record": True,
        "models": {t["name"]: t["model_name"] for t in tasks},
        "palette": {"low": "#2B8CC4", "mid": "#70C6B8", "high": "#D77FA8"},
        "interpretation": "SHAP explains model association, not physical causation.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
