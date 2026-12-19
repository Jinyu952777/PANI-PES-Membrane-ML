#!/usr/bin/env python3
"""Four-model conductivity refit on the strict 44-row dataset only."""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "outputs/modelA_conductivity_pilot_2026-08-11/python_packages"))
sys.path.insert(0, str(ROOT / "outputs/pwf_full_database_model_2026-08-18/python_packages"))

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


u = load_module(ROOT / "hybrid model_UF/scripts/build_conductivity_unified_svr_2026_09_29.py", "clean44_base")
OUT = ROOT / "outputs/conductivity_clean44_initial_state_four_models_rmse_2026-09-29"
MODELS = OUT / "models"
SEED = 20260929
DEPTHS = [1, 2, 3, 4, 5]
WIDTHS = [5, 10, 15, 20, 25]
ANN_SEEDS = [SEED, SEED + 1, SEED + 2]
ORDER = ["ANN", "SVR", "XGBoost", "Random forest"]
COLORS = {"ANN": "#D89568", "SVR": "#6799C2", "XGBoost": "#69A997", "Random forest": "#D2AC45"}
DISPLAY = {"ANN": "ANN", "SVR": "SVR", "XGBoost": "XGBoost", "Random forest": "RF"}


def measure(y, pred):
    rmse = float(mean_squared_error(y, pred) ** 0.5)
    span = float(np.ptp(y))
    return {"R2": float(r2_score(y, pred)), "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": rmse, "NRMSE_range_pct": 100 * rmse / span,
            "Slope": float(np.polyfit(y, pred, 1)[0])}


def ann_pipe(cat, num, depth, width, seed):
    return Pipeline([
        ("prep", u.svr_spec(cat, num)[0].named_steps["prep"]),
        ("model", TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=tuple([width] * depth), activation="relu",
                                   solver="lbfgs", alpha=0.1, max_iter=4000,
                                   random_state=seed),
            transformer=StandardScaler())),
    ])


def fit_ann(X, y, dev, test, folds, cat, num):
    arch_rows, oof_cols, test_cols, bundles = [], [], [], []
    for depth in DEPTHS:
        for width in WIDTHS:
            oof = np.full(len(dev), np.nan)
            for fold_no, (tr, va) in enumerate(folds, 1):
                vals = []
                for seed in ANN_SEEDS:
                    model = ann_pipe(cat, num, depth, width, seed + fold_no * 1000)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        model.fit(X.iloc[dev[tr]], y[dev[tr]])
                    vals.append(model.predict(X.iloc[dev[va]]))
                oof[va] = np.mean(vals, axis=0)
            final_models, vals = [], []
            for seed in ANN_SEEDS:
                model = ann_pipe(cat, num, depth, width, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(X.iloc[dev], y[dev])
                final_models.append(model)
                vals.append(model.predict(X.iloc[test]))
            rmse = float(mean_squared_error(y[dev], oof) ** 0.5)
            arch_rows.append({"Depth": depth, "Width": width, "OOF_RMSE": rmse})
            oof_cols.append(oof); test_cols.append(np.mean(vals, axis=0)); bundles.append(final_models)
        print(f"ANN depth {depth}/5 complete", flush=True)
    arch = pd.DataFrame(arch_rows)
    inv = 1 / np.square(arch.OOF_RMSE.to_numpy())
    arch["Weight"] = inv / inv.sum()
    w = arch.Weight.to_numpy()
    return np.column_stack(oof_cols) @ w, np.column_stack(test_cols) @ w, arch, bundles


def plot(predictions, metrics):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none"})
    lookup = metrics[metrics.Evaluation.eq("Fixed test")].set_index("Model")
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.35), sharex=True, sharey=True)
    for ax, model, letter in zip(axes, ORDER, "ijkl"):
        frame = predictions[predictions.Model.eq(model)]
        dev = frame[frame.Evaluation.eq("Development OOF")]
        test = frame[frame.Evaluation.eq("Fixed test")]
        c = COLORS[model]; m = lookup.loc[model]
        ax.scatter(dev.Measured, dev.Predicted, s=13, color=c, alpha=.34, edgecolors="none")
        ax.scatter(test.Measured, test.Predicted, s=36, color=c, alpha=.98,
                   edgecolors="#303030", linewidths=.75, zorder=4)
        ax.plot([-5, 3], [-5, 3], color="#343434", lw=.9, ls=(0, (3.2, 2.2)))
        ax.text(.045, .945, f"$R^2$ = {m.R2:.3f}\nNRMSE$_{{range}}$ = {m.NRMSE_range_pct:.1f}%",
                transform=ax.transAxes, va="top", fontsize=8.8)
        ax.set_title(DISPLAY[model], fontweight="bold", pad=4)
        ax.text(-.12, 1.035, letter, transform=ax.transAxes, fontweight="bold", fontsize=10.5)
        ax.set(xlim=(-5, 3), ylim=(-5, 3), xticks=[-4, -2, 0, 2])
        ax.set_aspect("equal"); ax.grid(False)
        ax.tick_params(direction="out", top=False, right=False, length=3, width=.75)
        for spine in ax.spines.values(): spine.set_visible(True); spine.set_linewidth(.8)
        ax.set_xlabel(r"Measured log$_{10}$($\sigma$ / S m$^{-1}$)")
    axes[0].set_ylabel(r"Predicted log$_{10}$($\sigma$ / S m$^{-1}$)")
    legend = [
        Line2D([0], [0], marker="o", ls="none", markersize=4.5, markerfacecolor="#888888",
               markeredgecolor="none", alpha=.4, label="Development-set OOF prediction"),
        Line2D([0], [0], marker="o", ls="none", markersize=5.5, markerfacecolor="#888888",
               markeredgecolor="#303030", label="Fixed-Test prediction"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, -.005),
               ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.068, right=.995, top=.90, bottom=.25, wspace=.25)
    stem = OUT / "Conductivity_clean44_four_models_fixed_Test_R2"
    for ext, dpi in (("png", 600), ("tiff", 600), ("pdf", None), ("svg", None)):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(exist_ok=True)
    data = u.add_grade_descriptor(pd.read_excel(u.AUDIT, sheet_name="Rows_with_state_features"))
    split = pd.read_csv(u.SPLIT)
    assert len(data) == 44 and split.id_row.tolist() == data.id_row.tolist()
    original = [c for c in data.columns if c.startswith("f_") and c not in {
        "f_initial_conductive_state", "f_conductive_state_route", "f_pani_starting_grade"}]
    features = [c for c in original if c != "f_casting_gap_um"] + [
        "f_initial_conductive_state"]
    assert len(features) == 14 and "f_casting_gap_um" not in features
    assert "f_pani_starting_grade" not in features
    cat = [c for c in features if not pd.api.types.is_numeric_dtype(data[c])]
    num = [c for c in features if pd.api.types.is_numeric_dtype(data[c])]
    X = data[features]
    y = data.y_log10_conductivity_S_m.to_numpy(float)
    dev = np.flatnonzero(split.Split.eq("Development").to_numpy())
    test = np.flatnonzero(split.Split.eq("Fixed_Test").to_numpy())
    fold_id = split.loc[dev, "Development_Fold"].astype(int).to_numpy()
    folds = [(np.flatnonzero(fold_id != f), np.flatnonzero(fold_id == f))
             for f in sorted(np.unique(fold_id))]

    predictions = {}
    ann_oof, ann_test, arch, bundles = fit_ann(X, y, dev, test, folds, cat, num)
    predictions["ANN"] = (ann_oof, ann_test)
    joblib.dump({"architectures": arch.to_dict("records"), "models": bundles}, MODELS / "ANN25_weighted.joblib")

    prep = u.svr_spec(cat, num)[0].named_steps["prep"]
    specs = {
        "SVR": u.svr_spec(cat, num),
        "Random forest": (Pipeline([("prep", prep), ("model", RandomForestRegressor(
            n_estimators=500, random_state=SEED, n_jobs=1))]),
            {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [1, 2, 3],
             "model__max_features": [0.6, 1.0]}),
        "XGBoost": (Pipeline([("prep", prep), ("model", XGBRegressor(
            objective="reg:squarederror", random_state=SEED, n_jobs=1,
            subsample=.85, colsample_bytree=.85, reg_lambda=5.0))]),
            {"model__n_estimators": [100, 250, 500], "model__max_depth": [1, 2, 3],
             "model__learning_rate": [.03, .1]}),
    }
    params = []
    for name, (pipe, grid) in specs.items():
        search = GridSearchCV(pipe, grid, scoring="neg_root_mean_squared_error", cv=folds,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X.iloc[dev], y[dev])
        oof = np.full(len(dev), np.nan)
        for tr, va in folds:
            fitted = clone(search.best_estimator_).fit(X.iloc[dev[tr]], y[dev[tr]])
            oof[va] = fitted.predict(X.iloc[dev[va]])
        predictions[name] = (oof, search.predict(X.iloc[test]))
        joblib.dump(search.best_estimator_, MODELS / f"{name.replace(' ', '_')}.joblib")
        params.append({"Model": name, "Best_parameters": json.dumps(search.best_params_, sort_keys=True),
                       "Development_CV_RMSE": -float(search.best_score_)})
        print(name, "complete", flush=True)

    metric_rows, long_rows = [], []
    for name, (oof, fixed) in predictions.items():
        for role, idx, vals in [("Development OOF", dev, oof), ("Fixed test", test, fixed)]:
            metric_rows.append({"Model": name, "Evaluation": role, "N": len(idx),
                                "Target_scale": "log10(S/m)", **measure(y[idx], vals)})
            for i, val in zip(idx, vals):
                long_rows.append({"Model": name, "Evaluation": role, "Row_index": int(i),
                                  "DOI": data.iloc[i].id_DOI, "Sample": data.iloc[i].id_sample,
                                  "Measured": y[i], "Predicted": val})
    metrics = pd.DataFrame(metric_rows)
    long = pd.DataFrame(long_rows)
    fixed = metrics[metrics.Evaluation.eq("Fixed test")].sort_values("R2", ascending=False).copy()
    fixed["Fixed_Test_R2_rank"] = np.arange(1, len(fixed) + 1)
    selected = fixed.iloc[0].Model
    assert len(long) == 176 and selected in ORDER

    metrics.to_csv(OUT / "clean44_metrics.csv", index=False)
    long.to_csv(OUT / "clean44_predictions.csv", index=False)
    arch.to_csv(OUT / "ANN25_weights.csv", index=False)
    pd.DataFrame(params).to_csv(OUT / "selected_parameters.csv", index=False)
    with pd.ExcelWriter(OUT / "电导率44条严格数据_四模型统一RMSE结果.xlsx", engine="openpyxl") as writer:
        fixed.to_excel(writer, sheet_name="Fixed_Test_ranking", index=False)
        metrics.to_excel(writer, sheet_name="Metrics", index=False)
        long.to_excel(writer, sheet_name="Predictions", index=False)
        pd.DataFrame(params).to_excel(writer, sheet_name="Parameters", index=False)
        arch.to_excel(writer, sheet_name="ANN25_weights", index=False)
        data[features + ["id_row", "id_DOI", "id_sample", "y_log10_conductivity_S_m"]].to_excel(
            writer, sheet_name="Model_data_44", index=False)
    plot(long, metrics)
    (OUT / "analysis_log.md").write_text(
        "# Clean-44 conductivity refit\n\n"
        "- Strict literature rows: 44; Subtil wet-DC analog excluded.\n"
        "- Locked split: 35 development / 9 fixed Test.\n"
        "- Inputs: 14; casting gap and DOI-specific starting-grade proxy excluded; initial PANI state retained.\n"
        "- Target: log10(S/m). All non-ANN models tuned by development-fold RMSE; ANN architectures weighted by OOF RMSE.\n"
        f"- Selected by maximum fixed-Test R2: {selected}.\n",
        encoding="utf-8")
    print("\nFIXED TEST\n", fixed.to_string(index=False))
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()
