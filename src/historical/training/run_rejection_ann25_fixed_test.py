#!/usr/bin/env python3
"""Fixed-Test 25-ANN ensemble and three baselines for multi-solute rejection."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import run_aqueous_rejection_four_models as source


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/rejection_ann25_fixed_test_2026-09-02"
FIG = OUT / "figures"
MODELS = OUT / "models"
SEED = 20260902
DEPTHS = [1, 2, 3, 4, 5]
WIDTHS = [5, 10, 15, 20, 25]
ANN_SEEDS = [SEED, SEED + 1, SEED + 2]
ORDER = ["ANN25_Weighted", "SVR", "XGBoost", "RandomForest"]


def ann_pipeline(depth: int, width: int, seed: int) -> Pipeline:
    return Pipeline([
        ("prep", source.preprocessor()),
        ("model", TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=tuple([width] * depth), activation="relu",
                solver="lbfgs", alpha=0.1, max_iter=4000, random_state=seed,
            ),
            transformer=StandardScaler(),
        )),
    ])


def scores(y: np.ndarray, raw_pred: np.ndarray) -> tuple[dict, np.ndarray]:
    pred = np.clip(np.asarray(raw_pred, float), 0.0, 100.0)
    err = np.abs(y - pred)
    return {
        "R2": r2_score(y, pred),
        "MAE_pct_point": mean_absolute_error(y, pred),
        "RMSE_pct_point": mean_squared_error(y, pred) ** 0.5,
        "rRMSE_percent": 100 * (mean_squared_error(y, pred) ** 0.5) / np.mean(y),
        "Within_10_pct_point": float(np.mean(err <= 10)),
        "Clipped_N": int(np.sum(raw_pred != pred)),
    }, pred


def bootstrap_r2(y: np.ndarray, pred: np.ndarray, draws: int = 4000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if np.var(y[idx]) > 1e-12:
            values.append(r2_score(y[idx], pred[idx]))
    return tuple(np.quantile(values, [0.025, 0.975]))


def locked_split(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
    # Predeclared rule: among five stratified group folds, use the fold with the
    # broadest solute coverage as Test; ties use the lowest fold number.
    strata = pd.qcut(y, 4, labels=False, duplicates="drop")
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = list(outer.split(df, strata, groups))
    coverage = [df.iloc[test].solute_name.nunique() for _, test in candidates]
    chosen = int(np.argmax(coverage))
    dev_idx, test_idx = candidates[chosen]
    if set(groups[dev_idx]) & set(groups[test_idx]):
        raise AssertionError("Same membrane crossed Development and Test")
    return dev_idx, test_idx, chosen, coverage


def plot_figure(plot_data: pd.DataFrame, test_metrics: pd.DataFrame) -> None:
    colors = {
        "ANN25_Weighted": "#D55E00", "SVR": "#0072B2",
        "XGBoost": "#009E73", "RandomForest": "#E69F00",
    }
    labels = {
        "ANN25_Weighted": "25-ANN ensemble", "SVR": "SVR",
        "XGBoost": "XGBoost", "RandomForest": "Random forest",
    }
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.75,
        "xtick.major.width": 0.75, "ytick.major.width": 0.75,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.20, 6.65), sharex=True, sharey=True,
                             constrained_layout=True)
    lookup = test_metrics.set_index("Model")
    for ax, letter, model in zip(axes.flat, "abcd", ORDER):
        group = plot_data.loc[plot_data.Model.eq(model)]
        dev = group.loc[group.Data_role.eq("Development_OOF")]
        test = group.loc[group.Data_role.eq("Fixed_Test")]
        color = colors[model]
        ax.scatter(dev.Actual_rejection_pct, dev.Pred_rejection_pct, s=14,
                   color=color, alpha=0.42, edgecolor="white", linewidth=0.25, zorder=2)
        ax.scatter(test.Actual_rejection_pct, test.Pred_rejection_pct, s=34,
                   color=color, alpha=0.98, edgecolor="#202020", linewidth=0.65, zorder=4)
        ax.plot([0, 100], [0, 100], color="#333333", lw=0.9,
                linestyle=(0, (4, 2.5)), zorder=1)
        row = lookup.loc[model]
        ax.text(-0.11, 1.04, letter, transform=ax.transAxes, fontsize=8.5,
                fontweight="bold", ha="left", va="bottom")
        ax.text(0.02, 1.04, labels[model], transform=ax.transAxes, fontsize=8.5,
                fontweight="bold", ha="left", va="bottom")
        ax.text(0.05, 0.95, f"$R^2$ = {row.R2:.3f}\n$r$RMSE = {row.rRMSE_percent:.1f}%",
                transform=ax.transAxes, fontsize=7.5, ha="left", va="top")
        ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.set_aspect("equal")
        ax.grid(False)
        for side in ("left", "right", "bottom", "top"):
            ax.spines[side].set_visible(True); ax.spines[side].set_linewidth(0.75)
        ax.tick_params(direction="out", top=False, right=False)
    legend = [
        Line2D([0], [0], marker="o", ls="none", markersize=4.6,
               markerfacecolor="#808080", markeredgecolor="white", alpha=0.48,
               label="Training dataset (n = 127)"),
        Line2D([0], [0], marker="o", ls="none", markersize=5.6,
               markerfacecolor="#808080", markeredgecolor="#202020",
               label="Testing dataset (n = 32)"),
    ]
    axes[0, 0].legend(handles=legend, loc="lower right", frameon=False, fontsize=6.5)
    fig.supxlabel("Measured rejection (%)", fontsize=8.5)
    fig.supylabel("Predicted rejection (%)", fontsize=8.5)
    stem = FIG / "Rejection_fixed_test_plus_OOF_four_model_parity_nature"
    for ext, dpi in (("pdf", None), ("svg", None), ("png", 600), ("tiff", 600)):
        fig.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    df = source.load_dataset()
    features = source.CATEGORICAL + source.NUMERIC
    X = df[features]
    y = df.y_rejection_pct.to_numpy(float)
    groups = (df.id_DOI.astype(str) + " | " + df.id_sample.astype(str)).to_numpy()
    dev_idx, test_idx, chosen_fold, coverage = locked_split(df, y, groups)
    dev_groups = groups[dev_idx]
    inner = list(GroupKFold(n_splits=10, shuffle=True, random_state=SEED + 100)
                 .split(np.arange(len(dev_idx)), y[dev_idx], dev_groups))

    split = df[["id_row", "id_DOI", "id_sample", "solute_name", "y_rejection_pct"]].copy()
    split["Split"] = "Development"; split.loc[test_idx, "Split"] = "Fixed_Test"
    split["Development_Fold"] = pd.NA
    for fold, (_, valid) in enumerate(inner, 1):
        split.loc[dev_idx[valid], "Development_Fold"] = fold
    split.to_csv(OUT / "locked_split_assignments.csv", index=False)

    arch_rows, long_rows, arch_oof = [], [], {}
    warning_count = 0
    for depth in DEPTHS:
        for width in WIDTHS:
            name = f"ANN_D{depth}_W{width}"
            pred = np.full(len(dev_idx), np.nan)
            for fold, (train, valid) in enumerate(inner, 1):
                fold_pred = []
                for seed in ANN_SEEDS:
                    model = ann_pipeline(depth, width, seed + fold * 1000)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        model.fit(X.iloc[dev_idx[train]], y[dev_idx[train]])
                    warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                    fold_pred.append(model.predict(X.iloc[dev_idx[valid]]))
                pred[valid] = np.mean(fold_pred, axis=0)
            metric, clipped = scores(y[dev_idx], pred)
            arch_oof[name] = clipped
            arch_rows.append({"Architecture": name, "Depth": depth, "Width": width, **metric})
            for pos, value in enumerate(clipped):
                idx = int(dev_idx[pos])
                long_rows.append({"Architecture": name, "Row_Index": idx,
                                  "Actual_rejection_pct": y[idx], "OOF_Pred_rejection_pct": value})
            print(f"completed {name}", flush=True)
    arch = pd.DataFrame(arch_rows).sort_values("RMSE_pct_point").reset_index(drop=True)
    inverse = 1 / np.square(arch.RMSE_pct_point.to_numpy(float))
    arch["Weight_All25"] = inverse / inverse.sum()
    arch.to_csv(OUT / "ann25_oof_metrics_and_weights.csv", index=False)
    pd.DataFrame(long_rows).to_csv(OUT / "ann25_oof_predictions.csv", index=False)

    members, test_arch = [], {}
    for _, row in arch.iterrows():
        predictions = []
        for seed in ANN_SEEDS:
            model = ann_pipeline(int(row.Depth), int(row.Width), seed)
            model.fit(X.iloc[dev_idx], y[dev_idx])
            predictions.append(model.predict(X.iloc[test_idx]))
            members.append({"architecture": row.Architecture, "seed": seed,
                            "weight": float(row.Weight_All25), "pipeline": model})
        test_arch[row.Architecture] = np.mean(predictions, axis=0)
    matrix = np.column_stack([test_arch[name] for name in arch.Architecture])
    ann_test_raw = matrix @ arch.Weight_All25.to_numpy(float)
    ann_metric, ann_test = scores(y[test_idx], ann_test_raw)
    ann_oof_matrix = np.column_stack([arch_oof[name] for name in arch.Architecture])
    ann_oof = np.clip(ann_oof_matrix @ arch.Weight_All25.to_numpy(float), 0, 100)
    joblib.dump({"target": "y_rejection_pct", "features": features,
                 "architecture_order": arch.Architecture.tolist(),
                 "weights": arch.Weight_All25.tolist(), "members": members},
                MODELS / "Rejection_ANN25_weighted_locked.joblib", compress=3)

    test_predictions = {"ANN25_Weighted": ann_test}
    dev_predictions = {"ANN25_Weighted": ann_oof}
    params = []
    for name in ["SVR", "XGBoost", "RandomForest"]:
        pipeline, grid = source.model_specs()[name]
        search = GridSearchCV(pipeline, grid, scoring="neg_mean_absolute_error", cv=inner,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X.iloc[dev_idx], y[dev_idx])
        test_predictions[name] = np.clip(search.predict(X.iloc[test_idx]), 0, 100)
        oof = np.full(len(dev_idx), np.nan)
        for train, valid in inner:
            model = clone(search.best_estimator_)
            model.fit(X.iloc[dev_idx[train]], y[dev_idx[train]])
            oof[valid] = np.clip(model.predict(X.iloc[dev_idx[valid]]), 0, 100)
        dev_predictions[name] = oof
        joblib.dump(search.best_estimator_, MODELS / f"Rejection_{name}_locked.joblib")
        params.append({"Model": name, "Best_Params": json.dumps(search.best_params_, sort_keys=True),
                       "Development_CV_Neg_MAE": search.best_score_})
        print(f"completed {name}", flush=True)

    metric_rows, plot_rows = [], []
    for name in ORDER:
        metric, pred = scores(y[test_idx], test_predictions[name])
        lo, hi = bootstrap_r2(y[test_idx], pred)
        metric_rows.append({"Model": name, "N_Test": len(test_idx), **metric,
                            "Bootstrap_R2_Low": lo, "Bootstrap_R2_High": hi})
        for role, indices, values in (("Development_OOF", dev_idx, dev_predictions[name]),
                                      ("Fixed_Test", test_idx, pred)):
            for idx, value in zip(indices, values):
                plot_rows.append({"Model": name, "Data_role": role, "Row_Index": int(idx),
                                  "id_row": df.iloc[idx].id_row, "DOI": df.iloc[idx].id_DOI,
                                  "Sample": df.iloc[idx].id_sample, "Solute": df.iloc[idx].solute_name,
                                  "Actual_rejection_pct": y[idx], "Pred_rejection_pct": value})
    metrics = pd.DataFrame(metric_rows).sort_values("R2", ascending=False)
    plot_data = pd.DataFrame(plot_rows)
    metrics.to_csv(OUT / "fixed_test_model_metrics.csv", index=False)
    plot_data.to_csv(OUT / "fixed_test_plus_oof_predictions.csv", index=False)
    pd.DataFrame(params).to_csv(OUT / "baseline_selected_params.csv", index=False)
    plot_figure(plot_data, metrics)

    with pd.ExcelWriter(OUT / "截留率固定Test四模型正式结果.xlsx", engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="四模型比较", index=False)
        plot_data.to_excel(writer, sheet_name="OOF与Test预测", index=False)
        split.to_excel(writer, sheet_name="固定数据划分", index=False)
        arch.to_excel(writer, sheet_name="ANN结构与权重", index=False)
        pd.DataFrame(params).to_excel(writer, sheet_name="基线模型参数", index=False)
    result = {"seed": SEED, "n_total": len(df), "n_development": len(dev_idx),
              "n_test": len(test_idx), "membrane_group_overlap": 0,
              "outer_fold_selected": chosen_fold, "candidate_solute_coverage": coverage,
              "raw_features": len(features), "architectures": 25,
              "ann_members": len(members), "convergence_warnings": warning_count,
              "metrics": metrics.set_index("Model").R2.to_dict()}
    (OUT / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(metrics[["Model", "R2", "MAE_pct_point", "RMSE_pct_point", "rRMSE_percent"]].to_string(index=False))
    print(OUT)


if __name__ == "__main__":
    main()
