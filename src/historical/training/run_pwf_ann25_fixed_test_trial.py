from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "hybrid model_UF/scripts/run_pwf_random_primary_four_models.py"
OUT = Path(os.environ.get(
    "PWF_ANN25_OUT",
    ROOT / "outputs/pwf_ann25_fixed_test_trial_2026-09-01",
))
FIG = OUT / "figures"
MODELS = OUT / "models"
SEED = 20260901
TEST_N = int(os.environ.get("PWF_ANN25_TEST_N", "14"))
CV_FOLDS = int(os.environ.get("PWF_ANN25_CV_FOLDS", "11"))
DEPTHS = [1, 2, 3, 4, 5]
WIDTHS = [5, 10, 15, 20, 25]
ANN_SEEDS = [SEED, SEED + 1, SEED + 2]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def preprocessor(cat: list[str], num: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), num),
    ], verbose_feature_names_out=False)


def ann_pipeline(cat, num, depth, width, seed):
    return Pipeline([
        ("prep", preprocessor(cat, num)),
        ("model", MLPRegressor(
            hidden_layer_sizes=tuple([width] * depth),
            activation="relu", solver="lbfgs", alpha=0.1,
            max_iter=4000, random_state=seed,
        )),
    ])


def metrics(y_true, pred):
    yt = np.power(10.0, y_true)
    yp = np.power(10.0, pred)
    return {
        "Log_R2": r2_score(y_true, pred),
        "Log_MAE": mean_absolute_error(y_true, pred),
        "Log_RMSE": mean_squared_error(y_true, pred) ** 0.5,
        "Typical_Error_x": 10 ** mean_absolute_error(y_true, pred),
        "Raw_R2": r2_score(yt, yp),
        "Raw_MAE_LMH_bar": mean_absolute_error(yt, yp),
        "Raw_RMSE_LMH_bar": mean_squared_error(yt, yp) ** 0.5,
    }


def bootstrap_r2(y, p, seed=SEED, draws=4000):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if np.var(y[idx]) > 1e-12:
            vals.append(r2_score(y[idx], p[idx]))
    return np.quantile(vals, [0.025, 0.975]) if vals else [np.nan, np.nan]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    source = load_module(SOURCE, "pwf_source_ann25")
    df, cat, num = source.load_data_and_features()
    features = cat + num
    X = df[features].copy()
    y = df["log10_PWF"].to_numpy(float)
    if len(df) != 124 or len(features) != 33 or np.isnan(y).any():
        raise AssertionError("PWF data contract failed")

    # Lock one representative test set before any model fitting.
    strata = pd.qcut(y, q=4, labels=False, duplicates="drop")
    dev_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=TEST_N, random_state=SEED, stratify=strata,
    )
    if len(dev_idx) != len(df) - TEST_N or len(test_idx) != TEST_N or set(dev_idx) & set(test_idx):
        raise AssertionError("split contract failed")
    cv = list(KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED + 100).split(dev_idx))
    if sorted(np.concatenate([v for _, v in cv]).tolist()) != list(range(len(dev_idx))):
        raise AssertionError("validation coverage failed")

    split = df[["Model_Row_ID", "id_DOI", "id_sample", "Research_Family", "log10_PWF"]].copy()
    split["Split"] = "Development"
    split.loc[test_idx, "Split"] = "Fixed_Test"
    split["Development_Fold"] = pd.NA
    for fold, (_, val_pos) in enumerate(cv, 1):
        split.loc[dev_idx[val_pos], "Development_Fold"] = fold
    split.to_csv(OUT / "locked_split_assignments.csv", index=False)

    arch_rows, oof_rows = [], []
    arch_oof = {}
    conv_warning_count = 0
    for depth in DEPTHS:
        for width in WIDTHS:
            name = f"ANN_D{depth}_W{width}"
            pred = np.full(len(dev_idx), np.nan)
            for fold, (tr_pos, va_pos) in enumerate(cv, 1):
                fold_preds = []
                for ann_seed in ANN_SEEDS:
                    pipe = ann_pipeline(cat, num, depth, width, ann_seed + fold * 1000)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        pipe.fit(X.iloc[dev_idx[tr_pos]], y[dev_idx[tr_pos]])
                    conv_warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                    fold_preds.append(pipe.predict(X.iloc[dev_idx[va_pos]]))
                pred[va_pos] = np.mean(fold_preds, axis=0)
            if np.isnan(pred).any():
                raise AssertionError(f"incomplete OOF prediction: {name}")
            arch_oof[name] = pred
            m = metrics(y[dev_idx], pred)
            arch_rows.append({"Architecture": name, "Depth": depth, "Width": width, **m})
            for pos, p in enumerate(pred):
                ridx = dev_idx[pos]
                oof_rows.append({
                    "Architecture": name, "Row_Index": int(ridx),
                    "Model_Row_ID": df.iloc[ridx]["Model_Row_ID"],
                    "Actual_log10_PWF": y[ridx], "OOF_Pred_log10_PWF": p,
                })
            print(f"completed {name}", flush=True)

    arch = pd.DataFrame(arch_rows).sort_values("Log_RMSE").reset_index(drop=True)
    inv = 1.0 / np.square(arch["Log_RMSE"].to_numpy())
    arch["Weight_All25"] = inv / inv.sum()
    arch["Weight_Top5"] = 0.0
    top5 = arch.index[:5]
    top_inv = inv[:5]
    arch.loc[top5, "Weight_Top5"] = top_inv / top_inv.sum()
    arch.to_csv(OUT / "ann25_oof_metrics_and_weights.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(OUT / "ann25_oof_predictions.csv", index=False)

    # Refit every architecture on all 110 development samples, averaging three initializations.
    test_arch_preds = {}
    for _, row in arch.iterrows():
        depth, width, name = int(row.Depth), int(row.Width), row.Architecture
        preds = []
        for ann_seed in ANN_SEEDS:
            pipe = ann_pipeline(cat, num, depth, width, ann_seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipe.fit(X.iloc[dev_idx], y[dev_idx])
            conv_warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            preds.append(pipe.predict(X.iloc[test_idx]))
        test_arch_preds[name] = np.mean(preds, axis=0)

    pred_matrix = np.column_stack([test_arch_preds[n] for n in arch.Architecture])
    pred_weighted = pred_matrix @ arch.Weight_All25.to_numpy(float)
    pred_top5 = pred_matrix @ arch.Weight_Top5.to_numpy(float)
    pred_equal = pred_matrix.mean(axis=1)
    best_name = arch.iloc[0].Architecture
    pred_best_ann = test_arch_preds[best_name]

    # Same-test conventional baselines; all tuning occurs within the 110 development samples.
    baseline_specs = {
        "SVR": (Pipeline([("prep", preprocessor(cat, num)), ("model", SVR())]), {
            "model__C": [1.0, 10.0, 30.0], "model__epsilon": [0.05, 0.10],
            "model__gamma": ["scale", 0.03],
        }),
        "RandomForest": (Pipeline([
            ("prep", preprocessor(cat, num)),
            ("model", RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=1)),
        ]), {
            "model__max_features": [0.5, 0.8], "model__min_samples_leaf": [1, 2, 3],
            "model__max_depth": [None, 8],
        }),
        "XGBoost": (Pipeline([
            ("prep", preprocessor(cat, num)),
            ("model", XGBRegressor(objective="reg:squarederror", random_state=SEED,
                                    n_jobs=1, verbosity=0)),
        ]), {
            "model__n_estimators": [150, 300], "model__max_depth": [2, 3],
            "model__learning_rate": [0.03, 0.06], "model__min_child_weight": [3],
            "model__subsample": [0.85], "model__colsample_bytree": [0.85],
            "model__reg_lambda": [8.0],
        }),
    }
    final_preds = {
        "ANN25_Weighted": pred_weighted,
        "ANN5Top_Weighted": pred_top5,
        "ANN25_Equal": pred_equal,
        f"BestSingle_{best_name}": pred_best_ann,
    }
    param_rows = []
    for name, (pipe, grid) in baseline_specs.items():
        search = GridSearchCV(pipe, grid, scoring="neg_root_mean_squared_error", cv=cv,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X.iloc[dev_idx], y[dev_idx])
        final_preds[name] = search.predict(X.iloc[test_idx])
        param_rows.append({"Model": name, "Best_Params": json.dumps(search.best_params_, sort_keys=True),
                           "CV_Neg_RMSE": search.best_score_})
        joblib.dump(search.best_estimator_, MODELS / f"{name}_fixed_test_candidate.joblib")
    dummy = DummyRegressor(strategy="median").fit(X.iloc[dev_idx], y[dev_idx])
    final_preds["MedianBaseline"] = dummy.predict(X.iloc[test_idx])
    pd.DataFrame(param_rows).to_csv(OUT / "baseline_cv_selected_params.csv", index=False)

    metric_rows, pred_rows = [], []
    for name, pred in final_preds.items():
        m = metrics(y[test_idx], pred)
        lo, hi = bootstrap_r2(y[test_idx], pred, seed=SEED + len(metric_rows))
        metric_rows.append({"Model": name, "N_Test": len(test_idx), **m,
                            "Bootstrap_Log_R2_Low": lo, "Bootstrap_Log_R2_High": hi})
        for ridx, p in zip(test_idx, pred):
            pred_rows.append({
                "Model": name, "Row_Index": int(ridx),
                "Model_Row_ID": df.iloc[ridx]["Model_Row_ID"],
                "DOI": df.iloc[ridx]["id_DOI"], "Sample": df.iloc[ridx]["id_sample"],
                "Actual_log10_PWF": y[ridx], "Pred_log10_PWF": p,
                "Actual_PWF_LMH_bar": 10 ** y[ridx], "Pred_PWF_LMH_bar": 10 ** p,
            })
    test_metrics = pd.DataFrame(metric_rows).sort_values("Log_R2", ascending=False).reset_index(drop=True)
    test_predictions = pd.DataFrame(pred_rows)
    test_metrics.to_csv(OUT / "fixed_test_model_metrics.csv", index=False)
    test_predictions.to_csv(OUT / "fixed_test_predictions.csv", index=False)

    # Compact comparison figure.
    order = test_metrics.Model.tolist()
    colors = ["#0072B2" if m == "ANN25_Weighted" else "#999999" for m in order]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    axes[0].barh(order[::-1], test_metrics.Log_R2.to_numpy()[::-1], color=colors[::-1])
    axes[0].axvline(0, color="#333333", lw=0.8)
    axes[0].set_xlabel("Fixed-test R² on log10(PWF)")
    axes[1].barh(order[::-1], test_metrics.Log_RMSE.to_numpy()[::-1], color=colors[::-1])
    axes[1].set_xlabel("Fixed-test RMSE on log10(PWF)")
    fig.tight_layout()
    fig.savefig(FIG / "fixed_test_model_comparison.png", dpi=300)
    fig.savefig(FIG / "fixed_test_model_comparison.pdf")
    plt.close(fig)

    parity_models = ["ANN25_Weighted", "SVR", "XGBoost", "RandomForest"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.2), sharex=True, sharey=True)
    lim_lo, lim_hi = y[test_idx].min() - 0.15, y[test_idx].max() + 0.15
    for ax, name in zip(axes.flat, parity_models):
        pred = final_preds[name]
        mm = test_metrics.set_index("Model").loc[name]
        ax.scatter(y[test_idx], pred, s=25, color="#0072B2", alpha=0.85)
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="#D55E00", lw=1)
        ax.set_title(f"{name}\nR²={mm.Log_R2:.3f}, RMSE={mm.Log_RMSE:.3f}", fontsize=9)
        ax.set_xlim(lim_lo, lim_hi); ax.set_ylim(lim_lo, lim_hi)
        for spine in ax.spines.values(): spine.set_visible(True)
    for ax in axes[-1, :]: ax.set_xlabel("Measured log10(PWF)")
    for ax in axes[:, 0]: ax.set_ylabel("Predicted log10(PWF)")
    fig.tight_layout()
    fig.savefig(FIG / "fixed_test_parity_four_models.png", dpi=300)
    fig.savefig(FIG / "fixed_test_parity_four_models.pdf")
    plt.close(fig)

    with pd.ExcelWriter(OUT / "PWF_ANN25固定测试集_试跑结果.xlsx", engine="openpyxl") as writer:
        test_metrics.to_excel(writer, sheet_name="模型比较", index=False)
        arch.to_excel(writer, sheet_name="25个ANN验证与权重", index=False)
        test_predictions.to_excel(writer, sheet_name="固定Test预测", index=False)
        split.to_excel(writer, sheet_name="固定数据划分", index=False)

    best = test_metrics.iloc[0]
    ann = test_metrics.set_index("Model").loc["ANN25_Weighted"]
    svr = test_metrics.set_index("Model").loc["SVR"]
    report = f"""# PWF 25-ANN固定测试集试跑

## 数据与验证

- 总样本：124；固定Test：{len(test_idx)}；开发集：{len(dev_idx)}。
- 开发集使用{CV_FOLDS}折交叉验证；每条开发集样本恰好作为一次折外验证数据。
- 25个ANN：深度1–5 × 节点数5/10/15/20/25；每折3个初始化取平均。
- Test在所有架构、权重和参数确定前保持封存。

## 固定Test结果

- 25-ANN加权集成：Log R²={ann.Log_R2:.3f}，Log RMSE={ann.Log_RMSE:.3f}，Raw R²={ann.Raw_R2:.3f}。
- 同Test SVR：Log R²={svr.Log_R2:.3f}，Log RMSE={svr.Log_RMSE:.3f}，Raw R²={svr.Raw_R2:.3f}。
- 当前最高：{best.Model}，Log R²={best.Log_R2:.3f}。
- ANN相对SVR的Log R²变化：{ann.Log_R2 - svr.Log_R2:+.3f}；RMSE变化：{ann.Log_RMSE - svr.Log_RMSE:+.3f}（负值更好）。

## 判断规则

只有当ANN集成在同一固定Test上同时提高R²并降低RMSE/MAE，且提升不是由单个极端样本驱动时，才值得进入SHAP和9膜设计。固定Test结果必须与bootstrap区间及开发集折外结果一起解释。
"""
    (OUT / "结果说明.md").write_text(report, encoding="utf-8")

    stamp = {
        "seed": SEED, "n_total": len(df), "n_development": len(dev_idx), "n_test": len(test_idx),
        "target": "log10_PWF", "raw_features": len(features),
        "architectures": 25, "depths": DEPTHS, "widths": WIDTHS,
        "folds": CV_FOLDS, "ann_seeds_per_fit": ANN_SEEDS,
        "convergence_warnings": int(conv_warning_count),
        "best_fixed_test_model": best.Model, "best_fixed_test_log_r2": float(best.Log_R2),
        "ann25_fixed_test_log_r2": float(ann.Log_R2), "svr_fixed_test_log_r2": float(svr.Log_R2),
        "python": sys.version,
    }
    (OUT / "result.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    print(test_metrics[["Model", "Log_R2", "Log_MAE", "Log_RMSE", "Raw_R2"]].to_string(index=False))
    print(f"outputs: {OUT}")


if __name__ == "__main__":
    main()
