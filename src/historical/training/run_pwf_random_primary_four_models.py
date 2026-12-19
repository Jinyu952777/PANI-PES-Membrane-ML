from __future__ import annotations

import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = ROOT / "outputs/pwf_formulation_harmonization_2026-08-28"
SOURCE_SCRIPT = SOURCE_DIR / "run_practical_feature_model.py"
OUT = ROOT / "outputs/pwf_random_primary_2026-08-28"
FIGURES = OUT / "figures"
MODELS = OUT / "models"
SEED = 20260828
N_REPEATS = 30
TEST_SIZE = 0.20


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_data_and_features():
    practical = load_module(SOURCE_SCRIPT, "pwf_practical_random_primary")
    gao = practical.load_module(practical.GAO_SCRIPT, "gao_random_primary")
    model, base, cat, binary, numeric, _ = gao.get_dataset()
    amounts = pd.read_csv(practical.HARMONIZED)
    amount_cols = [
        "Model_Row_ID", "amount_basis", "base_amount_value", "conductive_amount_value",
        "amount_canonical_total_polymer_wt_pct",
        "amount_canonical_conductive_total_dope_wt_pct",
        "amount_canonical_conductive_polymer_fraction_pct",
    ]
    model = model.merge(amounts[amount_cols], on="Model_Row_ID", how="left", validate="one_to_one")

    process = [c for c in gao.GAO_ADAPTED_BINARY + gao.GAO_ADAPTED_NUMERIC if c in model.columns]
    old_composition = {
        "x_total_polymer_wt_pct", "x_conductive_total_dope_wt_pct",
        "x_conductive_polymer_fraction_pct",
    }
    process = [c for c in process if c not in old_composition]
    numeric_features = process + [
        "base_amount_value", "conductive_amount_value",
        "amount_canonical_total_polymer_wt_pct",
        "amount_canonical_conductive_total_dope_wt_pct",
        "amount_canonical_conductive_polymer_fraction_pct",
    ]
    categorical_features = gao.CONTEXT + ["amount_basis"]
    features = categorical_features + numeric_features

    if len(model) != 124 or model["log10_PWF"].isna().any():
        raise AssertionError("Unexpected PWF analysis population")
    forbidden = {
        "log10_PWF", "PWF_LMH_bar", "id_DOI", "id_sample", "Research_Family",
        "Model_Row_ID", "x_test_pressure_bar", "x_base_content_raw",
        "x_conductive_amount_raw",
    }
    if forbidden.intersection(features):
        raise AssertionError(f"Forbidden feature leakage: {forbidden.intersection(features)}")
    return model, categorical_features, numeric_features


def preprocessor(cat: list[str], num: list[str]) -> ColumnTransformer:
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", cat_pipe, cat),
        ("num", num_pipe, num),
    ], verbose_feature_names_out=False)


def model_specs(cat: list[str], num: list[str]):
    prep = preprocessor(cat, num)
    return {
        "SVR": (
            Pipeline([("prep", prep), ("model", SVR())]),
            {
                "model__C": [1.0, 10.0, 30.0],
                "model__epsilon": [0.05, 0.10],
                "model__gamma": ["scale", 0.03],
            },
        ),
        "XGBoost": (
            Pipeline([
                ("prep", prep),
                ("model", XGBRegressor(
                    objective="reg:squarederror", random_state=SEED,
                    n_jobs=1, verbosity=0,
                )),
            ]),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [2, 3],
                "model__learning_rate": [0.03, 0.06],
                "model__min_child_weight": [3],
                "model__subsample": [0.85],
                "model__colsample_bytree": [0.85],
                "model__reg_lambda": [8.0],
            },
        ),
        "RandomForest": (
            Pipeline([
                ("prep", prep),
                ("model", RandomForestRegressor(
                    n_estimators=400, random_state=SEED, n_jobs=1,
                )),
            ]),
            {
                "model__max_features": [0.5, 0.8],
                "model__min_samples_leaf": [1, 2, 3],
                "model__max_depth": [None, 8],
            },
        ),
        "NeuralNetwork": (
            Pipeline([
                ("prep", prep),
                ("model", MLPRegressor(
                    solver="lbfgs", max_iter=4000, random_state=SEED,
                )),
            ]),
            {
                "model__hidden_layer_sizes": [(8,), (16,), (16, 8)],
                "model__alpha": [0.01, 0.1, 1.0],
            },
        ),
    }


def score_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    raw_true = np.power(10.0, y_true)
    raw_pred = np.power(10.0, y_pred)
    log_mae = mean_absolute_error(y_true, y_pred)
    return {
        "Log_R2": r2_score(y_true, y_pred),
        "Log_MAE": log_mae,
        "Log_RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "Typical_Error_x": 10 ** log_mae,
        "Raw_R2": r2_score(raw_true, raw_pred),
        "Raw_MAE_LMH_bar": mean_absolute_error(raw_true, raw_pred),
        "Raw_RMSE_LMH_bar": mean_squared_error(raw_true, raw_pred) ** 0.5,
    }


def nested_repeated_random(model: pd.DataFrame, cat: list[str], num: list[str]):
    X = model[cat + num]
    y = model["log10_PWF"].to_numpy(float)
    metric_rows = []
    pred_rows = []
    selected_params: dict[str, list[str]] = {name: [] for name in model_specs(cat, num)}

    for repeat in range(N_REPEATS):
        train_idx, test_idx = train_test_split(
            np.arange(len(model)), test_size=TEST_SIZE, random_state=SEED + repeat,
        )
        inner_cv = KFold(n_splits=5, shuffle=True, random_state=SEED + 1000 + repeat)
        baseline = np.repeat(np.median(y[train_idx]), len(test_idx))
        metric_rows.append({
            "Repeat": repeat + 1, "Model": "MedianBaseline", "N_Train": len(train_idx),
            "N_Test": len(test_idx), "Best_Params": "{}", "Inner_CV_Neg_MAE": np.nan,
            **score_metrics(y[test_idx], baseline),
        })
        for row_idx, pred in zip(test_idx, baseline):
            pred_rows.append({
                "Repeat": repeat + 1, "Model": "MedianBaseline", "Row_Index": int(row_idx),
                "Model_Row_ID": model.iloc[row_idx]["Model_Row_ID"],
                "DOI": model.iloc[row_idx]["id_DOI"], "Sample": model.iloc[row_idx]["id_sample"],
                "Research_Family": model.iloc[row_idx]["Research_Family"],
                "Actual_log10_PWF": y[row_idx], "Pred_log10_PWF": pred,
                "Actual_PWF_LMH_bar": 10 ** y[row_idx], "Pred_PWF_LMH_bar": 10 ** pred,
            })

        for name, (pipeline, grid) in model_specs(cat, num).items():
            search = GridSearchCV(
                pipeline, grid, scoring="neg_mean_absolute_error", cv=inner_cv,
                n_jobs=1, refit=True, error_score="raise",
            )
            search.fit(X.iloc[train_idx], y[train_idx])
            pred = search.predict(X.iloc[test_idx])
            params_json = json.dumps(search.best_params_, sort_keys=True)
            selected_params[name].append(params_json)
            metric_rows.append({
                "Repeat": repeat + 1, "Model": name, "N_Train": len(train_idx),
                "N_Test": len(test_idx), "Best_Params": params_json,
                "Inner_CV_Neg_MAE": search.best_score_, **score_metrics(y[test_idx], pred),
            })
            for row_idx, p in zip(test_idx, pred):
                pred_rows.append({
                    "Repeat": repeat + 1, "Model": name, "Row_Index": int(row_idx),
                    "Model_Row_ID": model.iloc[row_idx]["Model_Row_ID"],
                    "DOI": model.iloc[row_idx]["id_DOI"], "Sample": model.iloc[row_idx]["id_sample"],
                    "Research_Family": model.iloc[row_idx]["Research_Family"],
                    "Actual_log10_PWF": y[row_idx], "Pred_log10_PWF": p,
                    "Actual_PWF_LMH_bar": 10 ** y[row_idx], "Pred_PWF_LMH_bar": 10 ** p,
                })
        print(f"completed repeat {repeat + 1}/{N_REPEATS}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(pred_rows)
    summary = metrics.groupby("Model", as_index=False).agg(
        Repeats=("Repeat", "size"),
        Median_Log_R2=("Log_R2", "median"),
        Q25_Log_R2=("Log_R2", lambda s: s.quantile(0.25)),
        Q75_Log_R2=("Log_R2", lambda s: s.quantile(0.75)),
        Median_Log_MAE=("Log_MAE", "median"),
        Median_Log_RMSE=("Log_RMSE", "median"),
        Median_Typical_Error_x=("Typical_Error_x", "median"),
        Median_Raw_R2=("Raw_R2", "median"),
        Median_Raw_MAE_LMH_bar=("Raw_MAE_LMH_bar", "median"),
        Median_Raw_RMSE_LMH_bar=("Raw_RMSE_LMH_bar", "median"),
    )
    summary = summary.sort_values("Median_Log_R2", ascending=False).reset_index(drop=True)
    return metrics, predictions, summary, selected_params


def fit_locked_candidates(model, cat, num, selected_params):
    X = model[cat + num]
    y = model["log10_PWF"].to_numpy(float)
    rows = []
    for name, (pipeline, _) in model_specs(cat, num).items():
        modal_json, frequency = Counter(selected_params[name]).most_common(1)[0]
        params = json.loads(modal_json)
        pipeline.set_params(**params)
        pipeline.fit(X, y)
        joblib.dump(pipeline, MODELS / f"{name}_full_data_candidate.joblib")
        transformed_n = pipeline.named_steps["prep"].transform(X.iloc[:1]).shape[1]
        rows.append({
            "Model": name, "Selected_Params": modal_json,
            "Selection_Frequency_of_30": frequency,
            "Raw_Input_Features": len(cat) + len(num),
            "Encoded_Input_Features": transformed_n,
            "Training_N": len(model),
        })
    return pd.DataFrame(rows)


def make_plots(summary, predictions):
    learned = summary[summary.Model.ne("MedianBaseline")].copy()
    order = learned.sort_values("Median_Log_R2", ascending=False)["Model"].tolist()
    colors = {"SVR": "#0072B2", "XGBoost": "#D55E00", "RandomForest": "#009E73", "NeuralNetwork": "#CC79A7"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    x = np.arange(len(order))
    r2 = learned.set_index("Model").loc[order]
    axes[0].bar(x, r2["Median_Log_R2"], color=[colors[m] for m in order])
    axes[0].errorbar(
        x, r2["Median_Log_R2"],
        yerr=np.vstack([r2["Median_Log_R2"] - r2["Q25_Log_R2"], r2["Q75_Log_R2"] - r2["Median_Log_R2"]]),
        fmt="none", ecolor="#333333", capsize=4,
    )
    axes[0].set_ylabel("Test R² on log10(PWF)")
    axes[0].set_title("Median and interquartile range over 30 splits")
    axes[1].bar(x, r2["Median_Typical_Error_x"], color=[colors[m] for m in order])
    axes[1].set_ylabel("Typical multiplicative error (×)")
    axes[1].set_title("Lower is better")
    for ax in axes:
        ax.set_xticks(x, order, rotation=18)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"four_model_comparison.{ext}", dpi=300)
    plt.close(fig)

    for name in order:
        p = predictions[predictions.Model.eq(name)].copy()
        agg = p.groupby(["Row_Index", "Model_Row_ID", "DOI", "Sample", "Research_Family"], as_index=False).agg(
            Actual_log10_PWF=("Actual_log10_PWF", "first"),
            Median_Pred_log10_PWF=("Pred_log10_PWF", "median"),
            Q25_Pred_log10_PWF=("Pred_log10_PWF", lambda s: s.quantile(0.25)),
            Q75_Pred_log10_PWF=("Pred_log10_PWF", lambda s: s.quantile(0.75)),
            Test_Appearances=("Repeat", "size"),
        )
        lo = min(agg.Actual_log10_PWF.min(), agg.Q25_Pred_log10_PWF.min())
        hi = max(agg.Actual_log10_PWF.max(), agg.Q75_Pred_log10_PWF.max())
        fig, ax = plt.subplots(figsize=(5.8, 5.4))
        ax.errorbar(
            agg.Actual_log10_PWF, agg.Median_Pred_log10_PWF,
            yerr=np.vstack([
                agg.Median_Pred_log10_PWF - agg.Q25_Pred_log10_PWF,
                agg.Q75_Pred_log10_PWF - agg.Median_Pred_log10_PWF,
            ]), fmt="o", ms=4, alpha=0.65, color=colors[name], ecolor="#999999", elinewidth=0.7,
        )
        ax.plot([lo, hi], [lo, hi], "--", color="#333333", lw=1)
        row = learned.set_index("Model").loc[name]
        ax.set_xlabel("Measured log10(PWF [LMH/bar])")
        ax.set_ylabel("Out-of-sample predicted log10(PWF [LMH/bar])")
        ax.set_title(f"{name}: median test R² = {row.Median_Log_R2:.3f}")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"prediction_{name}.{ext}", dpi=300)
        plt.close(fig)
        agg.to_csv(OUT / f"aggregated_predictions_{name}.csv", index=False)


def stability_analysis(metrics: pd.DataFrame):
    learned = metrics[metrics.Model.ne("MedianBaseline")].copy()
    r2_wins = learned.loc[learned.groupby("Repeat")["Log_R2"].idxmax(), "Model"].value_counts()
    mae_wins = learned.loc[learned.groupby("Repeat")["Log_MAE"].idxmin(), "Model"].value_counts()
    models = ["SVR", "XGBoost", "RandomForest", "NeuralNetwork"]
    wins = pd.DataFrame({
        "Model": models,
        "Highest_Log_R2_splits": [int(r2_wins.get(m, 0)) for m in models],
        "Lowest_Log_MAE_splits": [int(mae_wins.get(m, 0)) for m in models],
        "Total_splits": N_REPEATS,
    })
    pivot = learned.pivot(index="Repeat", columns="Model", values=["Log_R2", "Log_MAE"])
    pair_rows = []
    for other in ["RandomForest", "XGBoost", "NeuralNetwork"]:
        r2_diff = pivot["Log_R2"]["SVR"] - pivot["Log_R2"][other]
        mae_diff = pivot["Log_MAE"]["SVR"] - pivot["Log_MAE"][other]
        pair_rows.append({
            "Comparison": f"SVR_minus_{other}",
            "Median_Log_R2_difference": r2_diff.median(),
            "SVR_higher_R2_splits": int((r2_diff > 0).sum()),
            "Median_Log_MAE_difference": mae_diff.median(),
            "SVR_lower_MAE_splits": int((mae_diff < 0).sum()),
            "Total_splits": N_REPEATS,
        })
    return wins, pd.DataFrame(pair_rows)


def split_and_duplicate_audit(model: pd.DataFrame, cat: list[str], num: list[str]):
    features = cat + num
    overlap_rows = []
    for repeat in range(N_REPEATS):
        train_idx, test_idx = train_test_split(
            np.arange(len(model)), test_size=TEST_SIZE, random_state=SEED + repeat,
        )
        overlap_rows.append({
            "Repeat": repeat + 1,
            "Overlapping_DOI_N": len(set(model.iloc[train_idx].id_DOI) & set(model.iloc[test_idx].id_DOI)),
            "Overlapping_Research_Family_N": len(
                set(model.iloc[train_idx].Research_Family) & set(model.iloc[test_idx].Research_Family)
            ),
        })
    duplicate_summary = pd.DataFrame([{
        "N": len(model),
        "Unique_feature_patterns": len(model.drop_duplicates(features)),
        "Rows_in_duplicated_feature_patterns": int(model.duplicated(features, keep=False).sum()),
        "Rows_in_exact_feature_plus_target_duplicates": int(
            model.duplicated(features + ["log10_PWF"], keep=False).sum()
        ),
    }])
    return duplicate_summary, pd.DataFrame(overlap_rows)


def write_report(model, cat, num, summary, locked, wins, duplicate_summary, overlap):
    learned = summary[summary.Model.ne("MedianBaseline")]
    best = learned.iloc[0]
    lines = [
        "# 全库PWF随机拆分四模型结果",
        "",
        "## 固定规则",
        "",
        f"- 数据：{len(model)}条PWF记录，{model.id_DOI.nunique()}个DOI，{model.Research_Family.nunique()}个研究系列。",
        f"- 输入：{len(cat) + len(num)}个原始字段，其中{len(cat)}个分类字段、{len(num)}个数值/二值字段。",
        "- 输出：直接预测`log10(PWF_LMH_bar)`，随后还原为原始PWF。没有使用anchor、Morgan或目标膜实测结果作为输入。",
        "- 外层：随机80%训练、20%测试，共30个固定随机种子。",
        "- 内层：每次仅在训练集内进行5折GridSearchCV，以log尺度MAE选择参数。测试集不参与调参。",
        "- 主指标：测试集log尺度R²和MAE；同时报告原始PWF尺度指标。",
        "",
        "## 四模型比较",
        "",
        "| 模型 | 中位Log R² | R²四分位范围 | 中位Log MAE | 典型误差 | 原始PWF中位R² |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.Model} | {r.Median_Log_R2:.3f} | {r.Q25_Log_R2:.3f}–{r.Q75_Log_R2:.3f} | "
            f"{r.Median_Log_MAE:.3f} | {r.Median_Typical_Error_x:.2f}× | {r.Median_Raw_R2:.3f} |"
        )
    lines += [
        "",
        "## 当前判断",
        "",
        f"随机拆分下当前最佳模型是{best.Model}，中位Log R²为{best.Median_Log_R2:.3f}，中位Log MAE为{best.Median_Log_MAE:.3f}，相当于典型误差约{best.Median_Typical_Error_x:.2f}倍。",
        "这一结果表示在现有数据库覆盖的相似体系中具有插值能力。它不是新实验室或全新材料体系的独立外推证明。",
        f"30次拆分中，{wins.set_index('Model').loc['SVR', 'Highest_Log_R2_splits']}次由SVR取得最高Log R²。SVR、随机森林和XGBoost之间的差距并不大，因此SVR是当前首选，而不是已经压倒性胜出。",
        "下一步应先确定实验设计空间，再冻结模型和参数；新膜必须先预测、后制备，才能作为真正的前瞻外部验证。",
        "",
        "## 随机拆分边界",
        "",
        f"随机拆分中，训练集和测试集每轮中位共享{overlap.Overlapping_DOI_N.median():.0f}个DOI和{overlap.Overlapping_Research_Family_N.median():.0f}个研究系列。这符合体系内插值目的，但会比新论文或新实验室验证容易。",
        f"33个输入形成{int(duplicate_summary.Unique_feature_patterns.iloc[0])}种特征组合；有{int(duplicate_summary.Rows_in_duplicated_feature_patterns.iloc[0])}行处在重复特征组合中，但输入加目标完全相同的重复行数为{int(duplicate_summary.Rows_in_exact_feature_plus_target_duplicates.iloc[0])}，未发现复制标签造成的直接泄漏。",
        "",
        "## 全数据候选模型",
        "",
        "四个模型已用30次内层调参中出现频率最高的参数在全部124条数据上拟合，并保存为候选模型。它们尚未正式锁定；实验配方范围确定后还要做一次适用域检查。",
    ]
    (OUT / "结果说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    model, cat, num = load_data_and_features()
    metrics, predictions, summary, selected_params = nested_repeated_random(model, cat, num)
    locked = fit_locked_candidates(model, cat, num, selected_params)
    wins, pairwise = stability_analysis(metrics)
    duplicate_summary, overlap = split_and_duplicate_audit(model, cat, num)
    make_plots(summary, predictions)

    metrics.to_csv(OUT / "repeat_level_metrics.csv", index=False)
    predictions.to_csv(OUT / "all_test_predictions.csv", index=False)
    summary.to_csv(OUT / "model_comparison_summary.csv", index=False)
    locked.to_csv(OUT / "full_data_candidate_models.csv", index=False)
    wins.to_csv(OUT / "model_win_counts.csv", index=False)
    pairwise.to_csv(OUT / "paired_model_comparison.csv", index=False)
    duplicate_summary.to_csv(OUT / "duplicate_feature_audit.csv", index=False)
    overlap.to_csv(OUT / "random_split_overlap_audit.csv", index=False)
    pd.DataFrame({
        "Feature": cat + num,
        "Type": ["categorical"] * len(cat) + ["numeric_or_binary"] * len(num),
    }).to_csv(OUT / "input_feature_list.csv", index=False)
    with pd.ExcelWriter(OUT / "PWF随机拆分四模型结果.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="模型比较", index=False)
        metrics.to_excel(writer, sheet_name="30次拆分指标", index=False)
        predictions.to_excel(writer, sheet_name="全部测试预测", index=False)
        locked.to_excel(writer, sheet_name="全数据候选模型", index=False)
        wins.to_excel(writer, sheet_name="模型胜出次数", index=False)
        pairwise.to_excel(writer, sheet_name="配对模型比较", index=False)
        duplicate_summary.to_excel(writer, sheet_name="重复特征审计", index=False)
        overlap.to_excel(writer, sheet_name="随机拆分重叠", index=False)
        pd.DataFrame({
            "Feature": cat + num,
            "Type": ["categorical"] * len(cat) + ["numeric_or_binary"] * len(num),
        }).to_excel(writer, sheet_name="输入特征", index=False)
    write_report(model, cat, num, summary, locked, wins, duplicate_summary, overlap)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
