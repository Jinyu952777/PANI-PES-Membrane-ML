from __future__ import annotations

import json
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
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "outputs/rejection_multisolute_expansion_2026-08-28/aqueous_rejection_multisolute_159.csv"
OUT = ROOT / "outputs/rejection_multisolute_models_2026-08-28"
FIGURES = OUT / "figures"
MODELS = OUT / "models"
SEED = 20260828
N_REPEATS = 30
TEST_SIZE = 0.20


CATEGORICAL = [
    "x_material_family", "x_matrix_family", "x_material_source",
    "x_membrane_geometry", "x_task_family", "x_network_route",
    "q_amount_basis_class", "solute_name", "solute_family", "solute_charge_class",
]

NUMERIC = [
    "x_support_present", "x_post_doped", "x_dedoping_step",
    "x_oxidant_APS", "x_solvent_NMP", "x_solvent_DMF", "x_solvent_4MP",
    "x_dopant_HCl", "x_dopant_DBSA", "x_additive_PEG", "x_coag_water",
    "x_polymerization_temp_C", "x_polymerization_time_h",
    "x_dope_mix_temp_C", "x_dope_mix_time_h", "x_nips_gap_um",
    "x_air_exposure_s", "x_coag_temp_C", "x_coag_time_h",
    "x_post_treatment_time_h", "x_post_dopant_concentration_M",
    "x_base_content_raw", "x_conductive_amount_raw",
    "x_total_polymer_wt_pct", "x_conductive_total_dope_wt_pct",
    "x_conductive_polymer_fraction_pct", "solute_log10_MW_Da",
    "x_rejection_pressure_bar", "x_log10_feed_concentration_mg_L",
    "x_feed_pH", "x_test_temperature_C",
]


def load_dataset():
    df = pd.read_csv(DATA)
    if len(df) != 159 or df["id_DOI"].nunique() != 31:
        raise AssertionError("Unexpected expanded rejection population")
    df["x_log10_feed_concentration_mg_L"] = np.where(
        df["x_feed_concentration_mg_L"].gt(0),
        np.log10(df["x_feed_concentration_mg_L"]),
        np.nan,
    )
    if df["y_rejection_pct"].isna().any() or not df["y_rejection_pct"].between(0, 100).all():
        raise AssertionError("Invalid target")
    forbidden = {
        "y_rejection_pct", "Representative_rejection", "q_rejection_operator",
        "label_is_approximate", "id_DOI", "id_sample", "id_row",
        "y_PWP_LMH_bar", "y_PWF_LMH", "y_conductivity_S_m", "y_porosity_pct",
        "y_WCA_deg", "y_MWCO_Da",
    }
    features = CATEGORICAL + NUMERIC
    if forbidden.intersection(features):
        raise AssertionError(f"Target leakage: {forbidden.intersection(features)}")
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise AssertionError(f"Missing inputs: {missing}")
    return df


def preprocessor():
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", cat_pipe, CATEGORICAL),
        ("num", num_pipe, NUMERIC),
    ], verbose_feature_names_out=False)


def model_specs():
    prep = preprocessor()
    return {
        "SVR": (
            Pipeline([("prep", prep), ("model", SVR())]),
            {
                "model__C": [1.0, 10.0, 30.0],
                "model__epsilon": [1.0, 3.0, 5.0],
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
                ("model", TransformedTargetRegressor(
                    regressor=MLPRegressor(
                        solver="lbfgs", max_iter=3000, random_state=SEED,
                    ),
                    transformer=StandardScaler(),
                )),
            ]),
            {
                "model__regressor__hidden_layer_sizes": [(8,), (16,), (16, 8)],
                "model__regressor__alpha": [0.1, 1.0, 10.0],
            },
        ),
    }


def metrics(y_true, pred_unclipped):
    pred = np.clip(np.asarray(pred_unclipped, dtype=float), 0.0, 100.0)
    err = np.abs(np.asarray(y_true) - pred)
    return {
        "R2": r2_score(y_true, pred),
        "MAE_pct_point": mean_absolute_error(y_true, pred),
        "RMSE_pct_point": mean_squared_error(y_true, pred) ** 0.5,
        "Within_5_pct_point": float(np.mean(err <= 5.0)),
        "Within_10_pct_point": float(np.mean(err <= 10.0)),
        "Prediction_clipped_N": int(np.sum(np.asarray(pred_unclipped) != pred)),
    }, pred


def solute_median_prediction(train_df, test_df, y_train):
    medians = pd.Series(y_train, index=train_df.index).groupby(train_df["solute_name"]).median()
    global_median = float(np.median(y_train))
    return test_df["solute_name"].map(medians).fillna(global_median).to_numpy(float)


def repeated_nested_random(df):
    X = df[CATEGORICAL + NUMERIC]
    y = df["y_rejection_pct"].to_numpy(float)
    groups = (df["id_DOI"].astype(str) + " | " + df["id_sample"].astype(str)).to_numpy()
    metric_rows, prediction_rows = [], []
    chosen = {name: [] for name in model_specs()}

    for repeat in range(N_REPEATS):
        outer = GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=SEED + repeat,
        )
        train_idx, test_idx = next(outer.split(X, y, groups=groups))
        inner = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1000 + repeat)
        baseline_predictions = {
            "GlobalMedianBaseline": np.repeat(np.median(y[train_idx]), len(test_idx)),
            "SoluteMedianBaseline": solute_median_prediction(
                df.iloc[train_idx], df.iloc[test_idx], y[train_idx]
            ),
        }
        for name, raw_pred in baseline_predictions.items():
            values, pred = metrics(y[test_idx], raw_pred)
            metric_rows.append({
                "Repeat": repeat + 1, "Model": name,
                "N_Train": len(train_idx), "N_Test": len(test_idx),
                "Best_Params": "{}", "Inner_CV_Neg_MAE": np.nan, **values,
            })
            prediction_rows.extend(prediction_records(df, repeat, name, test_idx, y, pred))

        for name, (pipeline, grid) in model_specs().items():
            search = GridSearchCV(
                pipeline, grid, scoring="neg_mean_absolute_error", cv=inner,
                n_jobs=1, refit=True, error_score="raise",
            )
            search.fit(X.iloc[train_idx], y[train_idx], groups=groups[train_idx])
            raw_pred = search.predict(X.iloc[test_idx])
            values, pred = metrics(y[test_idx], raw_pred)
            params = json.dumps(search.best_params_, sort_keys=True)
            chosen[name].append(params)
            metric_rows.append({
                "Repeat": repeat + 1, "Model": name,
                "N_Train": len(train_idx), "N_Test": len(test_idx),
                "Best_Params": params, "Inner_CV_Neg_MAE": search.best_score_, **values,
            })
            prediction_rows.extend(prediction_records(df, repeat, name, test_idx, y, pred))
        print(f"completed repeat {repeat + 1}/{N_REPEATS}", flush=True)

    raw_metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    summary = raw_metrics.groupby("Model", as_index=False).agg(
        Repeats=("Repeat", "size"),
        Median_R2=("R2", "median"),
        Q25_R2=("R2", lambda s: s.quantile(0.25)),
        Q75_R2=("R2", lambda s: s.quantile(0.75)),
        Median_MAE_pct_point=("MAE_pct_point", "median"),
        Median_RMSE_pct_point=("RMSE_pct_point", "median"),
        Median_Within_5=("Within_5_pct_point", "median"),
        Median_Within_10=("Within_10_pct_point", "median"),
        Total_clipped_predictions=("Prediction_clipped_N", "sum"),
    ).sort_values("Median_R2", ascending=False).reset_index(drop=True)
    return raw_metrics, predictions, summary, chosen


def prediction_records(df, repeat, model_name, test_idx, y, pred):
    rows = []
    for idx, p in zip(test_idx, pred):
        r = df.iloc[idx]
        rows.append({
            "Repeat": repeat + 1, "Model": model_name, "Row_Index": int(idx),
            "id_row": r["id_row"], "DOI": r["id_DOI"], "Sample": r["id_sample"],
            "Solute": r["solute_name"], "Solute_family": r["solute_family"],
            "Actual_rejection_pct": y[idx], "Pred_rejection_pct": p,
            "Absolute_error_pct_point": abs(y[idx] - p),
        })
    return rows


def fit_full_candidates(df, selected_params):
    X = df[CATEGORICAL + NUMERIC]
    y = df["y_rejection_pct"].to_numpy(float)
    rows = []
    for name, (pipeline, _) in model_specs().items():
        modal, frequency = Counter(selected_params[name]).most_common(1)[0]
        pipeline.set_params(**json.loads(modal))
        pipeline.fit(X, y)
        joblib.dump(pipeline, MODELS / f"{name}_full_data_candidate.joblib")
        rows.append({
            "Model": name, "Selected_Params": modal,
            "Selection_Frequency_of_30": frequency,
            "Raw_Input_Features": len(CATEGORICAL) + len(NUMERIC),
            "Encoded_Input_Features": pipeline.named_steps["prep"].transform(X.iloc[:1]).shape[1],
            "Training_N": len(df),
        })
    return pd.DataFrame(rows)


def feature_coverage(df):
    rows = []
    for kind, columns in (("categorical", CATEGORICAL), ("numeric_or_binary", NUMERIC)):
        for c in columns:
            x = df[c]
            rows.append({
                "Feature": c, "Type": kind, "Nonmissing_N": int(x.notna().sum()),
                "Coverage_pct": 100 * float(x.notna().mean()),
                "Unique_N": int(x.nunique(dropna=True)),
            })
    return pd.DataFrame(rows)


def stability(raw_metrics):
    learned = raw_metrics[~raw_metrics.Model.str.contains("Baseline")]
    r2_wins = learned.loc[learned.groupby("Repeat")["R2"].idxmax(), "Model"].value_counts()
    mae_wins = learned.loc[learned.groupby("Repeat")["MAE_pct_point"].idxmin(), "Model"].value_counts()
    return pd.DataFrame({
        "Model": ["SVR", "XGBoost", "RandomForest", "NeuralNetwork"],
        "Highest_R2_splits": [int(r2_wins.get(m, 0)) for m in ["SVR", "XGBoost", "RandomForest", "NeuralNetwork"]],
        "Lowest_MAE_splits": [int(mae_wins.get(m, 0)) for m in ["SVR", "XGBoost", "RandomForest", "NeuralNetwork"]],
        "Total_splits": N_REPEATS,
    })


def duplicate_audit(df):
    features = CATEGORICAL + NUMERIC
    return pd.DataFrame([{
        "N": len(df), "Unique_feature_patterns": len(df.drop_duplicates(features)),
        "Rows_in_duplicated_feature_patterns": int(df.duplicated(features, keep=False).sum()),
        "Rows_in_exact_feature_plus_target_duplicates": int(
            df.duplicated(features + ["y_rejection_pct"], keep=False).sum()
        ),
        "DOI_N": df.id_DOI.nunique(), "Solute_N": df.solute_name.nunique(),
        "Unique_membrane_groups": (df.id_DOI.astype(str) + " | " + df.id_sample.astype(str)).nunique(),
    }])


def make_plots(summary, predictions):
    colors = {"SVR": "#0072B2", "XGBoost": "#D55E00", "RandomForest": "#009E73", "NeuralNetwork": "#CC79A7"}
    learned = summary[~summary.Model.str.contains("Baseline")].copy()
    order = learned.sort_values("Median_R2", ascending=False).Model.tolist()
    d = learned.set_index("Model").loc[order]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    axes[0].bar(x, d.Median_R2, color=[colors[m] for m in order])
    axes[0].errorbar(
        x, d.Median_R2,
        yerr=np.vstack([d.Median_R2 - d.Q25_R2, d.Q75_R2 - d.Median_R2]),
        fmt="none", ecolor="#333333", capsize=4,
    )
    axes[0].set_ylabel("Test R² for rejection (%)")
    axes[0].set_title("Median and interquartile range over 30 splits")
    axes[1].bar(x, d.Median_MAE_pct_point, color=[colors[m] for m in order])
    axes[1].set_ylabel("MAE (percentage points)")
    axes[1].set_title("Lower is better")
    for ax in axes:
        ax.set_xticks(x, order, rotation=18)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"four_model_comparison.{ext}", dpi=300)
    plt.close(fig)

    for name in order:
        p = predictions[predictions.Model.eq(name)]
        agg = p.groupby(["Row_Index", "id_row", "DOI", "Sample", "Solute", "Solute_family"], as_index=False).agg(
            Actual_rejection_pct=("Actual_rejection_pct", "first"),
            Median_pred_rejection_pct=("Pred_rejection_pct", "median"),
            Q25_pred_rejection_pct=("Pred_rejection_pct", lambda s: s.quantile(0.25)),
            Q75_pred_rejection_pct=("Pred_rejection_pct", lambda s: s.quantile(0.75)),
            Test_appearances=("Repeat", "size"),
        )
        fig, ax = plt.subplots(figsize=(5.8, 5.4))
        ax.errorbar(
            agg.Actual_rejection_pct, agg.Median_pred_rejection_pct,
            yerr=np.vstack([
                agg.Median_pred_rejection_pct - agg.Q25_pred_rejection_pct,
                agg.Q75_pred_rejection_pct - agg.Median_pred_rejection_pct,
            ]), fmt="o", ms=4, alpha=0.65, color=colors[name],
            ecolor="#999999", elinewidth=0.7,
        )
        ax.plot([0, 100], [0, 100], "--", color="#333333", lw=1)
        row = d.loc[name]
        ax.set_xlim(-2, 102); ax.set_ylim(-2, 102)
        ax.set_xlabel("Measured rejection (%)")
        ax.set_ylabel("Out-of-sample predicted rejection (%)")
        ax.set_title(f"{name}: median test R² = {row.Median_R2:.3f}")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"prediction_{name}.{ext}", dpi=300)
        plt.close(fig)
        agg.to_csv(OUT / f"aggregated_predictions_{name}.csv", index=False)


def write_report(df, summary, wins, dup, full_models):
    learned = summary[~summary.Model.str.contains("Baseline")]
    best = learned.iloc[0]
    solute_base = summary[summary.Model.eq("SoluteMedianBaseline")].iloc[0]
    lines = [
        "# 水相截留率随机拆分四模型结果",
        "",
        "## 数据与目标",
        "",
        f"- 扩展模型集：{len(df)}条膜—溶质记录，{df.id_DOI.nunique()}个DOI，{df.solute_name.nunique()}种标准化溶质。",
        f"- 输入：{len(CATEGORICAL) + len(NUMERIC)}个原始字段，包括膜材料、配方、工艺、溶质信息、截留压力、进料浓度、pH和温度。进料浓度先转换为log10数值。",
        "- 输出：水相压力驱动条件下的截留率（%），直接预测百分数；预测值按物理范围裁剪到0–100%。",
        "- 排除：OSN、AEM/MCDI、电渗析、重力油水分离、络合状态不明和只有下限的`>`标签。",
        "",
        "## 验证规则",
        "",
        "- 外层30次随机80/20拆分；同一篇论文中的同一个膜样品作为一组，不能同时进入训练集和测试集。",
        "- 每次只在训练集内部进行5折分组GridSearchCV，以MAE调参。",
        "- 四个模型共享完全相同的拆分。另设全局中位数和按溶质训练中位数两个基线。",
        "",
        "## 结果",
        "",
        "| 模型 | 中位R² | R²四分位范围 | 中位MAE（百分点） | 中位RMSE（百分点） | ±10百分点比例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r.Model} | {r.Median_R2:.3f} | {r.Q25_R2:.3f}–{r.Q75_R2:.3f} | "
            f"{r.Median_MAE_pct_point:.2f} | {r.Median_RMSE_pct_point:.2f} | {100*r.Median_Within_10:.1f}% |"
        )
    lines += [
        "",
        "## 当前判断",
        "",
        f"当前最佳算法是{best.Model}，中位R²={best.Median_R2:.3f}、中位MAE={best.Median_MAE_pct_point:.2f}个百分点。",
        f"只按溶质类别取训练中位数的基线R²={solute_base.Median_R2:.3f}。正式模型相对该基线的R²增量为{best.Median_R2-solute_base.Median_R2:.3f}，用于判断模型是否真正学习到膜设计信息。",
        "该模型是统一的水相截留率模型，不是为每种溶质分别建立小模型。溶质信息作为输入，因此模型能够在同一个框架内处理盐、染料、蛋白质和中性聚合物。",
        "分溶质指标必须单独复核；总体R²不能理解为每一种溶质都同样可靠。",
        "",
        "## 限制",
        "",
        "- 当前已展开21条同膜第二溶质记录，但仍未穷尽每篇论文报告的全部溶质。",
        "- 测试压力和浓度已经加入；pH和温度仍有较多缺失，模型用缺失指示处理，结果需做敏感性复核。",
        "- MgSO4、Na2SO4、Pb2+等仍主要来自单个DOI；随机拆分结果表示已知体系内插值。",
        "- 随机拆分仍会让同一DOI的不同膜进入训练和测试，因此结果表示已知文献空间内的插值，不等于新论文外推。",
    ]
    sensitivity_path = OUT / "test_condition_sensitivity_summary.csv"
    if sensitivity_path.exists():
        sensitivity = pd.read_csv(sensitivity_path)
        xgb = sensitivity[sensitivity.Model.eq("XGBoost")].set_index("Scenario")
        lines += [
            "",
            "## 测试条件敏感性",
            "",
            f"- 固定已选参数后，保留全部条件时XGBoost中位R²={xgb.loc['all_reviewed_conditions', 'Median_R2']:.3f}。",
            f"- 屏蔽26条推断压力后，中位R²={xgb.loc['mask_26_inferred_pressures', 'Median_R2']:.3f}，只下降{abs(xgb.loc['mask_26_inferred_pressures', 'Delta_R2_vs_all_conditions']):.3f}。因此高分不是由推断压力单独造成。",
            f"- 去掉全部四个测试条件后，中位R²={xgb.loc['no_test_condition_values', 'Median_R2']:.3f}，下降{abs(xgb.loc['no_test_condition_values', 'Delta_R2_vs_all_conditions']):.3f}。测试条件有帮助，但不是主要得分来源。",
        ]

    subgroup_path = OUT / "xgboost_subgroup_audit.csv"
    if subgroup_path.exists():
        subgroup = pd.read_csv(subgroup_path)
        subgroup = subgroup[(subgroup.Model.eq("XGBoost")) & (subgroup.Grouping.eq("solute"))].set_index("Group")
        lines += [
            "",
            "## 分溶质复核",
            "",
            f"- BSA：{int(subgroup.loc['BSA', 'N_samples'])}条、{int(subgroup.loc['BSA', 'N_DOI'])}个DOI，描述性R²={subgroup.loc['BSA', 'R2_descriptive']:.3f}，MAE={subgroup.loc['BSA', 'MAE_pct_point']:.2f}个百分点。",
            f"- NaCl：{int(subgroup.loc['NaCl', 'N_samples'])}条、{int(subgroup.loc['NaCl', 'N_DOI'])}个DOI，描述性R²={subgroup.loc['NaCl', 'R2_descriptive']:.3f}，MAE={subgroup.loc['NaCl', 'MAE_pct_point']:.2f}个百分点。",
            f"- PEG：{int(subgroup.loc['PEG', 'N_samples'])}条、{int(subgroup.loc['PEG', 'N_DOI'])}个DOI，描述性R²={subgroup.loc['PEG', 'R2_descriptive']:.3f}，MAE={subgroup.loc['PEG', 'MAE_pct_point']:.2f}个百分点。PEG仍是当前主要薄弱区。",
            "- 只有1个DOI的溶质不能用其分组R²判断泛化能力；这些结果只作误差诊断。",
        ]
    (OUT / "结果说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    raw_metrics, predictions, summary, selected = repeated_nested_random(df)
    full_models = fit_full_candidates(df, selected)
    coverage = feature_coverage(df)
    wins = stability(raw_metrics)
    dup = duplicate_audit(df)
    make_plots(summary, predictions)

    raw_metrics.to_csv(OUT / "repeat_level_metrics.csv", index=False)
    predictions.to_csv(OUT / "all_test_predictions.csv", index=False)
    summary.to_csv(OUT / "model_comparison_summary.csv", index=False)
    full_models.to_csv(OUT / "full_data_candidate_models.csv", index=False)
    coverage.to_csv(OUT / "input_feature_coverage.csv", index=False)
    wins.to_csv(OUT / "model_win_counts.csv", index=False)
    dup.to_csv(OUT / "duplicate_feature_audit.csv", index=False)
    with pd.ExcelWriter(OUT / "水相截留率四模型结果.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="模型比较", index=False)
        raw_metrics.to_excel(writer, sheet_name="30次拆分指标", index=False)
        predictions.to_excel(writer, sheet_name="全部测试预测", index=False)
        full_models.to_excel(writer, sheet_name="全数据候选模型", index=False)
        coverage.to_excel(writer, sheet_name="输入特征覆盖", index=False)
        wins.to_excel(writer, sheet_name="模型胜出次数", index=False)
        dup.to_excel(writer, sheet_name="重复特征审计", index=False)
    write_report(df, summary, wins, dup, full_models)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
