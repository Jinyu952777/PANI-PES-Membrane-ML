#!/usr/bin/env python3
"""Replay the manuscript-era searches using the archived feature matrices and original model definitions.

The manuscript data splits and estimator configurations are reused. --prepare evaluates the archived fitted models without retraining.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/training"
EVIDENCE = ROOT / "results/literature"
HISTORY = ROOT / "models/literature"
FINAL_NAMES = {'PWP': 'ANN', 'Rejection': 'ANN', 'Conductivity': 'XGBoost'}
SOURCE_AND_Y = {
    'PWP': ('Model_Row_ID', 'log10_PWF', 'log10(L m-2 h-1 bar-1)', 33, 20260901),
    'Rejection': ('id_row', 'y_rejection_pct', '% / percentage points', 41, 20260902),
    'Conductivity': ('id_row', 'y_log10_conductivity_S_m', 'log10(S/m)', 14, 20260929),
}


def new_output_dir(path):
    """Create a fresh result directory without replacing an earlier run."""
    path = Path(path)
    candidate = path
    sequence = 2
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            print(f"Results: {candidate}", flush=True)
            return candidate
        except FileExistsError:
            candidate = path.with_name(f"{path.name}-{sequence}")
            sequence += 1


def norm_ids(values):
    return values.astype(str).str.replace(r'^([0-9]+)\.0$', r'\1', regex=True)


def hash_file(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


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

def pwp_ann(cat, num, depth, width, seed):
    return Pipeline([
        ("prep", preprocessor(cat, num)),
        ("model", MLPRegressor(
            hidden_layer_sizes=tuple([width] * depth),
            activation="relu", solver="lbfgs", alpha=0.1,
            max_iter=4000, random_state=seed,
        )),
    ])

def scaled_ann(cat, num, depth: int, width: int, seed: int, *, conductivity=False) -> Pipeline:
    return Pipeline([
        ("prep", conductivity_svr(cat, num)[0].named_steps["prep"] if conductivity else preprocessor(cat, num)),
        ("model", TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=tuple([width] * depth), activation="relu",
                solver="lbfgs", alpha=0.1, max_iter=4000, random_state=seed,
            ),
            transformer=StandardScaler(),
        )),
    ])

def conductivity_svr(cat: list[str], num: list[str]):
    prep = ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), num),
    ], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", SVR(kernel="rbf"))]), {
        "model__C": [0.5, 2.0, 10.0],
        "model__epsilon": [0.05, 0.15],
        "model__gamma": ["scale", 0.1],
    }

def pwp_specs(cat, num, SEED):
    return {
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

def rejection_specs(cat, num, SEED):
    prep = preprocessor(cat, num)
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
    }

def conductivity_specs(cat, num, SEED):
    prep = conductivity_svr(cat, num)[0].named_steps["prep"]
    return {
        "SVR": conductivity_svr(cat, num),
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

def spec_for(target):
    seed = SOURCE_AND_Y[target][-1]
    config = json.loads((ROOT / "data/model_inputs" / f"{target}_features.json").read_text())
    cat, num = config["categorical_features"], config["numeric_features"]
    if target == "PWP":
        split = EVIDENCE / "locked_split_assignments.csv"
        specs = pwp_specs(cat, num, seed)
        fit_ann = lambda d, w, s: pwp_ann(cat, num, d, w, s)
        frozen = HISTORY / "PWP_ANN25_weighted_locked_80_20.joblib"
        scorer = "neg_root_mean_squared_error"
    elif target == "Rejection":
        split = EVIDENCE / "Rejection_locked_split_assignments.csv"
        specs = rejection_specs(cat, num, 20260828)
        fit_ann = lambda d, w, s: scaled_ann(cat, num, d, w, s)
        frozen = HISTORY / "Rejection_ANN25_weighted_locked.joblib"
        scorer = "neg_mean_absolute_error"
    else:
        split = EVIDENCE / "Conductivity_locked_split_assignments.csv"
        specs = conductivity_specs(cat, num, seed)
        fit_ann = lambda d, w, s: scaled_ann(cat, num, d, w, s, conductivity=True)
        frozen = HISTORY / "Conductivity_XGBoost_strict44.joblib"
        scorer = "neg_root_mean_squared_error"
    if "Random forest" in specs:
        specs["RandomForest"] = specs.pop("Random forest")
    return cat, num, split, specs, fit_ann, frozen, scorer


def load_historical(target):
    cat, num, split_file, specs, ann_builder, frozen, scoring = spec_for(target)
    id_col, y_col, unit, expected_features, seed = SOURCE_AND_Y[target]
    features = cat + num
    mat = pd.read_csv(ROOT / "data/model_inputs" / f"{target}.csv", dtype={"observation_id":str}, float_precision="round_trip")
    split = pd.read_csv(split_file, dtype={id_col: str})
    assert list(mat.columns[6:]) == features and len(features) == expected_features
    assert norm_ids(mat.observation_id).equals(norm_ids(split[id_col])), target
    assert np.allclose(mat.response_model_scale, split[y_col]), target
    for col in ('id_DOI', 'id_sample', 'Split'):
        assert mat[col].astype(str).eq(split[col].astype(str)).all(), (target, col)
    assert np.array_equal(mat.Development_Fold.fillna(-1), split.Development_Fold.fillna(-1))
    assert mat.observation_id.is_unique
    if target == 'Rejection':
        assert mat.groupby(['id_DOI', 'id_sample']).Split.nunique().max() == 1
        assert mat.groupby(['id_DOI', 'id_sample']).Development_Fold.nunique().max() == 1
    return mat, features, cat, num, split_file, specs, ann_builder, frozen, unit, scoring, seed


def check_pwp_original_order(mat):
    y = mat.response_model_scale.to_numpy()
    strata = pd.qcut(y, q=4, labels=False, duplicates='drop')
    dev, test = train_test_split(np.arange(len(mat)), test_size=25, random_state=20260901, stratify=strata)
    assert mat.iloc[dev].Split.eq('Development').all()
    assert mat.iloc[test].Split.eq('Fixed_Test').all()
    for n, (_, valid) in enumerate(KFold(n_splits=10, shuffle=True, random_state=20261001).split(dev), 1):
        assert mat.iloc[dev[valid]].Development_Fold.eq(n).all()
    return mat.iloc[dev].observation_id.tolist(), mat.iloc[test].observation_id.tolist()


def metrics(observed, predicted):
    observations = np.asarray(observed, dtype=float)
    predictions = np.asarray(predicted, dtype=float)
    rmse = np.sqrt(np.mean((observations - predictions) ** 2))
    return {'n': len(observations), 'R2': r2_score(observations, predictions),
            'RMSE': rmse, 'NRMSE_range_pct': 100 * rmse / np.ptp(observations),
            'Slope': np.polyfit(observations, predictions, 1)[0],
            'MAE': np.mean(np.abs(observations - predictions)),
            'Observed_min': observations.min(), 'Observed_max': observations.max()}


def frozen_predictions(target, mat):
    if target == 'PWP':
        base = pd.read_csv(EVIDENCE / 'fixed_test_predictions.csv')
        base = base[base.Model.isin(['SVR', 'XGBoost', 'RandomForest'])]
        ann = pd.read_csv(EVIDENCE / 'locked_model_fixed_test_predictions.csv')
        rows = pd.concat([base, ann]).assign(role='Fixed_Test')
        rows = rows.rename(columns={'Model_Row_ID': 'observation_id', 'Model': 'algorithm',
                                   'Actual_log10_PWF': 'observed', 'Pred_log10_PWF': 'predicted'})
        arch = pd.read_csv(EVIDENCE / 'ann25_oof_metrics_and_weights.csv')
        oof = pd.read_csv(EVIDENCE / 'ann25_oof_predictions.csv').merge(
            arch[['Architecture', 'Weight_All25']], on='Architecture', validate='many_to_one')
        oof['weighted'] = oof.OOF_Pred_log10_PWF * oof.Weight_All25
        oof = oof.groupby('Model_Row_ID', sort=False).agg(
            observed=('Actual_log10_PWF', 'first'), predicted=('weighted', 'sum')).reset_index()
        oof = oof.rename(columns={'Model_Row_ID': 'observation_id'}).assign(
            algorithm='ANN', role='Development_OOF')
        rows = pd.concat([rows[['observation_id', 'algorithm', 'role', 'observed', 'predicted']], oof])
    elif target == 'Rejection':
        rows = pd.read_csv(EVIDENCE / 'Rejection_fixed_test_plus_oof_predictions.csv',
                           dtype={'id_row': str}).rename(columns={
                               'id_row': 'observation_id', 'Model': 'algorithm', 'Data_role': 'role',
                               'Actual_rejection_pct': 'observed', 'Pred_rejection_pct': 'predicted'})
    else:
        rows = pd.read_csv(EVIDENCE / 'Conductivity_clean44_predictions.csv')
        rows['observation_id'] = mat.iloc[rows.Row_index.to_numpy()].observation_id.to_numpy()
        rows = rows.rename(columns={'Model': 'algorithm', 'Evaluation': 'role', 'Measured': 'observed',
                                    'Predicted': 'predicted'})
    rows['algorithm'] = rows.algorithm.replace({'ANN25_Weighted': 'ANN', 'Random forest': 'RandomForest'})
    rows['role'] = rows.role.replace({'Fixed test': 'Fixed_Test', 'Development OOF': 'Development_OOF'})
    assert not rows.duplicated(['algorithm', 'observation_id']).any()
    first_observations = mat.set_index('observation_id').response_model_scale
    assert np.allclose(rows.observed, first_observations.loc[rows.observation_id])
    return rows[['observation_id', 'algorithm', 'role', 'observed', 'predicted']]


def member_predictions(bundle, X):
    output = np.asarray([
        row['weight'] * row['pipeline'].predict(X) for row in bundle['members']])
    return output.sum(axis=0) / sum(row['weight'] for row in bundle['members'])


def audit_frozen_inference(target, mat, features, archived, frozen):
    obj = joblib.load(frozen)
    by_id = mat.set_index('observation_id')
    saved = archived.loc[archived.algorithm.eq(FINAL_NAMES[target]) & archived.role.eq('Fixed_Test')]
    inputs = by_id.loc[saved.observation_id, features]
    predicted = obj.predict(inputs) if target == 'Conductivity' else member_predictions(obj, inputs)
    predicted = np.clip(predicted, 0, 100) if target == 'Rejection' else predicted
    err = float(np.max(np.abs(predicted - saved.predicted)))
    assert err < 1e-8, (target, err)
    prep = (obj if target == 'Conductivity' else obj['members'][0]['pipeline']).named_steps['prep']
    return err, list(prep.get_feature_names_out()), np.asarray(predicted, dtype=float)


def fit_architecture(target, build, depth, width, seed, X, y, cv_dev, fixed_dev, test, folds):
    warning_n = 0
    oof = np.full(len(cv_dev), np.nan)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        for fold, tr, va in folds:
            preds = []
            for run in range(3):
                p = build(depth, width, seed + run + 1000 * fold)
                p.fit(X.iloc[cv_dev[tr]], y[cv_dev[tr]])
                preds.append(p.predict(X.iloc[cv_dev[va]]))
            oof[va] = np.mean(preds, axis=0)
        members = [build(depth, width, seed + run).fit(X.iloc[fixed_dev], y[fixed_dev]) for run in range(3)]
        warning_n = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    assert np.isfinite(oof).all()
    if target == 'Rejection':
        oof = np.clip(oof, 0, 100)
    rmse = float(np.sqrt(np.mean((y[cv_dev] - oof) ** 2)))
    name = f'ANN_D{depth}_W{width}'
    return name, depth, width, rmse, oof, members, warning_n


def train_ann(target, ann_builder, seed, X, y, cv_dev, fixed_dev, test, folds, workers):
    args = (target, ann_builder)
    tasks = (delayed(fit_architecture)(*args, depth, width, seed, X, y, cv_dev, fixed_dev, test, folds)
             for depth in range(1, 6) for width in (5, 10, 15, 20, 25))
    print(f'{target}: beginning 25 ANN structures on {workers} workers', flush=True)
    fitted = Parallel(n_jobs=workers, verbose=5)(tasks)
    if target != 'Conductivity':
        fitted.sort(key=lambda a: a[3])
    inverse = np.array([1.0 / r[3] ** 2 for r in fitted])
    weights = inverse / inverse.sum()
    members = []
    oofs = []
    grid = []
    for row, weight in zip(fitted, weights):
        name, depth, width, rmse, oof, pipes, n_convergence_warning = row
        grid.append({'architecture': name, 'depth': depth, 'width': width, 'OOF_RMSE': rmse,
                     'weight': weight, 'ConvergenceWarnings': n_convergence_warning})
        oofs.append(oof)
        for run, pipe in enumerate(pipes):
            members.append({'architecture': name, 'seed': seed + run, 'weight': weight / 3,
                            'architecture_weight': weight, 'pipeline': pipe})
    bundle = {'features': X.columns.tolist(), 'members': members}
    p_test = member_predictions(bundle, X.iloc[test])
    p_oof = np.column_stack(oofs) @ weights
    if target == 'Rejection':
        p_test = np.clip(p_test, 0, 100)
        p_oof = np.clip(p_oof, 0, 100)
    return bundle, p_oof, p_test, pd.DataFrame(grid)


def train_other(target, algorithm, pipe, grid, scoring, X, y, cv_dev, test, cv, workers):
    print(f'{target}: beginning {algorithm} search', flush=True)
    search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=workers, refit=True, error_score='raise')
    search.fit(X.iloc[cv_dev], y[cv_dev])
    prediction = search.predict(X.iloc[test])
    oof = np.full(len(cv_dev), np.nan)
    for train, valid in cv:
        model = clone(search.best_estimator_).fit(X.iloc[cv_dev[train]], y[cv_dev[train]])
        oof[valid] = model.predict(X.iloc[cv_dev[valid]])
    if target == 'Rejection':
        prediction = np.clip(prediction, 0, 100)
        oof = np.clip(oof, 0, 100)
    return search, oof, prediction


def compare_corrected_validation(archived, corrected):
    """Evaluate both prediction sets on the same retained validation observations and corrected targets."""
    left = archived.loc[archived.role.eq("Fixed_Test"), ["observation_id", "algorithm", "predicted"]]
    right = corrected.loc[corrected.role.eq("Fixed_Test"), ["observation_id", "algorithm", "observed", "predicted"]]
    paired = right.merge(left, on=["observation_id", "algorithm"], validate="one_to_one", suffixes=("_refit", "_manuscript"))
    assert len(paired) == len(right)
    rows = []
    for name, group in paired.groupby("algorithm"):
        for version in ("manuscript", "refit"):
            rows.append({"algorithm": name, "prediction_version": version,
                         **metrics(group.observed, group["predicted_" + version])})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=tuple(SOURCE_AND_Y))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--evaluate', '--prepare', dest='prepare', action='store_true', help='Evaluate the frozen manuscript model and recorded validation predictions')
    parser.add_argument('--corrected-inputs', type=Path, help='Directory of source-corrected model CSVs')
    parser.add_argument('--out', type=Path, default=OUT, help='Output root for new replay results')
    args = parser.parse_args()
    target = args.target
    out = new_output_dir(args.out / target)
    model_path = out / 'models'
    model_path.mkdir(exist_ok=True)
    before, features, cat, num, split, model_specs, ann_builder, frozen_model, unit, scoring, seed = load_historical(target)
    baseline = frozen_predictions(target, before)
    err, original_encoded, predicted = audit_frozen_inference(target, before, features, baseline, frozen_model)
    # Use the direct model predictions for the selected validation model. Other
    # candidate and cross-validation predictions come from the recorded runs.
    selected = baseline.algorithm.eq(FINAL_NAMES[target]) & baseline.role.eq("Fixed_Test")
    baseline = baseline.copy()
    baseline.loc[selected, "predicted"] = predicted
    baseline["prediction_source"] = "archived"
    baseline.loc[selected, "prediction_source"] = "saved_model_inference"
    before.to_csv(out / 'frozen_model_inputs.csv', index=False)
    baseline.to_csv(out / 'frozen_predictions_verified.csv', index=False)
    print(f'{target}: archived final fixed predictions max absolute error {err:.3g}; raw/encoded {len(features)}/{len(original_encoded)}', flush=True)
    if args.prepare:
        pd.DataFrame([{"algorithm": name, "role": role, **metrics(group.observed, group.predicted)}
                      for (name, role), group in baseline.groupby(["algorithm", "role"])]).to_csv(out / "metrics.csv", index=False)
        return
    revised = before if args.corrected_inputs is None else pd.read_csv(
        args.corrected_inputs / f"{target}.csv", dtype={"observation_id": str}, float_precision="round_trip")
    if args.corrected_inputs is not None:
        original = before.set_index("observation_id").loc[revised.observation_id]
        assert original.Split.tolist() == revised.Split.tolist()
        np.testing.assert_array_equal(original.Development_Fold.fillna(-1), revised.Development_Fold.fillna(-1))
        assert revised.observation_id.is_unique
        revised.to_csv(out / "corrected_model_inputs.csv", index=False)
    index = {key: i for i, key in enumerate(revised.observation_id)}
    dev_sorted = np.flatnonzero(revised.Split.eq('Development').to_numpy())
    test_sorted = np.flatnonzero(revised.Split.eq('Fixed_Test').to_numpy())
    if target == 'PWP':
        dev_order, test_order = check_pwp_original_order(before)
        cv_dev = np.array([index[key] for key in dev_order if key in index])
        test_indices = np.array([index[key] for key in test_order if key in index])
    else:
        cv_dev, test_indices = dev_sorted, test_sorted
    fold_numbers = revised.iloc[cv_dev].Development_Fold.to_numpy(dtype=int)
    folds = [(int(fold), np.flatnonzero(fold_numbers != fold), np.flatnonzero(fold_numbers == fold))
             for fold in np.unique(fold_numbers)]
    assert sorted(np.concatenate([va for _, _, va in folds]).tolist()) == list(range(len(cv_dev)))
    assert len(folds) == before.Development_Fold.nunique(), 'An original fold became empty'
    if target == 'Rejection':
        assert revised.groupby(['id_DOI', 'id_sample']).Split.nunique().max() == 1
        assert revised.groupby(['id_DOI', 'id_sample']).Development_Fold.nunique().max() == 1
        group_data = before.loc[before.Split.eq('Development')]
        groups = (group_data.id_DOI.astype(str) + ' | ' + group_data.id_sample.astype(str)).to_numpy()
        for fold, (_, va) in enumerate(GroupKFold(n_splits=10, shuffle=True, random_state=20261002)
                                          .split(group_data, group_data.response_model_scale, groups), 1):
            assert group_data.iloc[va].Development_Fold.eq(fold).all()
    X, y = revised[features], revised.response_model_scale.to_numpy(float)
    outputs, params, grid_tables = [], [], []
    with threadpool_limits(limits=1):
        bundle, ann_oof, ann_test, architecture_metrics = train_ann(
            target, ann_builder, seed, X, y, cv_dev, dev_sorted, test_indices, folds, args.workers)
        joblib.dump(bundle, model_path / 'ANN.joblib', compress=3)
        architecture_metrics.to_csv(out / 'ann_architecture_search.csv', index=False)
        for idx, preds, role in ((cv_dev, ann_oof, 'Development_OOF'), (test_indices, ann_test, 'Fixed_Test')):
            outputs.append(pd.DataFrame({'observation_id': revised.iloc[idx].observation_id.to_numpy(),
                                         'algorithm': 'ANN', 'role': role, 'observed': y[idx], 'predicted': preds}))
        cv = [(tr, va) for _, tr, va in folds]
        for algorithm, (pipe, grid) in model_specs.items():
            search, oof, pred = train_other(
                target, algorithm, pipe, grid, scoring, X, y, cv_dev, test_indices, cv, args.workers)
            joblib.dump(search.best_estimator_, model_path / f'{algorithm}.joblib', compress=3)
            if algorithm == 'XGBoost':
                final_xgb = search.best_estimator_
            grid_tables.append(pd.DataFrame(search.cv_results_).assign(algorithm=algorithm))
            params.append({'algorithm': algorithm, 'score_used_by_search': scoring,
                           'best_score': search.best_score_, 'best_params': json.dumps(search.best_params_, sort_keys=True)})
            for idx, values, role in ((cv_dev, oof, 'Development_OOF'), (test_indices, pred, 'Fixed_Test')):
                outputs.append(pd.DataFrame({'observation_id': revised.iloc[idx].observation_id.to_numpy(),
                                             'algorithm': algorithm, 'role': role, 'observed': y[idx], 'predicted': values}))
    final = final_xgb if target == 'Conductivity' else bundle['members'][0]['pipeline']
    before_names, after_names = original_encoded, list(final.named_steps['prep'].get_feature_names_out())
    pd.DataFrame({'feature': sorted(set(before_names) | set(after_names))}).assign(
        original=lambda a: a.feature.isin(before_names), refit=lambda a: a.feature.isin(after_names)
    ).to_csv(out / 'encoded_feature_comparison.csv', index=False)
    predictions = pd.concat(outputs, ignore_index=True).assign(comparison="Corrected_data_refit" if args.corrected_inputs else "Original_data_refit")
    results = pd.DataFrame([
        {"target": target, "algorithm": algorithm, "role": role,
         "comparison": "Corrected_data_refit" if args.corrected_inputs else "Original_data_refit", "Target_scale": unit,
         **metrics(group.observed, group.predicted)}
        for (algorithm, role), group in predictions.groupby(["algorithm","role"], sort=True)
    ])
    results.to_csv(out / 'metrics.csv', index=False)
    predictions.to_csv(out / 'predictions.csv', index=False)
    if args.corrected_inputs is not None:
        compare_corrected_validation(baseline, predictions).to_csv(out / 'common_validation_metrics.csv', index=False)
    pd.DataFrame(params).to_csv(out / 'selected_grid_parameters.csv', index=False)
    pd.concat(grid_tables).to_csv(out / 'full_grid_search_results.csv', index=False)
    facts = {
        'target': target, 'frozen_development': int(before.Split.eq('Development').sum()),
        'frozen_fixed': int(before.Split.eq('Fixed_Test').sum()),
        'refit_development': len(cv_dev), 'refit_fixed': len(test_indices),
        'raw_features': len(features), 'frozen_encoded_features': len(before_names),
        'refit_encoded_features': len(after_names), 'original_split_file': str(split.relative_to(ROOT)),
        'original_split_sha256': hash_file(split), 'original_frozen_model_file': str(frozen_model.relative_to(ROOT)),
        'original_frozen_model_sha256': hash_file(frozen_model),
        'original_frozen_inference_max_absolute_difference': err,
        'refit_folds': {str(f): int(len(va)) for f, _, va in folds},
        'ANN_original_final_seeds': [seed, seed + 1, seed + 2],
        'categorical_features': cat, 'numeric_features': num, 'historical_target_scale': unit,
        'python': platform.python_version(), 'sklearn': sklearn.__version__, 'pandas': pd.__version__,
        'xgboost': xgboost.__version__, 'numpy': np.__version__, 'training_completed': True, 'baseline_retrain': args.corrected_inputs is None,
    }
    (out / 'replay_summary.json').write_text(json.dumps(facts, indent=2) + '\n', encoding='utf-8')
    print(results.loc[results.role.eq('Fixed_Test')].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
