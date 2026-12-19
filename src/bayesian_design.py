#!/usr/bin/env python3
"""Publication-grouped ANN Gaussian-process residuals and constrained sequential MC-EHVI."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import warnings

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_squared_error, pairwise_distances
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train_models import ROOT, new_output_dir, pwp_ann, scaled_ann

INPUT_TEMPLATE = ROOT / "data/bo/candidate_template.json"
SEED = 20260911
OUTER_FOLDS = INNER_FOLDS = 5
MC_SAMPLES = 4096
Q = 12
MIN_DISTANCE = 0.20
MIN_COMPOSITION_DISTANCE = 0.15
MIN_PER_GAP, MAX_PER_GAP = 2, 4
N_JOBS = 2
ARCHS = [(f"ANN_D{d}_W{w}", d, w) for d in range(1, 6) for w in (5, 10, 15, 20, 25)]
VERSION = "round1_nested_doi_cf_qehvi_v1.1.0"


def make_candidates(pwf_features, rej_features):
    pani = np.round(np.arange(0.25, 2.0001, 0.05), 2)
    pes = np.round(np.arange(17.0, 19.0001, 0.10), 2)
    gaps = [50, 100, 150, 200]
    design = pd.DataFrame([(a, b, g) for g in gaps for a in pani for b in pes],
                          columns=["PANI_wt_pct", "PES_wt_pct", "Gap_um"])
    design.insert(0, "Candidate_ID", [f"C{i:04d}" for i in range(1, len(design) + 1)])

    payload = json.loads(INPUT_TEMPLATE.read_text(encoding="utf-8"))
    p0 = payload["pwf_rows"][0]
    r0 = payload["rejection_rows"][0]
    prows, rrows = [], []
    for z in design.itertuples(index=False):
        common = {
            "x_material_source": "PURCHASED", "x_oxidant_APS": 0,
            "x_polymerization_temp_C": np.nan, "x_polymerization_time_h": np.nan,
            "x_nips_gap_um": float(z.Gap_um), "base_amount_value": float(z.PES_wt_pct),
            "conductive_amount_value": float(z.PANI_wt_pct),
            "amount_canonical_total_polymer_wt_pct": float(z.PES_wt_pct + z.PANI_wt_pct),
            "amount_canonical_conductive_total_dope_wt_pct": float(z.PANI_wt_pct),
            "amount_canonical_conductive_polymer_fraction_pct": float(100*z.PANI_wt_pct/(z.PES_wt_pct+z.PANI_wt_pct)),
        }
        p = dict(p0); p.update(common); prows.append(p)
        r = dict(r0); r.update({k: v for k, v in common.items() if k in r})
        r.update({"x_base_content_raw": float(z.PES_wt_pct),
                  "x_conductive_amount_raw": float(z.PANI_wt_pct),
                  "x_total_polymer_wt_pct": float(z.PES_wt_pct + z.PANI_wt_pct),
                  "x_conductive_total_dope_wt_pct": float(z.PANI_wt_pct),
                  "x_conductive_polymer_fraction_pct": float(100*z.PANI_wt_pct/(z.PES_wt_pct+z.PANI_wt_pct))})
        rrows.append(r)
    return design, pd.DataFrame(prows)[pwf_features], pd.DataFrame(rrows)[rej_features]

def weighted_prior(bundle, X, clip=None):
    by_arch: dict[str, list[np.ndarray]] = {}
    for member in bundle["members"]:
        p = np.asarray(member["pipeline"].predict(X), float)
        if clip is not None:
            p = np.clip(p, *clip)
        by_arch.setdefault(member["architecture"], []).append(p)
    order = bundle["architecture_order"]
    weights = np.asarray(bundle.get("architecture_weights", bundle.get("weights")), float)
    matrix = np.column_stack([np.mean(by_arch[a], axis=0) for a in order])
    return matrix @ weights

def physical_features(df, task):
    if task == "PWP":
        cols = ["conductive_amount_value", "base_amount_value", "x_nips_gap_um"]
        route = (df.x_material_family.eq("PANI") & df.x_matrix_family.eq("PES") &
                 df.x_network_route.eq("BLENDED_COMPOSITE")).astype(float).to_numpy()
    else:
        cols = ["x_conductive_amount_raw", "x_base_content_raw", "x_nips_gap_um"]
        route = (df.x_material_family.eq("PANI") & df.x_matrix_family.eq("PES") &
                 df.x_network_route.eq("BLENDED_COMPOSITE") & df.solute_name.eq("MgSO4")).astype(float).to_numpy()
    raw = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in cols])
    missing = np.isnan(raw).astype(float)
    bounds = np.array([[0.25, 2.0], [17.0, 19.0], [50.0, 200.0]])
    scaled = (raw - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    scaled[np.isnan(scaled)] = 0.5
    return np.column_stack([scaled, missing, route])

def build_representation(prep, train_frame, candidate_frame, task, n_svd=10):
    ztrain = prep.transform(train_frame)
    zcand = prep.transform(candidate_frame)
    ncomp = min(n_svd, ztrain.shape[1] - 1, ztrain.shape[0] - 1)
    svd = TruncatedSVD(n_components=ncomp, random_state=SEED)
    latent_train = svd.fit_transform(ztrain)
    latent_cand = svd.transform(zcand)
    phys_train = physical_features(train_frame, task)
    phys_cand = physical_features(candidate_frame, task)
    scaler = StandardScaler().fit(np.column_stack([latent_train, phys_train]))
    xtrain = scaler.transform(np.column_stack([latent_train, phys_train]))
    xcand = scaler.transform(np.column_stack([latent_cand, phys_cand]))
    return xtrain, xcand, {"svd": svd, "scaler": scaler,
                            "svd_explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
                            "latent_dimensions": int(xtrain.shape[1])}

def fit_residual_gp(x, residual):
    d = x.shape[1]
    kernel = (ConstantKernel(1.0, (1e-2, 1e2)) *
              Matern(length_scale=np.ones(d), length_scale_bounds=(0.08, 40.0), nu=2.5) +
              WhiteKernel(noise_level=0.08, noise_level_bounds=(1e-4, 2.0)))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=False,
                                  n_restarts_optimizer=1, random_state=SEED)
    gp.fit(x, residual)
    # Separate reducible latent-function uncertainty from irreducible
    # observation noise. qEHVI must use the latent posterior, otherwise a large
    # constant noise term is incorrectly rewarded as information gain.
    noise = float(gp.kernel_.k2.noise_level)
    latent = GaussianProcessRegressor(kernel=gp.kernel_.k1, alpha=noise + 1e-8,
                                      normalize_y=False, optimizer=None,
                                      random_state=SEED)
    latent.fit(x, residual)
    meta = {"optimized_full_kernel": str(gp.kernel_),
            "latent_kernel": str(latent.kernel_),
            "observation_noise_variance_standardized": noise,
            "optimized_log_marginal_likelihood": float(gp.log_marginal_likelihood_value_)}
    return latent, meta

def posterior_with_fantasies(base_gp, xtrain, residual, xcand, selected, selected_residual_means):
    if not selected:
        return base_gp.predict(xcand, return_std=True)
    xa = np.vstack([xtrain, xcand[selected]])
    ya = np.concatenate([residual, np.asarray(selected_residual_means, float)])
    gp = GaussianProcessRegressor(kernel=base_gp.kernel_, alpha=base_gp.alpha,
                                  normalize_y=False, optimizer=None, random_state=SEED)
    gp.fit(xa, ya)
    return gp.predict(xcand, return_std=True)

def pareto_front(points, ref):
    p = np.asarray(points, float)
    p = p[np.all(p > np.asarray(ref), axis=1)]
    if len(p) == 0:
        return np.empty((0, 2))
    keep = np.ones(len(p), dtype=bool)
    for i in range(len(p)):
        dominates = np.all(p >= p[i], axis=1) & np.any(p > p[i], axis=1)
        if np.any(dominates): keep[i] = False
    f = p[keep]
    return f[np.argsort(f[:, 0])]

def hypervolume_2d(front, ref):
    front = pareto_front(front, ref)
    prev, hv = ref[0], 0.0
    for x, y in front:
        hv += max(x - prev, 0) * max(y - ref[1], 0)
        prev = max(prev, x)
    return float(hv)

def mc_ehvi(mu1, sd1, mu2, sd2, front, ref, z):
    """Marginal MC-EHVI for all candidates against a deterministic front."""
    a = mu1[None, :] + z[:, [0]] * sd1[None, :]
    b = mu2[None, :] + z[:, [1]] * sd2[None, :]
    a = np.maximum(a, ref[0]); b = np.maximum(b, ref[1])
    f = pareto_front(front, ref)
    imp = np.zeros_like(a)
    prev = ref[0]
    for x, y in f:
        width = np.maximum(np.minimum(a, x) - prev, 0)
        imp += width * np.maximum(b - y, 0)
        prev = x
    imp += np.maximum(a - prev, 0) * np.maximum(b - ref[1], 0)
    return imp.mean(axis=0), imp.std(axis=0, ddof=1) / np.sqrt(len(z))

def design_distance(df):
    x = df[["PANI_wt_pct", "PES_wt_pct", "Gap_um"]].to_numpy(float)
    x[:, 0] = (x[:, 0] - 0.25) / 1.75
    x[:, 1] = (x[:, 1] - 17.0) / 2.0
    x[:, 2] = (x[:, 2] - 50.0) / 150.0
    return x

def greedy_batch_qehvi(candidates, gp_p, gp_r, xp_train, xr_train,
                       p_resid, r_resid, xp_cand, xr_cand,
                       p_prior_z, r_prior_z, observed_front, ref):
    """Greedy fantasized discrete qEHVI with experimental diversity constraints.

    The acquisition value alone ranks all feasible candidates.  Constraints do
    not add a heuristic score: they only exclude already selected, overly close,
    or gap-quota-infeasible candidates.  A separate PANI/PES distance prevents
    a change in gap alone from being counted as sufficient formulation diversity.
    """
    from scipy.stats import norm, qmc

    sobol = qmc.Sobol(d=2, scramble=True, seed=SEED)
    u = np.clip(sobol.random_base2(int(np.log2(MC_SAMPLES))), 1e-12, 1 - 1e-12)
    z = norm.ppf(u)
    phys = design_distance(candidates)
    comp = phys[:, :2]
    selected, p_fantasies, r_fantasies, trace = [], [], [], []
    initial_acq = None

    for step in range(1, Q + 1):
        p_delta, p_sd = posterior_with_fantasies(
            gp_p, xp_train, p_resid, xp_cand, selected, p_fantasies)
        r_delta, r_sd = posterior_with_fantasies(
            gp_r, xr_train, r_resid, xr_cand, selected, r_fantasies)
        p_mu, r_mu = p_prior_z + p_delta, r_prior_z + r_delta
        fantasy_front = observed_front.copy()
        if selected:
            fantasy_front = np.vstack([
                fantasy_front, np.column_stack([p_mu[selected], r_mu[selected]])])
        acq, acq_se = mc_ehvi(
            p_mu, p_sd, r_mu, r_sd, fantasy_front, ref, z)
        if initial_acq is None:
            initial_acq = acq.copy()

        feasible = np.ones(len(candidates), dtype=bool)
        feasible[selected] = False
        if selected:
            mind = pairwise_distances(phys, phys[selected]).min(axis=1)
            mind_comp = pairwise_distances(comp, comp[selected]).min(axis=1)
            feasible &= mind >= MIN_DISTANCE - 1e-12
            feasible &= mind_comp >= MIN_COMPOSITION_DISTANCE - 1e-12
        else:
            mind = np.full(len(candidates), np.nan)
            mind_comp = np.full(len(candidates), np.nan)

        gap_counts = candidates.iloc[selected].Gap_um.value_counts().to_dict() if selected else {}
        feasible &= np.array([
            gap_counts.get(int(g), 0) < MAX_PER_GAP for g in candidates.Gap_um])
        remaining_slots = Q - len(selected)
        deficits = {g: max(0, MIN_PER_GAP - gap_counts.get(g, 0))
                    for g in [50, 100, 150, 200]}
        total_deficit = sum(deficits.values())
        coverage_forced = bool(total_deficit and remaining_slots == total_deficit)
        if coverage_forced:
            feasible &= candidates.Gap_um.isin(
                [g for g, value in deficits.items() if value > 0]).to_numpy()

        score = np.where(feasible, acq, -np.inf)
        idx = int(np.argmax(score))
        if not np.isfinite(score[idx]):
            raise RuntimeError(f"No feasible candidate at step {step}")
        selected.append(idx)
        p_fantasies.append(float(p_delta[idx]))
        r_fantasies.append(float(r_delta[idx]))
        trace.append({
            "Selection_step": step,
            "Candidate_ID": candidates.iloc[idx].Candidate_ID,
            "Acquisition_value_MC_EHVI": float(acq[idx]),
            "Acquisition_MC_SE": float(acq_se[idx]),
            "Posterior_mean_PWP_z": float(p_mu[idx]),
            "Posterior_SD_PWP_z": float(p_sd[idx]),
            "Posterior_mean_rejection_z": float(r_mu[idx]),
            "Posterior_SD_rejection_z": float(r_sd[idx]),
            "Minimum_distance_when_selected": None if step == 1 else float(mind[idx]),
            "Minimum_composition_distance_when_selected": (
                None if step == 1 else float(mind_comp[idx])),
            "Gap_coverage_constraint_active": coverage_forced,
            "Pareto_front_size_before_selection": int(
                len(pareto_front(fantasy_front, ref))),
            "Hypervolume_before_selection": hypervolume_2d(fantasy_front, ref),
        })
    return selected, pd.DataFrame(trace), initial_acq

def safe_rmse(y, pred):
    return float(np.sqrt(mean_squared_error(y, pred)))

def splits_by_doi(n, y, groups, folds, seed):
    unique = np.unique(groups)
    if len(unique) < folds:
        raise ValueError(f"Only {len(unique)} DOI groups for {folds} folds")
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.arange(n), y, groups))

def fit_predict(factory, x_train, y_train, x_pred, seed, clip=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = factory(seed)
        model.fit(x_train, y_train)
    pred = np.asarray(model.predict(x_pred), float)
    if clip is not None:
        pred = np.clip(pred, *clip)
    return model, pred

def inner_architecture_predictions(X, y, groups, factory_for_arch, seed_base, clip=None):
    inner = splits_by_doi(len(y), y, groups, INNER_FOLDS, seed_base)

    def one_arch(aidx, name, depth, width):
        pred = np.full(len(y), np.nan)
        for ifold, (tr, va) in enumerate(inner, 1):
            seed = seed_base + 1000 * (aidx + 1) + ifold
            _, p = fit_predict(
                lambda s: factory_for_arch(depth, width, s),
                X.iloc[tr], y[tr], X.iloc[va], seed, clip,
            )
            pred[va] = p
        if np.isnan(pred).any():
            raise AssertionError(f"Incomplete inner OOF prediction for {name}")
        return name, pred, safe_rmse(y, pred)

    results = Parallel(n_jobs=N_JOBS, prefer="threads")(
        delayed(one_arch)(aidx, name, depth, width)
        for aidx, (name, depth, width) in enumerate(ARCHS)
    )
    matrix = np.column_stack([r[1] for r in results])
    rmses = np.asarray([r[2] for r in results], float)
    inverse = 1.0 / np.maximum(rmses, 1e-8) ** 2
    weights = inverse / inverse.sum()
    return matrix, rmses, weights

def outer_architecture_predictions(X_train, y_train, X_test, factory_for_arch,
                                   seed_base, clip=None, return_models=False):
    def one_arch(aidx, name, depth, width):
        seed = seed_base + 1000 * (aidx + 1)
        model, pred = fit_predict(
            lambda s: factory_for_arch(depth, width, s),
            X_train, y_train, X_test, seed, clip,
        )
        return name, model, pred, seed

    results = Parallel(n_jobs=N_JOBS, prefer="threads")(
        delayed(one_arch)(aidx, name, depth, width)
        for aidx, (name, depth, width) in enumerate(ARCHS)
    )
    matrix = np.column_stack([r[2] for r in results])
    models = [r[1] for r in results] if return_models else None
    seeds = [r[3] for r in results]
    return matrix, models, seeds

def nested_doi_crossfit(target, df, X, y, factory_for_arch, clip=None):
    groups = df["id_DOI"].astype(str).to_numpy()
    offset = 100000 if target == "PWP" else 200000
    outer = splits_by_doi(len(y), y, groups, OUTER_FOLDS, SEED + offset)
    cf = np.full(len(y), np.nan)
    fold_assignment = np.full(len(y), -1, int)
    weight_rows, audit_rows = [], []

    for ofold, (tr, te) in enumerate(outer, 1):
        train_doi, test_doi = set(groups[tr]), set(groups[te])
        overlap = train_doi & test_doi
        if overlap:
            raise AssertionError(f"{target} DOI leakage in outer fold {ofold}: {overlap}")
        inner_seed = SEED + offset + ofold * 10000 + 101
        _, rmses, weights = inner_architecture_predictions(
            X.iloc[tr], y[tr], groups[tr], factory_for_arch, inner_seed, clip,
        )
        outer_seed = SEED + offset + ofold * 10000 + 501
        matrix, _, seeds = outer_architecture_predictions(
            X.iloc[tr], y[tr], X.iloc[te], factory_for_arch, outer_seed, clip,
        )
        pred = matrix @ weights
        if clip is not None:
            pred = np.clip(pred, *clip)
        cf[te] = pred
        fold_assignment[te] = ofold
        for (name, depth, width), rmse, weight, model_seed in zip(ARCHS, rmses, weights, seeds):
            weight_rows.append({
                "Target": target, "Outer_fold": ofold, "Architecture": name,
                "Depth": depth, "Width": width, "Inner_grouped_RMSE": rmse,
                "Ensemble_weight": weight, "Outer_model_seed": model_seed,
                "Inner_seed_base": inner_seed,
            })
        audit_rows.append({
            "Target": target, "Outer_fold": ofold,
            "Outer_train_n": len(tr), "Outer_holdout_n": len(te),
            "Outer_train_DOI_n": len(train_doi), "Outer_holdout_DOI_n": len(test_doi),
            "DOI_overlap_n": len(overlap),
            "Heldout_DOIs": " | ".join(sorted(test_doi)),
            "Inner_folds": INNER_FOLDS, "Weight_sum": float(weights.sum()),
            "Prediction_n": int(len(pred)), "Prediction_missing_n": int(np.isnan(pred).sum()),
            "Inner_seed_base": inner_seed, "Outer_seed_base": outer_seed,
        })
        print(f"{target}: completed outer DOI fold {ofold}/{OUTER_FOLDS} "
              f"({len(te)} rows; {len(test_doi)} held-out DOI)", flush=True)

    if np.isnan(cf).any() or np.any(fold_assignment < 1):
        raise AssertionError(f"{target} cross-fitting is incomplete")
    pred_table = pd.DataFrame({
        "Target": target, "Row_Index": np.arange(len(df)),
        "id_DOI": groups, "Outer_fold": fold_assignment,
        "Observed": y, "Cross_fitted_prediction": cf,
        "Residual_observed_minus_CF": y - cf,
        "Prediction_role": "Nested_DOI_grouped_cross_fitted",
    })
    for col in ["Model_Row_ID", "id_row", "id_sample", "solute_name"]:
        if col in df:
            pred_table[col] = df[col].to_numpy()
    return cf, pred_table, pd.DataFrame(weight_rows), pd.DataFrame(audit_rows)

def fit_full_prior(target, df, X, y, candidate_X, factory_for_arch, clip=None):
    groups = df["id_DOI"].astype(str).to_numpy()
    offset = 300000 if target == "PWP" else 400000
    inner_seed = SEED + offset + 101
    _, rmses, weights = inner_architecture_predictions(
        X, y, groups, factory_for_arch, inner_seed, clip,
    )
    final_seed = SEED + offset + 501
    matrix, models, seeds = outer_architecture_predictions(
        X, y, candidate_X, factory_for_arch, final_seed, clip, return_models=True,
    )
    prior = matrix @ weights
    if clip is not None:
        prior = np.clip(prior, *clip)
    members, rows = [], []
    for (name, depth, width), rmse, weight, model, model_seed in zip(
            ARCHS, rmses, weights, models, seeds):
        members.append({
            "architecture": name, "depth": depth, "width": width,
            "weight": float(weight), "pipeline": model, "seed": int(model_seed),
        })
        rows.append({
            "Target": target, "Architecture": name, "Depth": depth, "Width": width,
            "Full_data_inner_grouped_RMSE": rmse, "Final_ensemble_weight": weight,
            "Final_model_seed": model_seed, "Inner_seed_base": inner_seed,
        })
    bundle = {
        "version": VERSION, "target": target,
        "training_role": "prospective prior mean trained after nested cross-fitting",
        "architecture_order": [a[0] for a in ARCHS],
        "architecture_weights": weights.tolist(), "members": members,
        "group_variable": "id_DOI", "inner_folds": INNER_FOLDS,
        "inner_seed_base": inner_seed, "final_seed_base": final_seed,
    }
    return prior, bundle, pd.DataFrame(rows)

def run_design(args):
    args.out = new_output_dir(args.out)
    evidence = ROOT / "results/bo"
    models = ROOT / "models/bo"
    tables = {}
    features = {}
    for task in ("PWP", "Rejection"):
        folder = args.corrected_inputs or ROOT / "data/model_inputs"
        df = pd.read_csv(folder/f"{task}.csv",float_precision="round_trip")
        config = json.loads((ROOT/"data/model_inputs"/f"{task}_features.json").read_text())
        features[task] = config["categorical_features"] + config["numeric_features"]
        tables[task] = df
    design, px, rx = make_candidates(features["PWP"], features["Rejection"])
    archived = pd.read_csv(evidence/"FROZEN_all_3024_candidate_posteriors.csv.gz")
    assert design.Candidate_ID.tolist() == archived.Candidate_ID.tolist()
    assert np.array_equal(design.iloc[:,1:].to_numpy(), archived[design.columns[1:]].to_numpy())
    result = {}
    for task, candidate, clip in [("PWP", px, None), ("Rejection", rx, (0.,100.))]:
        df = tables[task]
        X, y = df[features[task]], df.response_model_scale.to_numpy(float)
        center, scale = y.mean(), y.std(ddof=1)
        if args.refit:
            config = json.loads((ROOT/"data/model_inputs"/f"{task}_features.json").read_text())
            if task == "PWP":
                factory = lambda d,w,s: pwp_ann(config["categorical_features"], config["numeric_features"],d,w,s)
            else:
                factory = lambda d,w,s: scaled_ann(config["categorical_features"], config["numeric_features"],d,w,s)
            cf, cf_table, outer_weights, audit = nested_doi_crossfit(task, df, X, y, factory, clip)
            prior, bundle, weights = fit_full_prior(task, df, X, y, candidate, factory, clip)
            prep = bundle["members"][0]["pipeline"]["prep"]
            xtrain, xcand, representation = build_representation(prep, X, candidate, task)
            resid = (y - cf)/scale
            gp, gp_meta = fit_residual_gp(xtrain, resid)
            joblib.dump(bundle, args.out / f"{task}_prior.joblib", compress=3)
            for frame, suffix in [(cf_table,"crossfit"),(outer_weights,"outer_weights"),(audit,"DOI_audit"),(weights,"full_weights")]:
                frame.to_csv(args.out/f"{task}_{suffix}.csv",index=False)
        else:
            bundle = joblib.load(models/f"{task}_full_25ANN_prior_frozen.joblib")
            payload = joblib.load(models/f"{task}_nested_CF_residual_GP_frozen.joblib")
            np.testing.assert_allclose([center,scale],[payload["target_center"],payload["target_scale"]],rtol=1e-12)
            prior = weighted_prior(bundle,candidate,clip)
            prep = bundle["members"][0]["pipeline"]["prep"]
            rep = payload["representation"]
            def transform(frame):
                latent = rep["svd"].transform(prep.transform(frame))
                return rep["scaler"].transform(np.column_stack([latent,physical_features(frame,task)]))
            xtrain = payload["x_train"]
            np.testing.assert_allclose(transform(X),xtrain,rtol=1e-8,atol=1e-8)
            xcand = transform(candidate)
            resid = payload["nested_crossfitted_residual_standardized"]
            cf = pd.read_csv(evidence/f"{task}_nested_DOI_crossfitted_residuals.csv")
            np.testing.assert_allclose((y-cf.Cross_fitted_prediction)/scale,resid,rtol=1e-10,atol=1e-10)
            assert (cf.Outer_fold.groupby(cf.id_DOI).nunique()==1).all()
            gp = payload["gp"]
        delta, sd = gp.predict(xcand,return_std=True)
        result[task] = (gp,xtrain,resid,xcand,(prior-center)/scale,center,scale,prior,delta,sd)
        suffix = "log10_PWP" if task=="PWP" else "rejection_pct"
        if not args.refit:
            np.testing.assert_allclose(prior,archived[f"ANN_prior_mean_{suffix}"],atol=2e-8,rtol=2e-8)
            corrected = prior+scale*delta
            if task=="Rejection":
                corrected = np.clip(corrected,0,100)
            np.testing.assert_allclose(corrected,archived[f"Posterior_mean_{suffix}"],atol=2e-7,rtol=2e-8)
    p,r = result["PWP"],result["Rejection"]
    paired = tables["PWP"][["id_DOI","id_sample","response_model_scale"]].merge(
        tables["Rejection"].loc[tables["Rejection"].solute_name.eq("MgSO4"),["id_DOI","id_sample","response_model_scale"]],
        on=["id_DOI","id_sample"],suffixes=("_p","_r")).drop_duplicates(["id_DOI","id_sample"])
    observed = np.column_stack([(paired.response_model_scale_p-p[5])/p[6],(paired.response_model_scale_r-r[5])/r[6]])
    archived_pairs = pd.read_csv(evidence/"observed_paired_Pareto_baseline.csv")
    if args.corrected_inputs is None:
        np.testing.assert_allclose(observed,archived_pairs[["PWP_z","Rejection_z"]],rtol=1e-10,atol=1e-10)
    span = np.ptp(observed,axis=0)
    ref = tuple(np.min(observed,axis=0)-0.10*np.where(span>0,span,1.0))
    if args.corrected_inputs is not None:
        fixed = pd.read_csv(evidence / "FROZEN_formal_round1_12_formulations.csv").sort_values("Selection_step")
        ix = pd.Index(design.Candidate_ID).get_indexer(fixed.Candidate_ID)
        assert len(ix) == 12 and (ix >= 0).all()
        frame = design.iloc[ix].copy()
        frame["PWP_ANN_log10"] = p[7][ix]
        frame["PWP_GP_log10"] = p[7][ix] + p[6] * p[8][ix]
        frame["Rejection_ANN_pct"] = r[7][ix]
        frame["Rejection_GP_pct"] = np.clip(r[7][ix] + r[6] * r[8][ix], 0, 100)
        frame.to_csv(args.out / "fixed12_corrected_predictions.csv", index=False)
        print("Corrected-model sensitivity on the original 12 formulations.")
        return
    selected,trace,acq = greedy_batch_qehvi(design,p[0],r[0],p[1],r[1],p[2],r[2],p[3],r[3],p[4],r[4],observed,ref)
    frozen_trace = pd.read_csv(evidence/"FROZEN_greedy_qEHVI_selection_trajectory.csv")
    same = trace.Candidate_ID.tolist()==frozen_trace.Candidate_ID.tolist()
    if not args.refit:
        assert same, (trace.Candidate_ID.tolist(),frozen_trace.Candidate_ID.tolist())
        np.testing.assert_allclose(acq,archived.Initial_single_point_MC_EHVI,rtol=1e-7,atol=1e-8)
        num = trace.select_dtypes(include="number").columns
        np.testing.assert_allclose(trace[num],frozen_trace[num],rtol=1e-7,atol=1e-8,equal_nan=True)
    trace.to_csv(args.out/"selection.csv",index=False)
    design.iloc[selected].to_csv(args.out/"selected_formulations.csv",index=False)
    print(json.dumps({"candidates":len(design),"selected":len(selected),"matches_historical_selection":same,"refit":args.refit,"reference_point":ref},indent=2))


def run_random(args):
    args.out = new_output_dir(args.out)
    folder=ROOT/"results/bo"
    archive=folder/"random_sampling"
    c=pd.read_csv(folder/"FROZEN_all_3024_candidate_posteriors.csv.gz")
    formal=pd.read_csv(folder/"FROZEN_formal_round1_12_formulations.csv").sort_values("Selection_step")
    paired=pd.read_csv(folder/"observed_paired_Pareto_baseline.csv")[["PWP_z","Rejection_z"]].to_numpy()
    ref=np.array([-2.2836707610,-1.2584998895])
    np.testing.assert_allclose(np.min(paired,axis=0)-.1*np.ptp(paired,axis=0),ref,atol=5e-10,rtol=0)
    y=[pd.read_csv(folder/f"{t}_nested_DOI_crossfitted_residuals.csv").Observed for t in ("PWP","Rejection")]
    objective=np.column_stack([(c.Posterior_mean_log10_PWP-y[0].mean())/y[0].std(ddof=1),
                               (c.Posterior_mean_rejection_pct-y[1].mean())/y[1].std(ddof=1)])
    x=(c[["PANI_wt_pct","PES_wt_pct","Gap_um"]].to_numpy()-[.25,17,50])/[1.75,2,150]
    compat=(cdist(x,x)>=.20-1e-12)&(cdist(x[:,:2],x[:,:2])>=.15-1e-12)
    gap=(c.Gap_um.to_numpy(int)//50)-1
    ids=c.Candidate_ID.to_numpy()
    registry=pd.read_csv(archive/"random_seed_registry.csv")
    saved=pd.read_csv(archive/"random_40000_selected_formulations.csv.gz")
    assert len(registry)==registry.Random_seed.nunique()==40000 and len(saved)==480000
    assert saved.Run_ID.to_numpy().reshape(-1,12)[:,0].tolist()==registry.Run_ID.tolist()
    generated=np.empty((len(registry),12),int)
    # Vectorized gap quotas implement the original select_one() logic.
    for i,seed in enumerate(registry.Random_seed):
        rng=np.random.default_rng(int(seed))
        allowed=np.ones(len(c),bool)
        counts=np.zeros(4,int)
        for step in range(12):
            deficit=np.maximum(2-counts,0)
            mask=allowed & (counts[gap]<4) & (deficit.sum()-(deficit[gap]>0)<=11-step)
            selected=int(rng.choice(np.flatnonzero(mask)))
            generated[i,step]=selected
            counts[gap[selected]]+=1
            allowed &= compat[:,selected]
        assert np.all((counts>=2)&(counts<=4))
    assert np.array_equal(ids[generated].ravel(),saved.Candidate_ID.to_numpy())
    def hv(points):
        # Sweep from right to left, retaining the running maximum rejection.
        points=np.maximum(points-ref,0)
        order=np.argsort(points[:,:,0],axis=1)[:,::-1]
        x=np.take_along_axis(points[:,:,0],order,axis=1)
        y=np.take_along_axis(points[:,:,1],order,axis=1)
        widths=x-np.column_stack([x[:,1:],np.zeros(len(x))])
        return (widths*np.maximum.accumulate(y,axis=1)).sum(axis=1)
    pts=objective[generated]
    curve=np.column_stack([hv(pts[:,:k]) for k in range(1,13)])
    np.testing.assert_allclose(curve.ravel(),saved.Cumulative_selected_batch_HV,atol=1e-10,rtol=1e-10)
    bo=objective[pd.Index(ids).get_indexer(formal.Candidate_ID)]
    bo_hv=hv(bo[None,:,:])[0]
    summary=pd.read_csv(archive/"random_distribution_summary.csv").iloc[0]
    np.testing.assert_allclose([bo_hv,curve[:,-1].mean()],[summary.Original_BO_final_HV,summary.Mean_final_HV],atol=1e-10)
    percentile=100*np.mean(curve[:,-1]<=bo_hv+1e-15)
    np.testing.assert_allclose(percentile,summary.BO_percentile_among_random_pct,atol=1e-10)
    pd.DataFrame({"Run_ID":registry.Run_ID,"Final_HV":curve[:,-1]}).to_csv(args.out/"random_HV.csv",index=False)
    print(f"Verified all 480000 choices and cumulative HVs. BO HV={bo_hv:.8f}; percentile={percentile:.4f}%.")




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random", action="store_true", help="Evaluate the constrained random benchmark")
    parser.add_argument("--refit", action="store_true", help="Repeat the original DOI-grouped model fitting")
    parser.add_argument("--corrected-inputs", type=Path, help="Evaluate corrected predictions for the original 12 formulations")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.corrected_inputs is not None and (args.random or not args.refit):
        parser.error("Corrected inputs require --refit and cannot be combined with the frozen random benchmark")
    args.out = args.out or ROOT / "runs" / ("random_benchmark" if args.random else "bo")
    with threadpool_limits(limits=1):
        (run_random if args.random else run_design)(args)


if __name__ == "__main__":
    main()
