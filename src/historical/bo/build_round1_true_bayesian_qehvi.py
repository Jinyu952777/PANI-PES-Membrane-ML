#!/usr/bin/env python3
"""Literature-informed constrained batch multi-objective Bayesian design.

Formal uncertainty comes from independent residual Gaussian processes. The
locked literature ANN ensembles are used only as non-zero prior mean functions.
The q=12 discrete batch is built by greedy fantasized Monte-Carlo EHVI.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.stats import norm, qmc
from sklearn.decomposition import TruncatedSVD
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "outputs/pani_dbsa_pes_batch_bayesian_round1_2026-09-11"
OUT = ROOT / "outputs/pani_dbsa_pes_true_qehvi_round1_2026-09-11"
SCRIPTS = ROOT / "hybrid model_UF/scripts"
SEED = 20260911
MC_SAMPLES = 4096
MIN_DISTANCE = 0.20
Q = 12
MIN_PER_GAP = 2
MAX_PER_GAP = 4


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x, float)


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
    sobol = qmc.Sobol(d=2, scramble=True, seed=SEED)
    u = np.clip(sobol.random_base2(int(np.log2(MC_SAMPLES))), 1e-12, 1-1e-12)
    z = norm.ppf(u)
    phys = design_distance(candidates)
    selected: list[int] = []
    p_fantasies: list[float] = []
    r_fantasies: list[float] = []
    trace = []
    initial_acq = None

    for step in range(1, Q + 1):
        p_delta, p_sd = posterior_with_fantasies(gp_p, xp_train, p_resid, xp_cand, selected, p_fantasies)
        r_delta, r_sd = posterior_with_fantasies(gp_r, xr_train, r_resid, xr_cand, selected, r_fantasies)
        p_mu = p_prior_z + p_delta
        r_mu = r_prior_z + r_delta
        fantasy_front = observed_front.copy()
        if selected:
            fantasy_front = np.vstack([fantasy_front, np.column_stack([p_mu[selected], r_mu[selected]])])
        acq, acq_se = mc_ehvi(p_mu, p_sd, r_mu, r_sd, fantasy_front, ref, z)
        if initial_acq is None: initial_acq = acq.copy()

        feasible = np.ones(len(candidates), dtype=bool)
        feasible[selected] = False
        if selected:
            mind = pairwise_distances(phys, phys[selected]).min(axis=1)
            feasible &= mind >= MIN_DISTANCE - 1e-12
        else:
            mind = np.full(len(candidates), np.nan)

        gap_counts = candidates.iloc[selected].Gap_um.value_counts().to_dict() if selected else {}
        feasible &= np.array([gap_counts.get(int(g), 0) < MAX_PER_GAP for g in candidates.Gap_um])
        remaining_slots = Q - len(selected)
        deficits = {g: max(0, MIN_PER_GAP-gap_counts.get(g, 0)) for g in [50,100,150,200]}
        total_deficit = sum(deficits.values())
        # Pure diversity constraint: when all remaining slots are needed to
        # reach the minimum per gap, qEHVI maximization is restricted to gaps
        # that still have a deficit. No manual role or quota score is added.
        coverage_forced = bool(total_deficit and remaining_slots == total_deficit)
        if coverage_forced:
            feasible &= candidates.Gap_um.isin([g for g,v in deficits.items() if v>0]).to_numpy()
        score = np.where(feasible, acq, -np.inf)
        idx = int(np.argmax(score))
        if not np.isfinite(score[idx]):
            raise RuntimeError(f"No feasible candidate at step {step}")
        selected.append(idx)
        p_fantasies.append(float(p_delta[idx]))
        r_fantasies.append(float(r_delta[idx]))
        trace.append({
            "Selection_step": step, "Candidate_ID": candidates.iloc[idx].Candidate_ID,
            "Acquisition_value_MC_EHVI": float(acq[idx]), "Acquisition_MC_SE": float(acq_se[idx]),
            "Posterior_mean_PWP_z": float(p_mu[idx]), "Posterior_SD_PWP_z": float(p_sd[idx]),
            "Posterior_mean_rejection_z": float(r_mu[idx]), "Posterior_SD_rejection_z": float(r_sd[idx]),
            "Minimum_distance_when_selected": None if step == 1 else float(mind[idx]),
            "Gap_coverage_constraint_active": coverage_forced,
            "Pareto_front_size_before_selection": int(len(pareto_front(fantasy_front, ref))),
            "Hypervolume_before_selection": hypervolume_2d(fantasy_front, ref),
        })
    return selected, pd.DataFrame(trace), initial_acq


def reason(row):
    pperf = "较高" if row.PWP_posterior_mean_percentile >= 0.67 else "中等" if row.PWP_posterior_mean_percentile >= 0.33 else "较低"
    rperf = "较高" if row.Rejection_posterior_mean_percentile >= 0.67 else "中等" if row.Rejection_posterior_mean_percentile >= 0.33 else "较低"
    unc = "较高" if row.Combined_uncertainty_percentile >= 0.67 else "中等" if row.Combined_uncertainty_percentile >= 0.33 else "较低"
    forced = "；本步同时触发尚未覆盖gap的硬约束" if row.Gap_coverage_constraint_active else ""
    return (f"第{int(row.Selection_step)}步在当前幻想后验下取得最高可行MC-EHVI；"
            f"PWP均值处于{pperf}区间，截留率均值处于{rperf}区间，联合后验不确定性{unc}{forced}。")


def plot_design(candidates, selected, old):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
                         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.7), sharex=True, sharey=True, constrained_layout=True)
    lo = np.log10(selected.Acquisition_value_MC_EHVI.clip(lower=1e-12))
    vmin, vmax = float(lo.min()), float(lo.max())
    for ax, g, letter in zip(axes, [50, 100, 150, 200], "abcd"):
        bg = candidates[candidates.Gap_um.eq(g)]
        ss = selected[selected.Gap_um.eq(g)]
        ax.scatter(bg.PANI_wt_pct, bg.PES_wt_pct, s=5, color="#DFEAEC", alpha=.38, linewidth=0, rasterized=True)
        sc = ax.scatter(ss.PANI_wt_pct, ss.PES_wt_pct, s=145, c=np.log10(ss.Acquisition_value_MC_EHVI.clip(lower=1e-12)),
                        cmap="viridis", vmin=vmin, vmax=vmax, marker="o", edgecolor="#222222", linewidth=.9, zorder=4)
        for z in ss.itertuples():
            ax.annotate(z.Design_ID, (z.PANI_wt_pct, z.PES_wt_pct), xytext=(5, 5), textcoords="offset points",
                        fontsize=8.3, weight="bold")
        ax.set_title(f"{letter}   Casting gap = {g} µm", loc="left", weight="bold")
        ax.set_xlim(.18, 2.07); ax.set_ylim(16.92, 19.08); ax.grid(color="#E7EEF0", lw=.6)
        ax.set_xlabel("PANI in casting dope (wt%)")
    axes[0].set_ylabel("PES in casting dope (wt%)")
    cb = fig.colorbar(sc, ax=axes, location="bottom", shrink=.48, pad=.16, aspect=35)
    cb.set_label("log10 acquisition value (MC-EHVI at selection step)")
    fig.suptitle("Literature-informed Bayesian-selected prospective formulations", weight="bold", y=1.03)
    for ext, dpi in [("png",600),("tiff",600),("pdf",None),("svg",None)]:
        fig.savefig(OUT/f"QEHVI_round1_12_design_distribution.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Direct old/new comparison; no role labels are used for the new design.
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.35), sharex=True, sharey=True, constrained_layout=True)
    for ax, g, letter in zip(axes, [50,100,150,200], "abcd"):
        oo, nn = old[old.Gap_um.eq(g)], selected[selected.Gap_um.eq(g)]
        ax.scatter(oo.PANI_wt_pct, oo.PES_wt_pct, s=80, facecolor="none", edgecolor="#8A9AA0", lw=1.2,
                   marker="o", label="Old heuristic batch")
        ax.scatter(nn.PANI_wt_pct, nn.PES_wt_pct, s=105, color="#3E9C8C", edgecolor="#222", lw=.8,
                   marker="o", label="New Bayesian batch")
        ax.set_title(f"{letter}   Gap = {g} µm", loc="left", weight="bold")
        ax.set_xlim(.18,2.07); ax.set_ylim(16.92,19.08); ax.grid(color="#E7EEF0",lw=.6)
        ax.set_xlabel("PANI (wt%)")
    axes[0].set_ylabel("PES (wt%)")
    h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Old uncertainty-aware design versus formal Bayesian batch",weight="bold",y=1.03)
    for ext,dpi in [("png",600),("pdf",None),("svg",None)]:
        fig.savefig(OUT/f"Old_vs_QEHVI_round1_designs.{ext}",dpi=dpi,bbox_inches="tight")
    plt.close(fig)


def style_xlsx(path):
    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes="A2"; ws.sheet_view.showGridLines=False; ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.fill=PatternFill("solid",fgColor="286F7A")
            cell.font=Font(name="Arial",size=10,bold=True,color="FFFFFF")
            cell.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font=Font(name="Arial",size=9.5)
                cell.alignment=Alignment(vertical="center",wrap_text=True)
                cell.border=Border(bottom=Side(style="thin",color="D4E0E2"))
        for c in range(1,ws.max_column+1):
            vals=[str(ws.cell(r,c).value or "") for r in range(1,min(ws.max_row,80)+1)]
            ws.column_dimensions[get_column_letter(c)].width=min(42,max(10,max(map(len,vals))+2))
        ws.row_dimensions[1].height=34
    wb.save(path)


def summarize_set(name, x):
    phys=design_distance(x); dist=pairwise_distances(phys); np.fill_diagonal(dist,np.nan)
    return {"Design":name,"N":len(x),"Gap_counts":json.dumps(x.Gap_um.value_counts().sort_index().to_dict()),
            "Unique_compositions":int(x[["PANI_wt_pct","PES_wt_pct"]].drop_duplicates().shape[0]),
            "Min_pairwise_distance":float(np.nanmin(dist)),"Median_pairwise_distance":float(np.nanmedian(dist)),
            "Mean_PWP":float(x.Pred_PWP_LMH_bar.mean()),"Mean_rejection":float(x.Pred_rejection_pct.mean()),
            "Mean_PWP_posterior_SD_log10":float(x.PWP_posterior_SD_log10.mean()),
            "Mean_rejection_posterior_SD_pctpt":float(x.Rejection_posterior_SD_pctpt.mean()),
            "Mean_initial_EHVI":float(x.Initial_single_point_MC_EHVI.mean())}


def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/"frozen_models").mkdir(exist_ok=True)
    old_builder=load_module(SCRIPTS/"build_round1_batch_bayesian_design.py","old_builder")
    psrc=load_module(SCRIPTS/"run_pwf_random_primary_four_models.py","qehvi_pwp")
    rsrc=load_module(SCRIPTS/"run_aqueous_rejection_four_models.py","qehvi_rej")
    pwp,pcat,pnum=psrc.load_data_and_features(); pfeatures=pcat+pnum
    rej=rsrc.load_dataset(); rfeatures=rsrc.CATEGORICAL+rsrc.NUMERIC
    cond=pd.read_csv(OLD/"frozen_data/Conductivity_literature_model_table.csv")
    cfeatures=[c for c in cond if c.startswith("f_")]
    design,px,rx,cx=old_builder.make_candidates(pfeatures,rfeatures,cfeatures)
    old_candidates=pd.read_csv(OLD/"all_3024_candidate_predictions.csv.gz")
    assert design.Candidate_ID.tolist()==old_candidates.Candidate_ID.tolist()

    pfull=joblib.load(OLD/"frozen_models/PWP_ANN25_all_literature_frozen.joblib")
    rfull=joblib.load(OLD/"frozen_models/Rejection_ANN25_all_literature_frozen.joblib")
    cfull=joblib.load(OLD/"frozen_models/Conductivity_SVR_all_literature_frozen.joblib")
    p_prior_candidate=weighted_prior(pfull,px)
    r_prior_candidate=weighted_prior(rfull,rx,clip=(0,100))

    # Cross-fitted literature predictions define honest residual observations.
    ppred=pd.read_csv(ROOT/"outputs/pwf_ann25_fixed_test_80_20_trial_2026-09-08/figures/PWF_fixed_test_plus_development_oof_source_data.csv")
    ppred=ppred[ppred.Model.eq("ANN25_Weighted")].sort_values("Row_Index")
    rpred=pd.read_csv(ROOT/"outputs/rejection_ann25_fixed_test_2026-09-02/fixed_test_plus_oof_predictions.csv")
    rpred=rpred[rpred.Model.eq("ANN25_Weighted")].sort_values("Row_Index")
    assert ppred.Row_Index.tolist()==list(range(len(pwp)))
    assert rpred.Row_Index.tolist()==list(range(len(rej)))

    p_center=float(pwp.log10_PWF.mean()); p_scale=float(pwp.log10_PWF.std(ddof=1))
    r_center=float(rej.y_rejection_pct.mean()); r_scale=float(rej.y_rejection_pct.std(ddof=1))
    p_prior_train_z=(ppred.Pred_log10_PWF.to_numpy()-p_center)/p_scale
    r_prior_train_z=(rpred.Pred_rejection_pct.to_numpy()-r_center)/r_scale
    p_y_z=(pwp.log10_PWF.to_numpy(float)-p_center)/p_scale
    r_y_z=(rej.y_rejection_pct.to_numpy(float)-r_center)/r_scale
    p_resid=p_y_z-p_prior_train_z; r_resid=r_y_z-r_prior_train_z
    p_prior_cand_z=(p_prior_candidate-p_center)/p_scale
    r_prior_cand_z=(r_prior_candidate-r_center)/r_scale

    print("Building model-consistent latent representations...",flush=True)
    xp_train,xp_cand,prep_p=build_representation(pfull["members"][0]["pipeline"]["prep"],pwp[pfeatures],px,"PWP")
    xr_train,xr_cand,prep_r=build_representation(rfull["members"][0]["pipeline"]["prep"],rej[rfeatures],rx,"Rejection")
    print("Fitting PWP residual Gaussian process...",flush=True)
    gp_p,gp_p_meta=fit_residual_gp(xp_train,p_resid)
    print("Fitting rejection residual Gaussian process...",flush=True)
    gp_r,gp_r_meta=fit_residual_gp(xr_train,r_resid)

    # Paired observed baseline exists for only 18 MgSO4 membranes from one DOI.
    mg=rej[rej.solute_name.eq("MgSO4")]
    paired=pwp[["id_DOI","id_sample","log10_PWF","PWF_LMH_bar"]].merge(
        mg[["id_DOI","id_sample","y_rejection_pct"]],on=["id_DOI","id_sample"],how="inner")
    paired=paired.drop_duplicates(["id_DOI","id_sample"])
    paired["PWP_z"]=(paired.log10_PWF-p_center)/p_scale
    paired["Rejection_z"]=(paired.y_rejection_pct-r_center)/r_scale
    observed=paired[["PWP_z","Rejection_z"]].to_numpy(float)
    span=np.ptp(observed,axis=0)
    ref=tuple(np.min(observed,axis=0)-0.10*np.where(span>0,span,1.0))

    print("Computing formal GP posterior over 3,024 candidates...",flush=True)
    pd0,ps0=gp_p.predict(xp_cand,return_std=True); rd0,rs0=gp_r.predict(xr_cand,return_std=True)
    pmean_z=p_prior_cand_z+pd0; rmean_z=r_prior_cand_z+rd0
    print("Selecting q=12 by greedy fantasized MC-qEHVI...",flush=True)
    selected_idx,trace,initial_acq=greedy_batch_qehvi(
        design,gp_p,gp_r,xp_train,xr_train,p_resid,r_resid,xp_cand,xr_cand,
        p_prior_cand_z,r_prior_cand_z,observed,ref)

    candidates=old_candidates.copy()
    candidates["GP_PWP_posterior_mean_log10"]=p_center+p_scale*pmean_z
    candidates["GP_PWP_posterior_SD_log10"]=p_scale*ps0
    candidates["GP_PWP_observation_noise_SD_log10"]=p_scale*np.sqrt(gp_p_meta["observation_noise_variance_standardized"])
    candidates["GP_PWP_posterior_mean_LMH_bar"]=10**candidates.GP_PWP_posterior_mean_log10
    candidates["GP_PWP_95CrI_low_LMH_bar"]=10**(candidates.GP_PWP_posterior_mean_log10-1.96*candidates.GP_PWP_posterior_SD_log10)
    candidates["GP_PWP_95CrI_high_LMH_bar"]=10**(candidates.GP_PWP_posterior_mean_log10+1.96*candidates.GP_PWP_posterior_SD_log10)
    candidates["GP_rejection_posterior_mean_pct"]=r_center+r_scale*rmean_z
    candidates["GP_rejection_posterior_SD_pctpt"]=r_scale*rs0
    candidates["GP_rejection_observation_noise_SD_pctpt"]=r_scale*np.sqrt(gp_r_meta["observation_noise_variance_standardized"])
    candidates["GP_rejection_95CrI_low_pct"]=(candidates.GP_rejection_posterior_mean_pct-1.96*candidates.GP_rejection_posterior_SD_pctpt).clip(0,100)
    candidates["GP_rejection_95CrI_high_pct"]=(candidates.GP_rejection_posterior_mean_pct+1.96*candidates.GP_rejection_posterior_SD_pctpt).clip(0,100)
    candidates["Initial_single_point_MC_EHVI"]=initial_acq
    candidates["PWP_posterior_mean_percentile"]=candidates.GP_PWP_posterior_mean_log10.rank(pct=True)
    candidates["Rejection_posterior_mean_percentile"]=candidates.GP_rejection_posterior_mean_pct.rank(pct=True)
    candidates["Combined_uncertainty_percentile"]=0.5*candidates.GP_PWP_posterior_SD_log10.rank(pct=True)+0.5*candidates.GP_rejection_posterior_SD_pctpt.rank(pct=True)

    final=candidates.iloc[selected_idx].copy().reset_index(drop=True)
    final.insert(0,"Design_ID",[f"BQ1-{i:02d}" for i in range(1,Q+1)])
    final=final.merge(trace,on="Candidate_ID",how="left",validate="one_to_one")
    final["Pred_log10_PWP"]=final.GP_PWP_posterior_mean_log10
    final["Pred_PWP_LMH_bar"]=final.GP_PWP_posterior_mean_LMH_bar
    final["PWP_posterior_SD_log10"]=final.GP_PWP_posterior_SD_log10
    final["Pred_rejection_pct"]=final.GP_rejection_posterior_mean_pct.clip(0,100)
    final["Rejection_posterior_SD_pctpt"]=final.GP_rejection_posterior_SD_pctpt
    final["Selection_reason_CN"]=final.apply(reason,axis=1)
    final["Definition"]="literature-informed Bayesian-selected prospective formulation"
    final["Freeze_status"]="FROZEN BEFORE EXPERIMENT; do not overwrite"

    # Map the old 12 points into the new GP posterior for an apples-to-apples comparison.
    old=pd.read_csv(OLD/"FROZEN_round1_12_predictions.csv")
    key=["PANI_wt_pct","PES_wt_pct","Gap_um"]
    old=old[key+["Design_ID","Selection_role"]].merge(candidates,on=key,how="left",validate="many_to_one")
    old["Pred_PWP_LMH_bar"]=old.GP_PWP_posterior_mean_LMH_bar
    old["Pred_rejection_pct"]=old.GP_rejection_posterior_mean_pct.clip(0,100)
    old["PWP_posterior_SD_log10"]=old.GP_PWP_posterior_SD_log10
    old["Rejection_posterior_SD_pctpt"]=old.GP_rejection_posterior_SD_pctpt
    newkeys=set(map(tuple,final[key].round(6).to_numpy()))
    old["Also_selected_by_new_qEHVI"]=[tuple(x) in newkeys for x in old[key].round(6).to_numpy()]
    overlap=int(old.Also_selected_by_new_qEHVI.sum())

    # Diversity audit.
    pxsel=design_distance(final); dm=pairwise_distances(pxsel); np.fill_diagonal(dm,np.nan)
    diversity=pd.DataFrame([{"N":Q,"Gap_counts":json.dumps(final.Gap_um.value_counts().sort_index().to_dict()),
                             "Unique_compositions":int(final[key[:2]].drop_duplicates().shape[0]),
                             "Minimum_pairwise_normalized_distance":float(np.nanmin(dm)),
                             "Median_pairwise_normalized_distance":float(np.nanmedian(dm)),
                             "Required_minimum_distance":MIN_DISTANCE,
                             "All_four_gap_levels_covered":set(final.Gap_um)=={50,100,150,200}}])
    comparison=pd.DataFrame([summarize_set("Old heuristic uncertainty-aware batch",old),
                             summarize_set("New formal GP + greedy MC-qEHVI batch",final)])
    comparison["Exact_overlap_N"]=overlap

    gpinfo=pd.DataFrame([
        {"Target":"PWP","Prior_mean":"locked 25-ANN full-literature ensemble mean",
         "Residual_observations":"124 cross-fitted/fixed-Test residuals on log10(PWP)",
         "Kernel":gp_p_meta["latent_kernel"],"Optimized_full_kernel":gp_p_meta["optimized_full_kernel"],
         "Observation_noise_variance_standardized":gp_p_meta["observation_noise_variance_standardized"],
         "Log_marginal_likelihood":gp_p_meta["optimized_log_marginal_likelihood"],
         "Target_center":p_center,"Target_scale":p_scale,**{f"Representation_{k}":v for k,v in prep_p.items() if not hasattr(v,'transform')}},
        {"Target":"MgSO4 rejection","Prior_mean":"locked 25-ANN full-literature ensemble mean",
         "Residual_observations":"159 cross-fitted/fixed-Test residuals with solute identity retained",
         "Kernel":gp_r_meta["latent_kernel"],"Optimized_full_kernel":gp_r_meta["optimized_full_kernel"],
         "Observation_noise_variance_standardized":gp_r_meta["observation_noise_variance_standardized"],
         "Log_marginal_likelihood":gp_r_meta["optimized_log_marginal_likelihood"],
         "Target_center":r_center,"Target_scale":r_scale,**{f"Representation_{k}":v for k,v in prep_r.items() if not hasattr(v,'transform')}},
    ])
    acquisition=pd.DataFrame([
        ["Acquisition","Greedy fantasized Monte-Carlo qEHVI (Kriging-believer batch construction)"],
        ["Objectives","maximize standardized log10(PWP) and standardized MgSO4 rejection; equal hypervolume axis scaling"],
        ["Reference point",json.dumps(ref)],
        ["Observed Pareto baseline",f"{len(paired)} paired PWP+MgSO4 observations from {paired.id_DOI.nunique()} DOI"],
        ["MC integration",f"{MC_SAMPLES} scrambled Sobol normal samples per candidate and batch step"],
        ["Batch size",Q],["Candidate count",len(candidates)],
        ["Hard constraints","PANI/PES bounds; gap in {50,100,150,200}; minimum normalized physical distance 0.20; 2-4 selections per gap"],
        ["Conductivity weight",0.0],
        ["qEHVI definition","E[max(0, HV(P union f(X_batch); r) - HV(P; r))]"],
        ["Greedy fantasy rule","After each selection, condition each GP on that point at its posterior mean, then maximize the next marginal MC-EHVI."],
    ],columns=["Parameter","Value"])

    final_cols=["Design_ID","Selection_step","Candidate_ID","PANI_wt_pct","PES_wt_pct","Gap_um","DBSA_wt_pct_of_casting_dope",
                "Pred_PWP_LMH_bar","PWP_posterior_SD_log10","GP_PWP_95CrI_low_LMH_bar","GP_PWP_95CrI_high_LMH_bar",
                "Pred_rejection_pct","Rejection_posterior_SD_pctpt","GP_rejection_95CrI_low_pct","GP_rejection_95CrI_high_pct",
                "Pred_conductivity_S_m","PWP_AD_ratio","Rejection_AD_ratio","Conductivity_AD_ratio",
                "Acquisition_value_MC_EHVI","Acquisition_MC_SE","Minimum_distance_when_selected",
                "Gap_coverage_constraint_active","Selection_reason_CN","Definition","Freeze_status"]
    final[final_cols].to_csv(OUT/"FROZEN_qEHVI_round1_12_formulations.csv",index=False)
    candidates.to_csv(OUT/"all_3024_GP_posterior_and_initial_EHVI.csv.gz",index=False,compression="gzip")
    trace.to_csv(OUT/"FROZEN_qEHVI_selection_trace.csv",index=False)
    paired.to_csv(OUT/"observed_paired_Pareto_baseline.csv",index=False)
    comparison.to_csv(OUT/"old_vs_new_design_summary.csv",index=False)
    old.to_csv(OUT/"old_12_recomputed_under_GP_posterior.csv",index=False)

    joblib.dump({"target":"PWP log10","prior_mean_model":pfull,"gp":gp_p,
                 "representation":prep_p,"target_center":p_center,"target_scale":p_scale,"gp_fit_meta":gp_p_meta,
                 "x_train":xp_train,"residual_train":p_resid},OUT/"frozen_models/PWP_residual_GP_frozen.joblib",compress=3)
    joblib.dump({"target":"MgSO4 rejection","prior_mean_model":rfull,"gp":gp_r,
                 "representation":prep_r,"target_center":r_center,"target_scale":r_scale,"gp_fit_meta":gp_r_meta,
                 "x_train":xr_train,"residual_train":r_resid},OUT/"frozen_models/Rejection_residual_GP_frozen.joblib",compress=3)
    joblib.dump(cfull,OUT/"frozen_models/Conductivity_SVR_auxiliary_frozen.joblib",compress=3)

    book=OUT/"PANI_DBSA_PES_true_batch_multiobjective_BO_round1_12.xlsx"
    with pd.ExcelWriter(book,engine="openpyxl") as w:
        final[final_cols].to_excel(w,"01_Final_12",index=False)
        trace.to_excel(w,"02_qEHVI_trace",index=False)
        gpinfo.to_excel(w,"03_GP_surrogates",index=False)
        acquisition.to_excel(w,"04_Acquisition",index=False)
        diversity.to_excel(w,"05_Diversity_audit",index=False)
        comparison.to_excel(w,"06_Old_vs_new",index=False)
        old.to_excel(w,"07_Old_12_under_new_GP",index=False)
        paired.to_excel(w,"08_Pareto_baseline",index=False)
        candidates.to_excel(w,"09_All_3024_candidates",index=False)
    style_xlsx(book)
    plot_design(candidates,final,old)

    tracked=[Path(__file__).resolve(),book,OUT/"FROZEN_qEHVI_round1_12_formulations.csv",
             OUT/"FROZEN_qEHVI_selection_trace.csv",OUT/"observed_paired_Pareto_baseline.csv",
             OUT/"frozen_models/PWP_residual_GP_frozen.joblib",OUT/"frozen_models/Rejection_residual_GP_frozen.joblib",
             OUT/"frozen_models/Conductivity_SVR_auxiliary_frozen.joblib"]
    manifest={"freeze_timestamp_utc":datetime.now(timezone.utc).isoformat(),
              "status":"LITERATURE_INFORMED_BAYESIAN_SELECTED_PROSPECTIVE_FORMULATIONS",
              "supersedes":str(OLD.relative_to(ROOT)),"random_seed":SEED,"q":Q,"mc_samples":MC_SAMPLES,
              "minimum_distance":MIN_DISTANCE,"minimum_per_gap":MIN_PER_GAP,"maximum_per_gap":MAX_PER_GAP,
              "candidate_count":len(candidates),"reference_point_standardized":ref,
              "conductivity_acquisition_weight":0.0,
              "prohibition":"Do not overwrite or update these predictions with round-1 measurements before prospective external-validation scoring.",
              "files":[{"path":str(p.relative_to(ROOT)),"sha256":sha256(p)} for p in tracked]}
    (OUT/"FROZEN_MANIFEST.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print("DONE",OUT,flush=True)
    print(final[final_cols].to_string(index=False),flush=True)
    print(comparison.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
