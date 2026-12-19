#!/usr/bin/env python3
"""Freeze literature models and build round-1 constrained batch design.

The design is prospective: predictions are written once from literature-only
models. Experimental results must never overwrite these files.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import warnings
from copy import deepcopy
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
from sklearn.base import clone
from sklearn.metrics import pairwise_distances


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/pani_dbsa_pes_batch_bayesian_round1_2026-09-11"
SCRIPTS = ROOT / "hybrid model_UF/scripts"
SEED = 20260911

PWP_LOCK = ROOT / "outputs/pwf_ann25_fixed_test_80_20_trial_2026-09-08/models/PWP_ANN25_weighted_locked_80_20.joblib"
REJ_LOCK = ROOT / "outputs/rejection_ann25_fixed_test_2026-09-02/models/Rejection_ANN25_weighted_locked.joblib"
COND_LOCK = ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/models/Conductivity_SVR_locked.joblib"
PWP_SPLIT = ROOT / "outputs/pwf_ann25_fixed_test_80_20_trial_2026-09-08/locked_split_assignments.csv"
REJ_SPLIT = ROOT / "outputs/rejection_ann25_fixed_test_2026-09-02/locked_split_assignments.csv"
COND_SPLIT = ROOT / "outputs/conductivity_ann25_fixed_test_2026-09-02/locked_split_assignments.csv"
INPUT_TEMPLATE = ROOT / "outputs/pani_l9_external_validation_2026-09-02/model_inputs.json"
COND_BOOK = ROOT / "outputs/conductivity_feature_repair_v1_2026-08-28/电导率44样本_修正版输入v1.xlsx"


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


def rank01(x: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rank(method="average", pct=True).to_numpy(float)


def weighted_member_predictions(bundle, X, *, clip=None):
    """Return architecture-weighted mean and all-member weighted SD."""
    by_arch: dict[str, list[np.ndarray]] = {}
    rows = []
    member_weights = []
    for m in bundle["members"]:
        pred = np.asarray(m["pipeline"].predict(X), float)
        if clip is not None:
            pred = np.clip(pred, *clip)
        by_arch.setdefault(m["architecture"], []).append(pred)
        rows.append(pred)
        member_weights.append(float(m.get("architecture_weight", m["weight"])))
    order = bundle["architecture_order"]
    weights = np.asarray(bundle.get("architecture_weights", bundle.get("weights")), float)
    means = np.column_stack([np.mean(by_arch[a], axis=0) for a in order])
    mu = means @ weights
    raw = np.vstack(rows)
    w = np.asarray(member_weights, float)
    w = w / w.sum()
    sd = np.sqrt(np.sum(w[:, None] * (raw - mu[None, :]) ** 2, axis=0))
    return mu, sd, raw, w


def refit_bundle(bundle, X, y):
    fitted = deepcopy({k: v for k, v in bundle.items() if k != "members"})
    fitted["fit_scope"] = "all_available_literature_records"
    fitted["freeze_date"] = "2026-09-11"
    fitted["members"] = []
    for i, member in enumerate(bundle["members"], 1):
        m = {k: v for k, v in member.items() if k != "pipeline"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m["pipeline"] = clone(member["pipeline"]).fit(X, y)
        fitted["members"].append(m)
        if i % 15 == 0:
            print(f"  refit {i}/{len(bundle['members'])}", flush=True)
    return fitted


def conformal_calibration(y, mu, sd, alpha=0.10):
    """Small-sample split-conformal scale using a non-zero spread floor."""
    floor = float(max(np.median(sd), 1e-6))
    scale = np.sqrt(sd**2 + floor**2)
    scores = np.abs(np.asarray(y) - np.asarray(mu)) / scale
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    q = float(np.quantile(scores, level, method="higher"))
    return {"alpha": alpha, "coverage_target": 1 - alpha, "floor": floor, "q": q,
            "n_calibration": n, "empirical_coverage": float(np.mean(np.abs(y - mu) <= q * scale))}


def apply_interval(mu, sd, cal, lower=None, upper=None):
    half = cal["q"] * np.sqrt(sd**2 + cal["floor"]**2)
    lo, hi = mu - half, mu + half
    if lower is not None:
        lo = np.maximum(lo, lower)
    if upper is not None:
        hi = np.minimum(hi, upper)
    return lo, hi, half


def make_candidates(pwf_features, rej_features, cond_features):
    # Numerical grid resolution is finer than practical weighing precision; final
    # selected formulations remain at 0.05 wt% PANI and 0.10 wt% PES increments.
    pani = np.round(np.arange(0.25, 2.0001, 0.05), 2)
    pes = np.round(np.arange(17.0, 19.0001, 0.10), 2)
    gaps = [50, 100, 150, 200]
    design = pd.DataFrame([(a, b, g) for g in gaps for a in pani for b in pes],
                          columns=["PANI_wt_pct", "PES_wt_pct", "Gap_um"])
    design.insert(0, "Candidate_ID", [f"C{i:04d}" for i in range(1, len(design) + 1)])

    payload = json.loads(INPUT_TEMPLATE.read_text(encoding="utf-8"))
    p0 = payload["pwf_rows"][0]
    r0 = payload["rejection_rows"][0]
    prows, rrows, crows = [], [], []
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
        crows.append({
            "f_material_architecture": "PANI_PES_BLEND", "f_geometry_detail": "FLAT_SHEET",
            "f_dopant_chemistry_class": "AROMATIC_SULFONIC_SURFACTANT",
            "f_final_doping_condition": "ACID_DOPED",
            "f_conductive_loading_value": float(z.PANI_wt_pct),
            "f_conductive_loading_basis": "CASTING_DOPE_WT_PCT",
            "f_total_polymer_wt_pct": float(z.PES_wt_pct),
            "f_conductive_polymer_fraction_pct": np.nan,
            "f_polymerization_temp_C": np.nan, "f_polymerization_time_h": np.nan,
            "f_post_treatment_time_h": 0.0, "f_heat_treatment_state": "NONE",
            "f_casting_gap_um": float(z.Gap_um), "f_coagulation_bath_class": "WATER",
        })
    return design, pd.DataFrame(prows)[pwf_features], pd.DataFrame(rrows)[rej_features], pd.DataFrame(crows)[cond_features]


def dev_indices_from_split(df, split_path, key="id_row"):
    s = pd.read_csv(split_path)
    dev = set(s.loc[s["Split"].eq("Development"), key].astype(str))
    return np.flatnonzero(df[key].astype(str).isin(dev).to_numpy())


def ad_metrics(df, features, dev_idx, prep, cand, cat, num, prefix):
    train = df.iloc[dev_idx][features]
    zt, zc = dense(prep.transform(train)), dense(prep.transform(cand))
    scale = np.sqrt(zt.shape[1])
    loo = pairwise_distances(zt) / scale
    np.fill_diagonal(loo, np.inf)
    threshold = float(np.quantile(loo.min(axis=1), 0.95))
    cross = pairwise_distances(zc, zt) / scale
    nearest_pos = cross.argmin(axis=1)
    dist = cross[np.arange(len(cand)), nearest_pos]
    unseen, outside = [], []
    for _, row in cand.iterrows():
        u, o = [], []
        for f in cat:
            levels = set(train[f].fillna("MISSING").astype(str))
            val = "MISSING" if pd.isna(row[f]) else str(row[f])
            if val not in levels: u.append(f"{f}={val}")
        for f in num:
            values = pd.to_numeric(train[f], errors="coerce").dropna()
            val = pd.to_numeric(pd.Series([row[f]]), errors="coerce").iloc[0]
            if pd.notna(val) and len(values) and (val < values.min() or val > values.max()): o.append(f)
        unseen.append("; ".join(u)); outside.append("; ".join(o))
    nearest = df.iloc[dev_idx[nearest_pos]].reset_index(drop=True)
    ratio = dist / threshold
    return pd.DataFrame({
        f"{prefix}_AD_distance": dist, f"{prefix}_AD_threshold": threshold,
        f"{prefix}_AD_ratio": ratio,
        f"{prefix}_inside_AD": (ratio <= 1) & (np.array(unseen) == "") & (np.array(outside) == ""),
        f"{prefix}_unseen_category": unseen, f"{prefix}_numeric_extrapolation": outside,
        f"{prefix}_nearest_DOI": nearest["id_DOI"].astype(str),
        f"{prefix}_nearest_sample": nearest["id_sample"].astype(str),
    })


def choose_batch(c):
    d = c.copy()
    # Percentile ranks stop either target or uncertainty scale from dominating.
    d["PWP_performance_rank"] = rank01(d["Pred_log10_PWP"].to_numpy())
    d["Rejection_performance_rank"] = rank01(d["Pred_rejection_pct"].to_numpy())
    d["Balanced_performance"] = np.sqrt(d.PWP_performance_rank * d.Rejection_performance_rank)
    # Selection uses raw member dispersion. The calibrated intervals are kept
    # for reporting, but rejection intervals can saturate at the physical
    # 0--100% bounds and would then lose their ranking information.
    d["Uncertainty_rank"] = 0.5*rank01(d.PWP_member_SD_log10.to_numpy()) + 0.5*rank01(d.Rejection_member_SD_pctpt.to_numpy())
    max_ratio = d[["PWP_AD_ratio", "Rejection_AD_ratio"]].max(axis=1).to_numpy()
    d["AD_max_ratio"] = max_ratio
    d["AD_safety"] = 1 / (1 + np.maximum(max_ratio - 1, 0)**2)
    d["Boundary_information"] = np.exp(-0.5*((max_ratio - 1.15)/0.55)**2)
    d["Exploit_score"] = 0.72*d.Balanced_performance + 0.18*d.Uncertainty_rank + 0.10*d.AD_safety
    d["Explore_score"] = 0.50*d.Uncertainty_rank + 0.25*d.Balanced_performance + 0.25*d.Boundary_information

    # One common composition across all four gaps: a clean, interpretable gap-effect anchor.
    comp = d.groupby(["PANI_wt_pct", "PES_wt_pct"], as_index=False).agg(
        anchor_score=("Exploit_score", "mean"),
        perf=("Balanced_performance", "mean"), uncertainty=("Uncertainty_rank", "mean"),
        ad=("AD_safety", "mean"))
    comp["anchor_score"] = 0.75*comp.perf + 0.15*comp.uncertainty + 0.10*comp.ad
    anchor = comp.sort_values(["anchor_score", "perf"], ascending=False).iloc[0]
    selected = []
    reasons = {}
    for g in [50, 100, 150, 200]:
        idx = d.index[(d.Gap_um.eq(g)) & d.PANI_wt_pct.eq(anchor.PANI_wt_pct) & d.PES_wt_pct.eq(anchor.PES_wt_pct)][0]
        selected.append(idx)
        reasons[idx] = "共同性能锚点：同一PANI/PES配方跨四个gap重复，用于直接识别gap影响，同时处于两目标综合预测较高区域。"

    def physical_distance(rows, selected_idx):
        x = rows[["PANI_wt_pct", "PES_wt_pct", "Gap_um"]].to_numpy(float)
        x[:, 0] = (x[:, 0]-0.25)/(2.0-0.25)
        x[:, 1] = (x[:, 1]-17.0)/(19.0-17.0)
        x[:, 2] = (x[:, 2]-50)/(200-50)
        sel = d.loc[selected_idx, ["PANI_wt_pct", "PES_wt_pct", "Gap_um"]].to_numpy(float)
        sel[:, 0] = (sel[:, 0]-0.25)/(2.0-0.25)
        sel[:, 1] = (sel[:, 1]-17.0)/(19.0-17.0)
        sel[:, 2] = (sel[:, 2]-50)/(200-50)
        return pairwise_distances(x, sel).min(axis=1)

    # One uncertainty point per gap, with a diversity term to prevent clustering.
    for g in [50, 100, 150, 200]:
        pool = d[(d.Gap_um.eq(g)) & (~d.index.isin(selected))].copy()
        pool["min_dist"] = physical_distance(pool, selected)
        pool = pool[pool.min_dist >= 0.20]
        pool["batch_score"] = 0.72*pool.Explore_score + 0.28*rank01(pool.min_dist.to_numpy())
        idx = pool.sort_values(["batch_score", "Uncertainty_rank"], ascending=False).index[0]
        selected.append(idx)
        reasons[idx] = "不确定性探索点：模型分歧/校准区间较大，且与已选点保持距离，可优先降低目标体系中的预测不确定性。"

    # One maximin coverage point per gap, retaining a minimum utility floor.
    for g in [50, 100, 150, 200]:
        pool = d[(d.Gap_um.eq(g)) & (~d.index.isin(selected))].copy()
        pool["min_dist"] = physical_distance(pool, selected)
        utility_floor = float(d.Balanced_performance.quantile(0.20))
        pool = pool[pool.Balanced_performance >= utility_floor]
        pool["batch_score"] = 0.70*rank01(pool.min_dist.to_numpy()) + 0.18*pool.Balanced_performance + 0.12*pool.Uncertainty_rank
        idx = pool.sort_values(["batch_score", "Balanced_performance"], ascending=False).index[0]
        selected.append(idx)
        reasons[idx] = "空间覆盖点：在不进入最低性能尾部的前提下，最大化与现有批次点的距离，补足PANI/PES设计空间覆盖。"

    out = d.loc[selected].copy()
    role = ["Gap-effect performance anchor"]*4 + ["Uncertainty exploration"]*4 + ["Space-filling coverage"]*4
    out["Selection_role"] = role
    out["Selection_reason_CN"] = [reasons[i] for i in selected]
    out["Selection_reason_EN"] = [
        "Common performance anchor across all four gaps; isolates the gap effect while retaining high balanced predicted performance."
        if r.startswith("共同") else
        "Uncertainty-exploration point with a wide calibrated interval and adequate separation from earlier selections."
        if r.startswith("不确定") else
        "Space-filling point selected by maximin distance above a minimum predicted-performance floor."
        for r in out.Selection_reason_CN]
    out = out.sort_values(["Gap_um", "Selection_role", "PANI_wt_pct", "PES_wt_pct"]).reset_index(drop=True)
    out.insert(0, "Design_ID", [f"BO1-{i:02d}" for i in range(1, 13)])
    return d, out


def make_plot(candidates, selected):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    colors = {"Gap-effect performance anchor": "#DE8F6E", "Uncertainty exploration": "#4C9BC6", "Space-filling coverage": "#64B6A6"}
    markers = {"Gap-effect performance anchor": "D", "Uncertainty exploration": "o", "Space-filling coverage": "s"}
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.45), sharex=True, sharey=True, constrained_layout=True)
    for ax, g, letter in zip(axes, [50, 100, 150, 200], "abcd"):
        bg = candidates[candidates.Gap_um.eq(g)]
        ss = selected[selected.Gap_um.eq(g)]
        ax.scatter(bg.PANI_wt_pct, bg.PES_wt_pct, s=5, color="#DCE7EA", alpha=0.42, linewidth=0, rasterized=True)
        for role in colors:
            z = ss[ss.Selection_role.eq(role)]
            sizes = 120 + 70*z.Uncertainty_rank.to_numpy()
            ax.scatter(z.PANI_wt_pct, z.PES_wt_pct, s=sizes, color=colors[role], marker=markers[role],
                       edgecolor="#263238", linewidth=0.9, label=role, zorder=4)
            for row in z.itertuples():
                ax.annotate(row.Design_ID, (row.PANI_wt_pct, row.PES_wt_pct), xytext=(5, 5),
                            textcoords="offset points", fontsize=8.5, weight="bold")
        ax.set_title(f"{letter}   Casting gap = {g} µm", loc="left", weight="bold")
        ax.set_xlim(0.18, 2.07); ax.set_ylim(16.92, 19.08)
        ax.grid(color="#E7EEF0", linewidth=0.6)
        ax.set_xlabel("PANI in casting dope (wt%)")
    axes[0].set_ylabel("PES in casting dope (wt%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Round-1 constrained batch Bayesian experimental design", weight="bold", y=1.03)
    for ext, dpi in [("png", 600), ("tiff", 600), ("pdf", None), ("svg", None)]:
        fig.savefig(OUT / f"Round1_12_design_space_distribution.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def style_xlsx(path):
    wb = load_workbook(path)
    navy, pale, line = "276678", "E8F2F4", "CAD8DC"
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"; ws.sheet_view.showGridLines = False
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor=navy)
            cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for r in range(2, ws.max_row + 1):
            if r % 2 == 0:
                for cell in ws[r]: cell.fill = PatternFill("solid", fgColor=pale)
        for row in ws.iter_rows():
            for cell in row:
                cell.font = Font(name="Arial", size=9.5, bold=cell.row == 1, color="FFFFFF" if cell.row == 1 else "000000")
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                cell.border = Border(bottom=Side(style="thin", color=line))
        for col in range(1, ws.max_column + 1):
            values = [str(ws.cell(r, col).value or "") for r in range(1, min(ws.max_row, 80) + 1)]
            ws.column_dimensions[get_column_letter(col)].width = min(38, max(10, max(map(len, values)) + 2))
        ws.row_dimensions[1].height = 34
    wb.save(path)


def main():
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen_models").mkdir(exist_ok=True)
    (OUT / "frozen_data").mkdir(exist_ok=True)

    print("Loading literature datasets and locked models...", flush=True)
    psrc = load_module(SCRIPTS / "run_pwf_random_primary_four_models.py", "round1_pwp")
    rsrc = load_module(SCRIPTS / "run_aqueous_rejection_four_models.py", "round1_rej")
    pwp, pcat, pnum = psrc.load_data_and_features(); pfeatures = pcat + pnum
    rej = rsrc.load_dataset(); rfeatures = rsrc.CATEGORICAL + rsrc.NUMERIC
    cond = pd.read_excel(COND_BOOK, sheet_name="Repaired_Features")
    cfeatures = [x for x in cond.columns if x.startswith("f_")]
    pwp.to_csv(OUT / "frozen_data/PWP_literature_model_table.csv", index=False)
    rej.to_csv(OUT / "frozen_data/Rejection_literature_model_table.csv", index=False)
    cond.to_csv(OUT / "frozen_data/Conductivity_literature_model_table.csv", index=False)

    plock, rlock, clock = joblib.load(PWP_LOCK), joblib.load(REJ_LOCK), joblib.load(COND_LOCK)
    pdev = np.asarray(plock["development_row_indices"], int); ptest = np.asarray(plock["fixed_test_row_indices"], int)
    rdev = dev_indices_from_split(rej, REJ_SPLIT); rtest = np.setdiff1d(np.arange(len(rej)), rdev)
    cdev = dev_indices_from_split(cond, COND_SPLIT); ctest = np.setdiff1d(np.arange(len(cond)), cdev)

    # Fixed-Test conformal calibration is performed before all-literature refit.
    p_mu_t, p_sd_t, _, _ = weighted_member_predictions(plock, pwp.iloc[ptest][pfeatures])
    r_mu_t, r_sd_t, _, _ = weighted_member_predictions(rlock, rej.iloc[rtest][rfeatures], clip=(0, 100))
    pcal = conformal_calibration(pwp.iloc[ptest].log10_PWF.to_numpy(float), p_mu_t, p_sd_t)
    rcal = conformal_calibration(rej.iloc[rtest].y_rejection_pct.to_numpy(float), r_mu_t, r_sd_t)
    c_mu_t = np.asarray(clock.predict(cond.iloc[ctest][cfeatures]), float)
    cres = np.abs(cond.iloc[ctest].y_log10_conductivity_S_m.to_numpy(float) - c_mu_t)
    clevel = min(1.0, np.ceil((len(cres)+1)*0.90)/len(cres))
    c_half = float(np.quantile(cres, clevel, method="higher"))

    print("Refitting PWP 25-architecture ensemble on all 124 literature rows...", flush=True)
    pfull = refit_bundle(plock, pwp[pfeatures], pwp.log10_PWF.to_numpy(float))
    print("Refitting rejection 25-architecture ensemble on all 159 literature rows...", flush=True)
    rfull = refit_bundle(rlock, rej[rfeatures], rej.y_rejection_pct.to_numpy(float))
    print("Refitting conductivity SVR on all 44 literature rows...", flush=True)
    cfull = clone(clock).fit(cond[cfeatures], cond.y_log10_conductivity_S_m.to_numpy(float))
    joblib.dump(pfull, OUT / "frozen_models/PWP_ANN25_all_literature_frozen.joblib", compress=3)
    joblib.dump(rfull, OUT / "frozen_models/Rejection_ANN25_all_literature_frozen.joblib", compress=3)
    joblib.dump(cfull, OUT / "frozen_models/Conductivity_SVR_all_literature_frozen.joblib", compress=3)
    for src in [PWP_LOCK, REJ_LOCK, COND_LOCK]: shutil.copy2(src, OUT / "frozen_models" / src.name)

    design, px, rx, cx = make_candidates(pfeatures, rfeatures, cfeatures)
    print(f"Predicting {len(design)} manufacturable candidates...", flush=True)
    p_mu, p_sd, p_raw, pw = weighted_member_predictions(pfull, px)
    r_mu, r_sd, r_raw, rw = weighted_member_predictions(rfull, rx, clip=(0, 100))
    p_lo, p_hi, p_half = apply_interval(p_mu, p_sd, pcal)
    r_lo, r_hi, r_half = apply_interval(r_mu, r_sd, rcal, 0, 100)
    c_mu = np.asarray(cfull.predict(cx), float)

    pad = ad_metrics(pwp, pfeatures, pdev, plock["members"][0]["pipeline"]["prep"], px, pcat, pnum, "PWP")
    rad = ad_metrics(rej, rfeatures, rdev, rlock["members"][0]["pipeline"]["prep"], rx, rsrc.CATEGORICAL, rsrc.NUMERIC, "Rejection")
    ccat = [x for x in cfeatures if not pd.api.types.is_numeric_dtype(cond[x])]
    cnum = [x for x in cfeatures if x not in ccat]
    cad = ad_metrics(cond, cfeatures, cdev, clock["prep"], cx, ccat, cnum, "Conductivity")

    candidates = pd.concat([design.reset_index(drop=True), pad, rad, cad], axis=1)
    candidates["Pred_log10_PWP"] = p_mu
    candidates["Pred_PWP_LMH_bar"] = 10**p_mu
    candidates["PWP_PI90_low_LMH_bar"] = 10**p_lo
    candidates["PWP_PI90_high_LMH_bar"] = 10**p_hi
    candidates["PWP_interval_width_log10"] = 2*p_half
    candidates["PWP_member_SD_log10"] = p_sd
    candidates["Pred_rejection_pct"] = np.clip(r_mu, 0, 100)
    candidates["Rejection_PI90_low_pct"] = r_lo
    candidates["Rejection_PI90_high_pct"] = r_hi
    candidates["Rejection_interval_width_pctpt"] = r_hi-r_lo
    candidates["Rejection_member_SD_pctpt"] = r_sd
    candidates["Pred_log10_conductivity_S_m"] = c_mu
    candidates["Pred_conductivity_S_m"] = 10**c_mu
    candidates["Conductivity_PI90_low_S_m"] = 10**(c_mu-c_half)
    candidates["Conductivity_PI90_high_S_m"] = 10**(c_mu+c_half)
    candidates["DBSA_wt_pct_of_casting_dope"] = 0.50*candidates.PANI_wt_pct
    candidates["DBSA_to_PANI_mass_ratio"] = 0.50

    scored, final = choose_batch(candidates)
    # Restore prediction and AD columns added before scoring.
    final = final.merge(candidates.drop(columns=["PANI_wt_pct", "PES_wt_pct", "Gap_um"]), on="Candidate_ID", suffixes=("", "_raw"))
    # The merge duplicates columns that were already in the scored table; retain one clean copy.
    final = final.loc[:, ~final.columns.str.endswith("_raw")]
    final["Inside_primary_AD"] = final.PWP_inside_AD & final.Rejection_inside_AD
    final["Prospective_status"] = "FROZEN literature-only prediction; do not modify before measurement"

    raw_rows = []
    for j, z in final.iterrows():
        ci = design.index[design.Candidate_ID.eq(z.Candidate_ID)][0]
        for m, val in enumerate(p_raw[:, ci], 1): raw_rows.append([z.Design_ID, "PWP", m, val, "log10(LMH bar^-1)"])
        for m, val in enumerate(r_raw[:, ci], 1): raw_rows.append([z.Design_ID, "MgSO4 rejection", m, val, "%"])
    raw12 = pd.DataFrame(raw_rows, columns=["Design_ID", "Target", "Member_number", "Raw_member_prediction", "Unit"])

    # Pairwise-distance audit of the selected physical design.
    x = final[["PANI_wt_pct", "PES_wt_pct", "Gap_um"]].to_numpy(float)
    x[:, 0] = (x[:, 0]-0.25)/1.75; x[:, 1] = (x[:, 1]-17)/2; x[:, 2] = (x[:, 2]-50)/150
    pdist = pairwise_distances(x); np.fill_diagonal(pdist, np.nan)
    distance_audit = pd.DataFrame(pdist, index=final.Design_ID, columns=final.Design_ID)
    diversity_summary = pd.DataFrame([{
        "N_selected": len(final), "N_per_gap": json.dumps(final.Gap_um.value_counts().sort_index().to_dict()),
        "minimum_pairwise_normalized_distance": float(np.nanmin(pdist)),
        "median_pairwise_normalized_distance": float(np.nanmedian(pdist)),
        "unique_PANI_PES_compositions": int(final[["PANI_wt_pct", "PES_wt_pct"]].drop_duplicates().shape[0]),
        "note": "Four common anchor points intentionally share composition but differ in gap; remaining eight points are diversity-constrained."
    }])

    calibration = pd.DataFrame([
        {"Target": "PWP log10", **pcal, "caveat": "90% split-conformal interval calibrated on 25 random fixed-Test rows; not guaranteed under target-domain shift."},
        {"Target": "MgSO4 rejection", **rcal, "caveat": "Calibrated on all 32 fixed-Test rejection rows, not MgSO4-only; not guaranteed under target-domain shift."},
        {"Target": "Conductivity log10", "alpha": 0.10, "coverage_target": 0.90, "floor": np.nan, "q": c_half,
         "n_calibration": len(ctest), "empirical_coverage": float(np.mean(cres <= c_half)),
         "caveat": "Secondary constant-width interval; conductivity did not affect round-1 selection."},
    ])
    rules = pd.DataFrame([
        ["PANI in total casting dope", "continuous; candidate grid 0.05 wt%", 0.25, 2.00, "wt%", "Purchased PANI emeraldine base; excludes pure-PES control."],
        ["PES in total casting dope", "continuous; candidate grid 0.10 wt%", 17.0, 19.0, "wt%", "Manufacturable range already used in the planned target system."],
        ["Wet casting gap", "discrete", 50, 200, "µm", "Only 50, 100, 150, 200 µm are allowed."],
        ["DBSA", "fixed process ratio", 0.50, 0.50, "g DBSA per g PANI", "Not an optimized variable in round 1."],
        ["Other process/test settings", "fixed", np.nan, np.nan, "-", "NMP; unsupported flat-sheet NIPS; water bath; purchased PANI-EB; MgSO4 2000 mg/L, 0.5 bar, pH 7, 25 °C."],
    ], columns=["Variable", "Type", "Lower_or_value", "Upper", "Unit", "Definition"])
    strategy = pd.DataFrame([
        ["Primary objectives", "PWP and MgSO4 rejection; equal importance after percentile normalization."],
        ["Uncertainty", "25-ANN member dispersion plus fixed-Test split-conformal calibration."],
        ["Batch structure", "4 shared performance-anchor points + 4 uncertainty points + 4 maximin coverage points; exactly 3 points per gap."],
        ["Conductivity", "Predicted and measured for all 12 points, but zero acquisition weight in round 1."],
        ["Applicability domain", "Nearest-development distance in each locked model's encoded/scaled feature space; ratio <= 1 is inside."],
        ["Interpretation", "Recommended first batch, not global optima; out-of-domain flags remain visible."],
    ], columns=["Item", "Rule"])

    candidates.to_csv(OUT / "all_3024_candidate_predictions.csv.gz", index=False, compression="gzip")
    final.to_csv(OUT / "FROZEN_round1_12_predictions.csv", index=False)
    raw12.to_csv(OUT / "FROZEN_round1_12_raw_member_predictions.csv", index=False)
    np.savez_compressed(OUT / "all_candidate_raw_member_predictions.npz",
                        candidate_id=design.Candidate_ID.to_numpy(), pwp=p_raw, rejection=r_raw,
                        pwp_member_weights=pw, rejection_member_weights=rw)
    make_plot(candidates, final)

    book = OUT / "PANI_DBSA_PES_round1_batch_Bayesian_design_12.xlsx"
    final_cols = [
        "Design_ID", "Selection_role", "PANI_wt_pct", "PES_wt_pct", "Gap_um", "DBSA_wt_pct_of_casting_dope",
        "Pred_PWP_LMH_bar", "PWP_PI90_low_LMH_bar", "PWP_PI90_high_LMH_bar", "PWP_member_SD_log10",
        "Pred_rejection_pct", "Rejection_PI90_low_pct", "Rejection_PI90_high_pct", "Rejection_member_SD_pctpt",
        "Pred_conductivity_S_m", "Conductivity_PI90_low_S_m", "Conductivity_PI90_high_S_m",
        "PWP_AD_ratio", "Rejection_AD_ratio", "Conductivity_AD_ratio", "Inside_primary_AD",
        "Balanced_performance", "Uncertainty_rank", "Selection_reason_CN", "Selection_reason_EN", "Prospective_status",
    ]
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        final[final_cols].to_excel(writer, sheet_name="01_Final_12", index=False)
        rules.to_excel(writer, sheet_name="02_Design_space", index=False)
        strategy.to_excel(writer, sheet_name="03_Selection_strategy", index=False)
        calibration.to_excel(writer, sheet_name="04_Uncertainty", index=False)
        diversity_summary.to_excel(writer, sheet_name="05_Diversity_summary", index=False)
        distance_audit.to_excel(writer, sheet_name="06_Pairwise_distance")
        raw12.to_excel(writer, sheet_name="07_Raw_member_predictions", index=False)
        candidates.to_excel(writer, sheet_name="08_All_candidates", index=False)
    style_xlsx(book)

    # Source/model hash manifest: this is the prospective freeze record.
    tracked = [PWP_LOCK, REJ_LOCK, COND_LOCK, PWP_SPLIT, REJ_SPLIT, COND_SPLIT, INPUT_TEMPLATE, COND_BOOK,
               OUT / "frozen_models/PWP_ANN25_all_literature_frozen.joblib",
               OUT / "frozen_models/Rejection_ANN25_all_literature_frozen.joblib",
               OUT / "frozen_models/Conductivity_SVR_all_literature_frozen.joblib",
               OUT / "FROZEN_round1_12_predictions.csv", OUT / "FROZEN_round1_12_raw_member_predictions.csv",
               Path(__file__).resolve()]
    manifest = {
        "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PROSPECTIVE_FROZEN_BEFORE_EXPERIMENT",
        "prohibition": "Do not overwrite predictions or refit with round-1 measurements before prospective external-validation scoring.",
        "random_seed": SEED, "candidate_count": len(candidates), "selected_count": len(final),
        "design_bounds": {"PANI_wt_pct": [0.25, 2.0], "PES_wt_pct": [17.0, 19.0], "Gap_um": [50, 100, 150, 200]},
        "selection_objectives": {"PWP": 0.5, "MgSO4_rejection": 0.5, "conductivity": 0.0},
        "files": [{"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), "sha256": sha256(p)} for p in tracked],
    }
    (OUT / "FROZEN_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "analysis_log.md").write_text(
        "# Analysis log\n\n"
        "- Frozen literature-only model inputs and locked splits.\n"
        "- Calibrated 90% empirical prediction intervals using untouched fixed-Test residuals.\n"
        "- Refit locked model structures on all current literature records for prospective prediction.\n"
        "- Generated 3,024 manufacturable candidates and selected a 12-point batch.\n"
        "- Conductivity received zero acquisition weight and remains a secondary, out-of-domain prediction.\n"
        "- No experimental measurement was used.\n", encoding="utf-8")
    (OUT / "best_skill.md").write_text(
        "# Applied workflow\n\nUsed the Full empirical analysis skill for explicit data contracts, frozen analysis decisions, diagnostics, reproducible exports, and clear separation of model estimates from prospective measurements.\n",
        encoding="utf-8")
    print("DONE", OUT, flush=True)
    print(final[final_cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
