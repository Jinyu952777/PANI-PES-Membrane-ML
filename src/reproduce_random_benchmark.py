#!/usr/bin/env python3
"""Reproduce the constrained 40,000-batch random benchmark in SI Section 4.3."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/random_benchmark")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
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


if __name__=="__main__":
    main()
