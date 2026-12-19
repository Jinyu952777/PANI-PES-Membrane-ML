#!/usr/bin/env python3
"""Recompute permutation SHAP using the exact historical fitted models and splits."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/historical/shap"))
import run_latest_selected_model_shap as original
import shap
from sklearn.cluster import KMeans

MODEL_FILES = {"PWP":"PWP_ANN25_weighted_locked_80_20.joblib",
               "Rejection":"Rejection_ANN25_weighted_locked.joblib",
               "Conductivity":"Conductivity_XGBoost_strict44.joblib"}


def run(task, out):
    df = pd.read_csv(ROOT/"data/model_inputs"/f"{task}.csv")
    cfg = json.loads((ROOT/"data/model_inputs"/f"{task}_features.json").read_text())
    features = cfg["categorical_features"]+cfg["numeric_features"]
    x = df[features]
    model = joblib.load(ROOT/"models/literature"/MODEL_FILES[task])
    dev = np.flatnonzero(df.Split.eq("Development"))
    if task=="Conductivity":
        prep = model["prep"]
        predict = lambda a: np.asarray(model["model"].predict(a),float)
    else:
        prep=model["members"][0]["pipeline"]["prep"]
        original.assert_same_preprocessing(prep,model["members"],x)
        weights=np.array([m["weight"] for m in model["members"]],float)/3
        assert np.isclose(weights.sum(),1)
        estimators=[m["pipeline"]["model"] for m in model["members"]]
        predict=lambda a: sum(w*np.asarray(m.predict(a),float) for w,m in zip(weights,estimators))
    z=np.asarray(prep.transform(x),float)
    encoded=list(prep.get_feature_names_out())
    archived=pd.read_csv(ROOT/"results/shap/final_selected_models_SHAP_values.csv")
    archived=archived[archived.Task.eq(task)]
    assert len(archived)==len(x)*len(encoded)
    z0=archived.pivot(index="Sample_index",columns="Encoded_feature",values="Transformed_feature_value").loc[:,encoded].to_numpy()
    np.testing.assert_allclose(z,z0,rtol=1e-10,atol=1e-10)
    
    # The earlier ANN calls omitted an explicit explainer seed. A fixed seed is
    # used in this replay; permutation estimates may differ, so the original
    # frozen attributions are also distributed for exact figure reproduction.
    seed=original.SEED
    if task=="Conductivity":
        # Final strict-44 script set a distinct explicit seed.
        import ast
        tree=ast.parse((ROOT/"src/historical/shap/update_final_shap_clean44_xgboost_2026_09_29.py").read_text())
        seed=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="SEED" for t in node.targets))
    km=KMeans(n_clusters=12,random_state=seed,n_init=20).fit(z[dev])
    chosen=[]
    for center in km.cluster_centers_:
        order=np.argsort(np.sum((z[dev]-center)**2,axis=1))
        chosen.append(next(int(i) for i in order if int(i) not in chosen))
    background=z[dev][chosen]
    masker=shap.maskers.Independent(background,max_samples=len(background))
    explain=shap.Explainer(predict,masker,algorithm="permutation",feature_names=encoded,seed=seed)
    values=explain(z,max_evals=3*(2*z.shape[1]+1),batch_size=256,silent=True)
    pred=predict(z)
    b=np.asarray(values.base_values).reshape(-1)
    reconstructed=b+np.asarray(values.values).sum(axis=1)
    np.testing.assert_allclose(reconstructed,pred,rtol=1e-6,atol=1e-5)
    historic_phi=archived.pivot(index="Sample_index",columns="Encoded_feature",values="SHAP_value").loc[:,encoded].to_numpy()
    historical_base=pred-historic_phi.sum(axis=1)
    # All archived points must have the same additive reference value.
    np.testing.assert_allclose(historical_base,historical_base[0],rtol=1e-6,atol=1e-5)
    rows=pd.DataFrame({"Task":task,"Sample_index":np.repeat(np.arange(len(z)),len(encoded)),
                       "Encoded_feature":np.tile(encoded,len(z)),
                       "Transformed_feature_value":z.ravel(),"SHAP_value":values.values.ravel()})
    rows.to_csv(out/f"{task}_SHAP_recomputed.csv",index=False)
    print(json.dumps({"task":task,"rows":len(df),"encoded_features":len(encoded),
                      "attributions":len(rows),"max_additivity_error":float(np.max(np.abs(pred-reconstructed))),
                      "max_archived_additivity_error":float(np.max(np.abs(historical_base-historical_base[0]))),
                      "max_attribution_difference_vs_archived":float(np.max(np.abs(historic_phi-values.values)))},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",choices=[*MODEL_FILES,"all"],default="all")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/shap")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    for task in MODEL_FILES if args.target=="all" else [args.target]:
        run(task,args.out)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
