#!/usr/bin/env python3
"""Run the original v10 extraction and feature rules with the archived v9 checkpoint.

This is an audit of the available parser snapshot; the manuscript's modeling
matrices remain authoritative. The v10 script was edited after its August run.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/raw_features")
    args=parser.parse_args()
    output=args.out.resolve()
    output.mkdir(parents=True,exist_ok=False)
    lit=ROOT/"data/literature"
    v9=output/"modelA_feature_engineering_v9_2026-08-13"
    v10=output/"modelA_feature_engineering_v10_2026-08-13"
    v9.mkdir();v10.mkdir()
    shutil.copy2(lit/"model_features_v9.json",v9/"model_features_v9.json")
    for name in ["extract_modela_v10.py","build_features_v10_base.py","postprocess_v10.py"]:
        source=(ROOT/"src/historical/preprocessing"/name).read_text()
        if name=="extract_modela_v10.py":
            source=source.replace("Path('论文收集/模型a.xlsx')",f"Path({str(lit/'模型a.xlsx')!r})")
        elif name=="build_features_v10_base.py":
            source=source.replace('Path("论文收集/模型a.xlsx")',f"Path({str(lit/'模型a.xlsx')!r})")
        script=v10/name
        script.write_text(source)
        subprocess.run([sys.executable,"-B",str(script)],check=True,cwd=v10)
    actual=json.loads((v10/"model_features_v10.json").read_text())["rows"]
    frozen=json.loads((lit/"model_features_v10_frozen.json").read_text())["rows"]
    assert len(actual)==len(frozen)==396
    key=lambda r:(str(r["id_DOI"]).lower(),str(r["id_sample"]))
    source={key(r):r for r in frozen}
    assert {key(r) for r in actual}==set(source)
    changes=[]
    for r in actual:
        before=source[key(r)]
        for col in set(r)|set(before):
            if r.get(col)!=before.get(col):
                changes.append({"doi":key(r)[0],"sample":key(r)[1],"field":col,
                    "archive":before.get(col),"replay":r.get(col)})
    (output/"feature_snapshot_differences.json").write_text(json.dumps(changes,indent=2,ensure_ascii=False))
    print(f"All 396 record keys reproduced. Changed values relative to archive: {len(changes)}.")


if __name__=="__main__":
    main()
