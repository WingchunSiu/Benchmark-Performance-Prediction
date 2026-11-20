"""Post-selection descriptive calibration and validation error inspection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def main():
    df=pd.read_parquet(ROOT/"predictions_all.parquet");records={r["index"]:r for r in map(json.loads,(ROOT/"records.jsonl").read_text().splitlines())}
    out={}
    for split in ["validation","test"]:
        labels={r["index"]:r for r in json.loads((ROOT/f"labels_{split}.json").read_text())["rows"]}
        p=df[df.split==split].pivot(index="index",columns="method",values="probability")
        q=np.array([labels[int(i)]["rate"] for i in p.index]);bins={}
        for method in ["math_linear","frozen_mlp","lora_selected"]:
            prob=p[method].to_numpy();entries=[]
            for lo,hi in [(0,.5),(.5,.8),(.8,.95),(.95,1.000001)]:
                m=(prob>=lo)&(prob<hi);entries.append({"range":[lo,min(hi,1)],"questions":int(m.sum()),"predicted":float(prob[m].mean()) if m.any() else None,"actual":float(q[m].mean()) if m.any() else None})
            bins[method]=entries
        out[split]={"actual_success":float(q.mean()),"mean_prediction":{k:float(p[k].mean()) for k in ["math_linear","frozen_mlp","lora_selected"]},"frozen_lora_rank_spearman":float(p.frozen_mlp.corr(p.lora_selected,method="spearman")),"bins":bins}
        if split=="validation":
            loss_delta=(p.lora_selected-q)**2-(p.frozen_mlp-q)**2
            cases=[]
            for i in loss_delta.sort_values(ascending=False).head(10).index:
                cases.append({"index":int(i),"problem":records[int(i)]["problem"],"gold":records[int(i)]["gold"],"frozen_prediction":float(p.loc[i,"frozen_mlp"]),"lora_prediction":float(p.loc[i,"lora_selected"]),"observed_rate":labels[int(i)]["rate"],"sample_grades":labels[int(i)]["samples"]})
            out[split]["largest_lora_regressions"]=cases
    (ROOT/"calibration_diagnostics.json").write_text(json.dumps(out,indent=2,ensure_ascii=False))
    print(json.dumps({k:{j:v for j,v in val.items() if j!="largest_lora_regressions"} for k,val in out.items()},indent=2))


if __name__=="__main__":main()
