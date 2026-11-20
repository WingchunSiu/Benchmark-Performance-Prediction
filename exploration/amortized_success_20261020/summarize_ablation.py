"""Interpret adapter/head toggles without changing locked models or policies."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"self_success_20261020"))
from analyze import metrics


def main():
    a=np.load(ROOT/"student/ablation_predictions.npz");original=np.load(ROOT/"student/neural_predictions.npz")
    assert np.array_equal(a["indices"],original["indices"])
    frozen_delta=float(np.max(np.abs(a["base_frozen_head"]-original["frozen_mlp"])))
    lora_delta=float(np.max(np.abs(a["adapter_updated_head"]-original["lora_selected"])))
    assert frozen_delta<1e-4 and lora_delta<1e-4,(frozen_delta,lora_delta)
    result={"scope":"Post-hoc interpretation and saved-checkpoint integrity check, no selection or retraining.","max_reproduction_error":{"frozen":frozen_delta,"lora":lora_delta},"splits":{}}
    for split in ["validation","test"]:
        labels=json.loads((ROOT/f"labels_{split}.json").read_text())["rows"];ids=[r["index"] for r in labels];q=np.array([r["rate"] for r in labels]);out={}
        for key in a.files:
            if key=="indices":continue
            prob=a[key][ids];out[key]={**metrics(prob,q),"mean_probability_change_from_frozen":float(np.mean(prob-a["base_frozen_head"][ids])),"rank_spearman_with_frozen":float(pd.Series(prob).corr(pd.Series(a["base_frozen_head"][ids]),method="spearman"))}
        result["splits"][split]=out
    (ROOT/"ablation_results.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=="__main__":main()
