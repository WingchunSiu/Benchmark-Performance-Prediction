"""Independent local answer grading; test grading gated by model-selection lock."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"self_success_20261020"))
from grading import GRADING_POLICY,grade


def grade_rows(outputs,records):
    result=[]
    for r in outputs:
        record=records[r["index"]]
        samples=[]
        for s in r["samples"]:
            y,method,box=grade(s["text"],record["gold"])
            if y is None:
                raise ValueError(f"Unparsed gold at {r['index']}; resolve explicitly before analysis")
            samples.append({"label":y,"grading_method":method,"boxed":box,"output_tokens":s["output_tokens"],"finish_reason":s["finish_reason"]})
        labels=[s["label"] for s in samples]
        result.append({"index":r["index"],"split":record["split"],"samples":samples,"rate":float(np.mean(labels)),"mixed_groups":[int(0<sum(labels[j:j+4])<len(labels[j:j+4])) for j in range(0,len(labels),4)],"mean_output_tokens":float(np.mean([s["output_tokens"] for s in samples])),"input_tokens":r["input_tokens"]})
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--split",choices=["train","validation","test","fit"],default="fit");parser.add_argument("--server",action="store_true");args=parser.parse_args()
    records={r["index"]:r for r in map(json.loads,(ROOT/"records.jsonl").read_text().splitlines())}
    if args.server:
        for line in sys.stdin:
            try:
                out=grade_rows(json.loads(line),records)
                print(json.dumps({"rows":out}),flush=True)
            except Exception as e:
                print(json.dumps({"error":repr(e)}),flush=True)
        return
    splits=["train","validation"] if args.split=="fit" else [args.split]
    if "test" in splits:
        assert (ROOT/"LOCK.json").exists()
    for split in splits:
        outputs=[]
        for file in sorted((ROOT/"rollouts").glob(split+"_*.jsonl")):
            outputs.extend(map(json.loads,file.read_text().splitlines()))
        expected={i for i,r in records.items() if r["split"]==split}
        assert {r["index"] for r in outputs}==expected
        graded=grade_rows(outputs,records)
        (ROOT/f"labels_{split}.json").write_text(json.dumps({"grading_policy":GRADING_POLICY,"rows":graded},indent=2))
        print(json.dumps({"split":split,"questions":len(graded),"success_rate":float(np.mean([r["rate"] for r in graded])),"mixed_group_fraction":float(np.mean([g for r in graded for g in r["mixed_groups"]])),"truncated":sum(s["finish_reason"]=="length" for r in graded for s in r["samples"])}),flush=True)


if __name__=="__main__":main()
