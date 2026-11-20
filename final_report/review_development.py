"""CPU-only review of cached development predictions. Raw examples stay on Modal.

Run once with --show-examples to inspect bounded text in the terminal. The local
JSON stores only IDs, aggregate scores, and selection metadata. No model is fit.
"""
import json
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
app = modal.App("cs467-final-report-review-20261106")
volume = modal.Volume.from_name("cs467-public-outcomes-20261023")
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy==2.2.6")
diagnostic_image = image.pip_install("math-verify[antlr4_13_2]==0.8.0")


@app.function(image=image, cpu=1, memory=2048, timeout=300,
              volumes={"/runs": volume})
def review():
    import hashlib
    import numpy as np

    volume.reload()
    root = Path("/runs/cs467-data-quality-20261028-v1")
    rows = [json.loads(s) for s in (root / "records.jsonl").open()]
    grades = {g["index"]: g for g in json.loads((root / "grades.json").read_text())}
    path = root / "fits/all_data_final/prediction.npy"
    p = np.load(path)
    pool = [r["index"] for r in rows if r["role"] in ("dev_id", "dev_ood")]
    seed = 46711064
    chosen = np.random.default_rng(seed).choice(pool, 40, replace=False).tolist()
    summaries = []
    for i in chosen:
        g = grades[i]
        summaries.append({"index": i, "group": rows[i]["group"],
                          "topic": rows[i]["topic"], "predicted": float(p[i]),
                          "successes": g["successes"], "answers": g["n"],
                          "observed": g["successes"] / g["n"]})
    ranked = sorted(summaries,
                    key=lambda r: abs(r["predicted"] - r["observed"]), reverse=True)
    inspected = ranked[:6]
    wanted = {r["index"] for r in inspected}
    outputs = {}
    for shard in range(4):
        for batch in sorted((root / f"shard_{shard}").glob("batch_*.jsonl")):
            for s in batch.open():
                item = json.loads(s)
                if item["index"] in wanted:
                    assert item["index"] not in outputs
                    outputs[item["index"]] = item
    examples = []
    for r in inspected:
        i = r["index"]
        g = grades[i]
        # One representative failure, if present; otherwise the first success.
        j = next((j for j, s in enumerate(g["samples"]) if not s["correct"]), 0)
        text = outputs[i]["samples"][j]["text"]
        examples.append({**r, "question": rows[i]["problem"],
                         "reference": rows[i]["gold"], "sample": j,
                         "grade": g["samples"][j],
                         "response_start": text[:1800],
                         "response_tail": text[-2200:]})
    summary = {"seed": seed, "pool_questions": len(pool), "sample_questions": 40,
               "selection": "Uniform random development questions, independent of predictions and labels; inspect the six largest absolute forecast-minus-observed gaps within this sample.",
               "scope": "Previously used development data; descriptive manual review, not independent confirmation. Six answers per question give noisy empirical success fractions.",
               "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "sample": summaries, "inspected_indices": [r["index"] for r in inspected]}
    dest = Path("/runs/cs467-final-report-review-20261106-v1")
    dest.mkdir(exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (dest / "raw_examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    volume.commit()
    return {"summary": summary, "examples": examples}


@app.function(image=diagnostic_image, cpu=1, memory=2048, timeout=300,
              volumes={"/runs": volume})
def diagnose():
    import re
    from math_verify import parse, verify

    volume.reload()
    root = Path("/runs/cs467-data-quality-20261028-v1")
    rows = [json.loads(s) for s in (root / "records.jsonl").open()]
    wanted = {2522, 2654, 2420}
    results = []
    for shard in range(4):
        for batch in sorted((root / f"shard_{shard}").glob("batch_*.jsonl")):
            for line in batch.open():
                output = json.loads(line)
                i = output["index"]
                if i not in wanted:
                    continue
                r = rows[i]
                gold = parse(r["gold"])
                samples = []
                for s in output["samples"]:
                    text = s["text"]
                    pos = text.rfind("\\boxed{")
                    final = ""
                    if pos >= 0:
                        depth = 1
                        for end in range(pos + 7, len(text)):
                            depth += (text[end] == "{") - (text[end] == "}")
                            if depth == 0:
                                final = text[pos:end + 1]
                                break
                    pred = parse(final)
                    # Diagnostic only: exact conic category multiset, or numeric
                    # degree amount with unit and final punctuation removed.
                    if i == 2522:
                        reference_codes = sorted(re.findall(r"\b[CEHP]\b", r["gold"]))
                        answer_codes = sorted(re.findall(r"\b[CEHP]\b", final))
                        alternative = reference_codes == answer_codes
                    elif i == 2654:
                        normalized = r["gold"].replace("^\\circ.", "").replace("^\\circ", "")
                        normalized_pred = final.replace("^\\circ.", "").replace("^\\circ", "")
                        alternative = bool(verify(parse(normalized), parse(normalized_pred)))
                    else:
                        alternative = None
                    samples.append({"answer": final, "official_checker": bool(verify(gold, pred)),
                                    "diagnostic_equivalence": alternative,
                                    "parsed_reference": str(gold), "parsed_answer": str(pred)})
                results.append({"index": i, "samples": samples})
    dest = Path("/runs/cs467-final-report-review-20261106-v1")
    (dest / "diagnostic_examples.json").write_text(json.dumps(results, indent=2) + "\n")
    volume.commit()
    return results


@app.local_entrypoint()
def main(show_examples: bool = False, diagnostic: bool = False):
    if diagnostic:
        result = diagnose.remote()
        summary = [{"index": r["index"], "answers": len(r["samples"]),
                    "original_successes": sum(s["official_checker"] for s in r["samples"]),
                    "diagnostic_successes": (None if all(s["diagnostic_equivalence"] is None for s in r["samples"])
                                              else sum(s["diagnostic_equivalence"] is True for s in r["samples"]))}
                   for r in result]
        (LOCAL / "development_checker_diagnostic.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    result = review.remote()
    (LOCAL / "development_review.json").write_text(
        json.dumps(result["summary"], indent=2) + "\n")
    print(json.dumps(result["examples"] if show_examples else result["summary"], indent=2))
