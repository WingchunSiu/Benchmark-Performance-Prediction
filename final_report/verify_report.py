"""Check the draft against saved aggregate evidence and the compiled PDF.

This is an artifact audit, not a rerun of model evaluation. It catches stale table
values, unresolved references, page-limit errors, and missing draft-status labels.
"""
import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
checks = {}


def read(path):
    return json.loads(path.read_text())


def check(name, condition):
    checks[name] = bool(condition)
    if not condition:
        raise AssertionError(name)


tex = (HERE / "main.tex").read_text()
plain = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", tex)
compact = re.sub(r"\s+", "", plain)


def row(label, cells):
    expected = label + "&" + "&".join(cells) + r"\\"
    return re.sub(r"\s+", "", expected) in compact


latest_path = PROJECT / "experiments/controlled_math/four_group_eval/evaluate.json"
broad_path = PROJECT / "experiments/controlled_math/generalization/evaluate.json"
latest = read(latest_path)
broad = read(broad_path)
fresh = read(PROJECT / "experiments/controlled_math/frozen_head_eval/evaluate.json")

labels = {
    "final_logistic": "Final-layer logistic",
    "layer24_logistic": "Layer-24 logistic",
    "length": "Length/count features",
    "tfidf": "TF-IDF word features",
    "training_constant": "Training-rate constant",
}
for key, label in labels.items():
    m = latest["metrics"][key]
    check("latest_method/" + key, row(label, [
        f"{m['equal_group_nll']:.4f}", f"{m['equal_group_brier']:.4f}",
        f"{100*m['equal_group_mean_absolute_forecast_error']:.2f}"]))

for key, label in [("gsm8k", "GSM8K"), ("math_level5", "MATH level 5"),
                   ("mmlu_math", "MMLU mathematics"), ("mmlu_science", "MMLU science")]:
    m = latest["metrics"]["final_logistic"]["groups"][key]
    low, high = m["forecast_error_ci95"]
    check("latest_group/" + key, row(label, [
        f"{100*m['mean_raw_prediction']:.2f}\\%", f"{100*m['observed']:.2f}\\%",
        f"${100*m['forecast_error']:+.2f}\\ [{100*low:.2f},{100*high:.2f}]$",
        f"{m['nll']:.4f}", f"{m['auroc']:.3f}", str(m["failures"])]))
    check("latest_group_size/" + key, m["questions"] == 200 and m["answers"] == 400)

broader_labels = {
    "constant": "Constant training rate", "verbal": "Verbal confidence",
    "all_data_length": "Length/count features", "all_data_tfidf": "TF-IDF word features",
    "historical_mmlu": "Historical MMLU head", "word_problems": "Word only, 796",
    "easy_math": "Easy MATH, 796", "harder_math": "Harder MATH, 796",
    "broad_math": "Easy + harder MATH, 796", "mixed": "Mixed, 796",
    "all_math": "All MATH, 1,600", "all_data": "Full data, layer 24",
    "all_data_final": "Full data, final", "breadth_budget": r"2,388 questions $\times$ 1 answer",
    "repeats_budget": r"1,194 questions $\times$ 2 answers", "centroid": "Class-mean direction",
    "mlp": "Midterm MLP",
}
for key, label in broader_labels.items():
    m = broad["metrics"][key]["averages"]
    check("broader_method/" + key, row(label, [
        f"{m['equal_panel']['nll']:.3f}", f"{m['external_sources']['nll']:.3f}"]))

training = read(PROJECT / "experiments/controlled_math/four_group_eval/feature_audit.json")["training"]
for key, label in [("gsm8k", "GSM8K"), ("easy_math", "MATH levels 1--2"),
                   ("harder_math", "MATH levels 3--5")]:
    m = training[key]
    check("training_counts/" + key, row(label, [f"{m['questions']:,}",
          f"{m['successes']:,}", f"{m['failures']:,}"]))
check("training_totals", row("Total", ["2,396", "4,399", "393"]))

word = broad["metrics"]["word_problems"]["averages"]
mix = broad["metrics"]["mixed"]["averages"]
for key, shown in [("equal_panel", "29.9"), ("external_sources", "34.7")]:
    improvement = 100 * (1 - mix[key]["nll"] / word[key]["nll"])
    check("coverage_reduction/" + key, f"{improvement:.1f}" == shown and shown + r"\%" in tex)

dev = read(PROJECT / "experiments/controlled_math/data_recipe/fit.json")["methods"]
for key in ["mixed", "all_data", "all_data_final"]:
    check("selected_development_loss/" + key, f"{dev[key]['development_score']:.4f}" in tex)
check("fresh500_logistic", f"{fresh['metrics']['final_logistic']['nll']:.3f}" in tex)
check("fresh500_lda", f"{fresh['metrics']['lda']['nll']:.3f}" in tex)
check("fresh500_lda_calibrated", f"{fresh['metrics']['lda_calibrated']['nll']:.3f}" in tex)

review = read(HERE / "development_review.json")
diagnostic = {r["index"]: r for r in read(HERE / "development_checker_diagnostic.json")}
check("manual_review_selection", review["sample_questions"] == 40 and review["pool_questions"] == 260
      and len(review["inspected_indices"]) == 6)
check("manual_checker_counts", diagnostic[2522]["diagnostic_successes"] == 6
      and diagnostic[2654]["diagnostic_successes"] == 4
      and diagnostic[2420]["diagnostic_successes"] is None)

reader = PdfReader(HERE / "main.pdf")
pages = [p.extract_text() for p in reader.pages]
reference_pages = [i + 1 for i, text in enumerate(pages) if re.search(r"\bReferences\b", text)]
check("references_start_separately", reference_pages == [7])
check("six_body_pages", len(pages) == 7 and "7. Conclusion" in pages[5])
check("all_required_sections", all(s in tex for s in [
    r"\begin{abstract}", r"\section{Introduction}", r"\section{Related Work}",
    r"\section{Dataset and Evaluation}", r"\section{Methods}", r"\section{Experiments}",
    r"\section{Discussion}", r"\section{Conclusion}"]))
check("draft_status_present", "Initial draft, November 6, 2026" in pages[0]
      and "not ready for submission" in pages[0])
check("new_method_pending", "A substantive nonlinear refinement beyond the midterm is pending." in tex)
check("no_unresolved_citations", "?" not in "".join(pages[6:]) and "(?)" not in "".join(pages))
log = (HERE / "main.log").read_text()
check("no_overfull_boxes", "Overfull" not in log)
check("no_undefined_references", not re.search(r"undefined|multiply defined", log, re.I))

citations = set()
for group in re.findall(r"\\cite\w*\{([^}]+)\}", tex):
    citations.update(group.split(","))
bib = (HERE / "main.bib").read_text()
entries = set(re.findall(r"@\w+\{([^,]+),", bib))
check("all_citation_keys_exist", citations <= entries)
check("refreshed_related_work", {"vanadrichem2026", "zeng2026", "truong2025"} <= citations)

output = {
    "date": "2026-11-06", "checks": checks, "body_pages": 6, "reference_pages": 1,
    "pdf_sha256": hashlib.sha256((HERE / "main.pdf").read_bytes()).hexdigest(),
    "tex_sha256": hashlib.sha256((HERE / "main.tex").read_bytes()).hexdigest(),
    "source_json_sha256": {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [latest_path, broad_path]},
    "scope": "Artifact and numerical audit of an initial draft. Does not establish completion of pending experiments or course method requirements.",
}
(HERE / "verification.json").write_text(json.dumps(output, indent=2) + "\n")
print(f"Passed {len(checks)} artifact checks; six body pages and one references page.")
