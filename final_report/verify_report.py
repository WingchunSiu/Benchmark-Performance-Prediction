"""Verify the final report against its frozen aggregate evidence."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "experiments/task_information/benchmark_specific/score_confirmation"
JOINT = SOURCE / "joint_training"
TRANSFER = SOURCE / "heldout_breadth" / "evaluate.json"
REPOSITORY = "https://github.com/WingchunSiu/Benchmark-Performance-Prediction/tree/cs467-final"
REPRODUCTION_GUIDE = "https://github.com/WingchunSiu/Benchmark-Performance-Prediction/blob/cs467-final/final_report/README.md"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def displayed_rows(name):
    path = HERE / "figures" / name
    return [line.removesuffix(r" \\").split(" & ") for line in path.read_text().splitlines() if " & " in line]


def check_results():
    evaluation = read(JOINT / "evaluate_report.json")
    methods = evaluation["methods"]
    populations = {"mmlu": (282, 586), "gpqa": (126, 447),
                   "cruxeval_output": (231, 672), "mbpp_plus": (120, 250)}
    printed = displayed_rows("benchmark_table.tex")
    assert len(printed) == 12
    assert printed[0][1:5] == [f"{100 * k / n:.2f}" for k, n in populations.values()]
    keys = (
        "full__pooled_rate", "full__support_rate", "full__logistic__score", "full__mlp__score",
        "full__moe__score", "full__logistic__nll", "full__mlp__nll", "full__moe__nll",
        "reference__frozen_knowledge_code", "reference__separate3_score", "reference__moe3_score",
    )
    for key, row in zip(keys, printed[1:]):
        method = methods[key]
        families = method["families"]
        assert row[1:5] == [f"{families[f]['predicted_percent']:.2f}" for f in populations]
        assert row[5].removeprefix(r"\textbf{").removesuffix("}") == f"{method['primary_mae_pp']:.2f}"
        mean_ae = sum(families[f]["ae_pp"] for f in populations) / 4
        assert abs(mean_ae - method["primary_mae_pp"]) < 1e-9

    fit = read(JOINT / "fit.json")
    dev_rows = displayed_rows("development_table.tex")
    assert len(dev_rows) == 6
    choices = fit["choices"]
    for row, method_rule in zip(dev_rows, ("logistic__score", "logistic__nll", "mlp__score",
                                           "mlp__nll", "moe__score", "moe__nll")):
        c = choices[f"full__{method_rule}"]
        assert row[3:] == [str(c.get("epoch", "--")), f"{c['score']:.2f}", f"{c['nll']:.3f}"]
    assert choices["full__moe__score"]["epoch"] == 0
    assert choices["full__moe__nll"]["epoch"] == 5

    debug = read(JOINT / "debug_components.json")
    rows = [r for r in debug["records"] if r["config"]["id"] == 3 and r["epoch"] == 25]
    assert len(rows) == 3
    report = [r["roles"]["query_gpqa"] for r in rows]
    assert round(sum(r["mixture"]["predicted_percent"] for r in report) / 3, 2) == 65.49
    assert round(sum(r["without_most_code_trained_expert"]["predicted_percent"] for r in report) / 3, 2) == 43.65
    return dict(populations=populations, reproduced_table_rows=len(printed) + len(dev_rows),
                checked_figure_diagnostic=True)


def check_pdf():
    reader = PdfReader(HERE / "main.pdf")
    pages = [unicodedata.normalize("NFKC", p.extract_text()) for p in reader.pages]
    refs = next(i for i, p in enumerate(pages) if re.search(r"(?m)^References\s*$", p))
    assert refs in (5, 6), f"{refs} body pages"
    body = "\n".join(pages[:refs])
    expected = ("Abstract", "Introduction", "Related Work", "Dataset and Evaluation", "Methods",
                "Experiments", "Discussion", "Conclusion", "Code, Data, and Reproduction")
    for section in expected:
        assert re.search(rf"(?m)^(?:\d+\. *)?{re.escape(section)}\s*$", body), section
    assert "November 6" not in body
    for figure in range(1, 4):
        assert f"Figure {figure}." in body
    assert "Table 1." in body and "Table 2." in body and "Table 3." in body
    assert not re.search(r"\b(?:Figure|Table)\s*\?\?", body)
    assert "65.49" in body and "43.65" in body
    structured = read(TRANSFER)["suites"]["ifstruct"]["item_analysis"]["by_type"]
    assert "On IFStruct" in body and "192 prompts per format" in " ".join(body.split())
    for fmt in ("json", "yaml"):
        group = structured[fmt]
        assert group["n"] == 192
        for value in (group["predicted"], group["actual"]):
            assert f"{100 * value:.1f}%" in body
    assert "EarlyEval" not in "\n".join(pages)
    links = {str(a.get_object().get("/A", {}).get("/URI", ""))
             for p in reader.pages[:refs] for a in p.get("/Annots", [])}
    assert {REPOSITORY, REPRODUCTION_GUIDE} <= links
    return dict(body_pages=refs, reference_pages=len(pages) - refs, required_sections=list(expected),
                figures=3, tables=3, repository_url=REPOSITORY, reproduction_guide_url=REPRODUCTION_GUIDE)


def main():
    artifacts = ["main.tex", "main.bib", "main.pdf", "build_results.py",
                 "benchmark_sources.json", "fetch_benchmark_sources.py",
                 "figures/predictor_workflow.pdf", "figures/benchmark_bias.pdf", "figures/moe_diagnostics.pdf",
                 "figures/benchmark_table.tex", "figures/development_table.tex"]
    evidence = ["evaluate_report.json", "fit.json", "debug_components.json",
                "trained_only_diagnostic.json", "error_review.json"]
    result = {**check_pdf(), **check_results(),
              "report_sha256": {f: sha(HERE / f) for f in artifacts},
              "evidence_sha256": {**{f: sha(JOINT / f) for f in evidence},
                                  "heldout_breadth/evaluate.json": sha(TRANSFER)}}
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['body_pages']} body pages and {result['reference_pages']} reference page(s).")


if __name__ == "__main__":
    main()
