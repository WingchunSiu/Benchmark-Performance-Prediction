"""Build the report's workflow diagram, result tables, and plots."""

import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
STUDY = (HERE.parent / "experiments/task_information/benchmark_specific/"
         "score_confirmation/joint_training")
FIGURES = HERE / "figures"
FAMILIES = ("mmlu", "gpqa", "cruxeval_output", "mbpp_plus")
FAMILY_LABELS = ("MMLU-Pro", "GPQA", "CRUXEval-output", "MBPP+")
NAVY = "#0F4D92"
RED = "#B64342"
TEAL = "#277A77"
GRAY = "#515B66"

RESULT_GROUPS = (
    (
        ("Global pass rate", "full__pooled_rate"),
        ("Support-group pass rate", "full__support_rate"),
    ),
    (
        ("Pooled logistic (score)", "full__logistic__score"),
        ("MLP (score)", "full__mlp__score"),
        ("Joint MoE (score, epoch 0)", "full__moe__score"),
    ),
    (
        ("Pooled logistic (NLL)", "full__logistic__nll"),
        ("MLP (NLL)", "full__mlp__nll"),
        ("Joint MoE (NLL)", "full__moe__nll"),
    ),
    (
        ("Earlier 1.7B logistic pair", "reference__frozen_knowledge_code"),
        ("Separate logistic heads (score)", "reference__separate3_score"),
        ("Source-routed MoE (score)", "reference__moe3_score"),
    ),
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.3,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.45,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def read(name):
    return json.loads((STUDY / name).read_text())


def tex_rows(file, *groups):
    blocks = ["".join(" & ".join(row) + r" \\" + "\n" for row in rows) for rows in groups]
    (FIGURES / file).write_text((r"\addlinespace[3pt]" + "\n").join(blocks) + r"\bottomrule" + "\n")


def two_decimals(value):
    return f"{value:.2f}"


def predictor_workflow():
    fig = plt.figure(figsize=(6.75, 0.85))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 6.75), ylim=(0, 0.85))
    ax.set_axis_off()
    stages = (
        (0.03, 0.81, "Prompt", ""),
        (1.00, 1.18, "Solver prefill", "Frozen Qwen3-1.7B"),
        (2.34, 1.38, "Input features", "Last-token state (2,048)\n+ inference settings (3)"),
        (3.88, 1.37, "Fitted predictor", "Logistic, MLP, or MoE\nPass probability $p_i$"),
        (5.41, 1.31, "Benchmark score", "Mean of $p_i$ over tasks"),
    )
    for index, (left, width, heading, detail) in enumerate(stages):
        fill, edge = ("#EEF4FB", NAVY) if index in (2, 3) else ("#F5F6F7", GRAY)
        ax.add_patch(FancyBboxPatch(
            (left, 0.08), width, 0.69, boxstyle="round,pad=0,rounding_size=0.045",
            facecolor=fill, edgecolor=edge, linewidth=0.85,
        ))
        center = left + width / 2
        ax.text(center, 0.56 if detail else 0.425, heading, ha="center", va="center",
                fontweight="bold", fontsize=8.4, color="#202830")
        if detail:
            ax.text(center, 0.31, detail, ha="center", va="center",
                    fontsize=7.6, color="#202830", linespacing=1.25)
    for (left, width, _, _), (next_left, _, _, _) in zip(stages, stages[1:]):
        ax.add_patch(FancyArrowPatch(
            (left + width, 0.425), (next_left, 0.425), arrowstyle="-|>",
            shrinkA=1.2, shrinkB=1.2, mutation_scale=7, linewidth=0.85, color=GRAY,
        ))
    fig.savefig(FIGURES / "predictor_workflow.pdf")
    plt.close(fig)


def tables(evaluation, fit):
    actual = evaluation["full__logistic__score"]["families"]
    official = ("Official held-out score", *(two_decimals(actual[f]["actual_percent"]) for f in FAMILIES), "--")
    groups = [[official]]
    for group in RESULT_GROUPS:
        rows = []
        for name, key in group:
            v = evaluation[key]
            cells = [two_decimals(v["families"][f]["predicted_percent"]) for f in FAMILIES]
            mae = two_decimals(v["primary_mae_pp"])
            if key == "reference__frozen_knowledge_code":
                mae = r"\textbf{" + mae + "}"
            rows.append((name, *cells, mae))
        groups.append(rows)
    tex_rows("benchmark_table.tex", *groups)

    choices = fit["choices"]
    rows = []
    for method, label in (("logistic", "Logistic"), ("mlp", "MLP"), ("moe", "Joint MoE")):
        for rule_name, rule in (("Score", "score"), ("NLL", "nll")):
            c = choices[f"full__{method}__{rule}"]
            if method == "logistic":
                cfg = r"$C_{\mathrm{ref}}=" + f"10^{{{round(math.log10(c['c']))}}}" + "$"
                epoch = "--"
            else:
                config = c["config"]
                prefix = str(config["width"]) + " units" if method == "mlp" else config["init"].title()
                cfg = f"{prefix}, {config['weight_decay']:g}"
                epoch = str(c["epoch"])
            rows.append((label, rule_name, cfg, epoch, two_decimals(c["score"]), f"{c['nll']:.3f}"))
    tex_rows("development_table.tex", rows)


def family_bias(evaluation):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.48), sharex=True, sharey=True)
    methods = (
        ("logistic", "Pooled logistic", GRAY, "x", -0.24),
        ("mlp", "MLP", RED, "^", -0.08),
        ("moe", "Joint MoE", NAVY, "o", 0.08),
        (None, "Earlier 1.7B logistic pair", TEAL, "s", 0.24),
    )
    for ax, rule, title in zip(axes, ("score", "nll"),
                               ("(a) Select by development score error", "(b) Select by development log loss")):
        ax.set_title(title, loc="left", pad=8)
        ax.axvline(0, color="#818891", lw=0.8)
        ax.grid(axis="x", color="#E8EBEF", linewidth=0.75)
        ax.set_axisbelow(True)
        for method, _, color, marker, offset in methods:
            key = f"full__{method}__{rule}" if method else "reference__frozen_knowledge_code"
            values = [evaluation[key]["families"][f]["bias_pp"] for f in FAMILIES]
            face = "white" if method == "moe" and rule == "score" else color
            ax.plot(values, [i + offset for i in range(4)], linestyle="none", marker=marker,
                    markersize=5.7, markerfacecolor=face, markeredgecolor=color, markeredgewidth=1.0)
        ax.set_xlim(-10, 30)
        ax.set_ylim(3.53, -0.53)
        ax.set_yticks(range(4), FAMILY_LABELS)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-10, 0, 10, 20, 30])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Estimated minus official score (pp)")
    handles = [Line2D([], [], marker=marker, color=color, label=label, linestyle="none", markersize=5.5)
               for _, label, color, marker, _ in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=4, fontsize=7.8,
               columnspacing=1.25, handletextpad=0.35)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.88, bottom=0.30, wspace=0.22)
    fig.savefig(FIGURES / "benchmark_bias.pdf", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def diagnostics(fit, replay, trained_only):
    traces = [row["trace"] for row in fit["fits"]["full"]["moe"] if row["config"]["id"] == 0]
    assert len(traces) == 3
    epochs = [item["epoch"] for item in traces[0]]
    assert all([item["epoch"] for item in tr] == epochs for tr in traces)
    records = [row for row in replay["records"] if row["config"]["id"] == 3 and row["epoch"] == 25]
    assert len(records) == 3
    original = mean(row["roles"]["query_gpqa"]["mixture"]["predicted_percent"] for row in records)
    without = mean(row["roles"]["query_gpqa"]["without_most_code_trained_expert"]["predicted_percent"]
                   for row in records)
    actual = trained_only["families"]["gpqa"]["actual_percent"]
    assert abs(original - trained_only["families"]["gpqa"]["predicted_percent"]) < 1e-4

    fig, (loss, gpqa) = plt.subplots(1, 2, figsize=(6.75, 2.22), gridspec_kw={"width_ratios": [1, 1.1]})
    loss.set_title("(a) Training and development loss", loc="left", pad=8)
    for role, color, marker in (("train", GRAY, "o"), ("dev", NAVY, "s")):
        values = [mean(tr[i][role]["nll"] for tr in traces) for i in range(len(epochs))]
        loss.plot(epochs, values, color=color, marker=marker, markersize=3.4, label=role.capitalize())
    loss.set_xscale("symlog", linthresh=5)
    loss.set_xticks([0, 5, 10, 25, 50, 200], ["0", "5", "10", "25", "50", "200"])
    loss.set(xlabel="Epoch (symmetric log scale)", ylabel="Mean log loss", ylim=(0, 1.57))
    loss.legend(loc="upper left", ncol=2, fontsize=7.7, borderaxespad=0.1, handlelength=1.4)

    gpqa.set_title("(b) GPQA routing diagnostic", loc="left", pad=8)
    gpqa.axvline(actual, color=GRAY, linestyle="--", linewidth=1.05)
    gpqa.text(actual + 1.25, 1.47, f"Official {actual:.2f}%", color=GRAY, fontsize=7.7)
    gpqa.barh([1, 0], [original, without], height=0.43, color=[NAVY, TEAL])
    for i, v in zip([1, 0], [original, without]):
        gpqa.text(v + 1.4, i, f"{v:.2f}%", va="center", fontweight="bold", fontsize=8.1)
    gpqa.set_yticks([1, 0], ["Cold MoE, 25 epochs", "Remove code expert"])
    gpqa.set(xlim=(0, 88), ylim=(-0.48, 1.73), xlabel="Estimated GPQA score (%)")
    gpqa.set_xticks([0, 20, 40, 60, 80])
    gpqa.tick_params(axis="y", length=0)
    gpqa.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.82, wspace=0.62)
    fig.savefig(FIGURES / "moe_diagnostics.pdf", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    predictor_workflow()
    evaluation = read("evaluate_report.json")["methods"]
    fit = read("fit.json")
    tables(evaluation, fit)
    family_bias(evaluation)
    diagnostics(fit, read("debug_components.json"), read("trained_only_diagnostic.json"))


if __name__ == "__main__":
    main()
