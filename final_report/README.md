# Final report files

Current manuscript: the **November 6 initial draft**, not a report of the latest
research. The nonlinear experiments and smaller-solver studies were subsequently
completed; manuscript integration is still pending.

- [Current research state](../RESEARCH_NOTES.md)
- [Remaining writing and delivery tasks](REVISION_PLAN.md)
- [Editable manuscript](main.tex) and [bibliography](main.bib)
- [Initial distribution PDF](../output/pdf/cs467_final_report_initial.pdf)
- [Initial document checks](verification.json)
- [November 6 manual review](DEVELOPMENT_REVIEW.md)

## Build and check

From this directory:

```sh
tectonic -X compile main.tex --keep-logs --keep-intermediates
python3 verify_report.py
cp main.pdf ../output/pdf/cs467_final_report_initial.pdf
```

The verifier currently checks the initial draft. Update its numerical expectations
when revising the manuscript. It needs pypdf; a previously used runtime is
`/Users/michaelx/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3`.
Render and inspect all pages after a substantive revision. Keep 5–6 body pages,
excluding references, without reducing template fonts or margins. Existing
rendered pages live in `../tmp/pdfs/final_report/`.

## Reproduce the old manual review

From `/Users/michaelx/school`:

```sh
modal run cs467/project/final_report/review_development.py --show-examples
modal run cs467/project/final_report/review_development.py --diagnostic
```

These are CPU operations on saved outcomes and do not generate solver answers
or change grades. Raw review material stays on Modal, run
`/runs/cs467-final-report-review-20261106-v1` on volume
`cs467-public-outcomes-20261023`. This review concerns the old head.

For source versions, configurations and individual experiment commands, use each
experiment's protocol and README through the current research note. The complete
submission package and its verified sharing/access mechanism remain unfinished.
