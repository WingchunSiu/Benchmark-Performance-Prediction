# Experiment collections

## Status and evidence

- **Current work:** [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) tracks active runs, current baselines and decisions. Read it before launching anything.
- **Official 1.7B baseline:** the [complete-task comparison](task_information/full_task_history/RESULTS.md) is complete. Its [protocol](task_information/full_task_history/protocol.json) and [remote reproduction script](task_information/full_task_history/run.sh) document the run.
- **Merged worktree studies:** [trajectory supervision](task_information/trajectory_supervision/RESULTS.md) includes the completed behavior-mode and assistant-token replays; the [hinted short-rollout pilot](task_information/hinted_probe/README.md) is an unrun harness with local tests.
- **Previous or paused work:** the [evidence inventory](../research/inventory.md) records status and findings across all batches. For example, the [8,000-question expansion](controlled_math/paused_expansion/README.md) is paused, the [strong-assessor pilot](task_information/llm_assessor_pilot/FINDINGS.md) is historical report evidence, and the [early binary-only LoRA comparison](history/public_outcomes/REPORT.md) is a completed baseline check.

## On-disk layout

Collections retain stable paths by research batch, not by current status. A completed or paused study can stay in its original batch: other runners import the expansion engine, and the report links to the assessor pilot. An old “next step” in those collections is part of the study record, not a current instruction.

| Batch | Contents |
|---|---|
| [controlled_math/](controlled_math) | Controlled outcome data, baseline evaluation, grading audit and solver-size replication |
| [coverage_readouts/](coverage_readouts) | Official task coverage, training scale, nonlinear readouts, MoE and layer comparisons |
| [task_information/](task_information) | Prompt representations, instruction-following transfer and complete-task/history experiments |
| [history/](history) | Earlier pilots, inactive alternatives and historical audits; open only for a specific evidence question |

Dates and original paths are recorded in [manifest.json](manifest.json). The pre-migration source snapshot is Git commit `4400ae2`; audit JSON keeps its original paths and hashes. Remote run IDs are unchanged.
