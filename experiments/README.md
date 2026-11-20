# Experiment collections

Collections are grouped by research batch, with stable names. Dates and original paths are recorded once in [manifest.json](manifest.json); remote run IDs are unchanged.

| Batch | Contents |
|---|---|
| [controlled_math/](controlled_math) | Controlled outcome data, baseline evaluation, grading audit and solver-size replication |
| [coverage_readouts/](coverage_readouts) | Official task coverage, training scale, nonlinear readouts, MoE and layer comparisons |
| [task_information/](task_information) | Prompt representations, instruction-following transfer and complete-task/history experiments |
| [history/](history) | Earlier pilots, inactive alternatives and historical audits; open only for a specific evidence question |

Read **[RESEARCH_NOTES.md](../RESEARCH_NOTES.md)** for the current research state, and [the evidence index](../research/inventory.md) to find an existing result. An old “next step” inside a collection is part of that study's history, not a current instruction.

The pre-migration source snapshot is Git commit `4400ae2`. Existing audit JSON keeps its original paths/hashes; `manifest.json` maps these to the current layout. Model outcomes, fitted parameters and aggregate scores were preserved during the move.
