import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pilot import evaluate_task, load_tasks


class PilotTest(unittest.TestCase):
    def test_three_arms_and_costs_through_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks, out = root / "tasks.jsonl", root / "results.jsonl"
            tasks.write_text(''.join(json.dumps({"id": i, "task": "original task", "hint": "intermediate",
                                                 "hint_cost": 1}) + '\n' for i in ('x', 'y')))
            adapter = """
import json, sys
r = json.load(sys.stdin)
assert r['task'] == 'original task' and r['seed'] == 42
if r['budget'] == 100:
    assert r['hint'] is None
    status, cost = ('pass' if r['id'] == 'x' else 'fail'), 10
else:
    assert r['budget'] == 10
    if r['hint'] == 'intermediate':
        status, cost = 'fail', 2
    else:
        assert r['hint'] is None
        status, cost = 'budget_exhausted', 2
print(json.dumps({'status': status, 'cost': cost}))
"""
            proc = subprocess.run([sys.executable, str(Path(__file__).with_name("pilot.py")),
                                   "--tasks", str(tasks), "--out", str(out), "--short-budget", "10",
                                   "--full-budget", "100", "--adapter", sys.executable, "-c", adapter],
                                  check=True, capture_output=True, text=True)
            report = json.loads(proc.stdout)
            self.assertEqual(report["original_pass_rate"], .5)
            self.assertEqual(report["hinted_short"]["original_passes_among_skipped"], 1)
            self.assertEqual(report["hinted_short"]["simulated_policy_cost"], 6)
            self.assertEqual(report["unhinted_short"]["simulated_policy_cost"], 24)
            self.assertEqual(report["unhinted_short"]["skip_rate"], 0)
            self.assertEqual(len(out.read_text().splitlines()), 2)
            self.assertNotIn("intermediate", out.read_text())

    def test_full_run_requires_official_label(self):
        row = {"id": "a", "task": "text", "hint": "hint", "hint_cost": 0}
        with self.assertRaisesRegex(ValueError, "official policy"):
            evaluate_task(row, lambda _: {"status": "budget_exhausted", "cost": 0},
                          short_budget=1, full_budget=2, seed=42)

    def test_reject_extra_manifest_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            path.write_text('{"id":"a","task":"t","hint":"h","hint_cost":0,"gold":"answer"}')
            with self.assertRaisesRegex(ValueError, "exactly"):
                load_tasks(path)


if __name__ == "__main__":
    unittest.main()
