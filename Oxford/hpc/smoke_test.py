"""Quick check that the environment and data work: builds LoCoMo tasks and scores the fixed hybrid (no fitting)."""
import sys
from pathlib import Path

OX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OX))
import learn_parameters as P  # noqa: E402

tasks = P.locomo_tasks()
r = sum(P.LN.recall(t, t["rec"]["hybrid"][0]) for t in tasks) / len(tasks)
print("python", sys.version.split()[0], "| LoCoMo tasks", len(tasks), "| fixed hybrid recall@10", round(r, 4))
