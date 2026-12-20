"""
Flags decimal numbers and percentages in the manuscript draft that appear in none of the result files.
A match is by string, so write numbers as the reports print them (or the rounded form of a printed value).

Run:  python Oxford/manuscript/check_numbers.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = [ROOT / "Oxford/results/RESULTS.md", HERE / "abstract.md",
           ROOT / "CogSci_Assistance/reports/ESCONV_RESULTS.md", ROOT / "CogSci_Assistance/reports/ESCONV_SUPPORTER_WSLS.md",
           ROOT / "CogSci_Assistance/reports/QUERY_EFFICIENCY.md"]
JSONS = [ROOT / "CogSci_Assistance/reports/esconv_results.json", ROOT / "CogSci_Assistance/reports/esconv_efficiency.json",
         ROOT / "CogSci_Assistance/reports/esconv_supporter_wsls.json", ROOT / "datasets/processed/esconv_bench_stats.json"] + list((ROOT / "Oxford/datasets").glob("*/results/*.json"))
corpus = "\n".join(p.read_text(encoding="utf-8") for p in SOURCES if p.exists())
vals = set()


def walk(o):
    if isinstance(o, float):
        for nd in range(1, 6):
            vals.add(f"{o:.{nd}f}")
            vals.add(f"{100 * o:.{nd - 1}f}" if nd > 1 else f"{100 * o:.0f}")
            vals.add(f"{o:+.{nd}f}")
            vals.add(f"{-o:+.{nd}f}")
    elif isinstance(o, dict):
        [walk(v) for v in o.values()]
    elif isinstance(o, list):
        [walk(v) for v in o]
    elif isinstance(o, int):
        vals.add(str(o)); vals.add(f"{o:,}")


for p in JSONS:
    if p.exists():
        walk(json.load(open(p, encoding="utf-8")))
draft = (HERE / "manuscript_draft.md").read_text(encoding="utf-8")
draft = re.sub(r"^### Word budget.*", "", draft, flags=re.S | re.M)
missing = []
for m in re.finditer(r"[+\-−]?\d[\d,]*\.\d+%?|\b\d{1,3}(?:,\d{3})+\b|\b\d+(?:\.\d+)?%", draft):
    tok = m.group(0).replace("−", "-")
    core = tok.rstrip("%")
    if core in corpus or core in vals or core.lstrip("+-") in corpus or core.lstrip("+-") in vals:
        continue
    missing.append(tok)
print(f"{len(missing)} numbers not found in the result files:")
print(sorted(set(missing)))
