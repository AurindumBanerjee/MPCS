# ESConv (emotional support conversations)

Status: **done** (the main experiments live in `CogSci_Assistance/esconv_bench/`; nothing is duplicated here).

| | |
|---|---|
| Source | https://github.com/thu-coai/Emotional-Support-Conversation (`ESConv.json`) |
| Licence | CC BY-NC 4.0, non-commercial |
| Local copy | `datasets/raw/ESConv.json` (repository root, git-ignored) |
| Size | 1,300 conversations, 18,376 labelled supporter turns |
| Role in the paper | The supporter-facing task: recall similar past episodes and show strategy options with evidence; also the supporter win-stay-lose-shift test and the query-efficiency benchmark |

Reproduce (from the repository root):

```
python CogSci_Assistance/esconv_bench/build_benchmark.py
python CogSci_Assistance/esconv_bench/build_support_kg.py
python CogSci_Assistance/esconv_bench/evaluate.py --split test
python CogSci_Assistance/esconv_bench/report_esconv.py
python CogSci_Assistance/esconv_bench/supporter_wsls.py
python CogSci_Assistance/esconv_bench/query_efficiency.py
```

Results: `CogSci_Assistance/reports/ESCONV_RESULTS.md`, `ESCONV_SUPPORTER_WSLS.md`, `QUERY_EFFICIENCY.md`.
