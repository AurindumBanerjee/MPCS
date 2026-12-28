# Datasets: sources, licences and checksums

This repository redistributes unmodified copies of third-party data only where the licence allows it. Each dataset stays under **its own
licence**, not this repository's. ESConv and LoCoMo are **non-commercial**. Please cite the original authors.

## Included here

| Dataset | File | Licence | Source |
|:---|:---|:---|:---|
| ESConv | `datasets/raw/ESConv.json` | CC BY-NC 4.0; the authors state academic research use only | github.com/thu-coai/Emotional-Support-Conversation |
| LoCoMo | `Oxford/datasets/locomo/raw/locomo10.json` | CC BY-NC 4.0 (`LICENSE.txt` alongside) | github.com/snap-research/locomo |
| HRI CUES | `Oxford/datasets/hri_cues/raw/*.csv` | CC BY 4.0 | zenodo.org/records/12588810 |
| INTIMA | `Oxford/datasets/intima/raw/` | CC BY 4.0 | huggingface.co/datasets/AI-companionship/INTIMA |
| Psych-101 (the rows we sampled) | `datasets/raw/psych101_strided_raw.json` | Apache-2.0 | huggingface.co/datasets/marcelbinz/Psych-101 |

The Psych-101 file is a subset of the original rows, saved as JSON. The rest are the files as downloaded.

## Referenced, not included

| Dataset | Why | How to get it |
|:---|:---|:---|
| LongMemEval-S (cleaned), MIT | 277 MB, over GitHub's 100 MB file limit | huggingface.co/datasets/xiaowu0162/longmemeval-cleaned → `Oxford/datasets/longmemeval/raw/longmemeval_s_cleaned.json` |
| WildChat-1M, ODC-BY | real users' chat logs; not copied, for privacy | huggingface.co/datasets/allenai/WildChat-1M, via `supporting_codes/build_cogsci_dataset.py` |
| NRC VAD Lexicon v2.1 | its terms forbid redistribution | saifmohammad.com/WebPages/nrc-vad.html → `datasets/raw/NRC-VAD-Lexicon-v2.txt` |
| EmoWOZ-CS, Reddit companion chats | never obtained; access agreements needed | see their folders |

## SHA-256 of the files used

```
aa0556c5b330562ba009c1cd5137486bfa2a7255f33225a6524cd58f7efdd9af  datasets/raw/ESConv.json
5102ca20999ce8e7d957aa270d47d32ca8b23807094bcc5113a3329a78f1176b  datasets/raw/psych101_strided_raw.json
42c718817fc91d5c133581b24b0bb31d2b14a0b16edb19bc6ce6ab70343e5a45  datasets/raw/NRC-VAD-Lexicon-v2.txt
4e8d39b71c6e553d5d5f493168179555a61f4621606084496e026429860d2fa4  Oxford/datasets/hri_cues/raw/HRICUES_Dataset_Exchanges.csv
55d6608d53a42c0408dd771cd16c622d407bcaad970b8383d8e98c63b8603340  Oxford/datasets/hri_cues/raw/HRICUES_Dataset_Overall.csv
31b683f0592a88db078e9cd8f3b03eefbd59edeac14b7894a92894d1518eb136  Oxford/datasets/intima/raw/INTIMA.jsonl
095fdc2f7ab194995df4cc8fdd86bd91707acb246ec9d8f3a675d1a56d6631a6  Oxford/datasets/intima/raw/INTIMA.tsv
79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  Oxford/datasets/locomo/raw/locomo10.json
d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442  Oxford/datasets/longmemeval/raw/longmemeval_s_cleaned.json
```

## Citations

- **ESConv:** Liu et al. Towards Emotional Support Dialog Systems. ACL 2021. arXiv 2106.01144
- **LoCoMo:** Maharana et al. Evaluating Very Long-Term Conversational Memory of LLM Agents. 2024. arXiv 2402.17753
- **LongMemEval:** Wu et al. LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. ICLR 2025. arXiv 2410.10813
- **HRI CUES:** Irfan et al. HRI CUES Dataset - Anonymized. Zenodo, 2024. Record 12588810
- **INTIMA:** Kaffee, Pistilli, Jernite. INTIMA: A Benchmark for Human-AI Companionship Behavior. 2025. arXiv 2508.09998
- **NRC VAD:** Mohammad. NRC VAD Lexicon v2. 2025. arXiv 2503.23547
- **Psych-101** and **WildChat:** see the citation on each dataset's page.
