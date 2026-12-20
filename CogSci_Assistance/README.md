# CogSci & Oxford AI-Relationships — MPCS Assistance Visualizer

This subfolder houses the **cognitive-modelling & affect-adaptive assistance** runner and interactive visualization UI for MPCS, built on top of the combined real-data benchmark in [`../datasets/`](../datasets/README.md).

## Folder Contents

| File | Purpose |
| :--- | :--- |
| [`app.py`](app.py) | Interactive Streamlit + Plotly dashboard visualizing per-stream routing, adaptive vigilance threshold, memory contributions, and dynamic-MST memory structure. |
| [`cogsci_mpcs_runner.py`](cogsci_mpcs_runner.py) | Adapter connecting `datasets/processed/mpcs_cogsci_sample.jsonl` to [`Model/experimental/02_core/mpcs_engine.py`](../Model/experimental/02_core/mpcs_engine.py) without modifying core engine files, plus a single-linkage MST builder over stored memories. |
| [`experiments/exp1_threshold.py`](experiments/exp1_threshold.py) | Experiment 1: static vs. adaptive threshold vs. no reflex gate, by replay of every user stream (10 seeds). Writes `reports/results/exp1_results.json` and the figures in `reports/figures/`. |
| [`experiments/exp2_choice_fit.py`](experiments/exp2_choice_fit.py) | Experiment 2: per-participant maximum-likelihood fit of next-choice prediction on Psych-101. Writes `reports/results/exp2_results.json` and `exp2_by_experiment.md`. |
| `README.md` | This guide. |

## Quick Start

1. **Build the dataset** (the event files are not in git). Place the NRC VAD lexicon first, as described in [`../datasets/README.md`](../datasets/README.md), then run:
   ```bash
   python supporting_codes/build_cogsci_dataset.py --esconv-n 500 --wildchat-n 3000 --wildchat-max-users 300 --psych-n 300
   ```
2. **Launch the visualization UI**:
   ```bash
   streamlit run CogSci_Assistance/app.py
   ```

## What the UI Visualizes

1. **Cognitive Trajectory (`📈 Cognitive Trajectory`)**
   - Tracks MPCS's **adaptive action threshold** (vigilance/trust), **novelty**, and **observed outcome/reward** across every turn in a user or participant stream.
   - Highlights **REFLEXIVE** triggers (e.g., high-arousal negative affect or toxic safety gates) vs. **DELIBERATIVE** steps.
2. **Step Inspector & Memory Contributions (`🔍 Step Inspector & Memory`)**
   - Lets you scrub to any step in the stream to inspect the raw stimulus, active modalities (`text_affect`, `context`, `interaction`), deliberative action scores against the current threshold, and the exact past memories that contributed to the decision.
3. **Affective Circumplex & Dynamic MST (`🕸️ Affective Circumplex & MST`)**
   - Plots all stored experiences in **Valence–Arousal** space and overlays the **Single-Linkage Minimum Spanning Tree (MST)** computed over combined `(Valence, Arousal, Dominance)` and Z-number percept similarity — illustrating Dwivedi & Banerjee's dynamic-MST memory skeleton.
4. **Dataset Overview (`📊 Dataset Overview`)**
   - Summarizes event counts, ground-truth actions, and missing-modality distributions across `ESConv`, `WildChat-1M`, and `Psych-101`.

## Reproducing the experiments

```bash
python CogSci_Assistance/experiments/exp1_threshold.py --workers 4   # about 5 minutes
python CogSci_Assistance/experiments/exp2_choice_fit.py              # under a minute
```

## ESConv strategy support (RQ1)

A support tool that suggests how a supporter might respond next, with the evidence shown. It is scored against the strategies skilled human supporters chose in ESConv; it is not shown to help people.

| Script (`esconv_bench/`) | Does |
|---|---|
| `build_benchmark.py` | Original ESConv to `datasets/processed/esconv_strategy_bench.jsonl`, 70/15/15 split by conversation |
| `build_support_kg.py` | Support KG from the train split, in LocalKG's graph JSON format, plus `docs/kg_support_showcase.html` |
| `support_engine.py` | LocalKG persona engine on the Support KG, MPCS routing (reflex vs deliberative), episodic memory, provenance trace |
| `evaluate.py` | Tunes on validation, scores test once: baselines, ablations, bootstrap CIs, learning curve, figures |
| `ui_tab.py` | The "ESConv Support Assistant" tab in `app.py` (needs `streamlit` and `plotly`) |

Rebuild and rerun, in order (about 10 minutes in total on one machine):

```powershell
python CogSci_Assistance/esconv_bench/build_benchmark.py
python CogSci_Assistance/esconv_bench/build_support_kg.py
python CogSci_Assistance/esconv_bench/evaluate.py
```

Needs `datasets/raw/ESConv.json` (CC BY-NC 4.0) and `datasets/raw/NRC-VAD-Lexicon-v2.txt` (non-commercial). Results: `reports/ESCONV_RESULTS.md`, `reports/esconv_results.json`, `reports/figures/esconv_*.png`.
