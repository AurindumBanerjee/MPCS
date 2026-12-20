"""Streamlit tab: ESConv strategy support (Support KG + MPCS routing). Imported by app.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as C  # noqa: E402


@st.cache_resource(show_spinner="Loading the Support KG and train memory...")
def _engine():
    import json
    import support_engine as S
    stats = json.loads((C.REPORTS / "esconv_results.json").read_text(encoding="utf-8")) if (C.REPORTS / "esconv_results.json").exists() else None
    params = S.Params(**stats["tuned"]["params"]) if stats else S.Params()
    ob = stats["tuned"]["outcome_blend"] if stats else None
    return S.load_engine(params, outcome_blend=ob)


@st.cache_data(show_spinner=False)
def _test_examples() -> list[dict]:
    return C.load_bench("test")


def render() -> None:
    st.subheader("Support assistant on ESConv: ranked strategies with evidence")
    st.caption(
        "The tool suggests how a supporter might respond next and shows the evidence behind each suggestion. "
        "The supporter decides. The human supporter's actual strategy is shown for comparison only. "
        "Built from the ESConv train split (CC BY-NC 4.0); examples come from the held-out test split."
    )
    if not C.BENCH_PATH.exists() or not C.KG_PATH.exists():
        st.warning("Benchmark or Support KG not built. Run build_benchmark.py and build_support_kg.py in CogSci_Assistance/esconv_bench/.")
        return
    ex = _test_examples()
    convs = sorted({e["conv_id"] for e in ex})
    c1, c2 = st.columns([1, 2])
    conv = c1.selectbox("Test conversation", convs)
    turns = [e for e in ex if e["conv_id"] == conv]
    ix = c2.slider("Supporter turn to predict", 0, len(turns) - 1, 0, format="turn %d")
    e = turns[ix]
    eng = _engine()
    r = eng.predict(e)
    tr = r["trace"]

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Context:** {e['emotion']} · {e['problem']} · phase {e['phase']} · initial intensity {e['initial_intensity']}")
        st.markdown(f"**Situation:** {e['situation']}")
        for who, text in e["history"][-12:]:
            st.chat_message("user" if who == "seeker" else "assistant").write(text)
    with right:
        human = e["strategy"]
        top3 = [s for s, _ in r["ranking"][:3]]
        st.metric("Path used", "Reflex (fast)" if r["path"] == "reflex" else "Deliberative (memory + KG)", f"{r['latency_ms']:.2f} ms")
        st.markdown(f"**Suggested route:** {r['route_label']}")
        st.markdown(f"**Human supporter used:** `{human}` ({'in' if human in top3 else 'not in'} the suggested top 3)")
        df = pd.DataFrame(r["ranking"], columns=["strategy", "score"])
        fig = go.Figure(go.Bar(x=df["score"][::-1], y=df["strategy"][::-1], orientation="h",
                               marker_color=["#f47230" if s == human else "#257de0" for s in df["strategy"][::-1]]))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="score (orange = human choice)")
        st.plotly_chart(fig, use_container_width=True)
        if r["red_flag"]:
            st.error("Self-harm keyword gate activated (logged only; the ranking is unchanged). A person should review this turn.")

    st.markdown("#### Why this route")
    st.write(f"Margin between the top two KG strategies {tr['margin']:.3f} against a bar of {tr['margin_threshold']:.3f} "
             f"(hesitated: {tr['hesitated']}); novelty {tr['novelty']:.2f}; salience {tr['salience']:.2f}.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Activated KG evidence (top edges for the top 3 strategies)**")
        st.dataframe(pd.DataFrame(tr["kg_edges"]), use_container_width=True, hide_index=True)
        st.caption("Subgraph: " + ", ".join(sorted(tr["subgraph_nodes"]))[:600])
    with b:
        st.markdown("**Contributing memories (similar train turns)**")
        if tr["memories"]:
            st.dataframe(pd.DataFrame(tr["memories"]), use_container_width=True, hide_index=True)
        else:
            st.caption("The reflex path did not consult episodic memory for this case.")
