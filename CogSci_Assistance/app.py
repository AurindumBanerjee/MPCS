"""
MPCS — CogSci & Oxford AI-Relationships Visualization UI
==========================================================

Interactive Streamlit dashboard for visualizing how MPCS processes real
human-AI and cognitive-science event streams (`ESConv`, `WildChat-1M`,
`Psych-101`) from `datasets/processed/mpcs_cogsci_sample.jsonl`.

Run:
    streamlit run CogSci_Assistance/app.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
CORE_DIR = ROOT_DIR / "Model" / "experimental" / "02_core"
for p in (str(HERE), str(CORE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mpcs_engine as E  # noqa: E402
from cogsci_mpcs_runner import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    load_events,
    run_stream_simulation,
)

st.set_page_config(
    page_title="MPCS CogSci & Assistance Visualizer",
    page_icon="🧠",
    layout="wide",
)


@st.cache_data
def cached_load_events(path_str: str) -> list[dict]:
    return load_events(Path(path_str))


def main() -> None:
    st.title("🧠 MPCS — Cognitive Modelling & Affect-Adaptive Assistance")
    st.caption(
        "Visualizing real-data streams (ESConv, WildChat-1M, Psych-101) through "
        "MPCS v2: reflexive vs. deliberative routing, adaptive vigilance threshold, "
        "memory-derived reward, and dynamic-MST memory structure."
    )

    if not DEFAULT_DATASET_PATH.exists():
        st.error(
            f"Dataset not found at `{DEFAULT_DATASET_PATH}`. "
            "Run `python supporting_codes/build_cogsci_dataset.py` first."
        )
        return

    all_events = cached_load_events(str(DEFAULT_DATASET_PATH))

    # ------------------------------------------------------------------
    # Sidebar: Stream selection & MPCS parameters
    # ------------------------------------------------------------------
    st.sidebar.header("1. Stream Selection")
    sources = ["All"] + sorted({e["source_dataset"] for e in all_events})
    selected_source = st.sidebar.selectbox("Source Dataset", sources, index=0)

    filtered = (
        all_events
        if selected_source == "All"
        else [e for e in all_events if e["source_dataset"] == selected_source]
    )

    user_counts = Counter(e["user_id"] for e in filtered)
    # Sort users by stream length descending so rich multi-turn streams come first
    sorted_users = sorted(user_counts.keys(), key=lambda u: (-user_counts[u], u))
    user_labels = {
        u: f"{u} ({user_counts[u]} steps)" for u in sorted_users
    }
    selected_user = st.sidebar.selectbox(
        "User / Participant Stream",
        sorted_users,
        format_func=lambda u: user_labels[u],
    )
    stream_events = [e for e in filtered if e["user_id"] == selected_user]

    st.sidebar.header("2. MPCS Engine Parameters")
    profile = st.sidebar.selectbox("Cognitive Profile", ["balanced", "cautious", "exploratory"])
    top_k = st.sidebar.slider("Top-K Memories", min_value=1, max_value=15, value=5)
    time_decay = st.sidebar.slider("Time Decay (Ebbinghaus)", min_value=0.80, max_value=1.00, value=0.98, step=0.01)
    learning_rate = st.sidebar.slider("Threshold Learning Rate", min_value=0.01, max_value=0.15, value=0.04, step=0.01)
    init_threshold = st.sidebar.slider("Initial Action Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

    cfg = E.EngineConfig(
        top_k=top_k,
        time_decay=time_decay,
        learning_rate=learning_rate,
        action_threshold=init_threshold,
    )
    sim = run_stream_simulation(stream_events, cfg=cfg, profile=profile)
    trace = sim["trace"]
    summary = sim["summary"]

    # ------------------------------------------------------------------
    # KPI Metrics Row
    # ------------------------------------------------------------------
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Stream Steps", summary["steps"])
    c2.metric("Reflexive", summary["reflexive_count"])
    c3.metric("Deliberative", summary["deliberative_count"])
    c4.metric("Hesitations", summary["hesitated_count"])
    c5.metric("Final Threshold", f"{summary['final_threshold']:.3f}")
    c6.metric("Mean Novelty", f"{summary['mean_novelty']:.3f}")

    tab_stream, tab_step, tab_mst, tab_data, tab_esconv = st.tabs([
        "📈 Cognitive Trajectory",
        "🔍 Step Inspector & Memory",
        "🕸️ Affective Circumplex & MST",
        "📊 Dataset Overview",
        "🤝 ESConv Support Assistant",
    ])

    # ------------------------------------------------------------------
    # Tab 1: Cognitive Stream & Threshold Trajectory
    # ------------------------------------------------------------------
    with tab_stream:
        df_trace = pd.DataFrame(trace)
        fig_traj = go.Figure()
        fig_traj.add_trace(go.Scatter(
            x=df_trace["step"], y=df_trace["threshold"],
            mode="lines+markers", name="Adaptive Threshold (Vigilance)",
            line=dict(color="#2f7fd1", width=3),
        ))
        fig_traj.add_trace(go.Scatter(
            x=df_trace["step"], y=df_trace["novelty"],
            mode="lines+markers", name="Novelty",
            line=dict(color="#e0902b", width=2, dash="dash"),
        ))
        fig_traj.add_trace(go.Scatter(
            x=df_trace["step"], y=df_trace["observed_reward"],
            mode="lines+markers", name="Observed Outcome / Reward",
            line=dict(color="#2aa36b", width=2),
        ))
        # Highlight reflexive steps
        reflex_df = df_trace[df_trace["mode"] == "REFLEXIVE"]
        if not reflex_df.empty:
            fig_traj.add_trace(go.Scatter(
                x=reflex_df["step"], y=reflex_df["threshold"],
                mode="markers", name="REFLEXIVE Trigger",
                marker=dict(color="#d1483f", size=12, symbol="diamond"),
            ))
        fig_traj.update_layout(
            title=f"Threshold, Novelty & Outcome Trajectory — {selected_user}",
            xaxis_title="Step",
            yaxis_title="Score [0, 1]",
            yaxis=dict(range=[0, 1.05]),
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

        st.subheader("Step-by-Step Decision Log")
        display_cols = [
            "step", "mode", "mpcs_action", "gt_action", "action_match",
            "novelty", "threshold", "observed_reward", "valence", "arousal",
            "modalities_present", "text_excerpt",
        ]
        st.dataframe(df_trace[display_cols], use_container_width=True, height=300)

    # ------------------------------------------------------------------
    # Tab 2: Step Inspector & Memory Contributions
    # ------------------------------------------------------------------
    with tab_step:
        if len(trace) > 1:
            sel_step = st.slider("Inspect Step", min_value=0, max_value=len(trace) - 1, value=0)
        else:
            sel_step = 0
        row = trace[sel_step]
        ev_raw = stream_events[sel_step]

        left, right = st.columns([1.1, 1.0])
        with left:
            st.markdown(f"**Event ID:** `{row['event_id']}` | **Source:** `{row['source_dataset']}`")
            st.info(f"**User/Trial Input:** {row['text_excerpt']}")
            st.markdown(
                f"**Routing:** `{row['mode']}` ({row['policy']}) | "
                f"**MPCS Action:** `{row['mpcs_action']}` | "
                f"**Dataset Action:** `{row['gt_action']}`"
            )
            if row.get("reflex_rule_label"):
                st.warning(f"Reflex Rule Fired: **{row['reflex_rule_label']}**")
            st.markdown("**Active Modalities & Percept (`percept`):**")
            st.json(ev_raw.get("percept", {}))

        with right:
            scores = row.get("action_scores") or {}
            if scores:
                df_scores = pd.DataFrame(
                    [{"action": k, "score": v} for k, v in scores.items()]
                )
                fig_scores = px.bar(
                    df_scores, x="action", y="score", color="action",
                    title="Deliberative Action Scores",
                    range_y=[0, 1.05], height=280,
                )
                fig_scores.add_hline(
                    y=row["threshold"], line_dash="dash", line_color="red",
                    annotation_text="Threshold",
                )
                st.plotly_chart(fig_scores, use_container_width=True)

            contribs = row.get("contributions") or []
            st.markdown(f"**Contributing Past Memories ({len(contribs)}):**")
            if contribs:
                st.dataframe(pd.DataFrame(contribs), use_container_width=True, height=200)
            else:
                st.caption("Cold start or reflexive override — no deliberative memory contributions.")

    # ------------------------------------------------------------------
    # Tab 3: Affective Circumplex & Dynamic MST Memory Skeleton
    # ------------------------------------------------------------------
    with tab_mst:
        st.markdown(
            "Each stored experience is plotted on the **Russell Affective Circumplex** "
            "(`Valence` vs. `Arousal`). Dashed lines show the **Single-Linkage Minimum Spanning Tree (MST)** "
            "over combined `(Valence, Arousal, Dominance)` and Z-number percept similarity — illustrating "
            "how Dwivedi & Banerjee's dynamic MST maintains a compact skeleton of memory associations."
        )
        nodes = sim["stored_nodes"]
        mst_edges = sim["mst_edges"]

        fig_mst = go.Figure()
        for edge in mst_edges:
            u = nodes[edge["u"]]
            v = nodes[edge["v"]]
            fig_mst.add_trace(go.Scatter(
                x=[u["valence"], v["valence"]],
                y=[u["arousal"], v["arousal"]],
                mode="lines",
                line=dict(color="rgba(120, 130, 150, 0.55)", width=1.8),
                hoverinfo="skip",
                showlegend=False,
            ))

        df_nodes = pd.DataFrame(nodes)
        fig_mst.add_trace(go.Scatter(
            x=df_nodes["valence"],
            y=df_nodes["arousal"],
            mode="markers+text",
            text=df_nodes["step"].astype(str),
            textposition="top center",
            marker=dict(
                size=14,
                color=df_nodes["reward"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Reward"),
                line=dict(width=1, color="#222"),
            ),
            customdata=df_nodes[["event_id", "action", "label", "reward"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Label: %{customdata[2]}<br>"
                "Action: %{customdata[1]}<br>"
                "Reward: %{customdata[3]:.3f}<br>"
                "Valence: %{x:.3f}, Arousal: %{y:.3f}<extra></extra>"
            ),
            name="Stored Experiences",
        ))
        fig_mst.update_layout(
            title=f"Memory MST Skeleton in Valence–Arousal Space ({len(nodes)} nodes, {len(mst_edges)} MST edges)",
            xaxis_title="Valence (Negative → Positive)",
            yaxis_title="Arousal (Calm → Excited/Distressed)",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            height=500,
        )
        st.plotly_chart(fig_mst, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 4: Overall Dataset Explorer
    # ------------------------------------------------------------------
    with tab_data:
        df_all = pd.DataFrame([
            {
                "event_id": e["event_id"],
                "source_dataset": e["source_dataset"],
                "user_id": e["user_id"],
                "action": e["action"],
                "mode": e["mode"],
                "valence": e["valence"],
                "arousal": e["arousal"],
                "reward": e["reward"],
                "n_modalities": len(e.get("modalities_present", [])),
            }
            for e in all_events
        ])
        col_a, col_b = st.columns(2)
        with col_a:
            fig_src = px.histogram(
                df_all, x="source_dataset", color="action", barmode="group",
                title="Events by Source Dataset & Ground-Truth Action",
            )
            st.plotly_chart(fig_src, use_container_width=True)
        with col_b:
            fig_mod = px.histogram(
                df_all, x="n_modalities", color="source_dataset", barmode="group",
                title="Modality Count Distribution (Missing-Modality Realism)",
            )
            st.plotly_chart(fig_mod, use_container_width=True)

        st.dataframe(df_all.head(200), use_container_width=True, height=300)

    with tab_esconv:
        from esconv_bench import ui_tab  # noqa: E402
        ui_tab.render()


if __name__ == "__main__":
    main()
