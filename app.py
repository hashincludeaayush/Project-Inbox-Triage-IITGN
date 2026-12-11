"""Streamlit web application for Indian Digital Bank Support Inbox Triage.

Implements a 4-screen Glassmorphism + Soft Neumorphism dashboard backed by the
saved models, validation sweeps, field evaluations, and error logs on master.
Strictly excludes data/frozen_test.csv. Teaching prototype only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webapp_backend import (  # noqa: E402
    CONTRIBUTORS,
    GITHUB_REPO_LABEL,
    GITHUB_REPO_URL,
    MODEL_SPECS,
    SAMPLE_MESSAGES,
    VAL_SPLIT_PATH,
    evaluate_val_probs_at_threshold,
    load_all_models,
    load_confidence_distribution_data,
    load_error_inspector_data,
    load_field_generalisation_data,
    load_threshold_sweep_df,
    load_validation_benchmark,
    predict_batch,
    predict_message_detailed,
)
from webapp_charts import (  # noqa: E402
    make_batch_donut_chart,
    make_confidence_distribution_chart,
    make_confidence_gauge,
    make_confusion_heatmap,
    make_cost_breakdown_chart,
    make_error_tags_chart,
    make_field_comparison_chart,
    make_pareto_frontier_chart,
    make_queue_allocation_chart,
    make_queue_probabilities_chart,
    make_threshold_sweep_chart,
    make_top_intents_chart,
)
from webapp_styles import (  # noqa: E402
    GLOBAL_CSS,
    contributors_panel_html,
    decision_banner_html,
    kpi_tile_html,
)

NAV_PAGES = [
    "Live Triage Simulator",
    "Operating-Point & Cost",
    "Validation vs. Field A/B",
    "Error & Batch Inspector",
]


@st.cache_resource(show_spinner="Loading saved models and keyword rules...")
def get_models():
    return load_all_models()


@st.cache_data(show_spinner=False)
def get_benchmark_df():
    return load_validation_benchmark()


@st.cache_data(show_spinner=False)
def get_field_data(model_key: str):
    return load_field_generalisation_data(model_key)


@st.cache_data(show_spinner=False)
def get_sample_batch_df(n_rows: int = 50) -> pd.DataFrame:
    val_df = pd.read_csv(VAL_SPLIT_PATH, dtype=str, keep_default_na=False)
    return val_df[["id", "text"]].head(n_rows).copy()


def _init_session_state() -> None:
    if "triage_input" not in st.session_state:
        st.session_state["triage_input"] = SAMPLE_MESSAGES["Fraud Alert"]
    if "batch_results" not in st.session_state:
        st.session_state["batch_results"] = None


def render_live_triage(models: dict, benchmark_df: pd.DataFrame) -> None:
    """Screen 1: Live Inbox Triage Simulator."""
    available_keys = [k for k in MODEL_SPECS if k in models]
    with st.sidebar:
        st.markdown("#### Configuration")
        selected_model = st.selectbox(
            "Model",
            options=available_keys,
            format_func=lambda k: MODEL_SPECS[k]["label"],
            index=0,
        )
        spec = MODEL_SPECS[selected_model]

        if spec["supports_threshold"]:
            threshold = st.slider(
                "Confidence Threshold",
                min_value=0.20,
                max_value=0.95,
                value=float(spec["default_threshold"]),
                step=0.02,
            )
        else:
            threshold = 1.0
            st.caption("Keyword router uses ordered regex matching (first match wins).")

        if spec["supports_fraud_threshold"]:
            fraud_threshold = st.slider(
                "Early FRAUD Threshold",
                min_value=0.20,
                max_value=0.80,
                value=float(spec["default_fraud_threshold"]),
                step=0.02,
            )
        else:
            fraud_threshold = None

        st.markdown("#### Quick Presets")
        preset_cols = st.columns(2)
        for idx, (preset_name, preset_text) in enumerate(SAMPLE_MESSAGES.items()):
            with preset_cols[idx % 2]:
                if st.button(preset_name, key=f"preset_{preset_name}", width="stretch"):
                    st.session_state["triage_input"] = preset_text

    st.markdown('<div class="page-title">Live Inbox Triage Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Real-time 7-Queue Routing, Guardrail Explainer & Cross-Model Comparison</div>',
        unsafe_allow_html=True,
    )

    short_name = spec["short_label"]
    matched_rows = benchmark_df[benchmark_df["model"] == short_name]
    row = matched_rows.iloc[0] if not matched_rows.empty else benchmark_df.iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        cov_pass = row["coverage_pct"] >= 70.0
        st.markdown(
            kpi_tile_html(
                "Coverage (Val)",
                f"{row['coverage_pct']:.1f}%",
                "Pass (>=70%)" if cov_pass else "Below 70%",
                "pass" if cov_pass else "fail",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        mis_pass = row["misroute_pct"] <= 3.0
        st.markdown(
            kpi_tile_html(
                "Misroute Rate",
                f"{row['misroute_pct']:.2f}%",
                "Pass (<=3%)" if mis_pass else "Fail (>3%)",
                "pass" if mis_pass else "fail",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        fraud_pass = row["fraud_missed"] <= 2
        st.markdown(
            kpi_tile_html(
                "Fraud Missed",
                f"{int(row['fraud_missed'])} / {int(row['fraud_total'])}",
                "Pass" if fraud_pass else "Fail (>2)",
                "pass" if fraud_pass else "fail",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        savings = (12000.0 - float(row["cost_per_1000"])) / 12000.0 * 100.0
        cost_pass = row["cost_per_1000"] < 12000.0
        badge = f"{-savings:+.1f}% vs Human" if cost_pass else "Above Rs 12k"
        st.markdown(
            kpi_tile_html(
                "Cost / 1,000 Msgs",
                f"Rs {row['cost_per_1000']:,.0f}",
                badge,
                "pass" if cost_pass else "fail",
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    message = st.text_area(
        "Incoming Customer Support Message",
        key="triage_input",
        height=88,
        placeholder="Type or paste a banking support message (English or Hinglish)...",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    primary = predict_message_detailed(
        message,
        model_key=selected_model,
        models=models,
        threshold=threshold,
        fraud_threshold=fraud_threshold,
    )

    peer_comparisons: list[tuple[str, str, float]] = []
    for peer_key in available_keys:
        if peer_key == selected_model:
            continue
        peer_spec = MODEL_SPECS[peer_key]
        peer_res = predict_message_detailed(
            message,
            model_key=peer_key,
            models=models,
            threshold=peer_spec["default_threshold"],
            fraud_threshold=peer_spec["default_fraud_threshold"],
        )
        peer_comparisons.append((peer_spec["short_label"], peer_res["queue"], peer_res["confidence"]))

    st.markdown(
        decision_banner_html(
            primary["queue"],
            primary["confidence"],
            primary["reason_label"],
            peer_comparisons,
        ),
        unsafe_allow_html=True,
    )

    if primary.get("matched_rule"):
        mr = primary["matched_rule"]
        st.info(
            f"Matched regex rule in `{mr['queue']}`: `{mr['pattern']}` "
            f"(matched `{mr['matched_text']}`)"
        )

    c1, c2, c3 = st.columns([1.25, 1.15, 0.95])
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_queue_probabilities_chart(
                primary["queue_probabilities"],
                threshold if spec["supports_threshold"] else 0.0,
                primary["queue"],
            ),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_top_intents_chart(primary["top_intents"]),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_confidence_gauge(
                primary["confidence"],
                threshold if spec["supports_threshold"] else 0.50,
                primary["queue"],
            ),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)


def render_operating_point(models: dict, benchmark_df: pd.DataFrame) -> None:
    """Screen 2: Operating-Point & Business Cost Explorer."""
    sweep_options = [k for k in ("mean_embedding", "tfidf_lr_v2", "tfidf_lr", "bilstm") if k in models]
    with st.sidebar:
        st.markdown("#### Operating-Point Controls")
        arch_choice = st.radio(
            "Architecture",
            options=sweep_options,
            format_func=lambda k: MODEL_SPECS[k]["short_label"],
            index=0,
        )
        if arch_choice in ("tfidf_lr", "tfidf_lr_v2"):
            default_th = MODEL_SPECS[arch_choice]["default_threshold"]
            default_f = MODEL_SPECS[arch_choice]["default_fraud_threshold"]
            sim_threshold = st.slider(
                "Threshold Sweep",
                min_value=0.40,
                max_value=0.70,
                value=float(default_th),
                step=0.02,
            )
            sim_fraud_th = st.slider(
                "Fraud Priority Threshold",
                min_value=0.30,
                max_value=0.70,
                value=float(default_f),
                step=0.02,
            )
        else:
            default_th = MODEL_SPECS[arch_choice]["default_threshold"]
            sim_threshold = st.slider(
                "Threshold Sweep",
                min_value=0.20,
                max_value=0.90,
                value=float(default_th),
                step=0.02,
            )
            sim_fraud_th = None

    st.markdown(
        '<div class="page-title">Operating-Point & Business Cost Explorer</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="page-subtitle">Client Acceptance Terms & Rs / 1,000 Message Cost Model (Validation Split, n=2,095)</div>',
        unsafe_allow_html=True,
    )

    sim = evaluate_val_probs_at_threshold(
        arch_choice,
        threshold=sim_threshold,
        fraud_threshold=sim_fraud_th,
    )

    gate_cols = st.columns(5)
    for col, gate in zip(gate_cols, sim["gates"]):
        with col:
            passed = gate["passed"]
            badge_text = f"PASS ({gate['limit']})" if passed else f"FAIL ({gate['limit']})"
            st.markdown(
                kpi_tile_html(
                    gate["name"],
                    gate["actual"],
                    badge_text,
                    "pass" if passed else "fail",
                ),
                unsafe_allow_html=True,
            )

    sweep_df = load_threshold_sweep_df(arch_choice, fraud_threshold=sim_fraud_th)

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_threshold_sweep_chart(
                sweep_df,
                selected_threshold=sim_threshold,
                selected_cost=sim["total_cost_1k"],
                selected_coverage=sim["coverage_pct"],
            ),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with r1_c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_cost_breakdown_chart(benchmark_df),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    pareto_sweeps = {
        "Mean Embedding": load_threshold_sweep_df("mean_embedding"),
        "BiLSTM": load_threshold_sweep_df("bilstm"),
        "TF-IDF + LR v1": load_threshold_sweep_df("tfidf_lr", fraud_threshold=0.42),
    }
    if "tfidf_lr_v2" in models:
        pareto_sweeps["TF-IDF + LR v2"] = load_threshold_sweep_df("tfidf_lr_v2", fraud_threshold=0.42)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.altair_chart(
        make_pareto_frontier_chart(pareto_sweeps),
        width="stretch",
        theme=None,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_field_generalisation(models: dict, benchmark_df: pd.DataFrame) -> None:
    """Screen 3: Model Benchmark & Field Generalisation."""
    field_models = [k for k in ("mean_embedding", "tfidf_lr_v2", "tfidf_lr") if k in models]
    with st.sidebar:
        st.markdown("#### Generalisation Filters")
        selected_field_model = st.selectbox(
            "Evaluated Model",
            options=field_models,
            format_func=lambda k: MODEL_SPECS[k]["label"],
            index=0,
        )
        heatmap_choice = st.radio(
            "Confusion Matrix Sample",
            options=["Field A (n=360)", "Field B (n=40)"],
            index=0,
        )
        st.caption(
            "Every evaluated model fails full field safety & Hinglish fraud handling (no-go for production)."
        )

    field_data = get_field_data(selected_field_model)

    st.markdown(
        '<div class="page-title">Model Benchmark & Field Generalisation</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="page-subtitle">Domain-Shift Analysis ({MODEL_SPECS[selected_field_model]["short_label"]}): '
        "Validation vs. Field A (n=360) & Field B (n=40)</div>",
        unsafe_allow_html=True,
    )

    summary_df = field_data["summary_df"]
    agr = field_data["field_b_agreement"]
    cards = st.columns(3)
    for col, (_, r) in zip(cards, summary_df.iterrows()):
        with col:
            if r["all_pass"]:
                badge = f"PASS | Cost Rs {r['cost_per_1000']:,.0f}"
                kind = "pass"
            else:
                badge = f"Drift Alert | Cost Rs {r['cost_per_1000']:,.0f}"
                kind = "fail"
            extra = (
                f"Cov {r['coverage_pct']:.1f}% | Mis {r['misroute_pct']:.1f}% | "
                f"Fraud {int(r['fraud_missed'])}/{int(r['fraud_total'])}"
            )
            st.markdown(
                kpi_tile_html(r["dataset"], extra, badge, kind),
                unsafe_allow_html=True,
            )

    st.caption(
        f"Field B inter-annotator agreement: {agr.get('raw_agreement', 1.0):.0%} raw agreement "
        f"(Cohen's kappa = {agr.get('cohens_kappa', 1.0):.2f})."
    )

    c1, c2, c3 = st.columns([1.05, 1.1, 1.05])
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_field_comparison_chart(summary_df),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_queue_allocation_chart(field_data["queue_dist_df"]),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        if heatmap_choice.startswith("Field A"):
            mat = field_data["field_a_matrix"]
            title = "Field A Misroute Matrix"
        else:
            mat = field_data["field_b_matrix"]
            title = "Field B Misroute Matrix"
        st.altair_chart(
            make_confusion_heatmap(mat, title),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Official Common Validation Benchmark (All Models + All-Human)", expanded=False):
        display_cols = [
            "model",
            "operating_point",
            "coverage_pct",
            "misroute_pct",
            "fraud_missed",
            "oos_auto",
            "cost_per_1000",
            "terms_passed",
        ]
        st.dataframe(benchmark_df[display_cols], width="stretch", hide_index=True)


def render_error_batch_inspector(models: dict) -> None:
    """Screen 4: Error Audit & Batch CSV Triage Inspector."""
    available_keys = [k for k in MODEL_SPECS if k in models]
    with st.sidebar:
        st.markdown("#### Audit Log Filters")
        audit_options = {
            "val_mean_embedding": "Val: Mean Embedding (21)",
            "val_baseline": "Val: TF-IDF + LR (30)",
            "field_a_fraud": "Field A: Mean Embedding Fraud",
            "field_b_fraud": "Field B: Mean Embedding Fraud",
            "field_a_baseline_v2_fraud": "Field A: TF-IDF v2 Fraud",
            "field_b_baseline_v2_fraud": "Field B: TF-IDF v2 Fraud",
        }
        selected_audit = st.radio(
            "Audit Dataset",
            options=list(audit_options.keys()),
            format_func=lambda k: audit_options[k],
            index=0,
        )
        search_query = st.text_input("Search message, ID, or tag", value="")
        batch_model = st.selectbox(
            "Batch Triage Model",
            options=available_keys,
            format_func=lambda k: MODEL_SPECS[k]["short_label"],
            index=0,
        )

    st.markdown(
        '<div class="page-title">Error Audit & Batch CSV Triage Inspector</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="page-subtitle">Inspect Misroutes, Fraud Failures & Score Custom CSV Batches</div>',
        unsafe_allow_html=True,
    )

    top_l, top_r = st.columns([1.15, 0.95])
    with top_l:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop an id,text CSV file here (or run on a 50-message validation sample)",
            type=["csv"],
        )
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
            source_label = f"{uploaded.name} ({len(batch_df)} rows)"
        else:
            batch_df = get_sample_batch_df(50)
            source_label = f"Sample validation slice ({len(batch_df)} rows)"

        st.caption(f"Loaded batch: **{source_label}**")
        if "text" not in batch_df.columns:
            st.error("Uploaded CSV must contain a 'text' column (and ideally 'id').")
            st.markdown("</div>", unsafe_allow_html=True)
            return

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            run_clicked = st.button("Run Batch Triage", type="primary", width="stretch")

        batch_key = (source_label, batch_model)
        if (
            run_clicked
            or st.session_state["batch_results"] is None
            or st.session_state.get("batch_source_key") != batch_key
        ):
            spec = MODEL_SPECS[batch_model]
            scored = predict_batch(
                batch_df,
                model_key=batch_model,
                models=models,
                threshold=spec["default_threshold"],
                fraud_threshold=spec["default_fraud_threshold"],
            )
            st.session_state["batch_results"] = scored
            st.session_state["batch_source_key"] = batch_key

        batch_out = st.session_state["batch_results"]
        with btn_c2:
            csv_bytes = batch_out[["id", "queue", "confidence"]].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV",
                data=csv_bytes,
                file_name=f"batch_predictions_{batch_model}.csv",
                mime="text/csv",
                width="stretch",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with top_r:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        counts = batch_out["queue"].value_counts()
        st.altair_chart(
            make_batch_donut_chart(counts),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    error_df = load_error_inspector_data(selected_audit)
    if search_query.strip():
        q = search_query.strip().lower()
        mask = error_df.apply(lambda col: col.astype(str).str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered_errors = error_df[mask]
    else:
        filtered_errors = error_df

    if "baseline_v2" in selected_audit and "tfidf_lr_v2" in models:
        conf_model = "tfidf_lr_v2"
    elif selected_audit == "val_baseline":
        conf_model = "tfidf_lr"
    else:
        conf_model = "mean_embedding"

    conf_thr = float(MODEL_SPECS[conf_model]["default_threshold"])
    conf_df = load_confidence_distribution_data(conf_model)

    mid_l, mid_r = st.columns(2)
    with mid_l:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_confidence_distribution_chart(conf_df, threshold=conf_thr),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with mid_r:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.altair_chart(
            make_error_tags_chart(filtered_errors),
            width="stretch",
            theme=None,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown(f"**Misroute & Fraud Error Log** ({len(filtered_errors)} rows)")
    st.dataframe(filtered_errors, width="stretch", hide_index=True, height=280)
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Bank Inbox Triage",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    _init_session_state()

    with st.sidebar:
        st.markdown("### 🛡️ Bank Inbox Triage")
        st.caption("Indian Digital Bank · Support Triage Prototype")
        active_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            label_visibility="collapsed",
        )
        st.divider()

    models = get_models()
    benchmark_df = get_benchmark_df()

    main_col, right_col = st.columns([3.85, 1.05], gap="medium")

    with right_col:
        st.markdown(
            contributors_panel_html(
                GITHUB_REPO_URL,
                GITHUB_REPO_LABEL,
                CONTRIBUTORS,
            ),
            unsafe_allow_html=True,
        )

    with main_col:
        if active_page == "Live Triage Simulator":
            render_live_triage(models, benchmark_df)
        elif active_page == "Operating-Point & Cost":
            render_operating_point(models, benchmark_df)
        elif active_page == "Validation vs. Field A/B":
            render_field_generalisation(models, benchmark_df)
        else:
            render_error_batch_inspector(models)


if __name__ == "__main__":
    main()
