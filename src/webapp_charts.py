"""Altair chart builders styled for the Glassmorphism & Soft Neumorphism Streamlit UI."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from webapp_styles import QUEUE_COLORS

_FONT = "Plus Jakarta Sans, sans-serif"


def _apply_glass_theme(chart: alt.Chart | alt.LayerChart, height: int) -> alt.Chart | alt.LayerChart:
    return (
        chart.properties(
            height=height,
            background="transparent",
            padding={"left": 6, "right": 16, "top": 8, "bottom": 6},
        )
        .configure_view(strokeWidth=0, fill="rgba(255,255,255,0.22)")
        .configure_title(font=_FONT, fontSize=13, fontWeight=700, color="#0F172A", anchor="start")
        .configure_axis(
            labelFont=_FONT,
            titleFont=_FONT,
            labelColor="#334155",
            titleColor="#475569",
            gridColor="rgba(148,163,184,0.22)",
            domainColor="rgba(148,163,184,0.35)",
        )
        .configure_legend(
            labelFont=_FONT,
            titleFont=_FONT,
            labelColor="#334155",
            orient="top",
            labelLimit=140,
        )
    )


def make_queue_probabilities_chart(
    queue_probs: dict[str, float],
    threshold: float,
    selected_queue: str,
) -> alt.LayerChart:
    """Horizontal bar chart of the 7 bank queues + OUT_OF_SCOPE with threshold marker."""
    order = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH", "OUT_OF_SCOPE"]
    rows = []
    for q in order:
        val = float(queue_probs.get(q, 0.0))
        if q == "FRAUD" and q == selected_queue:
            color = "#EF4444"
        elif q == selected_queue:
            color = "#6366F1"
        elif q == "FRAUD":
            color = "#FCA5A5"
        else:
            color = "#94A3B8"
        rows.append({"queue": q, "probability": val, "pct_label": f"{val:.1%}", "color": color})

    df = pd.DataFrame(rows)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, size=18)
        .encode(
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1.15]), axis=alt.Axis(format="%", title=None)),
            y=alt.Y("queue:N", sort=order, axis=alt.Axis(title=None)),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("queue:N", title="Queue"),
                alt.Tooltip("probability:Q", title="Probability", format=".4f"),
            ],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, fontSize=11, fontWeight=600, color="#1E293B")
        .encode(
            x="probability:Q",
            y=alt.Y("queue:N", sort=order),
            text="pct_label:N",
        )
    )
    layers: list[Any] = [bars, text]
    if 0.0 < threshold <= 1.0:
        thr_df = pd.DataFrame([{"threshold": threshold, "label": f"Thr {threshold:.2f}"}])
        rule = (
            alt.Chart(thr_df)
            .mark_rule(color="#EF4444", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="threshold:Q")
        )
        rule_label = (
            alt.Chart(thr_df)
            .mark_text(align="left", dx=4, y=10, fontSize=11, fontWeight=700, color="#B91C1C")
            .encode(x="threshold:Q", text="label:N")
        )
        layers.extend([rule, rule_label])

    chart = alt.layer(*layers).properties(title="Queue Probabilities")
    return _apply_glass_theme(chart, height=265)


def make_top_intents_chart(top_intents: list[dict[str, Any]]) -> alt.Chart | alt.LayerChart:
    """Horizontal mini-bar chart of the top-5 predicted Banking77 intents."""
    if not top_intents:
        empty_df = pd.DataFrame([{"msg": "No intent scores (rule-based or empty/OOV input)"}])
        chart = (
            alt.Chart(empty_df)
            .mark_text(fontSize=12, color="#64748B")
            .encode(text="msg:N")
            .properties(title="Top Banking77 Intents")
        )
        return _apply_glass_theme(chart, height=265)

    df = pd.DataFrame(top_intents)
    df["color"] = df["queue"].map(lambda q: QUEUE_COLORS.get(q, "#6366F1"))
    df["pct_label"] = df["probability"].map(lambda p: f"{p:.1%}")
    order = df["intent"].tolist()
    max_x = max(float(df["probability"].max()) * 1.32, 0.25)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, size=20)
        .encode(
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, max_x]), axis=alt.Axis(format="%", title=None)),
            y=alt.Y("intent:N", sort=order, axis=alt.Axis(title=None, labelLimit=145)),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("intent:N", title="Intent"),
                alt.Tooltip("queue:N", title="Queue"),
                alt.Tooltip("probability:Q", title="Probability", format=".4f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, fontSize=11, fontWeight=600, color="#1E293B")
        .encode(
            x="probability:Q",
            y=alt.Y("intent:N", sort=order),
            text="pct_label:N",
        )
    )
    return _apply_glass_theme(alt.layer(bars, labels).properties(title="Top Banking77 Intents"), height=265)


def make_confidence_gauge(confidence: float, threshold: float, queue: str) -> alt.LayerChart:
    """Radial ring gauge comparing prediction confidence against the operating threshold."""
    pct = max(0.0, min(1.0, float(confidence)))
    bar_color = QUEUE_COLORS.get(queue, "#6366F1")
    ring_df = pd.DataFrame(
        [
            {"segment": "Confidence", "value": pct, "color": bar_color},
            {"segment": "Remaining", "value": max(0.0, 1.0 - pct), "color": "#E2E8F0"},
        ]
    )
    arc = (
        alt.Chart(ring_df)
        .mark_arc(innerRadius=58, outerRadius=82, cornerRadius=6)
        .encode(
            theta=alt.Theta("value:Q", stack=True),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("value:Q", title="Share", format=".1%"),
            ],
        )
    )
    center_df = pd.DataFrame(
        [
            {
                "main": f"{pct:.1%}",
                "sub": f"vs {threshold:.0%} threshold",
            }
        ]
    )
    main_txt = (
        alt.Chart(center_df)
        .mark_text(dy=-8, fontSize=24, fontWeight=800, color="#0F172A")
        .encode(text="main:N")
    )
    sub_txt = (
        alt.Chart(center_df)
        .mark_text(dy=16, fontSize=11, fontWeight=600, color="#64748B")
        .encode(text="sub:N")
    )
    return _apply_glass_theme(alt.layer(arc, main_txt, sub_txt).properties(title="Confidence Gauge"), height=265)


def make_threshold_sweep_chart(
    sweep_df: pd.DataFrame,
    selected_threshold: float,
    selected_cost: float,
    selected_coverage: float,
) -> alt.LayerChart:
    """Dual-axis smooth line chart: Coverage (%) and Cost per 1,000 (Rs) across thresholds."""
    base = alt.Chart(sweep_df).encode(x=alt.X("threshold:Q", axis=alt.Axis(title="Confidence Threshold", format=".2f")))

    cov_line = base.mark_line(color="#6366F1", strokeWidth=3, point=alt.OverlayMarkDef(color="#6366F1", size=55)).encode(
        y=alt.Y("coverage_pct:Q", scale=alt.Scale(domain=[0, 105]), axis=alt.Axis(title="Coverage (%)", titleColor="#4338CA")),
        tooltip=[
            alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
            alt.Tooltip("coverage_pct:Q", title="Coverage %", format=".1f"),
            alt.Tooltip("cost_per_1000:Q", title="Cost / 1k (Rs)", format=",.0f"),
        ],
    )
    cost_line = base.mark_line(color="#10B981", strokeWidth=3, point=alt.OverlayMarkDef(color="#10B981", size=55)).encode(
        y=alt.Y("cost_per_1000:Q", axis=alt.Axis(title="Cost / 1,000 (Rs)", titleColor="#047857")),
        tooltip=[
            alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
            alt.Tooltip("cost_per_1000:Q", title="Cost / 1k (Rs)", format=",.0f"),
            alt.Tooltip("coverage_pct:Q", title="Coverage %", format=".1f"),
        ],
    )

    sel_df = pd.DataFrame(
        [
            {
                "threshold": selected_threshold,
                "cost_per_1000": selected_cost,
                "label": f"Selected {selected_threshold:.2f}: Rs {selected_cost:,.0f} | {selected_coverage:.1f}%",
            }
        ]
    )
    sel_rule = alt.Chart(sel_df).mark_rule(color="#64748B", strokeDash=[5, 4], strokeWidth=1.5).encode(x="threshold:Q")
    sel_dot = alt.Chart(sel_df).mark_point(color="#EF4444", size=140, filled=True).encode(
        x="threshold:Q",
        y="cost_per_1000:Q",
        tooltip="label:N",
    )

    chart = (
        alt.layer(cov_line, alt.layer(cost_line, sel_dot), sel_rule)
        .resolve_scale(y="independent")
        .properties(title="Threshold Sweep: Coverage (%) vs. Cost (Rs)")
    )
    return _apply_glass_theme(chart, height=315)


def make_cost_breakdown_chart(benchmark_df: pd.DataFrame) -> alt.LayerChart:
    """Stacked bar chart of Cost per 1,000 Msgs (HUMAN Rs 12, Misroute Rs 40, Missed Fraud Rs 2,000)."""
    melted = benchmark_df.melt(
        id_vars=["model", "cost_per_1000"],
        value_vars=["cost_human_1k", "cost_misroute_1k", "cost_fraud_1k"],
        var_name="component",
        value_name="cost",
    )
    name_map = {
        "cost_human_1k": "HUMAN (Rs 12)",
        "cost_misroute_1k": "Misroute (Rs 40)",
        "cost_fraud_1k": "Missed Fraud (Rs 2k)",
    }
    melted["component_label"] = melted["component"].map(name_map)
    model_order = benchmark_df["model"].tolist()

    bars = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
        .encode(
            x=alt.X("model:N", sort=model_order, axis=alt.Axis(title=None, labelAngle=-14, labelLimit=100)),
            y=alt.Y("cost:Q", axis=alt.Axis(title="Rs / 1,000 Msgs")),
            color=alt.Color(
                "component_label:N",
                scale=alt.Scale(
                    domain=["HUMAN (Rs 12)", "Misroute (Rs 40)", "Missed Fraud (Rs 2k)"],
                    range=["#6366F1", "#F59E0B", "#EF4444"],
                ),
                legend=alt.Legend(title=None, columns=3),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("component_label:N", title="Component"),
                alt.Tooltip("cost:Q", title="Cost (Rs)", format=",.0f"),
                alt.Tooltip("cost_per_1000:Q", title="Total Cost (Rs)", format=",.0f"),
            ],
        )
    )
    ceil_df = pd.DataFrame([{"limit": 12000}])
    ceil_rule = alt.Chart(ceil_df).mark_rule(color="#0F172A", strokeDash=[5, 4], strokeWidth=1.8).encode(y="limit:Q")
    return _apply_glass_theme(alt.layer(bars, ceil_rule).properties(title="Cost Breakdown per 1,000 Msgs (Rs)"), height=315)


def make_pareto_frontier_chart(sweeps: dict[str, pd.DataFrame]) -> alt.LayerChart:
    """Safety (100 - Misroute %) vs. Coverage (%) across models with safe-zone highlight."""
    frames = []
    for label, df in sweeps.items():
        copy_df = df.copy()
        copy_df["model"] = label
        copy_df["safety_pct"] = 100.0 - copy_df["misroute_pct"]
        copy_df["thr_label"] = copy_df["threshold"].map(lambda t: f"{t:.2f}")
        frames.append(copy_df)
    combined = pd.concat(frames, ignore_index=True)

    zone_df = pd.DataFrame([{"x1": 70.0, "x2": 100.0, "y1": 97.0, "y2": 100.0}])
    safe_zone = (
        alt.Chart(zone_df)
        .mark_rect(fill="#10B981", opacity=0.14, stroke="#10B981", strokeDash=[4, 4])
        .encode(x="x1:Q", x2="x2:Q", y="y1:Q", y2="y2:Q")
    )

    lines = (
        alt.Chart(combined)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=65))
        .encode(
            x=alt.X("coverage_pct:Q", scale=alt.Scale(domain=[55, 101]), axis=alt.Axis(title="Auto-Routed Coverage (%)")),
            y=alt.Y("safety_pct:Q", scale=alt.Scale(domain=[90, 100.5]), axis=alt.Axis(title="Routing Safety (100% - Misroute %)")),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=["TF-IDF + LR v2", "TF-IDF + LR v1", "Mean Embedding", "BiLSTM"],
                    range=["#10B981", "#0EA5E9", "#6366F1", "#8B5CF6"],
                ),
                legend=alt.Legend(title=None, columns=4),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("thr_label:N", title="Threshold"),
                alt.Tooltip("coverage_pct:Q", title="Coverage %", format=".1f"),
                alt.Tooltip("safety_pct:Q", title="Safety %", format=".2f"),
                alt.Tooltip("cost_per_1000:Q", title="Cost / 1k (Rs)", format=",.0f"),
            ],
        )
    )
    return _apply_glass_theme(
        alt.layer(safe_zone, lines).properties(title="Safety vs. Coverage Pareto Frontier (Green = Safe Zone)"),
        height=295,
    )


def make_field_comparison_chart(summary_df: pd.DataFrame) -> alt.Chart:
    """Grouped bar chart comparing Coverage % and Misroute Rate % across Val, Field A, Field B."""
    df = summary_df.copy()
    df["short_ds"] = df["dataset"].str.replace(r"\s*\(.*\)", "", regex=True)
    melted = df.melt(
        id_vars=["short_ds"],
        value_vars=["coverage_pct", "misroute_pct"],
        var_name="metric",
        value_name="pct",
    )
    melted["metric_label"] = melted["metric"].map(
        {"coverage_pct": "Coverage (%)", "misroute_pct": "Misroute (%)"}
    )
    order = df["short_ds"].tolist()
    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("short_ds:N", sort=order, axis=alt.Axis(title=None, labelAngle=0)),
            y=alt.Y("pct:Q", scale=alt.Scale(domain=[0, 90]), axis=alt.Axis(title="Percentage (%)")),
            xOffset="metric_label:N",
            color=alt.Color(
                "metric_label:N",
                scale=alt.Scale(
                    domain=["Coverage (%)", "Misroute (%)"],
                    range=["#6366F1", "#EF4444"],
                ),
                legend=alt.Legend(title=None, columns=2),
            ),
            tooltip=[
                alt.Tooltip("short_ds:N", title="Dataset"),
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("pct:Q", title="Percent", format=".2f"),
            ],
        )
        .properties(title="Coverage vs. Misroute Rate")
    )
    return _apply_glass_theme(chart, height=300)


def make_queue_allocation_chart(queue_dist_df: pd.DataFrame) -> alt.Chart:
    """100% stacked horizontal bar chart showing Queue vs. HUMAN shares across datasets."""
    queues = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH", "HUMAN"]
    chart = (
        alt.Chart(queue_dist_df)
        .mark_bar(size=28)
        .encode(
            y=alt.Y("dataset:N", sort=["Validation", "Field A", "Field B"], axis=alt.Axis(title=None)),
            x=alt.X("share_pct:Q", stack="normalize", axis=alt.Axis(format="%", title=None)),
            color=alt.Color(
                "queue:N",
                scale=alt.Scale(domain=queues, range=[QUEUE_COLORS[q] for q in queues]),
                legend=alt.Legend(title=None, columns=4, symbolSize=80),
            ),
            tooltip=[
                alt.Tooltip("dataset:N", title="Dataset"),
                alt.Tooltip("queue:N", title="Queue"),
                alt.Tooltip("count:Q", title="Messages"),
                alt.Tooltip("share_pct:Q", title="Share %", format=".1f"),
            ],
        )
        .properties(title="Queue Allocation vs. HUMAN (%)")
    )
    return _apply_glass_theme(chart, height=300)


def make_confusion_heatmap(matrix_df: pd.DataFrame, title: str) -> alt.Chart | alt.LayerChart:
    """Heatmap of gold_queue vs predicted_queue misroute counts."""
    if matrix_df.empty:
        empty_df = pd.DataFrame([{"msg": "No misroute matrix rows"}])
        return _apply_glass_theme(
            alt.Chart(empty_df).mark_text(color="#64748B").encode(text="msg:N").properties(title=title),
            height=300,
        )

    rect = (
        alt.Chart(matrix_df)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("predicted_queue:N", axis=alt.Axis(title="Predicted Queue", labelAngle=-20)),
            y=alt.Y("gold_queue:N", axis=alt.Axis(title="Gold Queue")),
            color=alt.Color(
                "count:Q",
                scale=alt.Scale(range=["#E0E7FF", "#818CF8", "#EF4444"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("gold_queue:N", title="Gold"),
                alt.Tooltip("predicted_queue:N", title="Predicted"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
    )
    text = (
        alt.Chart(matrix_df)
        .mark_text(fontSize=13, fontWeight=700, color="#0F172A")
        .encode(
            x="predicted_queue:N",
            y="gold_queue:N",
            text="count:Q",
        )
    )
    return _apply_glass_theme(alt.layer(rect, text).properties(title=title), height=300)


def make_batch_donut_chart(counts_series: pd.Series) -> alt.Chart:
    """Donut chart showing batch queue distribution including HUMAN handoffs."""
    df = pd.DataFrame({"queue": counts_series.index.tolist(), "count": counts_series.values.tolist()})
    domain = df["queue"].tolist()
    colors = [QUEUE_COLORS.get(q, "#64748B") for q in domain]
    chart = (
        alt.Chart(df)
        .mark_arc(innerRadius=54, outerRadius=94, stroke="#FFFFFF", strokeWidth=2)
        .encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color("queue:N", scale=alt.Scale(domain=domain, range=colors), legend=alt.Legend(title=None, columns=4)),
            tooltip=[
                alt.Tooltip("queue:N", title="Queue"),
                alt.Tooltip("count:Q", title="Messages"),
            ],
        )
        .properties(title="Batch Routing Distribution")
    )
    return _apply_glass_theme(chart, height=280)


def make_confidence_distribution_chart(conf_df: pd.DataFrame, threshold: float) -> alt.LayerChart:
    """Overlapping confidence distribution across Correct, Misrouted, and HUMAN outcomes."""
    if conf_df.empty:
        empty_df = pd.DataFrame([{"msg": "Confidence distribution unavailable without validation probabilities"}])
        return _apply_glass_theme(
            alt.Chart(empty_df).mark_text(color="#64748B").encode(text="msg:N").properties(
                title="Confidence Distribution (Correct vs. Misrouted vs. HUMAN)"
            ),
            height=280,
        )

    bins = np.linspace(0.0, 1.0, 26)
    rows = []
    for outcome in ["Correct", "HUMAN", "Misrouted"]:
        vals = conf_df.loc[conf_df["outcome"] == outcome, "confidence"].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        hist, edges = np.histogram(vals, bins=bins, density=True)
        for h, left, right in zip(hist, edges[:-1], edges[1:]):
            rows.append(
                {
                    "bin_mid": float((left + right) / 2.0),
                    "density": float(h),
                    "outcome": f"{outcome} ({len(vals)})",
                }
            )
    binned_df = pd.DataFrame(rows)
    domain = binned_df["outcome"].unique().tolist()
    palette = []
    for name in domain:
        if name.startswith("Correct"):
            palette.append("#10B981")
        elif name.startswith("Misrouted"):
            palette.append("#EF4444")
        else:
            palette.append("#8B5CF6")

    area = (
        alt.Chart(binned_df)
        .mark_area(opacity=0.45, interpolate="monotone", line=True)
        .encode(
            x=alt.X("bin_mid:Q", scale=alt.Scale(domain=[0, 1.02]), axis=alt.Axis(title="Confidence Score")),
            y=alt.Y("density:Q", stack=None, axis=alt.Axis(title="Density")),
            color=alt.Color("outcome:N", scale=alt.Scale(domain=domain, range=palette), legend=alt.Legend(title=None, columns=3)),
            tooltip=[
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("bin_mid:Q", title="Confidence", format=".2f"),
                alt.Tooltip("density:Q", title="Density", format=".2f"),
            ],
        )
    )
    thr_df = pd.DataFrame([{"threshold": threshold}])
    rule = alt.Chart(thr_df).mark_rule(color="#0F172A", strokeDash=[5, 4], strokeWidth=2).encode(x="threshold:Q")
    return _apply_glass_theme(
        alt.layer(area, rule).properties(title="Confidence Distribution"),
        height=280,
    )


def make_error_tags_chart(error_df: pd.DataFrame) -> alt.Chart | alt.LayerChart:
    """Horizontal bar chart of error tag / cause counts in the selected audit log."""
    if error_df.empty or "Error Tag" not in error_df.columns:
        empty_df = pd.DataFrame([{"msg": "No matching error rows"}])
        return _apply_glass_theme(
            alt.Chart(empty_df).mark_text(color="#64748B").encode(text="msg:N").properties(title="Misroute & Error Tag Breakdown"),
            height=280,
        )

    counts = (
        error_df["Error Tag"]
        .replace("", "unspecified")
        .value_counts()
        .reset_index()
    )
    counts.columns = ["tag", "count"]
    counts["color"] = counts["tag"].map(
        lambda t: "#EF4444" if ("fraud" in str(t).lower() or "oos" in str(t).lower()) else "#6366F1"
    )
    order = counts["tag"].tolist()

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=6, size=20)
        .encode(
            x=alt.X("count:Q", axis=alt.Axis(title="Messages")),
            y=alt.Y("tag:N", sort=order, axis=alt.Axis(title=None, labelLimit=180)),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[alt.Tooltip("tag:N", title="Tag"), alt.Tooltip("count:Q", title="Count")],
        )
    )
    labels = (
        alt.Chart(counts)
        .mark_text(align="left", dx=5, fontSize=11, fontWeight=600, color="#1E293B")
        .encode(x="count:Q", y=alt.Y("tag:N", sort=order), text="count:Q")
    )
    return _apply_glass_theme(
        alt.layer(bars, labels).properties(title="Misroute & Error Tag Breakdown"),
        height=280,
    )
