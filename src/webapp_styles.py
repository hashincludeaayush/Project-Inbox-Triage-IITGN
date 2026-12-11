"""Glassmorphism and Soft Neumorphism CSS & HTML components for the Streamlit app."""

from __future__ import annotations

import html
from typing import Any

QUEUE_COLORS: dict[str, str] = {
    "FRAUD": "#EF4444",
    "CARDS": "#6366F1",
    "CHARGES": "#8B5CF6",
    "TRANSFERS": "#0EA5E9",
    "TOPUPS": "#14B8A6",
    "ACCOUNT": "#64748B",
    "CASH": "#F59E0B",
    "HUMAN": "#F97316",
    "OUT_OF_SCOPE": "#94A3B8",
}

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(99, 102, 241, 0.16) 0%, transparent 38%),
        radial-gradient(circle at 88% 15%, rgba(14, 165, 233, 0.14) 0%, transparent 36%),
        radial-gradient(circle at 55% 88%, rgba(139, 92, 246, 0.12) 0%, transparent 42%),
        linear-gradient(135deg, #EEF2FF 0%, #F8FAFC 52%, #EFF6FF 100%);
    color: #0F172A;
}

/* Tighten top padding and keep wide layout airy */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1480px;
}

/* Left Streamlit sidebar frosted glass */
section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.68) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-right: 1px solid rgba(255, 255, 255, 0.9);
    box-shadow: 6px 0 28px rgba(15, 23, 42, 0.05);
}

section[data-testid="stSidebar"] .stRadio > div {
    gap: 0.45rem;
}

section[data-testid="stSidebar"] .stRadio label {
    background: rgba(255, 255, 255, 0.65);
    border: 1px solid rgba(226, 232, 240, 0.9);
    border-radius: 14px;
    padding: 0.55rem 0.85rem;
    box-shadow: 3px 3px 8px rgba(148, 163, 184, 0.16), -3px -3px 8px rgba(255, 255, 255, 0.85);
    transition: all 0.18s ease;
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
    color: #FFFFFF !important;
    border-color: rgba(255, 255, 255, 0.4);
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35);
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700;
}

/* Neumorphic buttons & pills */
.stButton > button {
    border-radius: 14px !important;
    border: 1px solid rgba(255, 255, 255, 0.85) !important;
    background: rgba(255, 255, 255, 0.82) !important;
    color: #1E293B !important;
    font-weight: 600 !important;
    box-shadow: 4px 4px 12px rgba(148, 163, 184, 0.22), -4px -4px 12px rgba(255, 255, 255, 0.92) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 6px 6px 16px rgba(99, 102, 241, 0.20), -4px -4px 12px rgba(255, 255, 255, 0.95) !important;
    border-color: rgba(99, 102, 241, 0.4) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35) !important;
}

/* Text inputs & textareas */
.stTextArea textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.78) !important;
    border-radius: 16px !important;
    border: 1px solid rgba(226, 232, 240, 0.95) !important;
    box-shadow: inset 2px 2px 6px rgba(148, 163, 184, 0.14), inset -2px -2px 6px rgba(255, 255, 255, 0.9) !important;
}

/* Custom Glass & Neumorphic Cards */
.glass-card {
    background: rgba(255, 255, 255, 0.72);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.92);
    border-radius: 20px;
    padding: 1.1rem 1.25rem;
    box-shadow: 8px 10px 28px rgba(15, 23, 42, 0.06), -6px -6px 20px rgba(255, 255, 255, 0.85);
    margin-bottom: 0.9rem;
}

.neu-tile {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.90), rgba(241, 245, 249, 0.80));
    border: 1px solid rgba(255, 255, 255, 0.95);
    border-radius: 18px;
    padding: 0.95rem 1.05rem;
    box-shadow: 6px 8px 18px rgba(148, 163, 184, 0.22), -5px -5px 14px rgba(255, 255, 255, 0.95);
    margin-bottom: 0.75rem;
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    letter-spacing: 0.02em;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    margin-bottom: 0.4rem;
}

.pill {
    display: inline-block;
    padding: 0.20rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.pill-pass {
    background: rgba(16, 185, 129, 0.14);
    color: #047857;
    border: 1px solid rgba(16, 185, 129, 0.30);
}

.pill-fail {
    background: rgba(239, 68, 68, 0.14);
    color: #B91C1C;
    border: 1px solid rgba(239, 68, 68, 0.30);
}

.pill-warn {
    background: rgba(245, 158, 11, 0.16);
    color: #B45309;
    border: 1px solid rgba(245, 158, 11, 0.32);
}

.pill-info {
    background: rgba(99, 102, 241, 0.13);
    color: #4338CA;
    border: 1px solid rgba(99, 102, 241, 0.28);
}

.page-title {
    font-size: 1.85rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin-bottom: 0.15rem;
}

.page-subtitle {
    font-size: 0.92rem;
    color: #475569;
    margin-bottom: 1.0rem;
}

.decision-banner {
    border-radius: 18px;
    padding: 1rem 1.2rem;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin: 0.65rem 0 0.95rem 0;
}

.decision-fraud {
    background: rgba(254, 226, 226, 0.78);
    border: 1.5px solid rgba(239, 68, 68, 0.55);
    box-shadow: 0 8px 24px rgba(239, 68, 68, 0.14);
}

.decision-human {
    background: rgba(254, 243, 199, 0.80);
    border: 1.5px solid rgba(245, 158, 11, 0.50);
    box-shadow: 0 8px 24px rgba(245, 158, 11, 0.14);
}

.decision-queue {
    background: rgba(224, 231, 255, 0.78);
    border: 1.5px solid rgba(99, 102, 241, 0.48);
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.14);
}

.github-btn {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
    color: #FFFFFF !important;
    text-decoration: none !important;
    padding: 0.65rem 0.85rem;
    border-radius: 14px;
    font-size: 0.76rem;
    font-weight: 700;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.22);
    margin: 0.55rem 0 0.9rem 0;
    word-break: break-word;
}

.github-btn:hover {
    opacity: 0.93;
}

.contrib-row {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.48rem 0.55rem;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.55);
    border: 1px solid rgba(226, 232, 240, 0.8);
    margin-bottom: 0.45rem;
}

.contrib-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 800;
    flex-shrink: 0;
}

.contrib-name {
    font-size: 0.80rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}

.contrib-name a {
    color: #4338CA;
    text-decoration: none;
    font-weight: 600;
}

.contrib-role {
    font-size: 0.71rem;
    color: #64748B;
}

.prototype-note {
    background: rgba(255, 255, 255, 0.62);
    border: 1px dashed rgba(99, 102, 241, 0.35);
    border-radius: 14px;
    padding: 0.6rem 0.8rem;
    font-size: 0.73rem;
    color: #475569;
    margin-top: 0.75rem;
}
</style>
"""


def kpi_tile_html(
    label: str,
    value: str,
    badge_text: str,
    badge_kind: str = "pass",
) -> str:
    """Render a soft neumorphic KPI tile."""
    pill_cls = f"pill-{badge_kind}"
    return (
        '<div class="neu-tile">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<span class="pill {pill_cls}">{html.escape(badge_text)}</span>'
        "</div>"
    )


def decision_banner_html(
    queue: str,
    confidence: float,
    reason_label: str,
    comparisons: list[tuple[str, str, float]],
) -> str:
    """Render the frosted-glass live routing decision banner with peer model pills."""
    if queue == "FRAUD":
        cls = "decision-fraud"
        title_color = "#B91C1C"
        icon = "🚨"
    elif queue == "HUMAN":
        cls = "decision-human"
        title_color = "#B45309"
        icon = "🧑‍💼"
    else:
        cls = "decision-queue"
        title_color = "#3730A3"
        icon = "✅"

    pills_html = "".join(
        f'<span class="pill pill-info" style="margin-left:0.35rem;">'
        f'{html.escape(name)}: {html.escape(q)} ({conf:.2f})</span>'
        for name, q, conf in comparisons
    )

    return (
        f'<div class="decision-banner {cls}">'
        "<div>"
        f'<div style="font-size:1.12rem;font-weight:800;color:{title_color};">'
        f"{icon} ROUTED QUEUE: {html.escape(queue)}</div>"
        f'<div style="font-size:0.82rem;color:#334155;margin-top:0.2rem;">'
        f"{html.escape(reason_label)}</div>"
        "</div>"
        '<div style="text-align:right;">'
        f'<div style="font-size:0.95rem;font-weight:700;color:#0F172A;margin-bottom:0.3rem;">'
        f"Confidence: {confidence:.3f}</div>"
        f"<div>{pills_html}</div>"
        "</div>"
        "</div>"
    )


def contributors_panel_html(
    repo_url: str,
    repo_label: str,
    contributors: list[dict[str, str]],
) -> str:
    """Render the right-corner glassmorphic Contributors & GitHub Repo panel."""
    rows_html = []
    for c in contributors:
        rows_html.append(
            '<div class="contrib-row">'
            f'<div class="contrib-avatar" style="background:{html.escape(c["color"])};">'
            f'{html.escape(c["initials"])}</div>'
            "<div>"
            f'<div class="contrib-name">{html.escape(c["name"])} '
            f'<a href="{html.escape(c["url"])}" target="_blank">{html.escape(c["handle"])}</a>'
            "</div>"
            f'<div class="contrib-role">{html.escape(c["role"])}</div>'
            "</div>"
            "</div>"
        )

    github_svg = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="white" '
        'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
        '<path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 '
        '0-.28-.01-1.02-.02-2-3.2.7-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.71.08-.71 '
        '1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.69 '
        '0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.18 1.18a11.03 11.03 0 0 1 5.8 0c2.21-1.49 '
        '3.18-1.18 3.18-1.18.63 1.59.23 2.77.11 3.06.74.81 1.19 1.84 1.19 3.1 0 4.42-2.69 5.4-5.26 5.68.41.36.78 '
        '1.06.78 2.14 0 1.55-.01 2.8-.01 3.18 0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z"/>'
        "</svg>"
    )

    return (
        '<div class="glass-card">'
        '<div style="font-size:0.95rem;font-weight:800;color:#0F172A;">Contributors &amp; Repo</div>'
        f'<a class="github-btn" href="{html.escape(repo_url)}" target="_blank">'
        f"{github_svg}<span>{html.escape(repo_label)}</span></a>"
        '<div style="font-size:0.70rem;font-weight:700;color:#64748B;letter-spacing:0.06em;'
        'margin-bottom:0.45rem;">PROJECT TEAM</div>'
        + "".join(rows_html)
        + '<div class="prototype-note">'
        "<strong>Scope &amp; Safety:</strong> Teaching prototype on validation &amp; Field A/B "
        "samples. <code>frozen_test.csv</code> is excluded; not approved for live banking."
        "</div>"
        "</div>"
    )
