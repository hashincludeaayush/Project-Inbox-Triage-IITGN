"""Glassmorphism and Soft Neumorphism CSS & HTML components for the Streamlit app."""

from __future__ import annotations

import html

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

:root {
    color-scheme: light !important;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
}

/* Transparent top toolbar so title never collides with a dark bar */
header[data-testid="stHeader"] {
    background: rgba(238, 242, 255, 0.55) !important;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    color: #0F172A !important;
}
header[data-testid="stHeader"] * {
    color: #334155 !important;
}

.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(99, 102, 241, 0.16) 0%, transparent 38%),
        radial-gradient(circle at 88% 15%, rgba(14, 165, 233, 0.14) 0%, transparent 36%),
        radial-gradient(circle at 55% 88%, rgba(139, 92, 246, 0.12) 0%, transparent 42%),
        linear-gradient(135deg, #EEF2FF 0%, #F8FAFC 52%, #EFF6FF 100%) !important;
    color: #0F172A !important;
}

.block-container {
    padding-top: 3.1rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
    max-width: 1520px;
}

/* Left Streamlit sidebar frosted glass + explicit dark text contrast */
section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.78) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-right: 1px solid rgba(226, 232, 240, 0.95);
    box-shadow: 6px 0 28px rgba(15, 23, 42, 0.06);
    color: #0F172A !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small {
    color: #0F172A !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #475569 !important;
}

section[data-testid="stSidebar"] .stRadio > div {
    gap: 0.45rem;
}

section[data-testid="stSidebar"] .stRadio label {
    background: rgba(255, 255, 255, 0.85) !important;
    border: 1px solid rgba(203, 213, 225, 0.85) !important;
    border-radius: 14px !important;
    padding: 0.52rem 0.85rem !important;
    box-shadow: 3px 3px 8px rgba(148, 163, 184, 0.16), -3px -3px 8px rgba(255, 255, 255, 0.9);
    transition: all 0.18s ease;
}

section[data-testid="stSidebar"] .stRadio label p {
    color: #1E293B !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%) !important;
    border-color: rgba(255, 255, 255, 0.4) !important;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35);
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) p,
section[data-testid="stSidebar"] .stRadio label:has(input:checked) span {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Native Streamlit bordered containers styled as true frosted glass cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.76) !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    border-radius: 20px !important;
    padding: 0.85rem 1.05rem !important;
    box-shadow: 8px 10px 26px rgba(15, 23, 42, 0.06), -6px -6px 18px rgba(255, 255, 255, 0.88) !important;
    margin-bottom: 0.85rem;
}

/* Neumorphic buttons & download buttons */
.stButton > button,
.stDownloadButton > button {
    border-radius: 14px !important;
    border: 1px solid rgba(203, 213, 225, 0.9) !important;
    background: linear-gradient(145deg, #FFFFFF, #F1F5F9) !important;
    color: #0F172A !important;
    font-weight: 600 !important;
    box-shadow: 4px 4px 10px rgba(148, 163, 184, 0.22), -4px -4px 10px rgba(255, 255, 255, 0.95) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

.stButton > button p,
.stDownloadButton > button p {
    color: #0F172A !important;
    font-weight: 600 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 6px 6px 14px rgba(99, 102, 241, 0.22), -4px -4px 10px rgba(255, 255, 255, 0.98) !important;
    border-color: rgba(99, 102, 241, 0.45) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%) !important;
    border-color: rgba(255, 255, 255, 0.35) !important;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35) !important;
}

.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Form inputs, selectboxes, labels, and file uploader light contrast */
.stTextArea label, .stTextInput label, .stSelectbox label, .stSlider label,
[data-testid="stFileUploader"] label, [data-testid="stExpander"] summary p {
    color: #0F172A !important;
    font-weight: 600 !important;
}

.stTextArea textarea, .stTextInput input {
    background: rgba(255, 255, 255, 0.92) !important;
    color: #0F172A !important;
    border-radius: 14px !important;
    border: 1px solid rgba(203, 213, 225, 0.95) !important;
    box-shadow: inset 2px 2px 6px rgba(148, 163, 184, 0.14), inset -2px -2px 6px rgba(255, 255, 255, 0.9) !important;
}

.stTextArea textarea::placeholder, .stTextInput input::placeholder {
    color: #64748B !important;
}

div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.92) !important;
    color: #0F172A !important;
    border-radius: 14px !important;
    border: 1px solid rgba(203, 213, 225, 0.95) !important;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] div {
    color: #0F172A !important;
}

/* File uploader dropzone light glass style */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(248, 250, 252, 0.92) !important;
    border: 1.5px dashed rgba(99, 102, 241, 0.45) !important;
    border-radius: 16px !important;
    color: #0F172A !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div {
    color: #334155 !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #FFFFFF !important;
    color: #4338CA !important;
    border: 1px solid rgba(99, 102, 241, 0.35) !important;
    border-radius: 12px !important;
}

/* Custom HTML Glass & Neumorphic Cards */
.glass-card {
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.95);
    border-radius: 20px;
    padding: 1.05rem 1.15rem;
    box-shadow: 8px 10px 26px rgba(15, 23, 42, 0.06), -6px -6px 18px rgba(255, 255, 255, 0.88);
    margin-bottom: 0.85rem;
}

.neu-tile {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.94), rgba(241, 245, 249, 0.86));
    border: 1px solid rgba(255, 255, 255, 0.98);
    border-radius: 18px;
    padding: 0.90rem 1.00rem;
    box-shadow: 6px 8px 18px rgba(148, 163, 184, 0.22), -5px -5px 14px rgba(255, 255, 255, 0.96);
    margin-bottom: 0.75rem;
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748B;
    letter-spacing: 0.01em;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.48rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    margin-bottom: 0.42rem;
}

.pill {
    display: inline-block;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.01em;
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
    font-size: 1.80rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin-bottom: 0.15rem;
    line-height: 1.2;
}

.page-subtitle {
    font-size: 0.92rem;
    color: #475569;
    margin-bottom: 0.95rem;
}

.decision-banner {
    border-radius: 18px;
    padding: 0.95rem 1.15rem;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin: 0.45rem 0 0.9rem 0;
}

.decision-fraud {
    background: rgba(254, 226, 226, 0.85);
    border: 1.5px solid rgba(239, 68, 68, 0.55);
    box-shadow: 0 8px 24px rgba(239, 68, 68, 0.14);
}

.decision-human {
    background: rgba(254, 243, 199, 0.85);
    border: 1.5px solid rgba(245, 158, 11, 0.50);
    box-shadow: 0 8px 24px rgba(245, 158, 11, 0.14);
}

.decision-queue {
    background: rgba(224, 231, 255, 0.85);
    border: 1.5px solid rgba(99, 102, 241, 0.48);
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.14);
}

.github-btn {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
    color: #FFFFFF !important;
    text-decoration: none !important;
    padding: 0.65rem 0.85rem;
    border-radius: 14px;
    font-size: 0.78rem;
    font-weight: 700;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.20);
    margin: 0.55rem 0 0.85rem 0;
}

.github-btn:hover {
    opacity: 0.93;
}

.contrib-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.50rem 0.60rem;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.75);
    border: 1px solid rgba(226, 232, 240, 0.9);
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

.contrib-handle {
    font-size: 0.72rem;
    font-weight: 600;
    color: #4338CA !important;
    text-decoration: none !important;
    display: block;
    word-break: break-word;
}

.contrib-role {
    font-size: 0.70rem;
    color: #64748B;
}

.prototype-note {
    background: rgba(241, 245, 249, 0.88);
    border: 1px dashed rgba(99, 102, 241, 0.40);
    border-radius: 14px;
    padding: 0.65rem 0.8rem;
    font-size: 0.72rem;
    color: #334155;
    margin-top: 0.75rem;
    line-height: 1.45;
}

.prototype-note code {
    background: rgba(99, 102, 241, 0.12) !important;
    color: #3730A3 !important;
    padding: 0.1rem 0.35rem;
    border-radius: 6px;
    font-weight: 600;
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
        f'<span class="pill pill-info" style="margin:0.15rem 0 0.15rem 0.35rem;">'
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
            '<div style="min-width:0;">'
            f'<div class="contrib-name">{html.escape(c["name"])}</div>'
            f'<a class="contrib-handle" href="{html.escape(c["url"])}" target="_blank">'
            f'{html.escape(c["handle"])}</a>'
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
        f"{github_svg}"
        '<div><div style="font-size:0.78rem;font-weight:700;line-height:1.15;">GitHub Repository</div>'
        f'<div style="font-size:0.66rem;font-weight:500;color:#CBD5E1;margin-top:0.1rem;">'
        f"{html.escape(repo_label)}</div></div></a>"
        '<div style="font-size:0.70rem;font-weight:700;color:#64748B;letter-spacing:0.06em;'
        'margin-bottom:0.45rem;">PROJECT TEAM</div>'
        + "".join(rows_html)
        + '<div class="prototype-note">'
        "<strong>Scope &amp; Safety:</strong> Teaching prototype on validation &amp; Field A/B "
        "samples. <code>frozen_test.csv</code> is excluded; not approved for live banking."
        "</div>"
        "</div>"
    )
