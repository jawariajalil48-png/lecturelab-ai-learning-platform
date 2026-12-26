"""Shared LectureLab GUI helpers (theme, hero, cards, headers).

Everything here is offline-safe: no external fonts, images or URLs.
"""

from html import escape

import streamlit as st

NAVY = "#17365D"
TEAL = "#0F766E"
GOLD = "#C49002"
INK = "#1F2937"
MUTED = "#5B6B7F"
PAPER = "#F7F9FC"
CARD = "#FFFFFF"
LINE = "#D9E2EC"

SECTION_META = {
    "Dashboard": ("🏠", "Overview", "Start here"),
    "Lecture Generator": ("📚", "Learning package", "Connected flow"),
    "AI Prediction": ("🎯", "Prediction + regression", "Classification + Regression"),
    "Learning Agent": ("🤖", "Agent simulation", "Interactive simulation"),
    "Knowledge Graph": ("🕸️", "Graph database", "Neo4j graph"),
    "Learning DNA": ("🧬", "Original extension", "Personalised profile"),
}


def apply_theme() -> None:
    """Inject robust, light-theme CSS on top of .streamlit/config.toml."""
    st.markdown(
        """
        <style>
        :root { --ll-navy:#17365D; --ll-teal:#0F766E; --ll-gold:#C49002;
                --ll-ink:#1F2937; --ll-muted:#5B6B7F; --ll-line:#D9E2EC; }
        .stApp { background: linear-gradient(180deg,#F7F9FC 0%,#EEF4F8 100%); }
        .block-container { max-width: 1240px; padding-top: 1.4rem; padding-bottom: 2.5rem; }
        h1, h2, h3 { color: var(--ll-navy); letter-spacing: -0.02em; }
        h1 { font-size: 2.25rem !important; }
        p, li, label { color: var(--ll-ink); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg,#102A43 0%,#17365D 55%,#0F4C5C 100%);
        }
        [data-testid="stSidebar"] * { color: #F8FAFC !important; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color:#D9E2EC !important; }
        [data-testid="stSidebar"] .stRadio label {
            border: 1px solid rgba(255,255,255,.18); border-radius: 12px;
            padding: .45rem .6rem; margin: .18rem 0; background: rgba(255,255,255,.06);
        }
        [data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,.14); }
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px; font-weight: 650; border: 1px solid var(--ll-line);
            box-shadow: 0 2px 8px rgba(23,54,93,.08);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg,#0F766E,#155E75); border-color:#0F766E;
        }
        [data-testid="stMetric"] {
            background:#FFFFFF; border:1px solid var(--ll-line); border-radius:16px;
            padding: .85rem 1rem; box-shadow:0 6px 18px rgba(23,54,93,.07);
        }
        [data-testid="stMetricLabel"] * { color:var(--ll-muted) !important; font-weight:650; }
        [data-testid="stMetricValue"] { font-size:1.9rem !important; white-space:normal !important;
            overflow:visible !important; text-overflow:clip !important; line-height:1.15; }
        [data-testid="stMetricValue"] * { color:var(--ll-navy) !important;
            white-space:normal !important; overflow:visible !important; }
        [data-testid="stMetricDelta"] { white-space:normal !important; overflow:visible !important; }
        [data-testid="stMetricDelta"] * { white-space:normal !important; }
        [data-testid="stSidebarNav"] { display:none !important; }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border:1px solid var(--ll-line); border-radius:14px; overflow:hidden;
            box-shadow:0 4px 14px rgba(23,54,93,.05);
        }
        [data-testid="stExpander"] {
            background:#FFFFFF; border:1px solid var(--ll-line); border-radius:14px;
        }
        .ll-hero {
            background: linear-gradient(120deg,#102A43 0%,#17365D 52%,#0F766E 100%);
            color:white; border-radius:24px; padding:1.7rem 1.9rem; margin:.2rem 0 1.2rem;
            box-shadow:0 14px 34px rgba(16,42,67,.22);
        }
        .ll-hero h1 { color:white !important; margin:0 0 .35rem; font-size:2.6rem !important; }
        .ll-hero p { color:#E6EEF7; font-size:1.08rem; margin:.2rem 0 .8rem; max-width:850px; }
        .ll-badge {
            display:inline-block; padding:.28rem .65rem; margin:.12rem .25rem .12rem 0;
            border-radius:999px; background:rgba(255,255,255,.16);
            border:1px solid rgba(255,255,255,.35); color:white; font-size:.82rem; font-weight:700;
        }
        .ll-badge-light {
            display:inline-block; padding:.22rem .6rem; border-radius:999px;
            background:#E0F2F1; color:#0F4C5C; border:1px solid #BFE3DE;
            font-size:.8rem; font-weight:750;
        }
        .ll-card {
            background:#FFFFFF; border:1px solid var(--ll-line); border-radius:18px;
            padding:1.05rem 1.1rem; min-height:148px; margin-bottom:.7rem;
            box-shadow:0 8px 22px rgba(23,54,93,.07);
        }
        .ll-card h3 { margin:.15rem 0 .45rem; font-size:1.18rem !important; }
        .ll-card p { color:var(--ll-muted); margin:0; line-height:1.45; }
        .ll-kicker { color:var(--ll-teal); font-weight:800; text-transform:uppercase;
                     letter-spacing:.08em; font-size:.76rem; }
        .ll-section-head { margin:.2rem 0 1rem; }
        .ll-section-head h1 { margin-bottom:.25rem; }
        .ll-section-head p { color:var(--ll-muted); font-size:1.02rem; margin:.15rem 0 .55rem; }
        .ll-footer { color:var(--ll-muted); text-align:center; font-size:.86rem;
                     border-top:1px solid var(--ll-line); padding-top:1rem; margin-top:2rem; }
        .ll-flow { display:flex; flex-wrap:wrap; gap:.45rem; align-items:center; margin:.6rem 0 1rem; }
        .ll-flow span { background:#FFFFFF; border:1px solid var(--ll-line); border-radius:999px;
                        padding:.38rem .7rem; font-weight:700; color:var(--ll-navy); }
        .ll-flow b { color:var(--ll-teal); }
        @media (max-width: 700px) {
            .ll-hero { padding:1.25rem; } .ll-hero h1 { font-size:2rem !important; }
            .ll-card { min-height:auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def badges(items) -> str:
    return "".join(f'<span class="ll-badge">{escape(str(item))}</span>' for item in items)


def hero(title: str, subtitle: str, badge_items=()) -> None:
    st.markdown(
        f'<div class="ll-hero"><div class="ll-kicker" style="color:#F6C453">'
        f'CSC262 · AI Lab Terminal Project</div><h1>{escape(title)}</h1>'
        f'<p>{escape(subtitle)}</p>{badges(badge_items)}</div>',
        unsafe_allow_html=True,
    )


def section_header(icon: str, title: str, subtitle: str, badge: str = "") -> None:
    badge_html = f'<span class="ll-badge-light">{escape(badge)}</span>' if badge else ""
    st.markdown(
        f'<div class="ll-section-head"><h1>{escape(icon)} {escape(title)}</h1>'
        f'<p>{escape(subtitle)}</p>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def card(icon: str, title: str, description: str, badge: str = "") -> None:
    badge_html = f'<span class="ll-badge-light">{escape(badge)}</span>' if badge else ""
    st.markdown(
        f'<div class="ll-card"><div style="font-size:1.65rem">{escape(icon)}</div>'
        f'<h3>{escape(title)}</h3><p>{escape(description)}</p>'
        f'<div style="margin-top:.65rem">{badge_html}</div></div>',
        unsafe_allow_html=True,
    )


def flow(steps) -> None:
    parts = []
    for index, step in enumerate(steps):
        if index:
            parts.append("<b>→</b>")
        parts.append(f"<span>{escape(str(step))}</span>")
    st.markdown(f'<div class="ll-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<div class="ll-footer">LectureLab · CSC262 Artificial Intelligence · '
        'COMSATS University Islamabad · Runs locally in a desktop IDE · '
        'Metrics are computed from the included datasets</div>',
        unsafe_allow_html=True,
    )


def go_to(section: str) -> None:
    """Sidebar-navigation callback used by dashboard / next-step buttons."""
    st.session_state["section"] = section
