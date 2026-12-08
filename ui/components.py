"""Shared styling and UI components for the LPU attendance dashboard."""

import base64
import html
from pathlib import Path
import streamlit as st

LOGO_PATH = Path("ui/assets/lpu_round_logo.png")


def get_round_logo_base64() -> str:
    """Returns base64 encoded string of the single round circular LPU logo."""
    if LOGO_PATH.exists():
        try:
            with open(LOGO_PATH, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return ""
    return ""


def apply_lpu_glacial_css():
    """Apply restrained styling while allowing Streamlit's selected theme through."""
    st.markdown("""
        <style>
            html, body, [class*="css"] {
                font-family: "Segoe UI", Arial, sans-serif;
            }

            .stApp {
                background: transparent !important;
                color: inherit;
            }

            .stApp::before {
                content: none;
            }

            .lpu-card {
                background: rgba(127, 127, 127, 0.08);
                border: 1px solid rgba(127, 127, 127, 0.22);
                border-radius: 12px;
                padding: 18px 20px;
                box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
                transition: border-color 0.15s ease;
                position: relative;
                overflow: hidden;
            }

            .lpu-card:hover {
                border-color: rgba(243, 112, 35, 0.45);
            }

            .lpu-card::after {
                content: none;
            }

            .lpu-kpi-title {
                font-size: 0.82rem;
                letter-spacing: 0.02em;
                color: inherit;
                opacity: 0.72;
                font-weight: 600;
                margin-bottom: 8px;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .lpu-kpi-val {
                font-size: 2rem;
                font-weight: 700;
                color: inherit;
                -webkit-text-fill-color: currentColor;
                line-height: 1.1;
            }

            .lpu-kpi-sub {
                font-size: 0.82rem;
                color: inherit;
                opacity: 0.72;
                margin-top: 6px;
                font-weight: 500;
            }

            .lpu-hero-banner {
                background: rgba(127, 127, 127, 0.08);
                border: 1px solid rgba(127, 127, 127, 0.22);
                border-radius: 12px;
                padding: 14px 18px;
                margin-bottom: 18px;
                box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 16px;
            }

            .lpu-title-glow {
                font-size: 1.35rem;
                font-weight: 700;
                color: inherit;
                -webkit-text-fill-color: currentColor;
                margin: 0;
            }

            .lpu-sub-brand {
                font-size: 0.88rem;
                color: inherit;
                opacity: 0.72;
                font-weight: 500;
                margin-top: 4px;
            }

            .ai-pill {
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 4px 10px;
                border-radius: 8px;
                font-size: 0.78rem;
                font-weight: 600;
                color: inherit;
                background: rgba(127, 127, 127, 0.10);
                border: 1px solid rgba(127, 127, 127, 0.22);
            }

            .pulse-dot-lpu {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background: #f37023;
            }

            .stButton > button {
                background: #f37023 !important;
                color: #ffffff !important;
                border: 1px solid #f37023 !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
                padding: 9px 18px !important;
                box-shadow: none !important;
                transition: background-color 0.15s ease !important;
            }

            .stButton > button:hover {
                background: #d95f18 !important;
                border-color: #d95f18 !important;
                box-shadow: none !important;
                transform: none !important;
            }

            [data-testid="stSidebar"] {
                background: transparent !important;
                border-right: 1px solid rgba(127, 127, 127, 0.22) !important;
            }

            input, select, textarea {
                background: transparent !important;
                border: 1px solid rgba(127, 127, 127, 0.35) !important;
                color: inherit !important;
                border-radius: 8px !important;
            }
            input:focus, select:focus {
                border-color: #f37023 !important;
                box-shadow: 0 0 0 1px #f37023 !important;
            }

            .stApp [style*="color: #ffffff"],
            .stApp [style*="color: #bbf0ff"],
            .stApp [style*="color: #8ed9ec"],
            .stApp [style*="color: #a5b4cb"],
            .stApp [style*="color: #38ef7d"],
            .stApp [style*="color: #00f2fe"],
            .stApp [style*="color: #64b5f6"] {
                color: inherit !important;
            }

            .stApp [style*="color: #ff8533"] {
                color: #f37023 !important;
            }

            .stApp [style*="background: rgba(243, 112, 35, 0.12)"],
            .stApp [style*="background: rgba(0, 242, 254, 0.06)"],
            .stApp [style*="background: rgba(0, 242, 254, 0.08)"],
            .stApp [style*="background: rgba(56, 239, 125, 0.06)"] {
                background: rgba(127, 127, 127, 0.08) !important;
                border-color: rgba(127, 127, 127, 0.22) !important;
            }

            .lpu-status-strip {
                display: flex;
                gap: 8px;
                align-items: baseline;
                padding: 0 0 12px;
                margin-bottom: 18px;
                border-bottom: 1px solid rgba(127, 127, 127, 0.22);
            }

            .lpu-status-strip-label {
                color: inherit;
                opacity: 0.7;
                font-size: 0.85rem;
            }
        </style>
    """, unsafe_allow_html=True)


def render_lpu_hero_header(faculty_name: str = None, subject_name: str = None):
    """Renders the top branding banner with the single round LPU seal and faculty context."""
    faculty_badge = f'<div class="ai-pill ai-pill-lpu">👨‍🏫 FACULTY: {html.escape(faculty_name)}</div>' if faculty_name else ''
    subj_badge = f'<div class="ai-pill ai-pill-cyan">📚 SUBJECT: {html.escape(subject_name)}</div>' if subject_name else ''
    b64 = get_round_logo_base64()
    logo_html = f'<img src="data:image/png;base64,{b64}" width="65" height="65" style="filter: drop-shadow(0 0 12px rgba(243, 112, 35, 0.45)); border-radius: 50%; flex-shrink: 0;" />' if b64 else ''

    st.markdown(f"""
        <div class="lpu-hero-banner">
            <div style="display: flex; align-items: center; gap: 18px;">
                {logo_html}
                <div>
                    <div style="font-size: 0.82rem; font-weight: 600; color: #ff8533;">
                        Lovely Professional University
                    </div>
                    <h1 class="lpu-title-glow" style="margin: 2px 0;">Smart Face Recognition Attendance System</h1>
                    <div class="lpu-sub-brand">
                        Manage student attendance and class schedules
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">
                {faculty_badge}
                {subj_badge}
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_lpu_kpi(title: str, value: str, subtitle: str = "", icon: str = "🎓", border_color: str = "#f37023"):
    """Renders an LPU Solar-Glacial KPI metric card."""
    st.markdown(f"""
        <div class="lpu-card" style="border-left: 4px solid {border_color};">
            <div class="lpu-kpi-title">
                <span>{html.escape(icon)}</span> {html.escape(title)}
            </div>
            <div class="lpu-kpi-val">
                {html.escape(value)}
            </div>
            {f'<div class="lpu-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ''}
        </div>
    """, unsafe_allow_html=True)


def render_lpu_status_strip(active_period: str = "Auto-Sync"):
    """Shows the class period currently selected for attendance."""
    st.markdown(f"""
        <div class="lpu-status-strip">
            <span class="lpu-status-strip-label">Current class:</span>
            <div>
                {html.escape(active_period)}
            </div>
        </div>
    """, unsafe_allow_html=True)
